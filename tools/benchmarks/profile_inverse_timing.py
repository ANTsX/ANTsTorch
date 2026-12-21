#!/usr/bin/env python3
"""Diagnostic-only script (not part of the test suite or the comparison harness):
measures how much of one deformable SyN registration's wall-clock time is spent
inside the warp-inversion solvers, to test the hypothesis that antstorch's slower
wall time vs syntx on the *_regadam arms (see the 2026-12-20 project discussion)
comes from per-step host<->device synchronization inside the inverse-field
maintenance (Anderson refresh / end-of-level polish / composed-inverse LM polish),
not from the regularizer math itself.

Monkeypatches antstorch.syn.syn.update_inverse_field_nd and
..._hybrid_lm (both already bound into that module's namespace via
`from .core.inverse import ...`) to time each call, bracketed by
torch.mps.synchronize() / torch.cuda.synchronize() so the measured duration isn't
polluted by MPS/CUDA's async dispatch queue leaking into neighboring, unwrapped
ops. Calls are bucketed by their `steps` kwarg, which is a reliable fingerprint of
the call site in antstorch/syn/syn.py:
  - steps=in_loop_inverse_steps (10 by default)      -> "refresh" / "per_iteration" schedule, inside the main loop
  - steps=polish_inv_steps or max(in_loop,10) (30)    -> end-of-level polish (update_inverse_field_nd)
  - steps=end_of_level_inverse_steps                  -> end_of_level schedule's single inverse
  - steps=compose_polish_steps (update_inverse_field_nd_hybrid_lm) -> composed-inverse LM polish (full res)

Usage (same PYTHONPATH as tools/benchmarks/run_all_arms.sh), reusing an already
cached canonical affine so only the deformable stage is timed:

    PYTHONPATH=$HOME/Pkg/syntx/src:$HOME/Pkg/ANTsTorch \
    python3 tools/benchmarks/profile_inverse_timing.py \
        --pair 0 --model gaussian_regadam --device mps \
        --canonical-affine-dir ~/Desktop/mindboggle_mps_90_all/regadam/antstorch_canonical_affines

Run it once per model of interest (e.g. gaussian_regadam, dsti_regadam,
navier_regadam, div_curl_regadam, sobolev_regadam -- the five in the pasted log)
to see whether the inverse-solver share of total time is consistently large across
all of them (the architecture-level explanation) or concentrated in one (a
narrower, regularizer-specific explanation).
"""
import argparse
import sys
import time
from collections import defaultdict
from pathlib import Path

ANTSTORCH_ROOT = str(Path(__file__).resolve().parents[2])
sys.path.insert(0, ANTSTORCH_ROOT)

import torch  # noqa: E402  (must precede `import ants` elsewhere; harmless here)
import antstorch.syn.syn as syn_mod  # noqa: E402
from antstorch.benchmark.evaluate import evaluate_mindboggle_pair  # noqa: E402

_stats = defaultdict(lambda: [0, 0.0])  # (fn_name, steps) -> [call_count, total_seconds]


def _sync(device_type):
    if device_type == "mps" and torch.backends.mps.is_available():
        torch.mps.synchronize()
    elif device_type == "cuda" and torch.cuda.is_available():
        torch.cuda.synchronize()


def _instrument(fn, name):
    def wrapped(*args, **kwargs):
        steps = kwargs.get("steps")
        tensor_arg = args[0] if args else kwargs.get("W_disp")
        device_type = tensor_arg.device.type if hasattr(tensor_arg, "device") else "cpu"
        _sync(device_type)
        t0 = time.perf_counter()
        out = fn(*args, **kwargs)
        _sync(device_type)
        dt = time.perf_counter() - t0
        key = (name, steps)
        _stats[key][0] += 1
        _stats[key][1] += dt
        return out
    return wrapped


syn_mod.update_inverse_field_nd = _instrument(syn_mod.update_inverse_field_nd, "update_inverse_field_nd")
syn_mod.update_inverse_field_nd_hybrid_lm = _instrument(
    syn_mod.update_inverse_field_nd_hybrid_lm, "update_inverse_field_nd_hybrid_lm"
)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--pair", type=int, default=0, help="Pair index (0-89).")
    ap.add_argument("--model", default="gaussian_regadam")
    ap.add_argument("--device", default="mps")
    ap.add_argument("--data-dir", default=None)
    ap.add_argument(
        "--canonical-affine-dir", required=True,
        help="Reuse an already-fit affine cache (e.g. the one phase 'main' or 'regadam' wrote) "
             "so this only times the deformable stage, not affine fitting.",
    )
    ap.add_argument(
        "--inverse-method", default=None, choices=["anderson", "hybrid_lm", "fixed_point"],
        help="Override syn_registration(inverse_method=...) for every inverse call in this run "
             "(refresh/per_iteration, end-of-level polish, end_of_level). Omit to use the "
             "syntx-aligned default (anderson). Note: the final composed-inverse LM polish "
             "(update_inverse_field_nd_hybrid_lm, compose_polish_tol) always runs regardless of "
             "this flag -- it is a separate, hardcoded call in syn.py, not routed through "
             "inverse_method.",
    )
    ap.add_argument(
        "--check-interval", type=int, default=None,
        help="anderson only: throttle the early-exit check every N iterations (syntx's own "
             "pattern, 2026-12-20 port). Ignored unless --inverse-method anderson.",
    )
    ap.add_argument(
        "--check-after", type=int, default=None,
        help="anderson only: first early-exit check after this many iterations, then every "
             "--check-interval. Ignored unless --inverse-method anderson.",
    )
    args = ap.parse_args()

    extra_kwargs = {}
    if args.inverse_method is not None:
        extra_kwargs["inverse_method"] = args.inverse_method
    if args.check_interval is not None:
        extra_kwargs["check_interval"] = args.check_interval
    if args.check_after is not None:
        extra_kwargs["check_after"] = args.check_after

    t0 = time.perf_counter()
    result = evaluate_mindboggle_pair(
        pair_idx=args.pair,
        model=args.model,
        device=args.device,
        data_dir=args.data_dir,
        canonical_affine_dir=args.canonical_affine_dir,
        verbose=False,
        **extra_kwargs,
    )
    wall_total = time.perf_counter() - t0
    deform_s = result.get("deformable_seconds")

    print(f"\n=== profil d'inversion -- pair {args.pair}, modele {args.model}, device {args.device}, "
          f"inverse_method={args.inverse_method or '(defaut)'} "
          f"check_interval={args.check_interval} check_after={args.check_after} ===")
    print(f"temps total evaluate_mindboggle_pair (I/O + N4 + affine + deformable) : {wall_total:.1f}s")
    if deform_s is not None:
        print(f"temps deformable rapporte par le harnais (deformable_seconds)      : {deform_s:.1f}s")
    for k in ("dice_sym", "dice_fixed", "dice_moving", "folding_pct", "min_jacobian"):
        if k in result:
            print(f"  {k}: {result[k]:.4f}")

    inv_total = 0.0
    rows = sorted(_stats.items(), key=lambda kv: -kv[1][1])
    for (name, steps), (count, secs) in rows:
        inv_total += secs
        print(f"  {name}(steps={steps}): {count} appels, {secs:.1f}s cumule, {secs / count * 1000:.1f}ms/appel")

    denom = deform_s if deform_s else wall_total
    print(f"  -- somme des solveurs d'inverse : {inv_total:.1f}s "
          f"({100 * inv_total / denom:.1f}% du temps {'deformable' if deform_s else 'total'})")


if __name__ == "__main__":
    main()
