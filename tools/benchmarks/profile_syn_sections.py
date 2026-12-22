#!/usr/bin/env python3
"""Diagnostic-only: where does one antstorch dense-SyN registration spend its time?

Runs ``evaluate_mindboggle_pair`` for one pair/model with the same settings as the fair
(iso-algorithm) mode of ``compare_syntx_antstorch_mindboggle.py`` (inverse_schedule='refresh',
10 in-loop inverse steps, syntx_parity, use_analytical_gradients=False, Anderson inverses), and
times each section of ``antstorch.syn.syn`` by wrapping it, bracketed by a device
synchronization so that asynchronously queued GPU work is charged to the section that queued it:

  objective           the similarity loss and its half-warp gradients (fused path), or the
                      sampling + loss forward (autograd path; its backward lands in "rest of loop")
  regularizer         _apply_regularizer (both half-warps)
  cfl                 _cfl_normalize
  eulerian_update     _eulerian_update (warp composition)
  inverse[steps=N]    update_inverse_field_nd, by call site (10 = in-loop refresh, 30 = level polish)
  inverse_lm_polish   update_inverse_field_nd_hybrid_lm (final composed-inverse polish)
  digital_diffeo      enforce_digital_diffeomorphism_nd (final projection)
  compose             _compose_fixed_grid (final forward/inverse composition)
  rest of loop        _fit_syn_level minus the sections above (autograd backward, finiteness
                      check, best-state copies, Python overhead)
  outside levels      syn_registration minus _fit_syn_level (setup, pyramid, final steps not
                      listed, transform export)

The synchronizations themselves add some time, so the section total can exceed an
unsynchronized run; the split is what matters. A warm-up run (not reported) comes first, so
kernel compilation and allocator growth are excluded.

Usage (reusing the canonical affine the comparison harness already wrote):

    python3 tools/benchmarks/profile_syn_sections.py --pair 8 --model gaussian --device cuda \\
        --canonical-affine-dir ~/Desktop/test_fused/antstorch_canonical_affines

    # same, autograd path instead of the fused kernels:
    ANTSTORCH_DISABLE_FUSED_SYN_KERNELS=1 python3 tools/benchmarks/profile_syn_sections.py ...
"""
import argparse
import os
import sys
import time
from collections import defaultdict
from pathlib import Path

ANTSTORCH_ROOT = str(Path(__file__).resolve().parents[2])
sys.path.insert(0, ANTSTORCH_ROOT)

import torch  # noqa: E402  (before ants)
import antstorch.syn.syn as syn_mod  # noqa: E402
import antstorch.syn.core.digital_diffeomorphism as dd_mod  # noqa: E402
from antstorch.benchmark.evaluate import evaluate_mindboggle_pair  # noqa: E402

_stats = defaultdict(lambda: [0, 0.0])          # section key -> [calls, seconds]
_child_time = defaultdict(float)                 # outer name -> seconds spent in its direct child sections
_stack = []                                      # active wrapped calls: (key, is_outer)
_DEVICE_TYPE = ["cpu"]


def _sync():
    if _DEVICE_TYPE[0] == "cuda":
        torch.cuda.synchronize()
    elif _DEVICE_TYPE[0] == "mps":
        torch.mps.synchronize()


def _wrap(key_fn, fn, outer=False):
    def wrapped(*args, **kwargs):
        key = key_fn(args, kwargs)
        # Only the outermost occurrence of a section is timed (a section called from inside another
        # timed section is already part of that one).
        if _stack and not _stack[-1][1]:
            return fn(*args, **kwargs)
        parent = _stack[-1][0] if _stack else None
        _sync()
        _stack.append((key, outer))
        t0 = time.perf_counter()
        try:
            return fn(*args, **kwargs)
        finally:
            _sync()
            dt = time.perf_counter() - t0
            _stack.pop()
            _stats[key][0] += 1
            _stats[key][1] += dt
            if parent is not None:
                _child_time[parent] += dt
    return wrapped


def _timed(key_fn, fn):
    return _wrap(key_fn, fn)


def _outer(name, fn):
    return _wrap(lambda a, k: (name,), fn, outer=True)


def _instrument():
    syn_mod.update_inverse_field_nd = _timed(
        lambda a, k: ("inverse", f"steps={k.get('steps')}", k.get("method")), syn_mod.update_inverse_field_nd)
    syn_mod.update_inverse_field_nd_hybrid_lm = _timed(
        lambda a, k: ("inverse_lm_polish",), syn_mod.update_inverse_field_nd_hybrid_lm)
    syn_mod._apply_regularizer = _timed(lambda a, k: ("regularizer",), syn_mod._apply_regularizer)
    syn_mod._cfl_normalize = _timed(lambda a, k: ("cfl",), syn_mod._cfl_normalize)
    syn_mod._eulerian_update = _timed(lambda a, k: ("eulerian_update",), syn_mod._eulerian_update)
    syn_mod._compose_fixed_grid = _timed(lambda a, k: ("compose",), syn_mod._compose_fixed_grid)
    syn_mod.prepare_mid_images_and_gradients_torch = _timed(
        lambda a, k: ("objective", "autograd: sampling forward"), syn_mod.prepare_mid_images_and_gradients_torch)
    syn_mod._similarity_loss = _timed(lambda a, k: ("objective", "autograd: loss forward"), syn_mod._similarity_loss)
    # Multi-metric path (label_* arms): every term's two forward samplings (their backward runs inside the
    # objective's per-term backward and lands in "rest of loop").
    syn_mod.grid_sample_nd = _timed(lambda a, k: ("objective", "multi-metric: grid_sample_nd forward"), syn_mod.grid_sample_nd)
    dd_mod.enforce_digital_diffeomorphism_nd = _timed(
        lambda a, k: ("digital_diffeo",), dd_mod.enforce_digital_diffeomorphism_nd)

    real_make = syn_mod._make_fused_cc_objective

    def make(*args, **kwargs):
        f = real_make(*args, **kwargs)
        return None if f is None else _timed(lambda a, k: ("objective", "fused: loss + gradients"), f)

    syn_mod._make_fused_cc_objective = make
    syn_mod._fit_syn_level = _outer("_fit_syn_level", syn_mod._fit_syn_level)
    syn_mod.syn_registration = _outer("syn_registration", syn_mod.syn_registration)
    # evaluate.py imported syn_registration by name: point it at the wrapper too.
    import antstorch.benchmark.evaluate as ev
    if hasattr(ev, "syn_registration"):
        ev.syn_registration = syn_mod.syn_registration


def _fmt_key(key):
    return " ".join(str(p) for p in key if p is not None)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--pair", type=int, default=8)
    ap.add_argument("--model", default="gaussian",
                    help="compare-harness name (gaussian, sobolev, dsti, navier, ..., label_intensity_navier_syn, ...)")
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--data-dir", default=os.path.expanduser("~/Data/Public/Mindboggle/Volumes"))
    ap.add_argument("--canonical-affine-dir", required=True)
    ap.add_argument("--inverse-method", default="anderson", choices=["anderson", "hybrid_lm", "fixed_point"],
                    help="default anderson = syntx's, as in the harness's fair mode")
    ap.add_argument("--no-warmup", action="store_true")
    ap.add_argument("--cprofile", type=int, default=0, metavar="N",
                    help="also run the measured call under cProfile and print its N most expensive functions "
                         "(cumulative time; with the section synchronizations, GPU time lands on the right calls)")
    args = ap.parse_args()

    model = {"dsti": "dsti_syn"}.get(args.model, args.model if args.model.endswith(("_syn", "_regadam")) else f"{args.model}_syn")
    if model.startswith("label"):
        # As the comparison harness runs the label_* arms: no fair-mode loop settings, only the inverse method
        # (and its default use_analytical_gradients=True, multi-metric path: one term per optimized label).
        kwargs = dict(inverse_method=args.inverse_method)
    else:
        kwargs = dict(inverse_schedule="refresh", in_loop_inverse_steps=10, syntx_parity=True,
                      use_analytical_gradients=False, inverse_method=args.inverse_method)
    if args.model == "dsti":
        kwargs["optimizer"] = "syn_reg_adam"
    common = dict(pair_idx=args.pair, model=model, device=args.device, data_dir=args.data_dir,
                  canonical_affine_dir=args.canonical_affine_dir, verbose=False, **kwargs)

    if not args.no_warmup:
        print("[warm-up] (not reported) ...", flush=True)
        evaluate_mindboggle_pair(**common)

    _DEVICE_TYPE[0] = torch.device(args.device).type
    _instrument()
    _stats.clear()
    if args.cprofile > 0:
        import cProfile
        import pstats
        prof = cProfile.Profile()
        result = prof.runcall(evaluate_mindboggle_pair, **common)
    else:
        result = evaluate_mindboggle_pair(**common)

    fused = os.environ.get("ANTSTORCH_DISABLE_FUSED_SYN_KERNELS", "0") not in ("1", "true", "yes", "on")
    print(f"\n=== pair {args.pair}, {model}, {args.device}, inverse_method={args.inverse_method}, "
          f"fused kernels {'on' if fused else 'off'} ===")
    print(f"deformable_seconds (harness, synchronized run): {result['deformable_seconds']:.2f}s   "
          f"dice_sym={result['dice_sym']:.4f}")
    total = _stats[("syn_registration",)][1]
    levels = _stats[("_fit_syn_level",)][1]
    rows = []
    for key, (count, secs) in _stats.items():
        if key[0] in ("syn_registration", "_fit_syn_level"):
            continue
        rows.append((secs, count, _fmt_key(key)))
    rows.append((levels - _child_time[("_fit_syn_level",)], None, "rest of loop (backward, checks, overhead)"))
    rows.append((total - _child_time[("syn_registration",)], None, "outside levels (setup, export, ...)"))
    print(f"{'section':55s} {'calls':>6s} {'seconds':>8s} {'share':>6s}")
    for secs, count, name in sorted(rows, reverse=True):
        print(f"{name:55s} {'' if count is None else count:>6} {secs:8.2f} {100 * secs / total:5.1f}%")
    print(f"{'syn_registration total':55s} {'':>6s} {total:8.2f} 100.0%")
    if args.cprofile > 0:
        print(f"\n--- cProfile, top {args.cprofile} by cumulative time ---")
        pstats.Stats(prof).strip_dirs().sort_stats("cumulative").print_stats(args.cprofile)


if __name__ == "__main__":
    main()
