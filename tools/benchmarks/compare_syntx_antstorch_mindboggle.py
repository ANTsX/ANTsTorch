#!/usr/bin/env python3
"""Compare syntx vs antstorch on real Mindboggle-101 pairs, dense-SyN family.

Runs the same 4 SyN regularizer variants (gaussian, sobolev, dsti, bspline)
through both libraries' own Mindboggle benchmark harnesses on the same
pairs, using each library's own affine initialization. antstorch's
syn_registration() defaults are aligned with syntx's (cc2, grad_step /
flow_sigma / sobolev_alpha / iteration schedule per regularizer, flow_sigma
read as an ITK variance, voxel-unit gaussian sigma, conservative post-filter,
end-of-level inverse schedule -- see _SYNTX_DEFAULTS in antstorch/syn/syn.py),
so a bare ``python compare_syntx_antstorch_mindboggle.py`` is already the
matched comparison; the options below are only overrides/ablations.

Model-name mapping (see the project doc, this session's investigation):
  - gaussian, sobolev: 1:1 named models in both
    syntx.benchmark.evaluate.evaluate_mindboggle_pair(model=...) and
    antstorch.benchmark.evaluate.evaluate_mindboggle_pair(model="<x>_syn").
  - dsti: syntx names it "syn_dsti1" (dsti1 regularizer via the reg_adam
    optimizer branch); antstorch names it "dsti_syn".
  - <x>_regadam (x in gaussian/sobolev/dsti/bspline): antstorch-only
    variants. dsti_regadam was added first, 2026-09-24 (project doc Section
    40); the other three followed once it turned out optimizer='reg_adam'
    is a fully generic switch in antstorch.syn.syn_registration(),
    independent of the regularizer (project doc Section 41). Each is the
    SAME regularizer as its <x>_syn counterpart but run through a
    lightweight port of syntx's RegAdam optimizer pattern (Adam-momentum
    quotient applied to the gradient before the existing regularizer call,
    reset each pyramid level -- see antstorch/syn/syn.py, optimizer=
    "reg_adam") instead of antstorch's default plain gradient descent. Each
    is compared against the SAME syntx arm as its <x>_syn counterpart --
    there is no separate syntx-side "_regadam" model of its own for any of
    the four -- the point is to see whether matching syntx's optimizer, on
    antstorch's own greedy-SyN loop, closes any of the gap between antstorch
    and syntx for that regularizer (first explored for dsti in Sections
    34/36/39; the same question can now be asked of the other three).
  - bspline: antstorch exposes it directly as "bspline_syn" (one of the
    four _SYN_REGULARIZERS). syntx.benchmark.evaluate does NOT expose a
    "bspline" model name at all (its error message lists supported models
    and 'bspline' is not among them), even though the lower-level
    syntx.syn(..., regularizer='bspline', ...) call it dispatches to for
    the other three variants works fine with regularizer='bspline' too
    (syntx.syn._apply_regularizer has a 'bspline'/'bsplinesyn' branch that
    needs no extra caller-supplied kwargs). So _syntx_bspline_pair_eval()
    below is NOT part of syntx's own benchmark harness -- it is our own
    thin wrapper, built by mirroring the "sobolev" branch of
    syntx.benchmark.evaluate.evaluate_mindboggle_pair line for line (same
    canonical-affine caching, same iteration schedule, same metric
    computation) with regularizer="bspline" substituted in. Flagged in the
    output as "syntx_bspline (non-officiel)" so it isn't mistaken for an
    upstream syntx benchmark arm.

FireANTs (optional, --fireants; merged 2026-10-15 from the former compare_fireants_mindboggle.py, which remains as a thin
entry point forwarding here): a third arm, GreedyRegistration, run ONCE per pair after syntx, from the same shared syntx affine, on
the same auto-normalised images (antstorch.syn.core.utils.normalize_image, numerically identical to syntx's), CUDA only. Times are
deformable-only (construction + optimize, torch.cuda.synchronize()). FireANTs is a different algorithm (Adam, compositive warp): this
is a library comparison, not a parity check; its inverse is imperfect, so Dice fixed is reported next to Dice sym, and folding is
reported because FireANTs' best Dice settings fold the field (its documentation in syntx reports 3.7 % at its tuned setting).
--fireants-sweep runs a FireANTs-only hyper-parameter sweep on affines cached by an earlier run. Diagnostics: --fireants-iterations,
--fireants-lr, --fireants-warp-sigma, --fireants-grad-sigma, --fireants-cc-kernel, --fireants-preset, --fireants-early-stop.

ANTs C++ baseline (--ants-only): ants.registration(type_of_transform="antsRegistrationSyNQuick[so]") through antspyx (model name
`ants_syn_quick`), on the CPU, from the syntx affines cached in --out-dir by an earlier run (same shared start as every other arm).
Writes ants_<model>_results.json / ants_<model>_summary.md and compares with the syntx / ANTsTorch arms of the same pairs without
touching comparison_results.json. --ants-model picks another deformable-only ants.registration type_of_transform; --ants-threads sets
ITK_GLOBAL_DEFAULT_NUMBER_OF_THREADS (ANTs' CPU time depends on it).

Output: writes a JSON file with one record per (pair, model, library), plus
a Markdown summary table with syntx vs antstorch deltas, printed to stdout
and saved alongside the JSON.
"""
import torch  # noqa: F401  (keep BEFORE any `import ants`: OpenMP runtime load order, see tests/conftest.py)
import argparse
import contextlib
import json
import math
import os
from pathlib import Path
import shutil
import sys
import time
import traceback
import warnings

# Select this checkout before syntx (or another dependency) can import an
# installed ANTsTorch. Changing sys.path inside _run_antstorch is too late
# once Python has cached that installed package in sys.modules.
ANTSTORCH_ROOT = str(Path(__file__).resolve().parents[2])
sys.path.insert(0, ANTSTORCH_ROOT)

# syntx's own benchmark (syntx.benchmark.evaluate_mindboggle_pair) passes flow_sigma=3.0 to every SyN model, and syntx.syn warns that
# flow_sigma only acts as an on/off gate with the spectral regularizers (sobolev / dsti). That is expected here (the value is
# the model catalogue default, and syntx must not be modified), so the notice is hidden rather than printed for every pair.
warnings.filterwarnings("ignore", message=r"flow_sigma=.*has no effect", category=UserWarning)

PAIR_INDICES_DEFAULT = [0, 24, 88]
_BASE_MODELS = ["gaussian", "sobolev", "dsti", "bspline", "navier", "div_curl"]
SVF_MODELS = ["bspline_svf", "gaussian_svf"]  # ANTsTorch stationary velocity fields: no syntx counterpart, antstorch-only arms
LABEL_MODELS = ["label_syn", "label_intensity_syn", "label_navier_syn", "label_intensity_navier_syn",
                "label_sobolev_syn", "label_intensity_sobolev_syn"]
ANTSTORCH_ONLY_MODELS = SVF_MODELS + LABEL_MODELS
# syntx.greedy vs antstorch.greedy (see _run_greedy): "greedy" = both libraries' own defaults (syntx 6.44 canonical:
# navier + cfl), "greedy_regadam" = the same with optimizer='regadam', "greedy_gaussian" = the former default
# (gaussian + adam, learning_rate 0.375, flow_sigma 1.8, total_sigma 0.28), kept to compare with earlier runs.
GREEDY_MODELS = ["greedy", "greedy_regadam", "greedy_gaussian"]
MODELS = _BASE_MODELS + [f"{m}_regadam" for m in _BASE_MODELS] + GREEDY_MODELS + ANTSTORCH_ONLY_MODELS

SYNTX_ROOT = os.path.expanduser("~/Pkg/syntx")
DATA_DIR = os.path.expanduser("~/Data/Public/Mindboggle/Volumes")


def _base_reg(reg):
    """Strips a "_regadam" suffix, if present: gaussian_regadam -> gaussian,
    dsti -> dsti. Every "_regadam" model is compared against the same
    syntx-side arm as its non-"_regadam" counterpart (see module docstring)
    -- there is no separate syntx "_regadam" model for any of the four.
    """
    return reg[: -len("_regadam")] if reg.endswith("_regadam") else reg


# syntx model-name aliases for its evaluate_mindboggle_pair(model=...).
# "bspline" has no entry here -- see the "bspline" branch of _run_syntx()
# below, which routes it (and "bspline_regadam") to _syntx_bspline_pair_eval()
# instead, since syntx's own harness exposes no "bspline" model name at all.
_SYNTX_MODEL_NAME = {
    "gaussian": "gaussian",
    "sobolev": "sobolev",
    "dsti": "syn_dsti1",
    # syntx >= 6.44: its "syn"/"sobolev" model runs syntx.syn()'s own defaults, the canonical Navier-Cauchy
    # setting (syn_config, canonical_2026_11_20). navier / div_curl therefore go through "syn" (div_curl with an
    # explicit regularizer, SYNTX_KWARGS), and "sobolev" pins the Sobolev regularizer and its former canonical values.
    "navier": "syn",
    "div_curl": "syn",
}
# antstorch.benchmark.evaluate_mindboggle_pair(model=...) name for each
# --models entry: the four base regularizers use the "_syn" suffix; the
# four "_regadam" variants already match their antstorch.benchmark
# _SYN_REGULARIZERS/_SYN_OPTIMIZER_OVERRIDE registry key directly.
_ANTSTORCH_MODEL_NAME = {m: f"{m}_syn" for m in _BASE_MODELS}
_ANTSTORCH_MODEL_NAME.update({f"{m}_regadam": f"{m}_regadam" for m in _BASE_MODELS})
_ANTSTORCH_MODEL_NAME.update({m: m for m in ANTSTORCH_ONLY_MODELS})


# antstorch side: nothing to set here any more. The matched hyperparameters
# (formerly MATCHED_KWARGS, validated against syntx on Mindboggle-101) are now
# the defaults of antstorch.syn.syn_registration(), keyed by (regularizer,
# optimizer) in _SYNTX_DEFAULTS; use --legacy-defaults for the previous ones.
# syntx side: its gaussian/sobolev harness arms are pinned to cc2 and
# (100,100,20) so both sides always run the same schedule.
SYNTX_KWARGS = {
    "gaussian": dict(similarity_metric="cc2", reg_iterations=[100, 100, 20]),
    # Since syntx 6.44 its "sobolev" model is the canonical navier run; pin the Sobolev regularizer and the
    # v6.39 canonical values (grad_step 0.4, sobolev_alpha 2.25), which antstorch's sobolev_syn preset keeps.
    "sobolev": dict(similarity_metric="cc2", reg_iterations=[100, 100, 20], regularizer="sobolev",
                    grad_step=0.4, sobolev_alpha=2.25),
    "navier": dict(similarity_metric="cc2", reg_iterations=[100, 100, 20]),
    "div_curl": dict(similarity_metric="cc2", reg_iterations=[100, 100, 20], regularizer="div_curl"),
}


LABEL_WEIGHT = 1.0
LABEL_MAX_COUNT = 16  # --max-labels (0 = all common DKT31 labels; default 16 = 8 bilateral L/R pairs)
LABEL_SUBSET = None  # --label-subset (explicit list of label IDs; overrides LABEL_MAX_COUNT)
ANTSTORCH_EXTRA = {}  # set from CLI in main(); antstorch arms only (syntx arms are unaffected)

# --- "fair" mode (default of the CLI; module default False so tools importing _run_* keep their behavior) ---
# Isolates the dense-SyN algorithm: (1) antstorch starts from the SAME affine file syntx used (copied from the
# syntx result, see _share_affine); (2) antstorch runs syntx's loop: syntx >= 6.35 "Option A" inverse handling --
# warm-started in-loop inverses of both half-warps refreshed every (1, 2, 4) iterations per level with in_loop_inv_steps=10 (syntx.syn()/registration() default),
# a 30-step end-of-level polish and an LM polish of the composed inverse;
# syntx's CFL scale / slope early stop / best-state restore / floor pyramid (syntx_parity), and autograd through
# the image interpolation (use_analytical_gradients=False, as every syntx benchmark arm); (3) "dsti" is compared
# with antstorch's 'syn_reg_adam' optimizer, a port of syntx.syn()'s reg_adam (syntx's dsti arm = reg_adam + dsti1,
# sobolev_alpha 1.0, in_loop_inv_steps 10);
# (4) times compared are DEFORMABLE-ONLY on both sides (affine time reported separately).
FAIR = False
FAIR_ANTSTORCH_KWARGS = dict(
    inverse_schedule="refresh", in_loop_inverse_steps=10, syntx_parity=True, use_analytical_gradients=False,
    # syntx's benchmark arms (and syntx.syn's default) invert with Anderson; antstorch's own default has been
    # 'hybrid_lm' since 2026-12-20, so the fair (iso-algorithm) mode pins Anderson. --inverse-method overrides.
    inverse_method="anderson",
)
FAIR_MODEL_OVERRIDES = {  # reg -> (antstorch evaluate model name, extra kwargs)
    "dsti": ("dsti_syn", dict(optimizer="syn_reg_adam")),  # syntx.syn()'s reg_adam; alpha 1.0 from the defaults table
}
DEFAULT_MODELS = ["gaussian", "sobolev", "dsti"]
_SHARED_AFFINE_DONE = set()


def _run_antstorch(reg, pair_idx, device, out_dir, matched=True):  # `matched` kept for old callers; ignored
    if reg in GREEDY_MODELS:
        return _run_greedy("antstorch", pair_idx, device, out_dir, reg=reg)
    sys.path.insert(0, ANTSTORCH_ROOT)
    from antstorch.benchmark.evaluate import evaluate_mindboggle_pair as antstorch_eval

    model = _ANTSTORCH_MODEL_NAME[reg]
    extra = {}
    if reg not in SVF_MODELS:  # the SyN-specific options (fair-mode loop settings, inverse options) do not apply to SVF
        if FAIR and reg not in LABEL_MODELS:
            extra.update(FAIR_ANTSTORCH_KWARGS)
            if reg in FAIR_MODEL_OVERRIDES:
                model, model_extra = FAIR_MODEL_OVERRIDES[reg]
                extra.update(model_extra)
        extra.update(ANTSTORCH_EXTRA)
        if reg in LABEL_MODELS:
            extra["label_image_weighting"] = LABEL_WEIGHT
            extra["label_max_count"] = LABEL_MAX_COUNT
            if LABEL_SUBSET is not None:
                extra["label_subset"] = list(LABEL_SUBSET)
    t0 = time.time()
    try:
        rec = antstorch_eval(
            pair_idx=pair_idx,
            model=model,
            device=device,
            data_dir=DATA_DIR,
            canonical_affine_dir=os.path.join(out_dir, "antstorch_canonical_affines"),
            verbose=False,
            **extra,
        )
        rec["_wall_seconds"] = time.time() - t0
        rec["_library"] = "antstorch"
        rec["_regularizer"] = reg
        rec["_antstorch_model"] = model
        rec["_deformable_seconds"] = rec.get("deformable_seconds", rec["runtime_seconds"] - rec.get("affine_seconds", 0.0))
        rec["_status"] = "SUCCESS"
    except Exception as e:
        rec = {
            "_library": "antstorch", "_regularizer": reg, "pair_idx": pair_idx,
            "_status": "FAILED", "_error": str(e), "_traceback": traceback.format_exc(),
            "_wall_seconds": time.time() - t0,
        }
    return rec


def _run_syntx(reg, pair_idx, device, out_dir, matched=True):  # `matched` kept for old callers; ignored
    if reg in GREEDY_MODELS:
        return _run_greedy("syntx", pair_idx, device, out_dir, reg=reg)
    sys.path.insert(0, os.path.join(SYNTX_ROOT, "src"))
    os.chdir(SYNTX_ROOT)  # syntx.benchmark.evaluate caches to "results/..." relative to cwd
    import syntx
    from syntx.benchmark.evaluate import evaluate_mindboggle_pair as syntx_eval

    # A "_regadam" reg has no syntx-side model of its own -- run the SAME
    # syntx-side evaluation as its base regularizer (see _base_reg() and the
    # module docstring). rec["_regularizer"] below is still set to the
    # original (unstripped) `reg`, so main()'s by_key grouping still pairs
    # this record against the matching antstorch "_regadam" record.
    base = _base_reg(reg)
    extra = SYNTX_KWARGS.get(base, {})
    t0 = time.time()
    try:
        if base == "bspline":
            # Already grad_step=0.25 / similarity_metric='cc2' /
            # reg_iterations=[100,100,20] by construction (see the function
            # docstring) -- nothing further to force here.
            rec = _syntx_bspline_pair_eval(pair_idx=pair_idx, device=device, verbose=False)
        else:
            rec = syntx_eval(
                pair_idx=pair_idx,
                model=_SYNTX_MODEL_NAME[base],
                device=device,
                data_dir=DATA_DIR,
                pairs_csv="examples/pairs.csv",
                verbose=False,
                **extra,
            )
        rec["_wall_seconds"] = time.time() - t0
        rec["_library"] = "syntx"
        rec["_regularizer"] = reg
        # syntx's runtime_seconds = deformable + the (possibly cached) affine time; our own bspline wrapper
        # (_syntx_bspline_pair_eval) reports the deformable time alone.
        rec["_deformable_seconds"] = (rec["runtime_seconds"] if base == "bspline"
                                      else rec["runtime_seconds"] - rec.get("syntx_affine_time", 0.0))
        rec["_status"] = "SUCCESS"
    except Exception as e:
        rec = {
            "_library": "syntx", "_regularizer": reg, "pair_idx": pair_idx,
            "_status": "FAILED", "_error": str(e), "_traceback": traceback.format_exc(),
            "_wall_seconds": time.time() - t0,
        }
    return rec


def _syntx_bspline_pair_eval(pair_idx, device=None, verbose=False, seed=42):
    """Non-official 4th arm for the syntx side: mirrors the 'sobolev' branch
    of syntx.benchmark.evaluate.evaluate_mindboggle_pair (same affine cache,
    same iteration schedule/metric/inverse method) with regularizer='bspline'
    substituted in, since syntx's own benchmark harness does not expose a
    'bspline' model name. See the module docstring above.
    """
    import time as _time
    import json as _json
    import numpy as np
    import torch
    import ants
    import syntx
    from syntx.benchmark.data import load_mindboggle_pair
    from syntx.benchmark.evaluate import (
        clean_device_cache, normalize_intensity, AFFINE_BACKEND_KEY,
    )
    from syntx.deformation_metrics import compute_bidirectional_dice, compute_jacobian_metrics

    clean_device_cache()
    if device is None:
        device = "cuda" if torch.cuda.is_available() else ("mps" if torch.backends.mps.is_available() else "cpu")
    torch.manual_seed(seed + pair_idx)
    np.random.seed(seed + pair_idx)

    pair_data = load_mindboggle_pair(pair_idx=pair_idx, pairs_csv="examples/pairs.csv", data_dir=DATA_DIR, use_n4=True)
    fi_raw, mi_raw = pair_data["fixed"], pair_data["moving"]
    fl, ml = pair_data["fixed_label"], pair_data["moving_label"]
    fixed_id, moving_id, cohort_type = pair_data["fixed_id"], pair_data["moving_id"], pair_data["pair_type"]

    fi = normalize_intensity(fi_raw)
    mi = normalize_intensity(mi_raw)

    canonical_affine_dir = "results/canonical_affines"
    os.makedirs(canonical_affine_dir, exist_ok=True)
    aff_suffix = f"_{AFFINE_BACKEND_KEY}"
    aff_mat_path = os.path.join(canonical_affine_dir, f"pair_{pair_idx:03d}{aff_suffix}_affine.mat")
    aff_info_path = os.path.join(canonical_affine_dir, f"pair_{pair_idx:03d}{aff_suffix}_affine_info.json")

    aff_0 = None
    if os.path.exists(aff_mat_path) and os.path.exists(aff_info_path):
        try:
            with open(aff_info_path, "r") as f:
                aff_info = _json.load(f)
            if aff_info.get("affine_backend") == AFFINE_BACKEND_KEY:
                aff_0 = aff_mat_path
                t_aff = float(aff_info.get("runtime_seconds", 0.0))
                aff_dice_sym = float(aff_info.get("dice_sym", 0.0))
        except Exception:
            aff_0 = None

    if aff_0 is None:
        t0_aff = _time.time()
        reg_aff = syntx.robust_affine(fi, mi, mode="auto", verbose=verbose)
        t_aff = _time.time() - t0_aff
        import shutil
        shutil.copyfile(reg_aff["fwdtransforms"][0], aff_mat_path)
        aff_0 = aff_mat_path
        clean_device_cache()
        _, _, aff_dice_sym = compute_bidirectional_dice(fl, ml, fi, mi, [aff_mat_path], [aff_mat_path], [True])
        with open(aff_info_path, "w") as f:
            _json.dump({"dice_sym": float(aff_dice_sym), "runtime_seconds": float(t_aff),
                        "pair_idx": pair_idx, "affine_backend": AFFINE_BACKEND_KEY}, f, indent=2)

    clean_device_cache()
    t0_reg = _time.time()
    res_reg = syntx.syn(
        fixed=fi, moving=mi, initial_transform=aff_0,
        backend="pytorch", device=device,
        grad_step=0.25, flow_sigma=3.0, total_sigma=0.0,
        reg_iterations=[100, 100, 20], similarity_metric="cc2",
        use_ants_pseudo_gradient=False, use_analytical_gradients=False,
        syn_sampling=2, fast_smooth=False, inverse_method="anderson",
        formulation="eulerian", regularizer="bspline",
        antisymmetric=True, verbose=verbose,
    )
    t_reg = _time.time() - t0_reg

    fwd_tx = res_reg["fwdtransforms"]
    inv_tx = res_reg["invtransforms"]
    which_inv = res_reg.get("whichtoinvert_inv", [True, False])
    df_fixed, df_moving, dice_sym = compute_bidirectional_dice(fl, ml, fi, mi, fwd_tx, inv_tx, which_inv)
    jac = compute_jacobian_metrics(fi, fwd_tx[0]) if fwd_tx else {"folding_pct": float("nan"), "min": float("nan")}

    return {
        "pair_idx": int(pair_idx), "model_type": "bspline (non-officiel)",
        "cohort_type": cohort_type, "fixed_id": fixed_id, "moving_id": moving_id,
        "syntx_affine_dice_sym": float(aff_dice_sym), "syntx_affine_time": float(t_aff),
        "dice_sym": float(dice_sym), "dice_fixed": float(df_fixed), "dice_moving": float(df_moving),
        "folding_pct": float(jac.get("folding_pct", float("nan"))),
        "min_jacobian": float(jac.get("min", float("nan"))),
        "runtime_seconds": float(t_reg),
    }


# ======================================================================================================================
# Jacobian (uniform for every arm): the SAME finite-difference determinant of the exported forward warp, inside the
# fixed image's foreground mask (antstorch.benchmark.metrics.compute_jacobian_metrics), whatever library made the warp.
# (syntx's own record reports the determinant of its internal map; the two are different measures, hence this.)
# ======================================================================================================================
_JAC_LAST = (None, None)  # (pair_idx, fixed image): the fixed image of the pair being processed
JAC_KEYS = ("jac_folding_pct", "jac_min", "jac_max", "jac_mean", "jac_log_std")


def _jac_fixed_image(pair_idx):
    global _JAC_LAST
    if _JAC_LAST[0] != pair_idx:
        sys.path.insert(0, ANTSTORCH_ROOT)
        from antstorch.benchmark.data import load_mindboggle_pair
        _JAC_LAST = (pair_idx, load_mindboggle_pair(pair_idx=pair_idx, data_dir=DATA_DIR, use_n4=True)["fixed"])
    return _JAC_LAST[1]


def _add_jacobian(rec, pair_idx):
    """Add the uniform Jacobian statistics (`jac_*`) of the record's exported forward warp; NaN when no warp file exists.
    Never raises: a failure is recorded as `_jac_error` and the run goes on."""
    if rec.get("_status") != "SUCCESS":
        return rec
    nan = float("nan")
    out = dict.fromkeys(JAC_KEYS, nan)
    try:
        fwd = (rec.get("transforms") or {}).get("fwdtransforms") or []
        warp = next((str(t) for t in fwd if str(t).endswith(".nii.gz") and os.path.exists(str(t))), None)
        if warp is not None:
            from antstorch.benchmark.metrics import compute_jacobian_metrics
            m = compute_jacobian_metrics(_jac_fixed_image(pair_idx), warp)
            out.update(jac_folding_pct=float(m["folding_pct"]), jac_min=float(m["min"]), jac_max=float(m["max"]),
                       jac_mean=float(m["mean"]), jac_log_std=float(m.get("log_std", nan)))
    except Exception as e:  # noqa: BLE001
        rec["_jac_error"] = str(e)
    rec.update(out)
    return rec


def _jv(rec, key):
    """A Jacobian statistic of a record: the uniform `jac_*` value, else the library's own value (older records)."""
    v = rec.get(key)
    if v is None or (isinstance(v, float) and v != v):
        v = rec.get({"jac_folding_pct": "folding_pct", "jac_min": "min_jacobian"}.get(key, ""), float("nan"))
    return float(v)


def _jacobian_tables(results, models, pairs):
    """Markdown lines: per-record Jacobian table and medians per (model, library)."""
    import numpy as np
    libs = ("syntx", "antstorch", "fireants")
    ok = [r for r in results if r.get("_status") == "SUCCESS"]
    lines = ["| Paire | Modèle | Bibliothèque | repli. % | min J | max J | J moyen | σ(log J) |", "|---|---|---|---|---|---|---|---|"]
    for pair_idx in pairs:
        for reg in list(models) + [FIREANTS_LABEL]:
            for lib in libs:
                for r in ok:
                    if r.get("pair_idx") == pair_idx and r.get("_regularizer") == reg and r.get("_library") == lib:
                        lines.append(f"| {pair_idx} | {reg} | {lib} | {_jv(r, 'jac_folding_pct'):.4f} | {_jv(r, 'jac_min'):.3f} | "
                                     f"{_jv(r, 'jac_max'):.2f} | {_jv(r, 'jac_mean'):.3f} | {_jv(r, 'jac_log_std'):.3f} |")
    agg = ["| Modèle | Bibliothèque | n | repli. % (médiane) | min J (médiane) | max J (médiane) | σ(log J) (médiane) |", "|---|---|---|---|---|---|---|"]
    for reg in list(models) + [FIREANTS_LABEL]:
        for lib in libs:
            rs = [r for r in ok if r.get("_regularizer") == reg and r.get("_library") == lib]
            if not rs:
                continue
            med = lambda k: float(np.nanmedian([_jv(r, k) for r in rs]))  # noqa: E731
            agg.append(f"| {reg} | {lib} | {len(rs)} | {med('jac_folding_pct'):.4f} | {med('jac_min'):.3f} | {med('jac_max'):.2f} | {med('jac_log_std'):.3f} |")
    return agg, lines


def _share_affine(syntx_rec, pair_idx, out_dir):
    """Copy the affine syntx used for this pair into antstorch's canonical-affine cache (once per pair), so the
    antstorch arms start from exactly the same transform; the affine's fit time is stored beside it."""
    key = (os.path.abspath(out_dir), pair_idx)
    if key in _SHARED_AFFINE_DONE:
        return True
    try:
        src = [t for t in syntx_rec["transforms"]["fwdtransforms"] if str(t).endswith(".mat")][-1]
        dst_dir = os.path.join(out_dir, "antstorch_canonical_affines")
        os.makedirs(dst_dir, exist_ok=True)
        dst = os.path.join(dst_dir, f"pair_{pair_idx:03d}_0GenericAffine.mat")
        if os.path.abspath(src) == os.path.abspath(dst):  # syntx already ran from the cached shared affine
            _SHARED_AFFINE_DONE.add(key)
            return True
        shutil.copyfile(src, dst)
        import json as _json
        with open(os.path.join(dst_dir, f"pair_{pair_idx:03d}_affine_info.json"), "w") as f:
            _json.dump({"runtime_seconds": float(syntx_rec.get("syntx_affine_time", 0.0)), "pair_idx": int(pair_idx),
                        "source": "syntx"}, f)
        _SHARED_AFFINE_DONE.add(key)
        return True
    except Exception as e:  # noqa: BLE001 - never let affine sharing kill a long run
        print(f"    !! could not share syntx's affine for pair {pair_idx} ({e}); antstorch will fit its own", flush=True)
        return False


# --- Scratch space. syntx.syn() / syntx.greedy() (read-only here) and several antstorch paths write their displacement fields,
# affine files and midpoint warps into the system temp directory (tempfile.NamedTemporaryFile(delete=False) / mktemp)
# and never remove them: a long run fills /tmp (a tmpfs on many machines, so also RAM), TB-scale on 90 pairs x 12 models.
# Every (pair, model, library) run therefore gets its own scratch directory (tempfile.tempdir is redirected to it) that is
# deleted once the record has been scored and its Jacobian computed. --keep-fields keeps everything.
KEEP_FIELDS = False
SCRATCH_BASE = None  # set in main(): --tmp-dir, default <out-dir>/_scratch


@contextlib.contextmanager
def _scratch(tag):
    import tempfile
    base = SCRATCH_BASE
    if base is None:
        yield None
        return
    path = os.path.join(base, tag)
    os.makedirs(path, exist_ok=True)
    previous = tempfile.tempdir
    tempfile.tempdir = path
    try:
        yield path
    finally:
        tempfile.tempdir = previous
        if not KEEP_FIELDS:
            shutil.rmtree(path, ignore_errors=True)


def _drop_dir(path):
    """Delete a per-pair output directory (displacement fields) unless --keep-fields."""
    if not KEEP_FIELDS:
        shutil.rmtree(path, ignore_errors=True)


def _run_pair_model(reg, pair_idx, device, out_dir, libs):
    """One (pair, model): libs run in the given order; in fair mode syntx goes first and shares its affine."""
    recs = []
    if reg in ANTSTORCH_ONLY_MODELS:  # no syntx counterpart: antstorch only, from the shared affine if syntx produced one for this pair
        libs = tuple(l for l in libs if l[0] == "antstorch")
    for lib, fn in libs:
        with _scratch(f"{lib}_{reg}_pair{pair_idx:03d}"):
            rec = _add_jacobian(fn(reg, pair_idx, device, out_dir), pair_idx)
            if reg in ANTSTORCH_ONLY_MODELS and rec.get("_status") == "SUCCESS":
                rec["_affine_source"] = _affine_source(out_dir, pair_idx)
                if FAIR and rec["_affine_source"] != "syntx":
                    print(f"    !! {reg}: affine source is {rec['_affine_source']!r}, not syntx's (run a syntx model on this pair first "
                          f"or use the same --out-dir): the Dice is not on a shared start", flush=True)
            if FAIR and lib == "syntx" and rec.get("_status") == "SUCCESS":
                rec["_affine_shared"] = _share_affine(rec, pair_idx, out_dir)  # copies the .mat before the scratch is deleted
            if FAIR and lib == "antstorch" and not reg.startswith("greedy") and rec.get("_status") == "SUCCESS":
                gap = None
                for r in recs:
                    if r.get("_library") == "syntx" and r.get("_status") == "SUCCESS":
                        gap = abs(rec["affine_dice_sym"] - r["syntx_affine_dice_sym"])
                rec["_affine_dice_gap_vs_syntx"] = gap
                if gap is not None and gap > 1e-3:
                    print(f"    !! affine Dice differs between libraries by {gap:.4f}: the shared affine was not used", flush=True)
            if reg.startswith("greedy"):  # greedy writes under <out-dir>/<lib>_<reg>/pair_NNN (outprefix)
                _drop_dir(os.path.join(out_dir, f"{lib}_{reg}", f"pair_{pair_idx:03d}"))
            if not KEEP_FIELDS:
                rec["_fields_deleted"] = True  # the files named in rec["transforms"] no longer exist
        recs.append(rec)
    return recs


def _aggregate(results, models, skip_syntx):
    """Paired statistics over the pairs where both libraries succeeded (deformable-only times)."""
    import numpy as np
    lines = ["| Modèle | n | Dice syntx | Dice antstorch | Δ moyen ± ES | Δ médian | antstorch gagne | t déf. syntx (s) | t déf. antstorch (s) | rapport | repli. % syntx / antstorch (médiane) |",
             "|---|---|---|---|---|---|---|---|---|---|---|"]
    by = {}
    for r in results:
        if r.get("_status") == "SUCCESS":
            by.setdefault((r["_regularizer"], r["_library"]), {})[r["pair_idx"]] = r
    for reg in models:
        A, S = by.get((reg, "antstorch"), {}), by.get((reg, "syntx"), {})
        standalone = reg in ANTSTORCH_ONLY_MODELS
        pairs = sorted(set(A) & set(S)) if not (skip_syntx or standalone) else sorted(A)
        if not pairs:
            continue
        da = np.array([A[p]["dice_sym"] for p in pairs])
        ta = np.array([A[p]["_deformable_seconds"] for p in pairs])
        fa = np.nanmedian([_jv(A[p], "jac_folding_pct") for p in pairs])
        if skip_syntx or standalone:
            display = reg + (' (supervised)' if reg in LABEL_MODELS else '')
            lines.append(f"| {display}{' (antstorch seul)' if standalone else ''} | {len(pairs)} | — | {da.mean():.4f} | — | — | — | — | {ta.mean():.1f} | — | — / {fa:.4f} |")
            continue
        ds = np.array([S[p]["dice_sym"] for p in pairs])
        ts = np.array([S[p]["_deformable_seconds"] for p in pairs])
        fs = np.nanmedian([_jv(S[p], "jac_folding_pct") for p in pairs])
        d = da - ds
        se = d.std(ddof=1) / np.sqrt(len(d)) if len(d) > 1 else float("nan")
        lines.append(f"| {reg} | {len(pairs)} | {ds.mean():.4f} | {da.mean():.4f} | {d.mean():+.4f} ± {se:.4f} | {np.median(d):+.4f} | "
                     f"{int((d > 0).sum())}/{len(d)} | {ts.mean():.1f} | {ta.mean():.1f} | {ta.mean() / ts.mean():.2f}× | {fs:.4f} / {fa:.4f} |")
    return lines


# ======================================================================================================================
# Greedy arms (model "greedy" of --models): syntx.greedy vs antstorch.greedy (one-directional greedy compositive registration).
# ======================================================================================================================
GREEDY_KWARGS = dict(reg_iterations=[100, 100, 20])  # both libraries otherwise run their (identical) defaults
# Per-arm overrides, passed identically to syntx.greedy and antstorch.greedy. The previous fixed optimizer='adam'
# is refused with the navier default (componentwise Adam breaks the continuum coupling), so "greedy" now passes none.
GREEDY_ARM_KWARGS = {
    "greedy": {},
    "greedy_regadam": dict(optimizer="regadam"),
    "greedy_gaussian": dict(regularizer="gaussian", optimizer="adam", learning_rate=0.375, flow_sigma=1.8,
                            total_sigma=0.28),
}
GREEDY_LABEL = "greedy"


def _run_greedy(lib, pair_idx, device, out_dir, data_dir=DATA_DIR, reg="greedy"):
    """One `greedy` registration (lib = 'syntx' or 'antstorch') for one pair, from the SHARED syntx affine (the cached
    canonical affine of `out_dir`; produced by syntx.greedy itself when nothing else has), on the same pair/N4 data. Both are scored by the same antstorch metrics (Dice fixed from
    the forward warp, Dice moving from the Anderson-computed inverse). `_deformable_seconds` is the library's own
    `provenance['runtime_deformable_sec']` (optimisation only: no affine, no export, no inverse, no scoring)."""
    t0 = time.time()
    sys.path.insert(0, ANTSTORCH_ROOT)
    try:
        if lib == "syntx":
            sys.path.insert(0, os.path.join(SYNTX_ROOT, "src"))
            import syntx  # noqa: F401
            from syntx.greedy import greedy_registration as greedy_fn
        else:
            from antstorch.greedy import greedy_registration as greedy_fn
        import ants
        from antstorch.benchmark.data import load_mindboggle_pair
        from antstorch.benchmark.evaluate import _fit_or_load_canonical_affine, clean_device_cache
        from antstorch.benchmark.metrics import compute_bidirectional_dice, compute_jacobian_metrics

        clean_device_cache()
        pair_data = load_mindboggle_pair(pair_idx=pair_idx, data_dir=data_dir, use_n4=True)
        fi, mi = pair_data["fixed"], pair_data["moving"]
        fl, ml = pair_data["fixed_label"], pair_data["moving_label"]
        affine_dir = os.path.join(out_dir, "antstorch_canonical_affines")
        cached = os.path.join(affine_dir, f"pair_{pair_idx:03d}_0GenericAffine.mat")
        if lib == "syntx" and not os.path.exists(cached):
            # Nothing has produced a shared affine yet (e.g. --models greedy alone): syntx.greedy fits its own
            # (robust_affine) and `_run_pair_model` shares it, so antstorch.greedy starts from the same transform.
            affine_path = None
        else:
            _m, _t, _ts, affine_path = _fit_or_load_canonical_affine(fi, mi, pair_idx, affine_dir, device, False)
        affine_source = "syntx" if affine_path is None else _affine_source(out_dir, pair_idx)  # None: syntx fitted its own

        pair_out = os.path.join(out_dir, f"{lib}_{reg}", f"pair_{pair_idx:03d}")
        os.makedirs(pair_out, exist_ok=True)
        _sync(device)
        arm_kwargs = dict(GREEDY_ARM_KWARGS[reg])
        optimizer = arm_kwargs.get("optimizer", "default")
        res = greedy_fn(fi, mi, initial_transform=affine_path, return_inverse=True, device=device, verbose=False,
                        outprefix=os.path.join(pair_out, f"{reg}_"), **GREEDY_KWARGS, **arm_kwargs)
        _sync(device)
        prov = res["provenance"]
        deformable = float(prov.get("runtime_deformable_sec", time.time() - t0))
        clean_device_cache()
        df, dm, dsym = compute_bidirectional_dice(fl, ml, fi, mi, res["fwdtransforms"], res["invtransforms"],
                                                  res["whichtoinvert_inv"])
        warp = [t for t in res["fwdtransforms"] if "Warp" in os.path.basename(str(t)) or str(t).endswith(".nii.gz")][0]
        jac = compute_jacobian_metrics(fi, warp)
        rec = {
            "pair_idx": int(pair_idx), "model_type": f"{reg} ({lib})", "cohort_type": pair_data["pair_type"],
            "fixed_id": pair_data["fixed_id"], "moving_id": pair_data["moving_id"],
            "dice_sym": float(dsym), "dice_fixed": float(df), "dice_moving": float(dm),
            "folding_pct": float(jac.get("folding_pct", float("nan"))),
            "min_jacobian": float(jac.get("min", float("nan"))),
            "runtime_seconds": deformable, "_deformable_seconds": deformable, "_wall_seconds": time.time() - t0,
            "_affine_source": affine_source, "_greedy_kwargs": dict(GREEDY_KWARGS, **arm_kwargs),
            "_greedy_regularizer": prov.get("regularizer"), "_device": str(prov.get("device", device)),
            "_library": lib, "_regularizer": reg, "_greedy_optimizer": optimizer, "_status": "SUCCESS",
            "syntx_affine_time": float(prov.get("runtime_affine_sec", 0.0)),
            "transforms": {"fwdtransforms": [str(t) for t in res["fwdtransforms"]]},
        }
        if FAIR and lib == "antstorch" and affine_source != "syntx":
            print(f"    !! {reg} (antstorch) pair {pair_idx}: affine source is '{affine_source}', not syntx's.", flush=True)
    except Exception as e:  # noqa: BLE001
        rec = {"_library": lib, "_regularizer": reg, "pair_idx": pair_idx, "_status": "FAILED", "_error": str(e),
               "_traceback": traceback.format_exc(), "_wall_seconds": time.time() - t0}
    return rec


# ======================================================================================================================
# FireANTs (optional third arm, --fireants). Merged from the former compare_fireants_mindboggle.py (2026-10-15).
# ======================================================================================================================
FIREANTS_ROOT = os.path.expanduser("~/Pkg/fireants")


# GreedyRegistration presets (--fireants-preset). Each is a complete set of GreedyRegistration arguments (pyramid [4,2,1]);
# explicit --fireants-* options override single entries.
#   default           FireANTs' own defaults (smooth_warp_sigma 0.5, smooth_grad_sigma 1.0, optimizer_lr 0.5, cc_kernel_size 7)
#                     with the iteration schedule of its tutorial, [200,100,25]: what a user gets without tuning.
#   matched           same iteration budget as syntx / ANTsTorch in this benchmark, [100,100,20] (the fair-budget setting); smoothing
#                     sigmas 1.0 / 1.0, optimizer_lr 0.5 (a 2026-09-22 run showed that halving it undertrains FireANTs), CC window 5.
#   fine-tuned-syntx  the "Tuned Greedy Compositive" configuration of syntx's examples/compare_fireants_vs_syntx.py and
#                     docs/v_fire_ants/README.md (warp 0.35, grad 2.0, lr 0.4, CC window 5, iterations [100,100,50]); that document
#                     reports 3.7 % folded voxels for it. Its last level has 50 iterations, more than syntx's 20 here: use
#                     `--fireants-iterations 100 100 20` for an equal budget.
_FIREANTS_KWARGS = {
    "default": dict(scales=[4, 2, 1], iterations=[200, 100, 25], cc_kernel_size=7, optimizer_lr=0.5,
                    smooth_warp_sigma=0.5, smooth_grad_sigma=1.0),
    "matched": dict(scales=[4, 2, 1], iterations=[100, 100, 20], cc_kernel_size=5, optimizer_lr=0.5,
                    smooth_warp_sigma=1.0, smooth_grad_sigma=1.0),
    "fine-tuned-syntx": dict(scales=[4, 2, 1], iterations=[100, 100, 50], cc_kernel_size=5, optimizer_lr=0.4,
                             smooth_warp_sigma=0.35, smooth_grad_sigma=2.0),
}
FIREANTS_PRESET = "matched"
FIREANTS_NORMALIZE = True  # feed FireANTs the same auto-normalised images syntx's benchmark registers (see _run_fireants)
FIREANTS_OVERRIDES = {}  # optional overrides of the chosen preset's entries (set from the CLI)
FIREANTS_TOLERANCE = 1e9  # default: no early stop, every nominal iteration runs (equal budget). None: FireANTs' own early stop (tolerance 1e-6 on the loss slope, 10 iterations), --fireants-early-stop
FIREANTS_LABEL = "fireants"


def _sync(device):
    import torch as _t
    if str(device).startswith("cuda") and _t.cuda.is_available():
        _t.cuda.synchronize(device)


def _affine_source(out_dir, pair_idx):
    """'syntx' if the cached affine for this pair was copied from syntx's result, else 'antstorch-fit'/'missing'."""
    d = os.path.join(out_dir, "antstorch_canonical_affines")
    if not os.path.exists(os.path.join(d, f"pair_{pair_idx:03d}_0GenericAffine.mat")):
        return "missing"
    try:
        with open(os.path.join(d, f"pair_{pair_idx:03d}_affine_info.json")) as f:
            return json.load(f).get("source", "antstorch-fit")
    except (OSError, ValueError):
        return "antstorch-fit"


FIREANTS_VERBOSE = False  # --fireants-verbose: show FireANTs' own progress bars / log messages


def _run_fireants(pair_idx, device, out_dir, data_dir):
    """Run `_run_fireants_impl` with FireANTs' own console output (tqdm bars, log warnings) silenced, so the screen shows only the
    same summary lines as the syntx / ANTsTorch arms. Our own warnings are written to the original stdout; errors are recorded in
    the returned record (`_error`)."""
    if FIREANTS_VERBOSE:
        return _run_fireants_impl(pair_idx, device, out_dir, data_dir)
    import contextlib
    import logging
    prev_disable = logging.root.manager.disable
    logging.disable(logging.CRITICAL)
    try:
        with open(os.devnull, "w") as dn, contextlib.redirect_stdout(dn), contextlib.redirect_stderr(dn):
            return _run_fireants_impl(pair_idx, device, out_dir, data_dir)
    finally:
        logging.disable(prev_disable)


def _run_fireants_impl(pair_idx, device, out_dir, data_dir):
    """One FireANTs registration for one pair. `_deformable_seconds` times only the registration itself."""
    t0 = time.time()
    sys.path.insert(0, FIREANTS_ROOT)
    sys.path.insert(0, ANTSTORCH_ROOT)
    try:
        import torch
        import ants
        from fireants.io import Image, BatchedImages
        from fireants.registration.greedy import GreedyRegistration
        from antstorch.benchmark.data import load_mindboggle_pair
        from antstorch.benchmark.evaluate import _fit_or_load_canonical_affine, clean_device_cache
        from antstorch.benchmark.metrics import compute_bidirectional_dice, compute_jacobian_metrics

        clean_device_cache()
        pair_data = load_mindboggle_pair(pair_idx=pair_idx, data_dir=data_dir, use_n4=True)
        fi_ants, mi_ants = pair_data["fixed"], pair_data["moving"]
        fl_ants, ml_ants = pair_data["fixed_label"], pair_data["moving_label"]
        dim = fi_ants.dimension

        # The shared affine: syntx's, copied into this cache by the sibling's fair mode (syntx runs first).
        canonical_affine_dir = os.path.join(out_dir, "antstorch_canonical_affines")
        matrix, translation, _t_aff, _affine_path = _fit_or_load_canonical_affine(
            fi_ants, mi_ants, pair_idx, canonical_affine_dir, device, False
        )
        affine_source = _affine_source(out_dir, pair_idx)

        pair_out_dir = os.path.join(out_dir, "fireants_registration", f"pair_{pair_idx:03d}")
        os.makedirs(pair_out_dir, exist_ok=True)
        fixed_path = os.path.join(pair_out_dir, "fixed.nii.gz")
        moving_path = os.path.join(pair_out_dir, "moving.nii.gz")
        if FIREANTS_NORMALIZE:
            # syntx's benchmark registers images normalised with normalize_image(method='auto') (entropy-optimal foreground
            # percentile clip to [0, 1]); antstorch.syn.core.utils.normalize_image is the same function (checked numerically).
            # Scoring below still uses the original images: only the intensities fed to FireANTs change.
            from antstorch.syn.core.utils import normalize_image
            ants.image_write(normalize_image(fi_ants, method="auto"), fixed_path)
            ants.image_write(normalize_image(mi_ants, method="auto"), moving_path)
        else:
            ants.image_write(fi_ants, fixed_path)
            ants.image_write(mi_ants, moving_path)
        fixed_batch = BatchedImages([Image.load_file(fixed_path, device=device)])
        moving_batch = BatchedImages([Image.load_file(moving_path, device=device)])

        affine_4x4 = torch.eye(dim + 1, dtype=torch.float32)
        affine_4x4[:dim, :dim] = matrix
        affine_4x4[:dim, -1] = translation
        init_affine = affine_4x4.unsqueeze(0).to(device)

        kw = dict(_FIREANTS_KWARGS[FIREANTS_PRESET])
        kw.update(FIREANTS_OVERRIDES)
        smooth_warp_sigma = float(kw.pop("smooth_warp_sigma", 1.0))
        smooth_grad_sigma = float(kw.pop("smooth_grad_sigma", 1.0))
        extra_kw = {} if FIREANTS_TOLERANCE is None else dict(tolerance=float(FIREANTS_TOLERANCE))
        _sync(device)
        t_start = time.time()
        reg_obj = GreedyRegistration(
            scales=kw["scales"], iterations=kw["iterations"],
            fixed_images=fixed_batch, moving_images=moving_batch,
            loss_type="cc", cc_kernel_size=kw["cc_kernel_size"],
            deformation_type="compositive",
            optimizer="adam", optimizer_lr=kw["optimizer_lr"],
            smooth_warp_sigma=smooth_warp_sigma, smooth_grad_sigma=smooth_grad_sigma,
            init_affine=init_affine, **extra_kw,
        )
        # Count the iterations FireANTs really runs per pyramid level: its ConvergenceMonitor can stop a level early
        # (it stops when the slope of the last 10 losses exceeds `tolerance`), so the nominal budget may not be spent.
        iters_run, losses = [], []
        mon = reg_obj.convergence_monitor
        _orig_reset, _orig_converged = mon.reset, mon.converged

        def _reset():
            iters_run.append(0)
            losses.append([])
            _orig_reset()

        def _converged(loss=None):
            iters_run[-1] += 1
            if loss is not None:
                losses[-1].append(float(loss))
            return _orig_converged(loss)
        mon.reset, mon.converged = _reset, _converged
        reg_obj.optimize()
        _sync(device)
        deformable_seconds = time.time() - t_start

        fwd_warp_path = os.path.join(pair_out_dir, "1Warp.nii.gz")
        inv_warp_path = os.path.join(pair_out_dir, "1InverseWarp.nii.gz")
        reg_obj.save_as_ants_transforms(fwd_warp_path, save_inverse=False)
        reg_obj.save_as_ants_transforms(inv_warp_path, save_inverse=True)

        clean_device_cache()
        df_fixed, df_moving, dice_sym = compute_bidirectional_dice(
            fl_ants, ml_ants, fi_ants, mi_ants, [fwd_warp_path], [inv_warp_path], [False]
        )
        jac = compute_jacobian_metrics(fi_ants, fwd_warp_path)
        rec = {
            "pair_idx": int(pair_idx), "model_type": "greedy (fireants)",
            "cohort_type": pair_data["pair_type"], "fixed_id": pair_data["fixed_id"], "moving_id": pair_data["moving_id"],
            "dice_sym": float(dice_sym), "dice_fixed": float(df_fixed), "dice_moving": float(df_moving),
            "folding_pct": float(jac.get("folding_pct", float("nan"))),
            "min_jacobian": float(jac.get("min", float("nan"))),
            "runtime_seconds": deformable_seconds, "_deformable_seconds": deformable_seconds,
            "_wall_seconds": time.time() - t0, "_affine_source": affine_source,
            "_fireants_preset": FIREANTS_PRESET, "_fireants_normalized": bool(FIREANTS_NORMALIZE),
            "_fireants_iterations_run": list(iters_run), "_fireants_iterations_nominal": list(kw["iterations"]),
            "_fireants_tolerance": FIREANTS_TOLERANCE,
            # loss (negative local CC, lower is better) at the first / last iteration of each pyramid level
            "_fireants_loss_first_last": [[l[0], l[-1]] if l else None for l in losses],
            "_fireants_overrides": dict(FIREANTS_OVERRIDES),
            "transforms": {"fwdtransforms": [fwd_warp_path]},
            "_library": "fireants", "_regularizer": FIREANTS_LABEL, "_status": "SUCCESS",
        }
        if affine_source != "syntx":
            print(f"    !! FireANTs pair {pair_idx}: affine source is '{affine_source}', not syntx's -- "
                  f"the start is not shared with syntx.", file=sys.__stdout__, flush=True)
    except Exception as e:  # noqa: BLE001
        rec = {
            "_library": "fireants", "_regularizer": FIREANTS_LABEL, "pair_idx": pair_idx,
            "_status": "FAILED", "_error": str(e), "_traceback": traceback.format_exc(),
            "_wall_seconds": time.time() - t0,
        }
    return rec


SWEEP_GRIDS = {
    # set 1: smoothing x CC window, then the learning rate at (0.5, 7)
    1: ([dict(smooth_warp_sigma=sg, cc_kernel_size=k) for sg in (0.25, 0.5, 1.0, 2.0) for k in (5, 7, 9)]
        + [dict(smooth_warp_sigma=0.5, cc_kernel_size=7, optimizer_lr=lr) for lr in (0.1, 0.25, 1.0)]),
    # set 2 (after set 1: Dice kept rising with the learning rate up to 1.0): larger learning rates x smoothing, window 7
    2: [dict(smooth_warp_sigma=sg, cc_kernel_size=7, optimizer_lr=lr) for lr in (1.0, 2.0, 4.0) for sg in (0.35, 0.5, 0.75)],
    # set 3: gradient smoothing (never varied in sets 1-2, fixed at 1.0) x warp smoothing, at syntx's documented lr 0.4 / window 5
    3: [dict(smooth_grad_sigma=g, smooth_warp_sigma=w, optimizer_lr=0.4, cc_kernel_size=5)
        for g in (1.0, 2.0, 3.0) for w in (0.25, 0.35, 0.5)],
}
FOLDING_LIMIT_PCT = 0.01  # a FireANTs setting is only "comparable" to syntx / ANTsTorch if its median folding stays below this
SWEEP_SET = 1


def _run_sweep(pairs, device, out_dir, data_dir):
    """FireANTs-only hyper-parameter sweep (no syntx / ANTsTorch): full nominal budget (no early stop), the shared
    syntx affines already cached in `out_dir/antstorch_canonical_affines` by a previous run of this script."""
    global FIREANTS_OVERRIDES, FIREANTS_TOLERANCE
    import numpy as np
    missing = [p for p in pairs if _affine_source(out_dir, p) != "syntx"]
    if missing:
        sys.exit(f"--fireants-sweep needs syntx's cached affines in '{out_dir}/antstorch_canonical_affines' "
                 f"(pairs without one: {missing}). Point --out-dir at a directory from an earlier run of this script "
                 f"that covered these pairs.")
    FIREANTS_TOLERANCE = 1e9
    rows, raw = [], []
    for cfg in SWEEP_GRIDS[SWEEP_SET]:
        FIREANTS_OVERRIDES = dict(cfg)
        recs = [_run_fireants(p, device, out_dir, data_dir) for p in pairs]
        raw.append({"config": cfg, "records": recs})
        ok = [r for r in recs if r.get("_status") == "SUCCESS"]
        print(f"  {cfg}: " + (f"dice_sym={np.mean([r['dice_sym'] for r in ok]):.4f} "
                              f"dice_fixed={np.mean([r['dice_fixed'] for r in ok]):.4f} (n={len(ok)}/{len(recs)})"
                              if ok else "all failed"), flush=True)
        if ok:
            last = [r["_fireants_loss_first_last"][-1][1] for r in ok if r.get("_fireants_loss_first_last")
                    and r["_fireants_loss_first_last"][-1]]
            rows.append((cfg, len(ok), len(recs), np.mean([r["dice_sym"] for r in ok]), np.mean([r["dice_fixed"] for r in ok]),
                         np.mean([r["_deformable_seconds"] for r in ok]), float(np.mean(last)) if last else float("nan"),
                         float(np.median([r["folding_pct"] for r in ok]))))
        with open(os.path.join(out_dir, "fireants_sweep.json"), "w") as f:
            json.dump(raw, f, indent=2)
    md = ["# FireANTs hyper-parameter sweep (full budget, no early stop; shared syntx affine)", "",
          f"Pairs: {pairs}; preset: {FIREANTS_PRESET}, iterations {_FIREANTS_KWARGS[FIREANTS_PRESET]['iterations']}; other settings: the preset's.", "",
          "| smooth_warp_sigma | smooth_grad_sigma | cc_kernel_size | optimizer_lr | n | Dice sym | Dice fixed | t déf. (s) | final-level loss | folding % (median) |",
          "|---|---|---|---|---|---|---|---|---|---|"]
    base = _FIREANTS_KWARGS[FIREANTS_PRESET]
    for cfg, n, tot, ds, df, t, ll, fo in sorted(rows, key=lambda r: -r[4]):
        md.append(f"| {cfg.get('smooth_warp_sigma', base['smooth_warp_sigma'])} | {cfg.get('smooth_grad_sigma', base['smooth_grad_sigma'])} | {cfg.get('cc_kernel_size', base['cc_kernel_size'])} | "
                  f"{cfg.get('optimizer_lr', base['optimizer_lr'])} | {n}/{tot} | {ds:.4f} | {df:.4f} | {t:.1f} | {ll:.4f} | {fo:.4f} |")
    md.append("")
    ok_rows = [r for r in rows if r[7] < FOLDING_LIMIT_PCT]
    if ok_rows:
        b = max(ok_rows, key=lambda r: r[4])
        md.append(f"**Best setting with median folding < {FOLDING_LIMIT_PCT} %** (comparable regularity to syntx / ANTsTorch): "
                  f"{b[0]} -> Dice fixed {b[4]:.4f}, Dice sym {b[3]:.4f}, folding {b[7]:.4f} %.")
    else:
        md.append(f"No setting kept the median folding below {FOLDING_LIMIT_PCT} %.")
    md.append("")
    md.append("Sorted by Dice fixed (forward warp only; FireANTs' inverse is imperfect). For reference, the syntx / ANTsTorch "
              "Dice and the affine-only Dice of these pairs are in the comparison_summary.md of the run that produced the affines.")
    path = os.path.join(out_dir, "fireants_sweep.md")
    with open(path, "w") as f:
        f.write("\n".join(md) + "\n")
    print("\n" + "\n".join(md) + f"\n\nMarkdown: {path}")


def _run_fireants_only(pairs, device, out_dir, data_dir):
    """FireANTs alone (preset FIREANTS_PRESET) on `pairs`, from the shared syntx affines cached in `out_dir`; writes
    fireants_<preset>_results.json / _summary.md and, when `out_dir/comparison_results.json` exists, compares with its syntx / ANTsTorch arms."""
    import numpy as np
    missing = [p for p in pairs if _affine_source(out_dir, p) != "syntx"]
    if missing:
        sys.exit(f"--fireants-only needs syntx's cached affines in '{out_dir}/antstorch_canonical_affines' "
                 f"(pairs without one: {missing}). Use the --out-dir of an earlier run of this script that covered these pairs.")
    tag = FIREANTS_PRESET.replace("-", "_")
    json_path = os.path.join(out_dir, f"fireants_{tag}_results.json")
    results = []
    for pair_idx in pairs:
        print(f"[fireants / {FIREANTS_PRESET}] pair {pair_idx}", flush=True)
        with _scratch(f"fireants_pair{pair_idx:03d}"):
            rec = _add_jacobian(_run_fireants(pair_idx, device, out_dir, data_dir), pair_idx)
        _drop_dir(os.path.join(out_dir, "fireants_registration", f"pair_{pair_idx:03d}"))
        if not KEEP_FIELDS:
            rec["_fields_deleted"] = True
        results.append(rec)
        if rec.get("_status") == "SUCCESS":
            print(f"    -> {rec['_status']} {_fmt_dice(rec)} deformable={rec['_deformable_seconds']:.1f}s "
                  f"iterations_run={rec['_fireants_iterations_run']}/{rec['_fireants_iterations_nominal']}", flush=True)
        else:
            print(f"    -> fireants {rec.get('_status')}: {rec.get('_error')}", flush=True)
        with open(json_path, "w") as f:
            json.dump(results, f, indent=2)
    ok = [r for r in results if r.get("_status") == "SUCCESS"]
    kw = dict(_FIREANTS_KWARGS[FIREANTS_PRESET]); kw.update(FIREANTS_OVERRIDES)
    md = [f"# FireANTs `{FIREANTS_PRESET}` — Mindboggle-101", "",
          f"Pairs: {pairs}  ", f"Device: {device}  ", f"Settings: {kw}  ",
          f"Images {'normalised (auto)' if FIREANTS_NORMALIZE else 'raw'}; early stop {'disabled (full budget)' if FIREANTS_TOLERANCE else 'on (FireANTs default)'}; "
          f"shared syntx affine; time = construction + optimize, synchronised.", ""]
    if not ok:
        md.append("All runs failed.")
    else:
        g = lambda k: np.array([r.get(k, float("nan")) for r in ok], dtype=float)  # noqa: E731
        md += ["| n | Dice fixed (mean) | Dice sym (mean) | time s (mean) | folding % (median) | pairs folding > 0.01 % | min J (median) | max J (median) | σ(log J) (median) |",
               "|---|---|---|---|---|---|---|---|---|",
               f"| {len(ok)}/{len(results)} | {np.nanmean(g('dice_fixed')):.4f} | {np.nanmean(g('dice_sym')):.4f} | {np.nanmean(g('_deformable_seconds')):.1f} | "
               f"{np.nanmedian(g('jac_folding_pct')):.4f} | {int((g('jac_folding_pct') > FOLDING_LIMIT_PCT).sum())} | {np.nanmedian(g('jac_min')):.3f} | "
               f"{np.nanmedian(g('jac_max')):.2f} | {np.nanmedian(g('jac_log_std')):.3f} |", ""]
        prev_path = os.path.join(out_dir, "comparison_results.json")
        if os.path.exists(prev_path):
            try:
                with open(prev_path) as f:
                    prev = [r for r in json.load(f) if r.get("_status") == "SUCCESS" and r.get("_library") in ("syntx", "antstorch")]
            except (OSError, ValueError):
                prev = []
            fa = {r["pair_idx"]: r for r in ok}
            md += ["## Against the syntx / ANTsTorch arms of the same pairs (comparison_results.json)", "",
                   "| Modèle | n | Dice fixed syntx | Dice fixed ANTsTorch | Dice fixed FireANTs | Δ FireANTs − syntx (moy ± ES) | t déf. syntx | t déf. ANTsTorch | t déf. FireANTs | repli. % médiane s / a / f |",
                   "|---|---|---|---|---|---|---|---|---|---|"]
            models = []
            for r in prev:
                if r["_regularizer"] not in models:
                    models.append(r["_regularizer"])
            for reg in models:
                S = {r["pair_idx"]: r for r in prev if r["_regularizer"] == reg and r["_library"] == "syntx"}
                A = {r["pair_idx"]: r for r in prev if r["_regularizer"] == reg and r["_library"] == "antstorch"}
                ps = sorted(set(S) & set(A) & set(fa))
                if not ps:
                    continue
                v = lambda D, k: np.array([D[p].get(k, float("nan")) for p in ps], dtype=float)  # noqa: E731
                d = v(fa, "dice_fixed") - v(S, "dice_fixed")
                se = d.std(ddof=1) / np.sqrt(len(d)) if len(d) > 1 else float("nan")
                md.append(f"| {reg} | {len(ps)} | {np.nanmean(v(S, 'dice_fixed')):.4f} | {np.nanmean(v(A, 'dice_fixed')):.4f} | {np.nanmean(v(fa, 'dice_fixed')):.4f} | "
                          f"{np.nanmean(d):+.4f} ± {se:.4f} | {np.nanmean(v(S, '_deformable_seconds')):.1f} | {np.nanmean(v(A, '_deformable_seconds')):.1f} | "
                          f"{np.nanmean(v(fa, '_deformable_seconds')):.1f} | {np.nanmedian([_jv(S[p], 'jac_folding_pct') for p in ps]):.4f} / "
                          f"{np.nanmedian([_jv(A[p], 'jac_folding_pct') for p in ps]):.4f} / {np.nanmedian(v(fa, 'jac_folding_pct')):.4f} |")
            md.append("")
        md += ["## Per pair", "", "| Paire | Dice sym / fixe / mobile | t déf. (s) | repli. % | min J | max J | σ(log J) | itérations |", "|---|---|---|---|---|---|---|---|"]
        for r in ok:
            md.append(f"| {r['pair_idx']} | {_slash3(r)} | {r['_deformable_seconds']:.1f} | {_jv(r, 'jac_folding_pct'):.4f} | {_jv(r, 'jac_min'):.3f} | "
                      f"{_jv(r, 'jac_max'):.2f} | {_jv(r, 'jac_log_std'):.3f} | {r['_fireants_iterations_run']} |")
    md += ["", f"Résultats bruts : `{json_path}`"]
    md_path = os.path.join(out_dir, f"fireants_{tag}_summary.md")
    with open(md_path, "w") as f:
        f.write("\n".join(md) + "\n")
    print("\n" + "\n".join(md) + f"\n\nJSON: {json_path}\nMarkdown: {md_path}")


ANTS_MODEL = "ants_syn_quick"  # --ants-model: key of antstorch.benchmark.evaluate._ANTS_TRADITIONAL_MODELS or a deformable-only type_of_transform
ANTS_THREADS = None  # --ants-threads (ITK_GLOBAL_DEFAULT_NUMBER_OF_THREADS), None = leave the environment as is


def _run_ants(pair_idx, out_dir, data_dir, model=None):
    """ANTs C++ (antspyx `ants.registration`, deformable-only preset) on the CPU, from the cached shared affine of `out_dir`.
    Same record layout as the antstorch arms (`_library` 'ants'); ANTs has an inverse, so Dice sym / fixed / moving are all reported."""
    model = model or ANTS_MODEL
    sys.path.insert(0, ANTSTORCH_ROOT)
    from antstorch.benchmark.evaluate import evaluate_mindboggle_pair as antstorch_eval
    t0 = time.time()
    try:
        rec = antstorch_eval(
            pair_idx=pair_idx, model=model, device="cpu", data_dir=DATA_DIR,
            canonical_affine_dir=os.path.join(out_dir, "antstorch_canonical_affines"), verbose=False)
        rec["_wall_seconds"] = time.time() - t0
        rec["_library"] = "ants"
        rec["_regularizer"] = model
        rec["_deformable_seconds"] = rec.get("deformable_seconds", rec["runtime_seconds"] - rec.get("affine_seconds", 0.0))
        rec["_ants_threads"] = os.environ.get("ITK_GLOBAL_DEFAULT_NUMBER_OF_THREADS")
        rec["_status"] = "SUCCESS"
    except Exception as e:  # noqa: BLE001
        rec = {"_library": "ants", "_regularizer": model, "pair_idx": pair_idx, "_status": "FAILED", "_error": str(e),
               "_traceback": traceback.format_exc(), "_wall_seconds": time.time() - t0}
    return rec


def _run_ants_only(pairs, out_dir, data_dir):
    """The ANTs C++ baseline alone (ANTS_MODEL) on `pairs`, from the shared syntx affines cached in `out_dir`; writes
    ants_<model>_results.json / _summary.md and, when `out_dir/comparison_results.json` exists, compares with its syntx / ANTsTorch arms."""
    import numpy as np
    missing = [p for p in pairs if _affine_source(out_dir, p) != "syntx"]
    if missing:
        sys.exit(f"--ants-only needs syntx's cached affines in '{out_dir}/antstorch_canonical_affines' "
                 f"(pairs without one: {missing}). Use the --out-dir of an earlier run of this script that covered these pairs.")
    tag = "".join(c if c.isalnum() else "_" for c in ANTS_MODEL).strip("_")
    json_path = os.path.join(out_dir, f"ants_{tag}_results.json")
    threads = os.environ.get("ITK_GLOBAL_DEFAULT_NUMBER_OF_THREADS")
    print(f"[ants / {ANTS_MODEL}] CPU, ITK_GLOBAL_DEFAULT_NUMBER_OF_THREADS={threads}, cpu_count={os.cpu_count()}", flush=True)
    if threads in (None, "", "1"):
        print("    !! ANTs runs on "
              + ("a single thread" if threads == "1" else "all available threads (variable not set)")
              + ": its time depends on this; set --ants-threads N (or the variable) and keep it fixed across runs.", flush=True)
    results = []
    for pair_idx in pairs:
        print(f"[ants / {ANTS_MODEL}] pair {pair_idx}", flush=True)
        with _scratch(f"ants_pair{pair_idx:03d}"):
            rec = _add_jacobian(_run_ants(pair_idx, out_dir, data_dir), pair_idx)
        if not KEEP_FIELDS:
            rec["_fields_deleted"] = True
        results.append(rec)
        if rec.get("_status") == "SUCCESS":
            print(f"    -> {rec['_status']} {_fmt_dice(rec)} deformable={rec['_deformable_seconds']:.1f}s", flush=True)
        else:
            print(f"    -> ants {rec.get('_status')}: {rec.get('_error')}", flush=True)
        with open(json_path, "w") as f:
            json.dump(results, f, indent=2)
    ok = [r for r in results if r.get("_status") == "SUCCESS"]
    md = [f"# ANTs C++ `{ANTS_MODEL}` — Mindboggle-101", "",
          f"Pairs: {pairs}  ", "Device: cpu (antspyx, compiled ANTs)  ",
          f"ITK_GLOBAL_DEFAULT_NUMBER_OF_THREADS: {threads}; cpu_count: {os.cpu_count()}  ",
          "Shared syntx affine (initial transform); time = deformable stage only, wall clock.", ""]
    if not ok:
        md.append("All runs failed.")
    else:
        g = lambda k: np.array([r.get(k, float("nan")) for r in ok], dtype=float)  # noqa: E731
        md += ["| n | Dice sym (mean) | Dice fixed (mean) | Dice moving (mean) | time s (mean) | folding % (median) | pairs folding > 0.01 % | min J (median) | max J (median) | σ(log J) (median) |",
               "|---|---|---|---|---|---|---|---|---|---|",
               f"| {len(ok)}/{len(results)} | {np.nanmean(g('dice_sym')):.4f} | {np.nanmean(g('dice_fixed')):.4f} | {np.nanmean(g('dice_moving')):.4f} | "
               f"{np.nanmean(g('_deformable_seconds')):.1f} | {np.nanmedian(g('jac_folding_pct')):.4f} | {int((g('jac_folding_pct') > FOLDING_LIMIT_PCT).sum())} | "
               f"{np.nanmedian(g('jac_min')):.3f} | {np.nanmedian(g('jac_max')):.2f} | {np.nanmedian(g('jac_log_std')):.3f} |", ""]
        prev_path = os.path.join(out_dir, "comparison_results.json")
        if os.path.exists(prev_path):
            try:
                with open(prev_path) as f:
                    prev = [r for r in json.load(f) if r.get("_status") == "SUCCESS" and r.get("_library") in ("syntx", "antstorch")]
            except (OSError, ValueError):
                prev = []
            an = {r["pair_idx"]: r for r in ok}
            md += ["## Against the syntx / ANTsTorch arms of the same pairs (comparison_results.json)", "",
                   "Δ = ANTs − syntx on the symmetric Dice, mean ± standard error of the paired difference; times are deformable-only seconds.", "",
                   "| Modèle | n | Dice sym syntx | Dice sym ANTsTorch | Dice sym ANTs | Δ ANTs − syntx | t déf. syntx | t déf. ANTsTorch | t déf. ANTs | repli. % médiane s / a / ANTs |",
                   "|---|---|---|---|---|---|---|---|---|---|"]
            models = []
            for r in prev:
                if r["_regularizer"] not in models:
                    models.append(r["_regularizer"])
            for reg in models:
                S = {r["pair_idx"]: r for r in prev if r["_regularizer"] == reg and r["_library"] == "syntx"}
                A = {r["pair_idx"]: r for r in prev if r["_regularizer"] == reg and r["_library"] == "antstorch"}
                ps = sorted(set(S) & set(A) & set(an))
                if not ps:
                    continue
                v = lambda D, k: np.array([D[p].get(k, float("nan")) for p in ps], dtype=float)  # noqa: E731
                d = v(an, "dice_sym") - v(S, "dice_sym")
                se = d.std(ddof=1) / np.sqrt(len(d)) if len(d) > 1 else float("nan")
                md.append(f"| {reg} | {len(ps)} | {np.nanmean(v(S, 'dice_sym')):.4f} | {np.nanmean(v(A, 'dice_sym')):.4f} | {np.nanmean(v(an, 'dice_sym')):.4f} | "
                          f"{np.nanmean(d):+.4f} ± {se:.4f} | {np.nanmean(v(S, '_deformable_seconds')):.1f} | {np.nanmean(v(A, '_deformable_seconds')):.1f} | "
                          f"{np.nanmean(v(an, '_deformable_seconds')):.1f} | {np.nanmedian([_jv(S[p], 'jac_folding_pct') for p in ps]):.4f} / "
                          f"{np.nanmedian([_jv(A[p], 'jac_folding_pct') for p in ps]):.4f} / {np.nanmedian(v(an, 'jac_folding_pct')):.4f} |")
            md.append("")
        md += ["## Per pair", "", "| Paire | Dice sym / fixe / mobile | t déf. (s) | repli. % | min J | max J | σ(log J) |", "|---|---|---|---|---|---|---|"]
        for r in ok:
            md.append(f"| {r['pair_idx']} | {_slash3(r)} | {r['_deformable_seconds']:.1f} | {_jv(r, 'jac_folding_pct'):.4f} | {_jv(r, 'jac_min'):.3f} | "
                      f"{_jv(r, 'jac_max'):.2f} | {_jv(r, 'jac_log_std'):.3f} |")
    md += ["", f"Résultats bruts : `{json_path}`"]
    md_path = os.path.join(out_dir, f"ants_{tag}_summary.md")
    with open(md_path, "w") as f:
        f.write("\n".join(md) + "\n")
    print("\n" + "\n".join(md) + f"\n\nJSON: {json_path}\nMarkdown: {md_path}")


def _slash3(rec):
    """'sym / fixed / moving' Dice cell for a table."""
    g = lambda k: float(rec.get(k, float("nan")))  # noqa: E731
    return f"{g('dice_sym'):.4f} / {g('dice_fixed'):.4f} / {g('dice_moving'):.4f}"


def _aggregate_label_split(results, models):
    """Seen vs. unseen (held-out) Dice summary table for supervised label_* arms."""
    import numpy as np
    label_models = [m for m in models if m in LABEL_MODELS]
    if not label_models:
        return []
    by = {}
    for r in results:
        if r.get("_status") == "SUCCESS" and r.get("_library") == "antstorch":
            by.setdefault(r["_regularizer"], {})[r["pair_idx"]] = r
    rows = []
    for reg in label_models:
        A = by.get(reg, {})
        if not A:
            continue
        recs = [A[p] for p in sorted(A)]
        if not any("dice_sym_seen" in r for r in recs):
            continue
        opt_n = int(round(np.mean([r.get("num_labels_optimized", 0) for r in recs])))
        tot_n = int(round(np.mean([r.get("num_labels_total", 0) for r in recs])))
        all_d = float(np.mean([r["dice_sym"] for r in recs]))
        seen_vals = [r["dice_sym_seen"] for r in recs if r.get("dice_sym_seen") is not None]
        unseen_vals = [r["dice_sym_unseen"] for r in recs if r.get("dice_sym_unseen") is not None]
        seen_s = f"{np.mean(seen_vals):.4f}" if seen_vals else "—"
        unseen_s = f"{np.mean(unseen_vals):.4f}" if unseen_vals else "—"
        t_def = float(np.mean([r["_deformable_seconds"] for r in recs]))
        rows.append(f"| {reg} | {len(recs)} | {opt_n} / {tot_n} | {all_d:.4f} | {seen_s} | {unseen_s} | {t_def:.1f} |")
    if not rows:
        return []
    return [
        "### Détail supervisé : labels optimisés (`seen`) vs. tenus à l'écart (`unseen` / held-out)",
        "",
        "| Modèle | n | Labels opt. / total | Dice global (sym) | Dice seen (sym) | Dice unseen / held-out (sym) | t déf. (s) |",
        "|---|---|---|---|---|---|---|",
        *rows,
    ]


def _fmt_dice(rec):
    """'dice_sym=… dice_fixed=… dice_moving=…' for a successful record (nan when a library does not report a value)."""
    g = lambda k: float(rec.get(k, float("nan")))  # noqa: E731
    base = f"dice_sym={g('dice_sym'):.4f} dice_fixed={g('dice_fixed'):.4f} dice_moving={g('dice_moving'):.4f}"
    if rec.get("dice_sym_seen") is not None:
        base += f" seen={float(rec['dice_sym_seen']):.4f}"
        if rec.get("dice_sym_unseen") is not None:
            base += f" unseen={float(rec['dice_sym_unseen']):.4f}"
    return base


def _aggregate3(results, models, pairs):
    """Paired statistics on pairs where syntx, antstorch AND fireants all succeeded (deformable-only times)."""
    import numpy as np
    lines = ["| Modèle | n | Dice affine (syntx) | Dice syntx | Dice antstorch | Dice fireants (sym / fixe / mobile) | Dice fixe / mobile syntx ; antstorch | Δ antstorch−syntx (moy ± ES) | "
             "Δ fireants−syntx (moy ± ES) | t déf. syntx | t déf. antstorch | t déf. fireants (s) | "
             "repli. % médiane s / a / f |",
             "|---|---|---|---|---|---|---|---|---|---|---|---|---|"]
    by = {}
    for r in results:
        if r.get("_status") == "SUCCESS":
            by.setdefault((r["_regularizer"], r["_library"]), {})[r["pair_idx"]] = r
    F = by.get((FIREANTS_LABEL, "fireants"), {})
    for reg in models:
        A, S = by.get((reg, "antstorch"), {}), by.get((reg, "syntx"), {})
        ps = sorted(set(A) & set(S) & set(F))
        if not ps:
            continue
        g = lambda D, k: np.array([D[p][k] for p in ps], dtype=float)  # noqa: E731
        da, ds, df, dff = g(A, "dice_sym"), g(S, "dice_sym"), g(F, "dice_sym"), g(F, "dice_fixed")
        ta, ts, tf = g(A, "_deformable_seconds"), g(S, "_deformable_seconds"), g(F, "_deformable_seconds")

        mean_of = lambda D, k: float(np.nanmean([D[p].get(k, float('nan')) for p in ps]))  # noqa: E731

        def se(x):
            return x.std(ddof=1) / np.sqrt(len(x)) if len(x) > 1 else float("nan")
        xa, xf = da - ds, df - ds
        fm = [np.nanmedian([_jv(D[p], "jac_folding_pct") for p in ps]) for D in (S, A, F)]
        aff = np.array([S[p].get("syntx_affine_dice_sym", float("nan")) for p in ps], dtype=float)
        lines.append(
            f"| {reg} | {len(ps)} | {np.nanmean(aff):.4f} | {ds.mean():.4f} | {da.mean():.4f} | "
            f"{df.mean():.4f} / {dff.mean():.4f} / {np.nanmean(g(F, 'dice_moving')):.4f} | "
            f"{mean_of(S, 'dice_fixed'):.4f} / {mean_of(S, 'dice_moving'):.4f} ; {mean_of(A, 'dice_fixed'):.4f} / {mean_of(A, 'dice_moving'):.4f} | "
            f"{xa.mean():+.4f} ± {se(xa):.4f} | {xf.mean():+.4f} ± {se(xf):.4f} | {ts.mean():.1f} | {ta.mean():.1f} | "
            f"{tf.mean():.1f} | {fm[0]:.4f} / {fm[1]:.4f} / {fm[2]:.4f} |")
    return lines


def _fireants_pair_table(results, pairs, models):
    """Per-pair table: Dice (sym) of syntx / ANTsTorch / FireANTs (sym and fixed) and deformable times."""
    by_key = {}
    for r in results:
        by_key.setdefault((r.get("pair_idx"), r["_regularizer"]), {})[r["_library"]] = r
    out = ["| Paire | Modèle | syntx (sym / fixe / mobile) | antstorch (sym / fixe / mobile) | fireants (sym / fixe / mobile) | Δ a−s | Δ f−s | t déf. s | t déf. a | t déf. f (s) |",
           "|---|---|---|---|---|---|---|---|---|---|"]
    for pair_idx in pairs:
        f = by_key.get((pair_idx, FIREANTS_LABEL), {}).get("fireants", {})
        f_ok = f.get("_status") == "SUCCESS"
        for reg in models:
            if reg in ANTSTORCH_ONLY_MODELS:  # antstorch-only arms are not part of the three-way table
                continue
            e = by_key.get((pair_idx, reg), {})
            s, a = e.get("syntx", {}), e.get("antstorch", {})
            s_ok, a_ok = s.get("_status") == "SUCCESS", a.get("_status") == "SUCCESS"
            cells = [str(pair_idx), reg,
                     _slash3(s) if s_ok else "ÉCHEC", _slash3(a) if a_ok else "ÉCHEC", _slash3(f) if f_ok else "ÉCHEC",
                     f"{a['dice_sym'] - s['dice_sym']:+.4f}" if (s_ok and a_ok) else "—",
                     f"{f['dice_sym'] - s['dice_sym']:+.4f}" if (s_ok and f_ok) else "—",
                     f"{s['_deformable_seconds']:.1f}" if s_ok else "—", f"{a['_deformable_seconds']:.1f}" if a_ok else "—",
                     f"{f['_deformable_seconds']:.1f}" if f_ok else "—"]
            out.append("| " + " | ".join(cells) + " |")
    return out


def main():
    global FAIR, KEEP_FIELDS, SCRATCH_BASE, LABEL_WEIGHT, LABEL_MAX_COUNT, LABEL_SUBSET
    global FIREANTS_PRESET, FIREANTS_TOLERANCE, FIREANTS_OVERRIDES, SWEEP_SET, FIREANTS_NORMALIZE, FIREANTS_VERBOSE, ANTS_MODEL
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--pairs", type=int, nargs="+", default=PAIR_INDICES_DEFAULT)
    ap.add_argument("--models", nargs="+", default=DEFAULT_MODELS, choices=MODELS,
                    help="Default: gaussian sobolev dsti (the arms with a syntx counterpart of the same algorithm). "
                         "bspline_svf / gaussian_svf are ANTsTorch stationary-velocity-field models with no syntx counterpart: "
                         "antstorch only, from the shared affine, scored with the same Dice / time / Jacobian measures. "
                         "label_syn / label_intensity_syn are supervised label-only / label+T1 Gaussian SyN arms, "
                         "label_navier_syn / label_intensity_navier_syn and label_sobolev_syn / label_intensity_sobolev_syn "
                         "the same with the navier / sobolev regularizer, all antstorch only. "
                         "navier / div_curl: syntx 6.44's continuum regularizers (navier = both libraries' canonical default). "
                         "greedy = navier + cfl (6.44 defaults), greedy_gaussian = the former gaussian + adam greedy.")
    ap.add_argument("--label-weight", type=float, default=1.0,
                    help="Per-label MSQ weight for the label_* arms (default 1).")
    ap.add_argument("--max-labels", type=int, default=16,
                    help="Maximum number of DKT31 labels optimized by label_* arms via deterministic bilateral "
                         "selection (default 16 = 8 L/R pairs; 0 uses all common labels). Global Dice is still "
                         "evaluated over all 62 DKT31 labels, plus separate seen/unseen (held-out) Dice.")
    ap.add_argument("--label-subset", type=int, nargs="+", default=None,
                    help="Explicit DKT31 label IDs to optimize in label_* arms (overrides --max-labels).")
    ap.add_argument("--device", default=None,
                    help="cuda / mps / cpu. Default: auto-detect (cuda, then mps, then cpu), passed identically to both libraries.")
    ap.add_argument("--inverse-schedule", choices=["refresh", "per_iteration", "end_of_level"], default=None,
                    help="When antstorch maintains the half-warp inverses (antstorch arms only). 'refresh' (default) is "
                         "syntx >= 6.35's Option A (every (1, 2, 4) iterations per level + end-of-level polish); "
                         "'per_iteration' every iteration; 'end_of_level' inverts once after the last level "
                         "(see syn_registration docstring).")
    ap.add_argument("--end-of-level-inverse-steps", type=int, default=None,
                    help="Solver steps for the single end-of-level inversion (default 30).")
    ap.add_argument("--syntx-parity", action="store_true",
                    help="antstorch only: mimic syntx's loop (CFL scaled by sqrt(curr/orig size), early stop on loss slope "
                         "<=1e-6 over 10 its, restore best-loss warps).")
    ap.add_argument("--no-analytical-gradients", action="store_true",
                    help="antstorch only: use autograd through the image interpolation (as syntx's benchmark does, "
                         "use_analytical_gradients=False) instead of antstorch's analytical image-gradient backward.")
    ap.add_argument("--skip-syntx", action="store_true",
                    help="Run only the antstorch arms (syntx records are left out; the summary shows '—' for syntx). "
                         "Use for antstorch-only ablations such as --inverse-method, where the syntx arms would be identical "
                         "to an earlier run.")
    ap.add_argument("--inverse-method", choices=["anderson", "fixed_point", "hybrid_lm"], default=None,
                    help="In-loop field-inversion solver for the ANTSTORCH arms only (default: antstorch's own, anderson). "
                         "fixed_point measured ~2.2x faster than anderson on MPS at 6 steps (bench_inverse_field.py); "
                         "syntx arms keep their own solver, so use this as an ablation, not the main comparison.")
    ap.add_argument("--out-dir", default=None)
    ap.add_argument("--legacy-defaults", action="store_true",
                    help="antstorch only: restore antstorch's previous defaults (lncc, grad_step 0.5, flow_sigma 3.0, "
                         "(100,100,50) iterations, physical sigma, per-iteration inverses) instead of the syntx-aligned ones "
                         "(syn_registration(syntx_defaults=False)). Writes to an '_legacy' out-dir suffix.")
    ap.add_argument("--matched", action="store_true", help=argparse.SUPPRESS)  # deprecated no-op: matched is the default
    ap.add_argument("--own-defaults", action="store_true",
                    help="Disable the fair mode: antstorch runs with its own defaults (end-of-level inverses, analytical "
                         "gradients, no syntx parity) and fits its own affine, as before 2026-10-14. Default (fair): syntx runs "
                         "first, antstorch starts from the same affine file and runs syntx's loop (syntx's Option A inverses with "
                         "10 steps, syntx parity, autograd; dsti with syntx.syn()'s reg_adam), and times compared are deformable-only.")
    ap.add_argument("--no-warmup", action="store_true",
                    help="Skip the throwaway first run per library (device/kernel initialisation) that is excluded from the timings.")
    ap.add_argument("--tmp-dir", default=None,
                    help="Base directory of the per-run scratch folders (default: <out-dir>/_scratch). syntx and several antstorch paths write "
                         "displacement fields to the system temp directory and never delete them; each run now gets its own scratch folder, "
                         "redirected through tempfile.tempdir and deleted after scoring. Put it on a disk, not a tmpfs.")
    ap.add_argument("--keep-fields", action="store_true",
                    help="Keep the scratch folders and the per-pair displacement fields (greedy, FireANTs) instead of deleting them after each run. "
                         "Needs a lot of disk on 90 pairs x many models (hundreds of MB per run).")
    # --- FireANTs (optional third arm; CUDA only) ---
    ap.add_argument("--fireants", action="store_true",
                    help="Add FireANTs (GreedyRegistration) as a third arm. It runs ONCE per pair, after syntx, from the same shared "
                         "syntx affine, on the same auto-normalised images; times are deformable-only and synchronized. Needs a CUDA "
                         "GPU and ~/Pkg/fireants. Reported with Dice sym and Dice fixed (FireANTs' inverse is imperfect).")
    ap.add_argument("--fireants-sweep", action="store_true",
                    help="FireANTs-only hyper-parameter sweep (implies --fireants; syntx / ANTsTorch are NOT run). Reuses the syntx "
                         "affines cached in --out-dir by an earlier run. Writes fireants_sweep.md / fireants_sweep.json.")
    ap.add_argument("--fireants-only", action="store_true",
                    help="Run ONLY the FireANTs arm (implies --fireants; syntx / ANTsTorch are NOT run) with --fireants-preset on --pairs, "
                         "from the syntx affines cached in --out-dir by an earlier run of this script (use the same --out-dir). Writes "
                         "fireants_<preset>_results.json / fireants_<preset>_summary.md and leaves comparison_results.json untouched; "
                         "when that file exists, the summary compares FireANTs with the syntx / ANTsTorch arms of the same pairs.")
    ap.add_argument("--ants-only", action="store_true",
                    help="Run ONLY the ANTs C++ baseline (antspyx ants.registration, deformable-only, CPU; syntx / ANTsTorch are NOT run) "
                         "on --pairs, from the syntx affines cached in --out-dir by an earlier run (use the same --out-dir). Writes "
                         "ants_<model>_results.json / ants_<model>_summary.md and leaves comparison_results.json untouched; when that file "
                         "exists, the summary compares ANTs with the syntx / ANTsTorch arms of the same pairs.")
    ap.add_argument("--ants-model", default="ants_syn_quick",
                    help="Model of --ants-only: 'ants_syn_quick' (= antsRegistrationSyNQuick[so], default) or any deformable-only "
                         "ants.registration type_of_transform (e.g. 'SyNOnly', 'antsRegistrationSyN[bo]'); a preset that fits its own affine is rejected.")
    ap.add_argument("--ants-threads", type=int, default=None,
                    help="Number of CPU threads for ANTs (sets ITK_GLOBAL_DEFAULT_NUMBER_OF_THREADS before ANTs is loaded). Default: the "
                         "environment's value. ANTs' time depends on it; keep it fixed and report it.")
    ap.add_argument("--sweep-set", type=int, choices=sorted(SWEEP_GRIDS), default=1,
                    help="Grid for --fireants-sweep: 1 = warp smoothing x CC window (+ small lr set); 2 = larger learning rates "
                         "(1, 2, 4) x warp smoothing; 3 = gradient smoothing (1, 2, 3) x warp smoothing (0.25, 0.35, 0.5) at lr 0.4.")
    ap.add_argument("--fireants-preset", choices=sorted(_FIREANTS_KWARGS), default="matched",
                    help="FireANTs configuration. 'matched' (default) = same iteration budget as syntx / ANTsTorch, [100,100,20]; "
                         "'default' = FireANTs' own defaults with its tutorial schedule [200,100,25]; 'fine-tuned-syntx' = the tuned "
                         "greedy-compositive setting of syntx's docs/v_fire_ants (warp 0.35, grad 2.0, lr 0.4, [100,100,50]; that document "
                         "reports 3.7 %% folding). Explicit --fireants-* options override single entries of the preset.")
    ap.add_argument("--fireants-iterations", type=int, nargs="+", default=None,
                    help="FireANTs iterations per pyramid level (3 values). '1 1 1' with --fireants-lr 0 tests the affine export / "
                         "scoring chain: the Dice should equal the affine-only Dice.")
    ap.add_argument("--fireants-lr", type=float, default=None, help="FireANTs Adam learning rate (default 0.5).")
    ap.add_argument("--fireants-warp-sigma", type=float, default=None,
                    help="FireANTs smooth_warp_sigma (this script's default 1.0; FireANTs' own default 0.5).")
    ap.add_argument("--fireants-grad-sigma", type=float, default=None, help="FireANTs smooth_grad_sigma (default 1.0).")
    ap.add_argument("--fireants-cc-kernel", type=int, default=None, help="FireANTs cc_kernel_size (default 5).")
    ap.add_argument("--fireants-early-stop", action="store_true",
                    help="Keep FireANTs' own convergence-based early stop (tolerance 1e-6 on the loss slope, 10 iterations). By default "
                         "it is disabled so every nominal iteration runs, as for syntx and ANTsTorch (equal budget, comparable times).")
    ap.add_argument("--fireants-no-early-stop", action="store_true", help=argparse.SUPPRESS)  # kept for old command lines (now the default)
    ap.add_argument("--fireants-verbose", action="store_true",
                    help="Show FireANTs' own console output (tqdm progress bars, log warnings); silenced by default.")
    ap.add_argument("--no-normalize", action="store_true",
                    help="Feed FireANTs the raw images instead of the auto-normalised ones syntx registers.")
    args = ap.parse_args()
    if args.ants_threads is not None:
        os.environ["ITK_GLOBAL_DEFAULT_NUMBER_OF_THREADS"] = str(args.ants_threads)  # before ANTs is first imported
    if args.ants_only:
        if args.fireants or args.fireants_sweep or args.fireants_only:
            sys.exit("--ants-only runs the ANTs baseline alone: do not combine it with the FireANTs options.")
        ANTS_MODEL = args.ants_model
        args.device = "cpu"
    if args.fireants_sweep or args.fireants_only:
        args.fireants = True
    if args.device is None:
        import torch
        args.device = "cuda" if torch.cuda.is_available() else (
            "mps" if getattr(torch.backends, "mps", None) is not None and torch.backends.mps.is_available() else "cpu")
    if args.out_dir is None:
        base = os.path.expanduser("~/Desktop/syntx_antstorch_mindboggle_comparison")
        args.out_dir = base + ("_legacy" if args.legacy_defaults else "") + ("_own" if args.own_defaults or args.legacy_defaults else "")
    FAIR = not (args.own_defaults or args.legacy_defaults)
    # ANTsTorch-only arms go last, so syntx has already produced the shared affine of each pair's earlier arms.
    LABEL_WEIGHT = args.label_weight
    if not math.isfinite(LABEL_WEIGHT) or LABEL_WEIGHT <= 0:
        ap.error("--label-weight must be finite and positive")
    LABEL_MAX_COUNT = args.max_labels
    if LABEL_MAX_COUNT < 0:
        ap.error("--max-labels must be >= 0 (0 = all common labels)")
    LABEL_SUBSET = list(args.label_subset) if args.label_subset is not None else None
    args.models = [m for m in args.models if m not in ANTSTORCH_ONLY_MODELS] + [m for m in args.models if m in ANTSTORCH_ONLY_MODELS]
    if args.fireants:
        import torch  # (local: main() imports torch locally elsewhere, which makes the name local to this function)
        if not (str(args.device).startswith("cuda") and torch.cuda.is_available()):
            sys.exit(f"--fireants needs a CUDA GPU (got --device {args.device!r}, cuda available: {torch.cuda.is_available()}). "
                     f"Run it on the GPU machine (e.g. hyperwolf), or drop --fireants.")
        FIREANTS_PRESET = args.fireants_preset
        FIREANTS_TOLERANCE = None if (args.fireants_early_stop and not args.fireants_no_early_stop) else 1e9
        SWEEP_SET = args.sweep_set
        FIREANTS_NORMALIZE = not args.no_normalize
        FIREANTS_VERBOSE = args.fireants_verbose
        if args.fireants_grad_sigma is not None:
            FIREANTS_OVERRIDES["smooth_grad_sigma"] = args.fireants_grad_sigma
        if args.fireants_iterations is not None:
            FIREANTS_OVERRIDES["iterations"] = list(args.fireants_iterations)
        if args.fireants_lr is not None:
            FIREANTS_OVERRIDES["optimizer_lr"] = args.fireants_lr
        if args.fireants_warp_sigma is not None:
            FIREANTS_OVERRIDES["smooth_warp_sigma"] = args.fireants_warp_sigma
        if args.fireants_cc_kernel is not None:
            FIREANTS_OVERRIDES["cc_kernel_size"] = args.fireants_cc_kernel
    if FAIR and args.skip_syntx:
        print("!! --skip-syntx with the fair mode: syntx's affine is unavailable, antstorch will use/fit its own affine "
              "(the Dice comparison is then no longer on a shared start).", flush=True)

    if args.legacy_defaults:
        ANTSTORCH_EXTRA["syntx_defaults"] = False
    if args.inverse_method:
        ANTSTORCH_EXTRA["inverse_method"] = args.inverse_method
    if args.inverse_schedule:
        ANTSTORCH_EXTRA["inverse_schedule"] = args.inverse_schedule
    if args.no_analytical_gradients:
        ANTSTORCH_EXTRA["use_analytical_gradients"] = False
    if args.syntx_parity:
        ANTSTORCH_EXTRA["syntx_parity"] = True
    if args.end_of_level_inverse_steps is not None:
        ANTSTORCH_EXTRA["end_of_level_inverse_steps"] = args.end_of_level_inverse_steps
    os.makedirs(args.out_dir, exist_ok=True)
    KEEP_FIELDS = args.keep_fields
    SCRATCH_BASE = os.path.abspath(os.path.expanduser(args.tmp_dir)) if args.tmp_dir else os.path.join(os.path.abspath(args.out_dir), "_scratch")
    os.makedirs(SCRATCH_BASE, exist_ok=True)
    print(f"[scratch] temporary files go to {SCRATCH_BASE} (deleted after each run{'; kept: --keep-fields' if KEEP_FIELDS else ''})", flush=True)
    if args.fireants_sweep:
        _run_sweep(args.pairs, args.device, args.out_dir, DATA_DIR)
        return
    if args.fireants_only:
        _run_fireants_only(args.pairs, args.device, args.out_dir, DATA_DIR)
        return
    if args.ants_only:
        _run_ants_only(args.pairs, args.out_dir, DATA_DIR)
        return
    results = []
    json_path = os.path.join(args.out_dir, "comparison_results.json")

    if args.skip_syntx:
        libs = (("antstorch", _run_antstorch),)
    elif FAIR:
        libs = (("syntx", _run_syntx), ("antstorch", _run_antstorch))  # syntx first: it produces the shared affine
    else:
        libs = (("antstorch", _run_antstorch), ("syntx", _run_syntx))

    if not args.no_warmup and args.pairs and args.models:
        # Throwaway run of every library on the first pair/model so CUDA/MPS initialisation, kernel compilation and
        # allocator warm-up are not charged to the first timed pair. Results are discarded.
        warm_dir = os.path.join(args.out_dir, "_warmup")
        os.makedirs(warm_dir, exist_ok=True)
        print(f"[warm-up] pair {args.pairs[0]} / {args.models[0]} (not recorded) ...", flush=True)
        _run_pair_model(args.models[0], args.pairs[0], args.device, warm_dir, libs)
        if args.fireants:
            _run_fireants(args.pairs[0], args.device, warm_dir, DATA_DIR)
        if any(m.startswith("greedy") for m in args.models) and not args.models[0].startswith("greedy"):
            _run_pair_model("greedy", args.pairs[0], args.device, warm_dir, libs)
        for model in args.models[1:]:
            if model in ANTSTORCH_ONLY_MODELS:
                _run_pair_model(model, args.pairs[0], args.device, warm_dir, libs)
        _SHARED_AFFINE_DONE.clear()
        shutil.rmtree(warm_dir, ignore_errors=True)  # the warm-up fields are never needed

    total = len(args.pairs) * sum(1 if m in ANTSTORCH_ONLY_MODELS else len(libs) for m in args.models)
    done = 0
    for pair_idx in args.pairs:
        for reg in args.models:
            print(f"pair {pair_idx} / {reg} ...", flush=True)
            for lib_pos, rec in enumerate(_run_pair_model(reg, pair_idx, args.device, args.out_dir, libs)):
                lib = rec.get("_library", libs[lib_pos][0])
                print(f"[{done + 1}/{total}] {lib} / {reg} / pair {pair_idx}", flush=True)
                results.append(rec)
                done += 1
                status = rec.get("_status")
                secs = rec.get("_deformable_seconds", float("nan"))
                print(f"    -> {status} {_fmt_dice(rec)} deformable={secs:.1f}s" if status == "SUCCESS"
                      else f"    -> {status}: {rec.get('_error')}", flush=True)
                # Write incrementally so a partial run is never lost.
                with open(json_path, "w") as f:
                    json.dump(results, f, indent=2)
        if args.fireants:  # once per pair, after syntx has produced (and shared) the affine
            print(f"pair {pair_idx} / fireants ...", flush=True)
            print(f"[fireants / {FIREANTS_PRESET}] pair {pair_idx}", flush=True)
            with _scratch(f"fireants_pair{pair_idx:03d}"):
                rec = _add_jacobian(_run_fireants(pair_idx, args.device, args.out_dir, DATA_DIR), pair_idx)
            _drop_dir(os.path.join(args.out_dir, "fireants_registration", f"pair_{pair_idx:03d}"))
            if not KEEP_FIELDS:
                rec["_fields_deleted"] = True
            results.append(rec)
            if rec.get("_status") == "SUCCESS":
                print(f"    -> {rec['_status']} {_fmt_dice(rec)} deformable={rec['_deformable_seconds']:.1f}s "
                      f"iterations_run={rec['_fireants_iterations_run']}/{rec['_fireants_iterations_nominal']}", flush=True)
            else:
                print(f"    -> fireants {rec.get('_status')}: {rec.get('_error')}", flush=True)
            with open(json_path, "w") as f:
                json.dump(results, f, indent=2)

    # Build summary table
    by_key = {}
    for r in results:
        by_key.setdefault((r.get("pair_idx"), r["_regularizer"]), {})[r["_library"]] = r

    table_lines = ["| Paire | Modèle | syntx dice_sym | antstorch dice_sym | Δ (antstorch − syntx) | syntx t déf. (s) | antstorch t déf. (s) |",
                   "|---|---|---|---|---|---|---|"]
    for pair_idx in args.pairs:
        for reg in args.models:
            pair = by_key.get((pair_idx, reg), {})
            s, a = pair.get("syntx", {}), pair.get("antstorch", {})
            s_ok, a_ok = s.get("_status") == "SUCCESS", a.get("_status") == "SUCCESS"
            s_dice = f"{s['dice_sym']:.4f}" if s_ok else ("—" if (args.skip_syntx or reg in ANTSTORCH_ONLY_MODELS) else "ÉCHEC")
            a_dice = f"{a['dice_sym']:.4f}" if a_ok else "ÉCHEC"
            delta = f"{(a['dice_sym'] - s['dice_sym']):+.4f}" if (s_ok and a_ok) else "—"
            s_t = f"{s.get('_deformable_seconds', float('nan')):.1f}" if s_ok else "—"
            a_t = f"{a.get('_deformable_seconds', float('nan')):.1f}" if a_ok else "—"
            base = _base_reg(reg)
            if reg == "bspline":
                label = reg + " (non-officiel)"
            elif reg == "bspline_regadam":
                label = reg + " (non-officiel, vs syntx bspline)"
            elif reg == "greedy_regadam":
                label = reg + " (les deux bibliothèques en regadam)"
            elif reg == "greedy_gaussian":
                label = reg + " (ancien défaut : gaussian + adam)"
            elif reg.endswith("_regadam"):
                label = reg + f" (vs syntx {base})"
            else:
                label = reg
            table_lines.append(f"| {pair_idx} | {label} | {s_dice} | {a_dice} | {delta} | {s_t} | {a_t} |")

    _eff_schedule = args.inverse_schedule or ("per_iteration" if args.legacy_defaults else "refresh")
    md_lines = ["# Comparaison syntx vs antstorch — Mindboggle-101 (dense SyN)", "",
                f"Paires : {args.pairs}  ", f"Modèles : {args.models}  ", f"Device : {args.device or 'auto'}  ", f"antstorch inverse_method : {args.inverse_method or ('anderson (fair mode, = syntx)' if FAIR else 'default (hybrid_lm)')}  ", f"Mode : {'JUSTE — affine syntx partagée ; antstorch iso-algorithme (inverses Option A de syntx 10 pas, parité syntx, autograd ; dsti = syn_reg_adam) ; temps déformable seul' if FAIR else 'défauts propres de chaque bibliothèque (affines propres)'}  ",
                f"antstorch defaults : {'legacy' if args.legacy_defaults else 'syntx-aligned'}  ",
f"antstorch inverse_schedule : {_eff_schedule}"
                + (f" ({args.end_of_level_inverse_steps or 30} steps)" if _eff_schedule == "end_of_level" else "") + "  ",
                f"syntx arms : {'skipped' if args.skip_syntx else 'run'}", ""]
    md_lines.append("## Résumé apparié (paires où les deux bibliothèques ont réussi ; temps = partie déformable seule)")
    md_lines.append("")
    if any(model in LABEL_MODELS for model in args.models):
        subset_desc = (
            f"explicit subset ({len(LABEL_SUBSET)} IDs: {LABEL_SUBSET})"
            if LABEL_SUBSET is not None
            else ("all common DKT31 labels" if LABEL_MAX_COUNT == 0
                  else f"deterministic bilateral subset of up to {LABEL_MAX_COUNT} DKT31 labels")
        )
        md_lines.extend([
            "", "**Supervised label-guided arms:** `label_syn` (labels only) and `label_intensity_syn` (labels + T1), "
            "Gaussian SyN; `label_navier_syn` / `label_intensity_navier_syn` and `label_sobolev_syn` / "
            "`label_intensity_sobolev_syn`, the same with the navier / sobolev regularizer. "
            f"Label selection: {subset_desc}. Global `dice_sym` is evaluated on all 62 DKT31 labels, while "
            "`dice_sym_seen` and `dice_sym_unseen` separate optimized vs. held-out labels. "
            f"Per-label MSQ weight: {LABEL_WEIGHT}. Both start from the cached canonical affine "
            "(see each record’s `_affine_source`), levels 4/2/1 and iterations 100/100/20; "
            "the T1 term uses CC radius 2 with weight 1. Label arms keep native ANTsTorch optimizer settings "
            "unless explicitly overridden; fair-mode syntx loop overrides do not apply.", "",
        ])
    md_lines.extend(_aggregate(results, args.models, args.skip_syntx))
    label_split_lines = _aggregate_label_split(results, args.models)
    if label_split_lines:
        md_lines.append("")
        md_lines.extend(label_split_lines)
    md_lines.append("")
    md_lines.append("## Détail par paire")
    md_lines.append("")
    md_lines.extend(table_lines)
    md_lines.append("")
    jac_agg, jac_rows = _jacobian_tables(results, args.models, args.pairs)
    md_lines.append("## Jacobien du déplacement direct (même mesure pour toutes les bibliothèques)")
    md_lines.append("")
    md_lines.append("Déterminant par différences finies du champ direct exporté, dans le masque du fixe "
                    "(`antstorch.benchmark.metrics.compute_jacobian_metrics`) ; repli. % = voxels avec det ≤ 0 ; σ(log J) = écart-type "
                    "du logarithme des déterminants positifs (variation locale de volume).")
    md_lines.append("")
    md_lines.extend(jac_agg)
    md_lines.append("")
    md_lines.append("<details><summary>Par paire</summary>")
    md_lines.append("")
    md_lines.extend(jac_rows)
    md_lines.append("")
    md_lines.append("</details>")
    md_lines.append("")
    if args.fireants:
        md_lines.append("## FireANTs (3ᵉ bras ; une exécution par paire, comparée à chaque modèle)")
        md_lines.append("")
        md_lines.append(f"GreedyRegistration, préréglage `{FIREANTS_PRESET}`, itérations {FIREANTS_OVERRIDES.get('iterations', _FIREANTS_KWARGS[FIREANTS_PRESET]['iterations'])}, "
                        f"surcharges {FIREANTS_OVERRIDES or 'aucune'}, images {'normalisées (auto)' if FIREANTS_NORMALIZE else 'brutes'}, "
                        f"early stop {'désactivé (budget complet)' if FIREANTS_TOLERANCE else 'actif (réglage natif de FireANTs)'} ; temps = construction + optimize, "
                        f"synchronisé, hors affine / E-S / métriques. `dice_fixed` (déformation directe seule) est la mesure la plus "
                        f"fiable pour FireANTs : son inverse est imparfait.")
        md_lines.append("")
        md_lines.extend(_aggregate3(results, args.models, args.pairs))
        md_lines.append("")
        md_lines.extend(_fireants_pair_table(results, args.pairs, args.models))
        md_lines.append("")
    md_lines.append(f"Résultats bruts : `{json_path}`")

    md_path = os.path.join(args.out_dir, "comparison_summary.md")
    with open(md_path, "w") as f:
        f.write("\n".join(md_lines) + "\n")

    print("\n" + "\n".join(md_lines))
    print(f"\nJSON: {json_path}\nMarkdown: {md_path}")


if __name__ == "__main__":
    main()
