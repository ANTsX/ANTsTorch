"""Standalone supervised-arm routing and reporting in the comparison CLI."""
import importlib.util
import json
from pathlib import Path

import pytest


ROOT = Path(__file__).resolve().parents[2]


def load_script(name):
    spec = importlib.util.spec_from_file_location(name, ROOT / 'tools' / 'benchmarks' / f'{name}.py')
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


@pytest.mark.parametrize('model', ['label_syn', 'label_intensity_syn', 'label_navier_syn', 'label_intensity_navier_syn',
                                   'label_sobolev_syn', 'label_intensity_sobolev_syn'])
def test_label_models_route_only_to_antstorch_and_appear_in_summary(tmp_path, monkeypatch, model):
    comparison = load_script('compare_syntx_antstorch_mindboggle')
    monkeypatch.setattr(comparison, '_add_jacobian', lambda rec, pair: rec)
    monkeypatch.setattr(comparison, 'SCRATCH_BASE', str(tmp_path))
    monkeypatch.setattr(comparison, 'FAIR', True)
    monkeypatch.setattr(comparison, '_affine_source', lambda *args: 'syntx')
    record = dict(pair_idx=0, _library='antstorch', _regularizer=model, _status='SUCCESS',
                  dice_sym=.8, dice_fixed=.8, _deformable_seconds=1., jac_folding_pct=0.)

    def no_syntx(*args):
        pytest.fail('Label-guided models have no syntx counterpart')

    records = comparison._run_pair_model(model, 0, 'cpu', str(tmp_path),
        [('syntx', no_syntx), ('antstorch', lambda *args: dict(record))])
    assert len(records) == 1
    assert records[0]['_affine_source'] == 'syntx'
    summary = '\n'.join(comparison._aggregate(records, [model], False))
    assert f'{model} (supervised)' in summary
    assert '0.8000' in summary

    (tmp_path / 'comparison_results.json').write_text(json.dumps(records))
    plots = load_script('plot_mindboggle_results')
    assert f'{model} (supervised)' in plots.collect(str(tmp_path))


def test_label_cli_keeps_native_gradients_and_forwards_label_weight(tmp_path, monkeypatch):
    from antstorch.benchmark import evaluate
    comparison = load_script('compare_syntx_antstorch_mindboggle')
    monkeypatch.setattr(comparison, 'FAIR', True)
    monkeypatch.setattr(comparison, 'LABEL_WEIGHT', .25)
    captured = {}

    def evaluate_stub(**kwargs):
        captured.update(kwargs)
        return dict(runtime_seconds=2., affine_seconds=1.)

    monkeypatch.setattr(evaluate, 'evaluate_mindboggle_pair', evaluate_stub)
    result = comparison._run_antstorch('label_intensity_syn', 0, 'mps', str(tmp_path))
    assert result['_status'] == 'SUCCESS'
    assert captured['label_image_weighting'] == .25
    assert 'use_analytical_gradients' not in captured
    assert 'syntx_parity' not in captured
    assert captured['model'] == 'label_intensity_syn'


def test_label_only_cli_writes_both_supervised_results(mock_mindboggle_dataset, tmp_path, monkeypatch):
    import torch
    from antstorch.ants_transform_io import write_affine_transform
    from antstorch.benchmark import evaluate

    pairs_csv, data_dir = mock_mindboggle_dataset
    comparison = load_script('compare_syntx_antstorch_mindboggle')
    out = tmp_path / 'comparison'
    affines = out / 'antstorch_canonical_affines'
    affines.mkdir(parents=True)
    write_affine_transform(torch.eye(3), torch.zeros(3), 3, str(affines / 'pair_000_0GenericAffine.mat'))
    (affines / 'pair_000_affine_info.json').write_text(json.dumps({'source': 'syntx', 'runtime_seconds': 0.}))
    from antstorch.benchmark.data import load_mindboggle_pair
    fixed = load_mindboggle_pair(0, pairs_csv=pairs_csv, data_dir=data_dir, use_n4=False)['fixed']
    monkeypatch.setattr(comparison, '_JAC_LAST', (0, fixed))
    real_evaluate = evaluate.evaluate_mindboggle_pair

    def tiny_evaluate(**kwargs):
        kwargs.update(pairs_csv=pairs_csv, data_dir=data_dir, use_n4=False,
                      levels=(1,), reg_iterations=(1,))
        return real_evaluate(**kwargs)

    monkeypatch.setattr(evaluate, 'evaluate_mindboggle_pair', tiny_evaluate)
    monkeypatch.setattr(comparison.sys, 'argv', ['benchmark', '--pairs', '0', '--models',
        'label_syn', 'label_intensity_syn', '--skip-syntx', '--no-warmup', '--device', 'cpu',
        '--out-dir', str(out)])
    comparison.main()
    records = json.loads((out / 'comparison_results.json').read_text())
    assert len(records) == 2
    assert all(r['_status'] == 'SUCCESS' and r['supervision'] == 'evaluation_labels' for r in records)
    assert all(r['_affine_source'] == 'syntx' for r in records)
    assert all('_jac_error' not in r for r in records)
    summaries = list(out.glob('*.md'))
    assert summaries
    assert 'Supervised label-guided arms' in summaries[0].read_text()


def test_script_selects_checkout_before_dependency_can_import_installed_package(tmp_path):
    import os
    import subprocess
    import sys

    stale = tmp_path / 'installed' / 'antstorch'
    stale.mkdir(parents=True)
    (stale / '__init__.py').write_text("raise RuntimeError('stale installed ANTsTorch imported')\n")
    script = ROOT / 'tools' / 'benchmarks' / 'compare_syntx_antstorch_mindboggle.py'
    # Launch outside the checkout with a stale installation on PYTHONPATH.
    # A dependency may import antstorch before _run_antstorch is reached.
    code = (
        'import runpy; '
        f'runpy.run_path({str(script)!r}, run_name="benchmark_import_check"); '
        'import antstorch.benchmark.evaluate as e; '
        f'assert e.__file__ == {str(ROOT / "antstorch/benchmark/evaluate.py")!r}; '
        'assert "label_syn" in e._LABEL_MODELS'
    )
    environment = dict(os.environ, PYTHONPATH=str(stale.parent))
    result = subprocess.run([sys.executable, '-c', code], cwd=tmp_path,
                            env=environment, capture_output=True, text=True, timeout=60)
    assert result.returncode == 0, result.stdout + result.stderr


def test_syntx_arm_mapping_for_v644_models():
    """syntx >= 6.44 runs canonical navier for its 'sobolev'/'syn' model: navier / div_curl go through 'syn',
    and the sobolev arm pins its regularizer and the former canonical values."""
    comparison = load_script('compare_syntx_antstorch_mindboggle')
    assert comparison._SYNTX_MODEL_NAME['navier'] == comparison._SYNTX_MODEL_NAME['div_curl'] == 'syn'
    assert comparison.SYNTX_KWARGS['sobolev']['regularizer'] == 'sobolev'
    assert comparison.SYNTX_KWARGS['sobolev']['sobolev_alpha'] == 2.25
    assert comparison.SYNTX_KWARGS['div_curl']['regularizer'] == 'div_curl'
    assert 'regularizer' not in comparison.SYNTX_KWARGS['navier']
    assert comparison._ANTSTORCH_MODEL_NAME['navier'] == 'navier_syn'
    assert comparison._ANTSTORCH_MODEL_NAME['div_curl_regadam'] == 'div_curl_regadam'


def test_greedy_arms_do_not_force_adam_on_navier(tmp_path, monkeypatch):
    """optimizer='adam' with the navier default raises (componentwise Adam): 'greedy' passes no optimizer."""
    comparison = load_script('compare_syntx_antstorch_mindboggle')
    assert comparison.GREEDY_ARM_KWARGS['greedy'] == {}
    assert comparison.GREEDY_ARM_KWARGS['greedy_regadam'] == {'optimizer': 'regadam'}
    gauss = comparison.GREEDY_ARM_KWARGS['greedy_gaussian']
    assert gauss['regularizer'] == 'gaussian' and gauss['optimizer'] == 'adam'
    from antstorch.syn.core.optimizers import validate_regularizer_optimizer_pair
    for kw in comparison.GREEDY_ARM_KWARGS.values():
        validate_regularizer_optimizer_pair(kw.get('regularizer', 'navier'), kw.get('optimizer'))


def test_select_label_subset_bilateral_dkt31():
    """On a 62-label bilateral DKT31 map, select_label_subset picks matched L/R pairs."""
    import ants
    import numpy as np
    from antstorch.benchmark.evaluate import select_label_subset

    left_ids = [1002, 1003, *range(1005, 1032), 1034, 1035]
    right_ids = [i + 1000 for i in left_ids]
    all_ids = left_ids + right_ids
    assert len(all_ids) == 62

    arr = np.zeros((16, 16, 16), dtype=np.float32)
    for idx, lid in enumerate(all_ids):
        arr[idx % 16, (idx // 16) % 16, 1] = float(lid)
    img = ants.from_numpy(arr)

    fl_opt, ml_opt, sel, held = select_label_subset(img, img, max_labels=16)
    assert len(sel) == 16
    assert len(held) == 46
    assert set(sel).isdisjoint(held)
    assert sorted(sel + held) == sorted(all_ids)
    sel_left = [i for i in sel if i < 2000]
    sel_right = [i for i in sel if i >= 2000]
    assert len(sel_left) == len(sel_right) == 8
    assert [i + 1000 for i in sel_left] == sel_right
    # Filtered images contain only selected IDs + background 0; original untouched
    assert sorted(int(v) for v in np.unique(fl_opt.numpy()) if v > 0) == sel
    assert len(np.unique(img.numpy())) == 63

    # max_labels=0 keeps all 62 labels
    _, _, sel_all, held_all = select_label_subset(img, img, max_labels=0)
    assert len(sel_all) == 62 and held_all == []

    # Explicit subset overrides max_labels
    explicit = [1002, 2002, 1028, 2028]
    _, _, sel_exp, held_exp = select_label_subset(img, img, max_labels=16, label_ids=explicit)
    assert sel_exp == sorted(explicit)
    assert len(held_exp) == 58


def test_label_cli_forwards_max_labels_and_label_subset(tmp_path, monkeypatch):
    from antstorch.benchmark import evaluate
    comparison = load_script('compare_syntx_antstorch_mindboggle')
    monkeypatch.setattr(comparison, 'LABEL_MAX_COUNT', 20)
    monkeypatch.setattr(comparison, 'LABEL_SUBSET', [1002, 2002])
    captured = {}

    def evaluate_stub(**kwargs):
        captured.update(kwargs)
        return dict(runtime_seconds=2., affine_seconds=1.)

    monkeypatch.setattr(evaluate, 'evaluate_mindboggle_pair', evaluate_stub)
    result = comparison._run_antstorch('label_syn', 0, 'cpu', str(tmp_path))
    assert result['_status'] == 'SUCCESS'
    assert captured['label_max_count'] == 20
    assert captured['label_subset'] == [1002, 2002]


def test_label_only_cli_with_max_labels_reports_seen_and_unseen_dice(mock_mindboggle_dataset, tmp_path, monkeypatch):
    import torch
    from antstorch.ants_transform_io import write_affine_transform
    from antstorch.benchmark import evaluate

    pairs_csv, data_dir = mock_mindboggle_dataset
    comparison = load_script('compare_syntx_antstorch_mindboggle')
    out = tmp_path / 'comparison_partial'
    affines = out / 'antstorch_canonical_affines'
    affines.mkdir(parents=True)
    write_affine_transform(torch.eye(3), torch.zeros(3), 3, str(affines / 'pair_000_0GenericAffine.mat'))
    (affines / 'pair_000_affine_info.json').write_text(json.dumps({'source': 'syntx', 'runtime_seconds': 0.}))
    from antstorch.benchmark.data import load_mindboggle_pair
    fixed = load_mindboggle_pair(0, pairs_csv=pairs_csv, data_dir=data_dir, use_n4=False)['fixed']
    monkeypatch.setattr(comparison, '_JAC_LAST', (0, fixed))
    real_evaluate = evaluate.evaluate_mindboggle_pair

    def tiny_evaluate(**kwargs):
        kwargs.update(pairs_csv=pairs_csv, data_dir=data_dir, use_n4=False,
                      levels=(1,), reg_iterations=(1,))
        return real_evaluate(**kwargs)

    monkeypatch.setattr(evaluate, 'evaluate_mindboggle_pair', tiny_evaluate)
    monkeypatch.setattr(comparison.sys, 'argv', [
        'benchmark', '--pairs', '0', '--models', 'label_syn', '--max-labels', '2',
        '--skip-syntx', '--no-warmup', '--device', 'cpu', '--out-dir', str(out),
    ])
    comparison.main()
    records = json.loads((out / 'comparison_results.json').read_text())
    assert len(records) == 1
    rec = records[0]
    assert rec['_status'] == 'SUCCESS'
    assert rec['label_supervision_mode'] == 'partial'
    assert rec['num_labels_total'] == 3
    assert rec['num_labels_optimized'] == 2
    assert rec['num_labels_heldout'] == 1
    assert 0.0 <= rec['dice_sym_seen'] <= 1.0
    assert 0.0 <= rec['dice_sym_unseen'] <= 1.0
    summary = (out / 'comparison_summary.md').read_text()
    assert 'Dice seen (sym)' in summary
    assert 'Dice unseen / held-out (sym)' in summary
