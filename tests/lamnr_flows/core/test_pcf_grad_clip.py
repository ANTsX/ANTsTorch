"""--pcf-grad-clip-ratio: regularizer gradient computed apart and clipped against the likelihood gradient."""
import math
import os

import pytest
import torch
import torch.distributed as dist
import torch.multiprocessing as mp

from antstorch.lamnr_flows.core.train_lamnr_glow_base import GlowDDP, GlowStepWrapper
from antstorch.lamnr_flows.misc.pcf_terms import add_clipped_reg_grad, reg_grad_flat
from antstorch.lamnr_flows.scripts import train_lamnr_glow_2d as g2

from .test_glow_image_channels import cohort
from .test_pcf_ddp import ALPHA, _data, _glow
from .test_pcf_terms import _cli


def _terms(model, x):
    """(likelihood in bits/dim, alpha * PCF in bits/dim) for one batch, PCF on a 2-sample subset."""
    logp, _, pen, _ = model(x, pcf_dims=10 ** 6, pcf_samples=2)
    n = x[0].numel()
    return -logp.mean() / (n * math.log(2.0)), ALPHA * pen.mean() / (n * math.log(2.0))


def test_add_clipped_reg_grad_scaling_and_nonfinite():
    p = torch.nn.Parameter(torch.zeros(4))
    p.grad = torch.tensor([3.0, 0.0, 0.0, 4.0])                        # ||main|| = 5
    n_main, n_reg, scale = add_clipped_reg_grad([p], torch.tensor([0.0, 100.0, 0.0, 0.0]), 0.5)
    assert (n_main, n_reg) == (5.0, 100.0) and scale == pytest.approx(0.025)
    torch.testing.assert_close(p.grad, torch.tensor([3.0, 2.5, 0.0, 4.0]))
    p.grad = torch.tensor([3.0, 0.0, 0.0, 4.0])
    assert add_clipped_reg_grad([p], torch.tensor([1.0, 1.0, 0.0, 0.0]), 1.0)[2] == 1.0   # under the cap
    torch.testing.assert_close(p.grad, torch.tensor([4.0, 1.0, 0.0, 4.0]))
    p.grad = torch.tensor([3.0, 0.0, 0.0, 4.0])
    assert add_clipped_reg_grad([p], torch.tensor([float("nan"), 1.0, 0.0, 0.0]), 1.0)[2] == 0.0
    torch.testing.assert_close(p.grad, torch.tensor([3.0, 0.0, 0.0, 4.0]))   # dropped, not added


def test_unclipped_split_equals_joint_backward():
    """With a cap that is never reached, main backward + separate regularizer gradient
    gives the gradient of the joint loss."""
    x = _data()[0][:4]
    model = GlowStepWrapper(_glow(0))
    like, reg = _terms(model, x)
    (like + reg).backward()
    ref = [p.grad.clone() for p in model.model.parameters()]

    model = GlowStepWrapper(_glow(0))
    params = list(model.model.parameters())
    like, reg = _terms(model, x)
    flat = reg_grad_flat(reg, params)
    like.backward()
    assert add_clipped_reg_grad(params, flat, 1e9)[2] == 1.0
    for g, r in zip([p.grad for p in params], ref):
        torch.testing.assert_close(g, r, rtol=1e-4, atol=1e-6)


def _worker_clip(rank, world, init_file, out_dir):
    os.environ["OMP_NUM_THREADS"] = "1"
    dist.init_process_group("gloo", init_method=f"file://{init_file}", rank=rank, world_size=world)
    model = GlowDDP(GlowStepWrapper(_glow(0)))
    params = list(model.module.model.parameters())
    like, reg = _terms(model, _data()[0][4 * rank:4 * rank + 4])
    flat = reg_grad_flat(reg, params, ddp=True)     # averaged over ranks here
    like.backward()                                 # averaged over ranks by DDP
    add_clipped_reg_grad(params, flat, 1e9)
    torch.save([p.grad.detach().clone() for p in params], os.path.join(out_dir, f"clip_{rank}.pt"))
    dist.destroy_process_group()


def test_ddp_split_gradient_matches_joint_single_process(tmp_path):
    mp.spawn(_worker_clip, args=(2, str(tmp_path / "init"), str(tmp_path)), nprocs=2, join=True)
    ranks = [torch.load(tmp_path / f"clip_{r}.pt") for r in range(2)]
    model = GlowStepWrapper(_glow(0))
    total = 0
    for r in range(2):
        like, reg = _terms(model, _data()[0][4 * r:4 * r + 4])
        total = total + 0.5 * (like + reg)
    total.backward()
    for g0, g1, gr in zip(ranks[0], ranks[1], [p.grad for p in model.model.parameters()]):
        torch.testing.assert_close(g0, g1, rtol=1e-5, atol=1e-6)    # ranks synchronized
        torch.testing.assert_close(g0, gr, rtol=1e-4, atol=1e-5)    # equal to the joint gradient


def _train(tmp_path, name, extra):
    import pandas as pd
    views, _, _, _ = cohort(tmp_path)
    cli = _cli(tmp_path, [views[0], views[1]], 2, 2,
               ['--pcf-alpha', '0.1', '--pcf-dims', '2', '--pcf-every', '2', '--pcf-samples', '1',
                '--max-iter', '4', '--eval-interval', '4', '--grad-norm-every', '2'] + extra)
    cli[cli.index('--out-dir') + 1] = str(tmp_path / name)
    args = g2._build_args(cli)
    trainer = g2.LAMNrGlow2DTrainer()
    trainer.setup(args)
    trainer.train_loader.dataset.do_data_augmentation = False
    trainer.train()
    assert all(torch.isfinite(p).all() for m in trainer.models for p in m.parameters())
    return pd.read_csv(tmp_path / name / "metrics.csv").set_index("iter")


def test_cpu_training_with_grad_clip_ratio(tmp_path):
    from antstorch.lamnr_flows.core.train_lamnr_glow_base import METRIC_COLUMNS
    df = _train(tmp_path, "clip", ['--pcf-grad-clip-ratio', '0.5'])
    assert list(df.reset_index().columns) == METRIC_COLUMNS and "reg_scale" in METRIC_COLUMNS
    assert df.loc[[1, 3], "reg_scale"].isna().all()                  # no PCF on odd iterations
    s = df.loc[[2, 4], "reg_scale"]
    assert s.notna().all() and ((s > 0) & (s <= 1)).all()
    clipped = df.loc[[2, 4]]
    capped = clipped["grad_norm_reg"] > 0.5 * clipped["grad_norm_main"] * (1 + 1e-6)
    assert (s[capped] < 1).all()                                       # cap applied when exceeded


def test_grad_clip_ratio_off_by_default(tmp_path):
    df = _train(tmp_path, "noclip", [])
    assert df["reg_scale"].isna().all()
    run_config = (tmp_path / "noclip" / "run_config.txt").read_text()
    assert "pcf_grad_clip_ratio" in run_config and "0.0" in run_config.split("pcf_grad_clip_ratio")[1].splitlines()[0]
