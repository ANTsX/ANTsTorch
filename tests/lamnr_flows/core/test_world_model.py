import pytest
import torch

from antstorch.lamnr_flows import InvertibleRiemannianWorldModel
from antstorch.lamnr_flows.architectures import (
    RiemannianIPCF2D,
    RiemannianIPCF3D,
    RiemannianIPCFTabular,
    SmoothConvAE2D,
    SmoothConvAE3D,
    SmoothTabularAE,
)


def _make_multiview_gait_like_views():
    ae2d = SmoothConvAE2D(in_channels=2, latent_dim=4, base_ch=8, bottleneck_ch=4, spatial_dims=(16, 16))
    v_seg = RiemannianIPCF2D(ae2d, num_flow_layers=2, flow_hidden=16, flow_bins=4, seed=0)
    ae_tab = SmoothTabularAE(in_dim=10, latent_dim=4, hidden_dims=(16,))
    v_pose = RiemannianIPCFTabular(ae=ae_tab, num_flow_layers=2, flow_hidden=16, flow_bins=4, seed=1)
    return {"seg": v_seg, "pose": v_pose}


@pytest.mark.parametrize("dynamics_mode", ["joint", "per_view"])
def test_multiview_world_model_transition_rollout_surprise_biomarkers_and_ckpt(tmp_path, dynamics_mode):
    torch.manual_seed(0)
    views = _make_multiview_gait_like_views()
    wm = InvertibleRiemannianWorldModel(
        views=views,
        dynamics_mode=dynamics_mode,
        action_dim=2,
        use_dt=True,
        context_dim=16,
        history_encoder="last",
        num_flow_layers=2,
        flow_hidden=16,
        num_bins=4,
        shared_dim=8,
        align_hidden=16,
        align_method="vicreg",
        freeze_views=True,
        use_ema_target=True,
    )
    assert all(not p.requires_grad for p in wm.views.parameters())

    B = 6
    x0 = {"seg": torch.rand(B, 2, 16, 16), "pose": torch.randn(B, 10)}
    x1 = {"seg": torch.rand(B, 2, 16, 16), "pose": torch.randn(B, 10)}
    dt = torch.rand(B) + 0.1
    act = torch.randn(B, 2)

    enc0 = wm.encode_views(x0)
    enc1 = wm.encode_views(x1)
    z0 = {k: enc0[k][0] for k in enc0}
    z1 = {k: enc1[k][0] for k in enc1}

    # Transition loss with alignment & missing-view masks
    masks = {
        "seg": torch.tensor([True, True, True, True, True, False]),
        "pose": torch.tensor([True, True, True, True, False, True]),
    }
    opt = torch.optim.Adam([p for p in wm.parameters() if p.requires_grad], lr=1e-3)
    opt.zero_grad()
    loss_out = wm.compute_transition_loss(
        z0, z1, dt=dt, action=act,
        nll_weight=1.0, jepa_weight=1.0, align_weight=0.1, align_on="both",
        view_masks=masks,
    )
    assert torch.isfinite(loss_out["loss"])
    assert torch.isfinite(loss_out["nll"])
    assert torch.isfinite(loss_out["jepa"])
    assert torch.isfinite(loss_out["align"])
    loss_out["loss"].backward()
    opt.step()

    # Unfreeze + EMA update smoke test
    wm.set_views_trainable(True)
    assert all(p.requires_grad for p in wm.views.parameters())
    wm.update_ema_targets(decay=0.9)
    wm.set_views_trainable(False)

    # Perturb transition base mean so rollouts move unlocked coordinates
    with torch.no_grad():
        if dynamics_mode == "joint":
            wm.transition_flow.base.context_encoder.bias[: wm.total_latent_dim].fill_(0.2)
        else:
            for tf in wm.transition_flows.values():
                tf.base.context_encoder.bias[: tf.latent_dim].fill_(0.2)
    wm.eval()

    # Individualized counterfactual rollout with trait locking & anatomical decoding
    trait_dims = {"seg": [0, 2], "pose": [1]}
    ro = wm.counterfactual_rollout(
        steps=4,
        x_init_views=x0,
        dt=0.5,
        actions=act,
        mode="deterministic",
        trait_dims=trait_dims,
        decode=True,
        return_log_probs=True,
    )
    assert ro["z_traj"]["seg"].shape == (B, 4, 4)
    assert ro["z_traj"]["pose"].shape == (B, 4, 4)
    assert ro["x_traj"]["seg"].shape == (B, 4, 2, 16, 16)
    assert ro["x_traj"]["pose"].shape == (B, 4, 10)
    assert torch.all((ro["x_traj"]["seg"] >= 0.0) & (ro["x_traj"]["seg"] <= 1.0))

    # Locked trait contours stay identical to baseline; unlocked contours evolve
    assert torch.allclose(ro["z_traj"]["seg"][:, :, 0], z0["seg"][:, 0:1].expand(B, 4), atol=1e-5)
    assert torch.allclose(ro["z_traj"]["seg"][:, :, 2], z0["seg"][:, 2:3].expand(B, 4), atol=1e-5)
    assert torch.allclose(ro["z_traj"]["pose"][:, :, 1], z0["pose"][:, 1:2].expand(B, 4), atol=1e-5)
    assert not torch.allclose(ro["z_traj"]["seg"][:, -1, 1], z0["seg"][:, 1])

    # Exact predictive normative surprise (with pullback metric computation)
    surp = wm.predictive_surprise(
        x_hist_views={k: v[:2] for k, v in x0.items()},
        x_next_views={k: v[:2] for k, v in x1.items()},
        dt=dt[:2],
        action=act[:2],
        compute_pullback=True,
        pullback_batch_size=2,
        per_dim=True,
    )
    assert surp["predictive_surprise"].shape == (2,)
    assert surp["static_surprise"].shape == (2,)
    assert surp["information_gain"].shape == (2,)
    assert torch.isfinite(surp["predictive_surprise"]).all()

    # Riemannian trajectory biomarkers (stretch-weighted + exact pullback JVP)
    traj_full = {
        k: torch.cat([z0[k][:2].unsqueeze(1), ro["z_traj"][k][:2]], dim=1)
        for k in ("seg", "pose")
    }
    stretches = {"seg": torch.tensor([3.0, 2.0, 1.5, 1.0]), "pose": torch.tensor([2.0, 1.5, 1.0, 0.5])}
    bio = wm.trajectory_biomarkers(
        traj_full,
        stretches_views=stretches,
        compute_pullback=True,
        num_substeps=2,
    )
    for k in ("seg", "pose"):
        assert bio[k]["stretch_path_length"].shape == (2,)
        assert bio[k]["stretch_per_dim"].shape == (2, 4)
        assert bio[k]["pullback_path_length"].shape == (2,)
        assert torch.all(bio[k]["pullback_path_length"] >= 0.0)
        assert torch.all((bio[k]["pullback_straightness"] >= 0.0) & (bio[k]["pullback_straightness"] <= 1.0 + 1e-5))

    # Full checkpoint round-trip
    ckpt = tmp_path / f"wm_{dynamics_mode}.pt"
    wm.save_checkpoint(ckpt, extra={"tag": dynamics_mode})
    loaded = InvertibleRiemannianWorldModel.load_checkpoint(ckpt).eval()
    ro2 = loaded.counterfactual_rollout(
        steps=4,
        z_init_views=z0,
        dt=0.5,
        actions=act,
        mode="deterministic",
        trait_dims=trait_dims,
        decode=False,
    )
    for k in ("seg", "pose"):
        assert torch.allclose(ro["z_traj"][k], ro2["z_traj"][k], atol=1e-5)


def test_world_model_sequence_training_and_3d_longitudinal_view(tmp_path):
    torch.manual_seed(2)
    # 1. Parallel teacher-forced sequence training with causal TCN (gait-like)
    views = _make_multiview_gait_like_views()
    wm_seq = InvertibleRiemannianWorldModel(
        views=views,
        dynamics_mode="joint",
        action_dim=1,
        use_dt=True,
        context_dim=16,
        history_encoder="tcn",
        tcn_dilations=(1, 2),
        num_flow_layers=2,
        flow_hidden=16,
        num_bins=4,
        shared_dim=8,
        align_method="vicreg",
    )
    B, T = 4, 6
    z_seq = {"seg": torch.randn(B, T, 4), "pose": torch.randn(B, T, 4)}
    dt_seq = torch.full((B, T - 1), 0.1)
    act_seq = torch.randn(B, T - 1, 1)
    seq_mask = torch.ones(B, T - 1)
    seq_mask[0, -1] = 0.0

    out = wm_seq.compute_sequence_loss(
        z_seq, dt_seq=dt_seq, action_seq=act_seq, seq_mask=seq_mask, burn_in=1, align_weight=0.05
    )
    assert torch.isfinite(out["loss"])
    out["loss"].backward()

    # 2. 3D MRI + tabular IDP longitudinal brain world model
    ae3d = SmoothConvAE3D(
        in_channels=1, latent_dim=4, base_ch=8, bottleneck_ch=4, spatial_dims=(16, 16, 16), conv_mode="2p1d"
    )
    v_mri = RiemannianIPCF3D(ae3d, num_flow_layers=2, flow_hidden=16, flow_bins=4, seed=3)
    v_idp = RiemannianIPCFTabular(ae=None, latent_dim=4, num_flow_layers=2, flow_hidden=16, flow_bins=4, seed=4)
    wm_brain = InvertibleRiemannianWorldModel(
        views={"mri": v_mri, "idp": v_idp},
        dynamics_mode="joint",
        action_dim=2,  # e.g. baseline age, sex
        use_dt=True,   # elapsed years
        context_dim=16,
        num_flow_layers=2,
        flow_hidden=16,
        num_bins=4,
        shared_dim=6,
    ).eval()

    x_init = {"mri": torch.rand(2, 1, 16, 16, 16), "idp": torch.randn(2, 4)}
    ro = wm_brain.counterfactual_rollout(
        steps=2, x_init_views=x_init, dt=2.0, actions=torch.randn(2, 2), decode=True
    )
    assert ro["x_traj"]["mri"].shape == (2, 2, 1, 16, 16, 16)
    assert ro["x_traj"]["idp"].shape == (2, 2, 4)

    ckpt = tmp_path / "wm_brain_3d.pt"
    wm_brain.save_checkpoint(ckpt)
    loaded = InvertibleRiemannianWorldModel.load_checkpoint(ckpt).eval()
    assert loaded.view_names == ["mri", "idp"]
