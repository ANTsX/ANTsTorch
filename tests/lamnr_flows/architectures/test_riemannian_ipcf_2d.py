import pytest
import torch

from antstorch.lamnr_flows.architectures import RiemannianIPCF2D, SmoothConvAE2D


def test_smooth_conv_ae_2d_and_ipcf_roundtrip(tmp_path):
    torch.manual_seed(0)
    ae = SmoothConvAE2D(in_channels=6, latent_dim=4, base_ch=8, bottleneck_ch=4, spatial_dims=(32, 32))
    x = torch.rand(6, 6, 32, 32)
    rec, u = ae(x)
    assert rec.shape == x.shape
    assert u.shape == (6, 4)
    assert torch.all((rec >= 0.0) & (rec <= 1.0))

    model = RiemannianIPCF2D(ae, num_flow_layers=2, flow_hidden=16, flow_bins=4, seed=0)
    M = model.compute_pullback_metrics(u, batch_size=3)
    assert M.shape == (6, 4, 4)
    assert torch.isfinite(M).all()

    diag = model.fit_stage2(
        u[:4], M[:4], u[4:], M[4:],
        alpha=1.0, epochs=2, batch_size=4, warmup_epochs=1, flow_device="cpu", verbose=False,
    )
    assert "log_pM_per_dim" in diag and "I_P_per_dim" in diag and "fig6a_diag" in diag

    z, _ = model.encode_latent(x[:2])
    rec2 = model.decode_latent(z)
    assert rec2.shape == (2, 6, 32, 32)

    ckpt = tmp_path / "ipcf2d.pt"
    model.save_checkpoint(ckpt)
    loaded = RiemannianIPCF2D.load_checkpoint(ckpt)
    z2, _ = loaded.encode_latent(x[:2])
    assert torch.allclose(z, z2, atol=1e-5)
