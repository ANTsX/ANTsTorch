import pytest
import torch

from antstorch.lamnr_flows.architectures import RiemannianIPCFTabular, SmoothTabularAE


def test_riemannian_ipcf_tabular_with_ae_roundtrip(tmp_path):
    torch.manual_seed(0)
    ae = SmoothTabularAE(in_dim=12, latent_dim=4, hidden_dims=(16, 8), output_activation=None)
    x = torch.randn(10, 12)
    rec, u = ae(x)
    assert rec.shape == x.shape
    assert u.shape == (10, 4)

    model = RiemannianIPCFTabular(ae=ae, num_flow_layers=2, flow_hidden=16, flow_bins=4, seed=0)
    M = model.compute_pullback_metrics(u, batch_size=5)
    assert M.shape == (10, 4, 4)
    assert torch.isfinite(M).all()

    diag = model.fit_stage2(
        u[:6], M[:6], u[6:], M[6:],
        alpha=1.0, epochs=2, batch_size=6, warmup_epochs=1, flow_device="cpu", verbose=False,
    )
    assert "log_pM_per_dim" in diag and "I_P_per_dim" in diag and "fig6a_diag" in diag

    z, ld = model.encode_latent(x[:3])
    assert z.shape == (3, 4) and ld.shape == (3,)
    rec2 = model.decode_latent(z)
    assert rec2.shape == (3, 12)

    ckpt = tmp_path / "ipcf_tab_ae.pt"
    model.save_checkpoint(ckpt)
    loaded = RiemannianIPCFTabular.load_checkpoint(ckpt)
    z2, _ = loaded.encode_latent(x[:3])
    assert torch.allclose(z, z2, atol=1e-5)


def test_riemannian_ipcf_tabular_bijective_no_ae(tmp_path):
    torch.manual_seed(1)
    x = torch.randn(10, 6)
    model = RiemannianIPCFTabular(
        ae=None, latent_dim=6, num_flow_layers=2, flow_hidden=16, flow_bins=4, seed=1
    )
    M = model.compute_pullback_metrics(x)
    assert torch.allclose(M, torch.eye(6, dtype=torch.float64).unsqueeze(0).expand(10, 6, 6))

    diag = model.fit_stage2(
        x[:6], None, x[6:], None,
        alpha=1.0, epochs=2, batch_size=6, warmup_epochs=1, flow_device="cpu", verbose=False,
    )
    assert "log_pM_per_dim" in diag

    z, _ = model.encode_latent(x[:4])
    x_rec = model.decode_latent(z)
    assert torch.allclose(x_rec, x[:4], atol=1e-4)

    ckpt = tmp_path / "ipcf_tab_direct.pt"
    model.save_checkpoint(ckpt)
    loaded = RiemannianIPCFTabular.load_checkpoint(ckpt)
    z2, _ = loaded.encode_latent(x[:4])
    assert torch.allclose(z, z2, atol=1e-5)
