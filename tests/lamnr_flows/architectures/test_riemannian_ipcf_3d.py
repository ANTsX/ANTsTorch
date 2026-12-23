import importlib.util
import tempfile
from pathlib import Path
import unittest

import torch
from torch.testing import assert_close

from antstorch.lamnr_flows.architectures import RiemannianIPCF3D, SmoothConvAE3D

_HAS_RIEMANNIAN_PCF = importlib.util.find_spec("antsnormflows.utils.riemannian_pcf") is not None


class TestRiemannianIPCF3D(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(0)

    def test_smooth_conv_ae_both_modes(self):
        for mode in ("2p1d", "3d"):
            with self.subTest(conv_mode=mode):
                ae = SmoothConvAE3D(
                    in_channels=2, latent_dim=4, base_ch=8, bottleneck_ch=4,
                    spatial_dims=(16, 16, 16), conv_mode=mode,
                ).eval()
                x = torch.rand(3, 2, 16, 16, 16)
                rec, u = ae(x)
                assert rec.shape == x.shape
                assert u.shape == (3, 4)
                assert (rec >= 0.0).all() and (rec <= 1.0).all()

    @unittest.skipUnless(_HAS_RIEMANNIAN_PCF, "requires antsnormflows.utils.riemannian_pcf")
    def test_both_conv_modes_shapes_and_pullback(self):
        for mode in ("2p1d", "3d"):
            with self.subTest(conv_mode=mode):
                ae = SmoothConvAE3D(
                    in_channels=2, latent_dim=4, base_ch=8, bottleneck_ch=4,
                    spatial_dims=(16, 16, 16), conv_mode=mode,
                ).eval()
                x = torch.rand(3, 2, 16, 16, 16)
                _, u = ae(x)
                ipcf = RiemannianIPCF3D(ae, num_flow_layers=2, flow_hidden=12, flow_bins=4)
                M = ipcf.compute_pullback_metrics(u, batch_size=2)
                assert M.shape == (3, 4, 4)
                A_rot, A_inv_rot, ldM, cond = ipcf.rotate_metrics(M)
                assert torch.isfinite(A_rot).all() and torch.isfinite(A_inv_rot).all()
                assert torch.isfinite(ldM).all() and (cond >= 1.0).all()

    @unittest.skipUnless(_HAS_RIEMANNIAN_PCF, "requires antsnormflows.utils.riemannian_pcf")
    def test_stage2_fit_and_checkpoint_roundtrip(self):
        ae = SmoothConvAE3D(
            in_channels=2, latent_dim=4, base_ch=8, bottleneck_ch=4,
            spatial_dims=(16, 16, 16), conv_mode="2p1d",
        ).eval()
        Q, _ = torch.linalg.qr(torch.randn(4, 4))
        ipcf = RiemannianIPCF3D(ae, num_flow_layers=2, flow_hidden=12, flow_bins=4, rotation=Q)
        x_tr = torch.rand(12, 2, 16, 16, 16)
        x_va = torch.rand(6, 2, 16, 16, 16)
        with torch.no_grad():
            u_tr = ipcf.encode_bottleneck(x_tr)
            u_va = ipcf.encode_bottleneck(x_va)
        M_tr = ipcf.compute_pullback_metrics(u_tr, batch_size=4)
        M_va = ipcf.compute_pullback_metrics(u_va, batch_size=4)

        diag = ipcf.fit_stage2(
            u_tr, M_tr, u_va, M_va, alpha=2.0, epochs=6, batch_size=6,
            lr=1e-3, warmup_epochs=2, verbose=False,
        )
        assert diag["I_P"] >= -1e-5
        assert 0.0 <= diag["fig6a_diag"] <= 1.0

        z, ld = ipcf.encode_latent(x_va[:2])
        rec = ipcf.decode_latent(z)
        assert z.shape == (2, 4) and ld.shape == (2,) and rec.shape == (2, 2, 16, 16, 16)

        with tempfile.TemporaryDirectory() as td:
            ck = Path(td) / "ipcf.pt"
            ipcf.save_checkpoint(ck, extra={"tag": "unit"})
            loaded = RiemannianIPCF3D.load_checkpoint(ck)
            z2, _ = loaded.encode_latent(x_va[:2])
            assert_close(z2, z, rtol=1e-5, atol=1e-5)

    @unittest.skipUnless(_HAS_RIEMANNIAN_PCF, "requires antsnormflows.utils.riemannian_pcf")
    def test_num_levels_4_and_grad_checkpoint_roundtrip(self):
        ae = SmoothConvAE3D(
            in_channels=1, latent_dim=4, base_ch=8, bottleneck_ch=4,
            spatial_dims=(32, 32, 32), conv_mode="3d", num_levels=4,
            grad_checkpoint=True, full_res_refine=True,
        )
        x = torch.rand(2, 1, 32, 32, 32)
        rec, u = ae(x)
        assert rec.shape == x.shape and u.shape == (2, 4)
        ((rec - x) ** 2).mean().backward()
        ae.eval()
        ipcf = RiemannianIPCF3D(ae, num_flow_layers=2, flow_hidden=12, flow_bins=4)
        M = ipcf.compute_pullback_metrics(u.detach(), batch_size=2)
        assert M.shape == (2, 4, 4)
        with tempfile.TemporaryDirectory() as td:
            ck = Path(td) / "ipcf_l4.pt"
            ipcf.save_checkpoint(ck)
            loaded = RiemannianIPCF3D.load_checkpoint(ck)
            assert loaded.ae.num_levels == 4
            assert loaded.ae.full_res_refine is True
            z1, _ = ipcf.encode_latent(x)
            z2, _ = loaded.encode_latent(x)
            assert_close(z2, z1, rtol=1e-5, atol=1e-5)


if __name__ == "__main__":
    unittest.main()
