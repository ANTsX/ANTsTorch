"""Two-stage 2D Riemannian Injective Principal Component Flow (iPCF) architecture.

Pairs a smooth, per-sample 2D convolutional autoencoder (``SmoothConvAE2D``)
with an exact bijective spline flow on the learned manifold equipped with the
exact 2D image-space pullback metric M(u) = J_f(u)^T J_f(u) from
``antsnormflows.utils.riemannian_pcf``.
"""
from pathlib import Path
from typing import Dict, Optional, Sequence, Tuple

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F


def _require_riemannian_pcf():
    try:
        from antsnormflows.utils import riemannian_pcf as rpcf
    except ImportError as exc:
        raise ImportError(
            "RiemannianIPCF2D requires antsnormflows with "
            "utils.riemannian_pcf; update the installed antsnormflows."
        ) from exc
    return rpcf


class _SmoothResBlock2D(nn.Module):
    def __init__(self, ch: int, groups: int = 8):
        super().__init__()
        g = min(groups, ch)
        self.net = nn.Sequential(
            nn.GroupNorm(g, ch),
            nn.SiLU(),
            nn.Conv2d(ch, ch, kernel_size=3, stride=1, padding=1),
            nn.GroupNorm(g, ch),
            nn.SiLU(),
            nn.Conv2d(ch, ch, kernel_size=3, stride=1, padding=1),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return x + self.net(x)


class SmoothConvAE2D(nn.Module):
    """Per-sample smooth (GroupNorm + SiLU, Sigmoid output) 2D convolutional autoencoder.

    Designed for exact Riemannian pullback geometry M(u) = J_f(u)^T J_f(u):
      * No BatchNorm (samples are strictly independent);
      * Smooth C^infty activations (SiLU, bilinear upsampling, Sigmoid head);
      * No skip connections across the d-dimensional bottleneck.
    """

    def __init__(
        self,
        in_channels: int = 6,
        latent_dim: int = 16,
        base_ch: int = 32,
        bottleneck_ch: int = 16,
        spatial_dims: Sequence[int] = (64, 64),
    ):
        super().__init__()
        H, W = tuple(int(s) for s in spatial_dims)
        if any(s % 8 != 0 for s in (H, W)):
            raise ValueError(f"spatial_dims must be divisible by 8, got {(H, W)}.")
        self.in_channels = int(in_channels)
        self.latent_dim = int(latent_dim)
        self.base_ch = int(base_ch)
        self.bottleneck_ch = int(bottleneck_ch)
        self.spatial_dims = (H, W)
        self.grid_shape = (bottleneck_ch, H // 8, W // 8)
        flat_dim = int(np.prod(self.grid_shape))

        c1, c2, c3 = base_ch, base_ch * 2, base_ch * 4
        self.enc_conv = nn.Sequential(
            nn.Conv2d(in_channels, c1, kernel_size=4, stride=2, padding=1),
            _SmoothResBlock2D(c1),
            nn.Conv2d(c1, c2, kernel_size=4, stride=2, padding=1),
            _SmoothResBlock2D(c2),
            nn.Conv2d(c2, c3, kernel_size=4, stride=2, padding=1),
            _SmoothResBlock2D(c3),
            nn.GroupNorm(min(8, c3), c3),
            nn.SiLU(),
            nn.Conv2d(c3, bottleneck_ch, kernel_size=1),
        )
        self.enc_fc = nn.Linear(flat_dim, latent_dim)

        self.dec_fc = nn.Linear(latent_dim, flat_dim)
        self.dec_in = nn.Sequential(
            nn.Conv2d(bottleneck_ch, c3, kernel_size=1),
            _SmoothResBlock2D(c3),
        )
        self.up1 = nn.Sequential(
            nn.Conv2d(c3, c2, kernel_size=3, stride=1, padding=1),
            _SmoothResBlock2D(c2),
        )
        self.up2 = nn.Sequential(
            nn.Conv2d(c2, c1, kernel_size=3, stride=1, padding=1),
            _SmoothResBlock2D(c1),
        )
        mid_out = max(16, c1 // 2)
        self.dec_out = nn.Sequential(
            nn.GroupNorm(min(8, c1), c1),
            nn.SiLU(),
            nn.Conv2d(c1, mid_out, kernel_size=3, stride=1, padding=1),
            nn.GroupNorm(min(8, mid_out), mid_out),
            nn.SiLU(),
            nn.Conv2d(mid_out, in_channels, kernel_size=1),
        )

    def encode(self, x: torch.Tensor) -> torch.Tensor:
        return self.enc_fc(self.enc_conv(x).flatten(1))

    def decode(self, u: torch.Tensor) -> torch.Tensor:
        h = self.dec_fc(u).view(-1, *self.grid_shape)
        h = self.dec_in(h)
        h = self.up1(F.interpolate(h, scale_factor=2, mode="bilinear", align_corners=False))
        h = self.up2(F.interpolate(h, scale_factor=2, mode="bilinear", align_corners=False))
        h = F.interpolate(h, scale_factor=2, mode="bilinear", align_corners=False)
        return torch.sigmoid(self.dec_out(h))

    def forward(self, x: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        u = self.encode(x)
        return self.decode(u), u

    def config_dict(self) -> Dict[str, object]:
        return {
            "in_channels": self.in_channels,
            "latent_dim": self.latent_dim,
            "base_ch": self.base_ch,
            "bottleneck_ch": self.bottleneck_ch,
            "spatial_dims": list(self.spatial_dims),
        }


class RiemannianIPCF2D(nn.Module):
    """Composed 2D Riemannian iPCF: smooth 2D AE + exact bijective spline flow on R^d."""

    def __init__(
        self,
        ae: SmoothConvAE2D,
        num_flow_layers: int = 8,
        flow_hidden: int = 48,
        flow_bins: int = 8,
        tail_bound: float = 6.0,
        rotation: Optional[torch.Tensor] = None,
        seed: int = 42,
    ):
        super().__init__()
        rpcf = _require_riemannian_pcf()
        d = ae.latent_dim
        self.ae = ae
        self.flow = rpcf.BijectiveSplineFlow(
            dim=d, num_layers=num_flow_layers, hidden=flow_hidden,
            num_bins=flow_bins, tail_bound=tail_bound, seed=seed,
        )
        self.flow_cfg = dict(
            num_flow_layers=num_flow_layers, flow_hidden=flow_hidden,
            flow_bins=flow_bins, tail_bound=tail_bound, seed=seed,
        )
        R = torch.eye(d, dtype=torch.float32) if rotation is None else torch.as_tensor(rotation, dtype=torch.float32)
        self.register_buffer("R", R)

    def encode_bottleneck(self, x: torch.Tensor) -> torch.Tensor:
        return self.ae.encode(x)

    def encode_latent(self, x: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        u_rot = self.ae.encode(x) @ self.R.T
        return self.flow.inverse_and_log_det(u_rot)

    def decode_latent(self, z: torch.Tensor) -> torch.Tensor:
        u_rot, _ = self.flow.forward_and_log_det(z)
        u = u_rot @ self.R
        return self.ae.decode(u)

    def compute_pullback_metrics(self, u: torch.Tensor, batch_size: int = 64) -> torch.Tensor:
        """Compute exact 2D image-space pullback metrics M_i = J_{ae.decode}(u_i)^T J_{ae.decode}(u_i)."""
        rpcf = _require_riemannian_pcf()
        return rpcf.pullback_metric(self.ae.decode, u, batch_size=batch_size)

    def rotate_metrics(self, M: torch.Tensor, eps_rel: float = 1e-6):
        """Factorize M and apply the model's orthogonal buffer R so u_rot = u @ R^T."""
        rpcf = _require_riemannian_pcf()
        A, A_inv, logdet_M, cond = rpcf.factorize_pullback_metric(M, eps_rel=eps_rel, dtype=torch.float32)
        R = self.R.detach().cpu()
        A_rot = torch.einsum("nij,kj->nik", A, R)
        A_inv_rot = torch.einsum("ij,njk->nik", R, A_inv)
        return A_rot, A_inv_rot, logdet_M, cond

    def fit_stage2(
        self,
        u_train: torch.Tensor,
        M_train: torch.Tensor,
        u_val: torch.Tensor,
        M_val: torch.Tensor,
        alpha: float = 5.0,
        epochs: int = 80,
        batch_size: int = 256,
        eval_batch_size: int = 256,
        lr: float = 2e-3,
        weight_decay: float = 1e-2,
        warmup_epochs: int = 15,
        flow_device: str = "cpu",
        verbose: bool = True,
    ) -> Dict[str, object]:
        """Train Stage 2 spline flow on frozen AE codes with exact 2D Riemannian PCF penalty."""
        rpcf = _require_riemannian_pcf()
        d = self.ae.latent_dim
        fdev = torch.device(flow_device)
        self.flow.to(fdev)
        R = self.R.detach().cpu()
        Utr = (u_train.detach().cpu().float() @ R.T).to(fdev)
        Uva = (u_val.detach().cpu().float() @ R.T).to(fdev)
        Atr, Atr_inv, ldM_tr, _ = self.rotate_metrics(M_train)
        Ava, Ava_inv, ldM_va, _ = self.rotate_metrics(M_val)
        Atr_inv, ldM_tr = Atr_inv.to(fdev), ldM_tr.to(fdev)
        Ava, Ava_inv, ldM_va = Ava.to(fdev), Ava_inv.to(fdev), ldM_va.to(fdev)

        self.flow.init_actnorm(Utr[:min(len(Utr), 4096)])
        opt = torch.optim.AdamW(self.flow.parameters(), lr=lr, weight_decay=weight_decay)
        sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs, eta_min=1e-4)

        best_score = float("inf")
        best_sd = None
        best_ep = 0
        warmup = warmup_epochs if alpha > 0 else 0
        n = len(Utr)

        for ep in range(1, epochs + 1):
            self.flow.train()
            perm = torch.randperm(n, device=fdev)
            w_a = alpha * min(1.0, ep / float(warmup)) if alpha > 0 else 0.0
            for i0 in range(0, n, batch_size):
                ix = perm[i0:i0 + batch_size]
                opt.zero_grad()
                if w_a > 0.0:
                    lp, ni = rpcf.riemannian_pcf_penalty(self.flow, Utr[ix], Atr_inv[ix], ldM_tr[ix])
                    loss = (-lp.mean() + w_a * ni.mean()) / d
                else:
                    lp = self.flow.log_prob(Utr[ix]) - 0.5 * ldM_tr[ix]
                    loss = -lp.mean() / d
                loss.backward()
                torch.nn.utils.clip_grad_norm_(self.flow.parameters(), 5.0)
                opt.step()
            sched.step()

            if (alpha == 0.0) or (ep % 5 == 0) or (ep == epochs):
                self.flow.eval()
                lp_sum, ni_sum, nv = 0.0, 0.0, len(Uva)
                with torch.no_grad():
                    for j0 in range(0, nv, eval_batch_size):
                        j1 = min(j0 + eval_batch_size, nv)
                        lp_b, ni_b = rpcf.riemannian_pcf_penalty(
                            self.flow, Uva[j0:j1], Ava_inv[j0:j1], ldM_va[j0:j1]
                        )
                        lp_sum += float(lp_b.sum().item())
                        ni_sum += float(ni_b.sum().item())
                vnll = -lp_sum / (nv * d)
                vni = ni_sum / (nv * d)
                sc = vnll + alpha * vni
                if ep >= warmup and sc < best_score:
                    best_score = sc
                    best_ep = ep
                    best_sd = {k: v.detach().cpu().clone() for k, v in self.flow.state_dict().items()}
                if verbose and (ep % 20 == 0 or ep == epochs):
                    print(f"  [iPCF-2D d={d} a={alpha:g}] ep={ep:3d}/{epochs} | "
                          f"val_nll/d={vnll:.4f} | val_-Ihat2D/d={vni:.4f} | best_ep={best_ep}", flush=True)

        if best_sd is not None:
            self.flow.load_state_dict(best_sd)
        self.flow.cpu()
        # Evaluate diagnostics on CPU (chunked internally or compact val set)
        val_diag = rpcf.riemannian_pcf_diagnostics(
            self.flow, Uva.cpu(), Ava.cpu(), Ava_inv.cpu(), ldM_va.cpu()
        )
        val_diag["best_ep"] = best_ep
        return val_diag

    def save_checkpoint(self, path: Path, extra: Optional[dict] = None) -> None:
        blob = {
            "ae_cfg": self.ae.config_dict(),
            "flow_cfg": self.flow_cfg,
            "ae_state_dict": {k: v.detach().cpu() for k, v in self.ae.state_dict().items()},
            "flow_state_dict": {k: v.detach().cpu() for k, v in self.flow.state_dict().items()},
            "R": self.R.detach().cpu(),
        }
        if extra:
            blob["extra"] = extra
        Path(path).parent.mkdir(parents=True, exist_ok=True)
        torch.save(blob, str(path))

    @classmethod
    def load_checkpoint(cls, path: Path, map_location="cpu") -> "RiemannianIPCF2D":
        blob = torch.load(str(path), map_location=map_location, weights_only=False)
        ae = SmoothConvAE2D(**blob["ae_cfg"])
        ae.load_state_dict(blob["ae_state_dict"])
        model = cls(ae, rotation=blob["R"], **blob["flow_cfg"])
        model.flow.load_state_dict(blob["flow_state_dict"])
        return model
