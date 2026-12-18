"""Two-stage Tabular Riemannian Injective Principal Component Flow (iPCF).

Pairs an optional smooth, per-sample tabular autoencoder (``SmoothTabularAE``,
using LayerNorm + SiLU and no BatchNorm) with an exact bijective spline flow
from ``antsnormflows.utils.riemannian_pcf``.

Supports both:
  * **Injective Riemannian iPCF** (``ae = SmoothTabularAE(...)``): embeds
    high-dimensional tabular / IDP / SiMLR feature vectors ``x in R^D`` onto
    a smooth ``d``-dimensional manifold with exact pullback metric
    ``M(u) = J_g(u)^T J_g(u)``.
  * **Bijective Euclidean PCF** (``ae = None``): fits an exact bijective
    principal component spline flow directly on ``R^d`` (identity immersion,
    ``M(u) = I_d``), suited to already low-dimensional views such as pose
    splines or pre-projected embeddings.
"""
from __future__ import annotations

from pathlib import Path
from typing import Dict, Optional, Sequence, Tuple

import torch
import torch.nn as nn


def _require_riemannian_pcf():
    try:
        from antsnormflows.utils import riemannian_pcf as rpcf
    except ImportError as exc:
        raise ImportError(
            "RiemannianIPCFTabular requires antsnormflows with "
            "utils.riemannian_pcf; update the installed antsnormflows."
        ) from exc
    return rpcf


class SmoothTabularAE(nn.Module):
    """Per-sample smooth (LayerNorm + SiLU) MLP autoencoder for tabular / IDP data.

    Designed for exact Riemannian pullback geometry ``M(u) = J_g(u)^T J_g(u)``:
      * No BatchNorm (samples are strictly independent);
      * Smooth C^infty activations (SiLU, optional Sigmoid/Tanh output);
      * No skip connections across the ``d``-dimensional bottleneck.
    """

    def __init__(
        self,
        in_dim: int,
        latent_dim: int = 16,
        hidden_dims: Sequence[int] = (128, 64),
        output_activation: Optional[str] = None,
    ):
        super().__init__()
        if in_dim < 1 or latent_dim < 1:
            raise ValueError(f"in_dim and latent_dim must be >= 1, got {in_dim}, {latent_dim}.")
        if output_activation not in (None, "sigmoid", "tanh"):
            raise ValueError(
                f"output_activation must be None, 'sigmoid', or 'tanh', got {output_activation!r}."
            )
        self.in_dim = int(in_dim)
        self.latent_dim = int(latent_dim)
        self.hidden_dims = tuple(int(h) for h in hidden_dims)
        self.output_activation = output_activation

        enc_layers = []
        prev = self.in_dim
        for h in self.hidden_dims:
            enc_layers.extend([nn.Linear(prev, h), nn.LayerNorm(h), nn.SiLU()])
            prev = h
        enc_layers.append(nn.Linear(prev, self.latent_dim))
        self.encoder = nn.Sequential(*enc_layers)

        dec_layers = []
        prev = self.latent_dim
        for h in reversed(self.hidden_dims):
            dec_layers.extend([nn.Linear(prev, h), nn.LayerNorm(h), nn.SiLU()])
            prev = h
        dec_layers.append(nn.Linear(prev, self.in_dim))
        self.decoder = nn.Sequential(*dec_layers)

    def encode(self, x: torch.Tensor) -> torch.Tensor:
        return self.encoder(x)

    def decode(self, u: torch.Tensor) -> torch.Tensor:
        out = self.decoder(u)
        if self.output_activation == "sigmoid":
            return torch.sigmoid(out)
        if self.output_activation == "tanh":
            return torch.tanh(out)
        return out

    def forward(self, x: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        u = self.encode(x)
        return self.decode(u), u

    def config_dict(self) -> Dict[str, object]:
        return {
            "in_dim": self.in_dim,
            "latent_dim": self.latent_dim,
            "hidden_dims": list(self.hidden_dims),
            "output_activation": self.output_activation,
        }


class RiemannianIPCFTabular(nn.Module):
    """Tabular Riemannian iPCF (optional ``SmoothTabularAE`` + ``BijectiveSplineFlow`` on R^d)."""

    def __init__(
        self,
        ae: Optional[SmoothTabularAE] = None,
        latent_dim: Optional[int] = None,
        num_flow_layers: int = 8,
        flow_hidden: int = 48,
        flow_bins: int = 8,
        tail_bound: float = 6.0,
        rotation: Optional[torch.Tensor] = None,
        seed: int = 42,
    ):
        super().__init__()
        rpcf = _require_riemannian_pcf()
        if ae is None and latent_dim is None:
            raise ValueError("Provide either ae (SmoothTabularAE) or latent_dim when ae is None.")
        d = ae.latent_dim if ae is not None else int(latent_dim)
        if ae is not None and latent_dim is not None and int(latent_dim) != ae.latent_dim:
            raise ValueError(
                f"latent_dim={latent_dim} disagrees with ae.latent_dim={ae.latent_dim}."
            )
        self.ae = ae
        self.latent_dim = int(d)
        self.flow = rpcf.BijectiveSplineFlow(
            dim=self.latent_dim,
            num_layers=num_flow_layers,
            hidden=flow_hidden,
            num_bins=flow_bins,
            tail_bound=tail_bound,
            seed=seed,
        )
        self.flow_cfg = dict(
            num_flow_layers=num_flow_layers,
            flow_hidden=flow_hidden,
            flow_bins=flow_bins,
            tail_bound=tail_bound,
            seed=seed,
        )
        R = (
            torch.eye(self.latent_dim, dtype=torch.float32)
            if rotation is None
            else torch.as_tensor(rotation, dtype=torch.float32)
        )
        self.register_buffer("R", R)

    def encode_bottleneck(self, x: torch.Tensor) -> torch.Tensor:
        return self.ae.encode(x) if self.ae is not None else x

    def decode_bottleneck(self, u: torch.Tensor) -> torch.Tensor:
        return self.ae.decode(u) if self.ae is not None else u

    def encode_latent(self, x: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        u_rot = self.encode_bottleneck(x) @ self.R.T
        return self.flow.inverse_and_log_det(u_rot)

    def decode_latent(self, z: torch.Tensor) -> torch.Tensor:
        u_rot, _ = self.flow.forward_and_log_det(z)
        u = u_rot @ self.R
        return self.decode_bottleneck(u)

    def compute_pullback_metrics(self, u: torch.Tensor, batch_size: int = 64) -> torch.Tensor:
        """Compute exact pullback metrics ``M_i = J_{ae.decode}(u_i)^T J_{ae.decode}(u_i)`` (or I_d if ``ae is None``)."""
        if self.ae is None:
            N, d = u.shape
            return torch.eye(d, dtype=torch.float64).unsqueeze(0).expand(N, d, d).clone()
        rpcf = _require_riemannian_pcf()
        return rpcf.pullback_metric(self.ae.decode, u, batch_size=batch_size)

    def rotate_metrics(self, M: torch.Tensor, eps_rel: float = 1e-6):
        """Factorize ``M`` and apply the model's orthogonal buffer ``R`` so ``u_rot = u @ R^T``."""
        rpcf = _require_riemannian_pcf()
        A, A_inv, logdet_M, cond = rpcf.factorize_pullback_metric(M, eps_rel=eps_rel, dtype=torch.float32)
        R = self.R.detach().cpu()
        A_rot = torch.einsum("nij,kj->nik", A, R)
        A_inv_rot = torch.einsum("ij,njk->nik", R, A_inv)
        return A_rot, A_inv_rot, logdet_M, cond

    def fit_stage2(
        self,
        u_train: torch.Tensor,
        M_train: Optional[torch.Tensor],
        u_val: torch.Tensor,
        M_val: Optional[torch.Tensor],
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
        """Train Stage 2 spline flow on frozen bottleneck codes with exact Riemannian/Euclidean PCF."""
        rpcf = _require_riemannian_pcf()
        d = self.latent_dim
        fdev = torch.device(flow_device)
        self.flow.to(fdev)
        R = self.R.detach().cpu()
        Utr = (u_train.detach().cpu().float() @ R.T).to(fdev)
        Uva = (u_val.detach().cpu().float() @ R.T).to(fdev)

        if M_train is not None:
            Atr, Atr_inv, ldM_tr, _ = self.rotate_metrics(M_train)
            Atr_inv, ldM_tr = Atr_inv.to(fdev), ldM_tr.to(fdev)
        else:
            Atr_inv, ldM_tr = None, None

        if M_val is not None:
            Ava, Ava_inv, ldM_va, _ = self.rotate_metrics(M_val)
            Ava, Ava_inv, ldM_va = Ava.to(fdev), Ava_inv.to(fdev), ldM_va.to(fdev)
        else:
            Ava, Ava_inv, ldM_va = None, None, None

        self.flow.init_actnorm(Utr[: min(len(Utr), 4096)])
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
                ix = perm[i0 : i0 + batch_size]
                opt.zero_grad()
                a_inv_b = Atr_inv[ix] if Atr_inv is not None else None
                ldm_b = ldM_tr[ix] if ldM_tr is not None else None
                if w_a > 0.0:
                    lp, ni = rpcf.riemannian_pcf_penalty(self.flow, Utr[ix], a_inv_b, ldm_b)
                    loss = (-lp.mean() + w_a * ni.mean()) / d
                else:
                    lp = self.flow.log_prob(Utr[ix])
                    if ldm_b is not None:
                        lp = lp - 0.5 * ldm_b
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
                        a_inv_v = Ava_inv[j0:j1] if Ava_inv is not None else None
                        ldm_v = ldM_va[j0:j1] if ldM_va is not None else None
                        lp_b, ni_b = rpcf.riemannian_pcf_penalty(self.flow, Uva[j0:j1], a_inv_v, ldm_v)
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
                    print(
                        f"  [iPCF-Tab d={d} a={alpha:g}] ep={ep:3d}/{epochs} | "
                        f"val_nll/d={vnll:.4f} | val_-Ihat/d={vni:.4f} | best_ep={best_ep}",
                        flush=True,
                    )

        if best_sd is not None:
            self.flow.load_state_dict(best_sd)
        self.flow.cpu()
        val_diag = rpcf.riemannian_pcf_diagnostics(
            self.flow,
            Uva.cpu(),
            Ava.cpu() if Ava is not None else None,
            Ava_inv.cpu() if Ava_inv is not None else None,
            ldM_va.cpu() if ldM_va is not None else None,
        )
        val_diag["best_ep"] = best_ep
        return val_diag

    def save_checkpoint(self, path: Path, extra: Optional[dict] = None) -> None:
        blob = {
            "ae_cfg": self.ae.config_dict() if self.ae is not None else None,
            "latent_dim": self.latent_dim,
            "flow_cfg": self.flow_cfg,
            "ae_state_dict": (
                {k: v.detach().cpu() for k, v in self.ae.state_dict().items()}
                if self.ae is not None
                else None
            ),
            "flow_state_dict": {k: v.detach().cpu() for k, v in self.flow.state_dict().items()},
            "R": self.R.detach().cpu(),
        }
        if extra:
            blob["extra"] = extra
        Path(path).parent.mkdir(parents=True, exist_ok=True)
        torch.save(blob, str(path))

    @classmethod
    def load_checkpoint(cls, path: Path, map_location="cpu") -> "RiemannianIPCFTabular":
        blob = torch.load(str(path), map_location=map_location, weights_only=False)
        ae = None
        if blob["ae_cfg"] is not None:
            ae = SmoothTabularAE(**blob["ae_cfg"])
            ae.load_state_dict(blob["ae_state_dict"])
        model = cls(
            ae=ae,
            latent_dim=blob["latent_dim"],
            rotation=blob["R"],
            **blob["flow_cfg"],
        )
        model.flow.load_state_dict(blob["flow_state_dict"])
        return model
