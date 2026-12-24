"""Two-stage 3D Riemannian Injective Principal Component Flow (iPCF) architecture.

Pairs a smooth, per-sample 3D convolutional autoencoder (``SmoothConvAE3D``)
with an exact bijective spline flow on the learned manifold equipped with the
exact 3D image-space pullback metric M(u) = J_f(u)^T J_f(u) from
``antsnormflows.utils.riemannian_pcf``.

Supports both:
  * ``conv_mode="2p1d"``: factorized (3,1,3) + (1,3,1) 3D convolutions built on
    native Conv2d (fast on Apple Silicon MPS and CPU as well as CUDA);
  * ``conv_mode="3d"``: standard full 3D convolutions (optimal on CUDA GPUs).
"""
from pathlib import Path
from typing import Dict, Mapping, Optional, Sequence, Tuple, Union

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.checkpoint import checkpoint as grad_ckpt


def _require_riemannian_pcf():
    try:
        from antsnormflows.utils import riemannian_pcf as rpcf
    except ImportError as exc:
        raise ImportError(
            "RiemannianIPCF3D requires antsnormflows with "
            "utils.riemannian_pcf; update the installed antsnormflows."
        ) from exc
    return rpcf


class _Conv2p1D(nn.Module):
    """Exact factorized 3D convolution via native Conv2d: (3,1,3) then (1,3,1)."""
    def __init__(self, ci: int, co: int, stride: int = 1):
        super().__init__()
        self.c2d = nn.Conv2d(ci, co, kernel_size=3, stride=stride, padding=1)
        self.c1d = nn.Conv2d(co, co, kernel_size=(3, 1), stride=(stride, 1), padding=(1, 0))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        B, C, H, W, D = x.shape
        h = self.c2d(x.permute(0, 3, 1, 2, 4).reshape(B * W, C, H, D))
        Co, H2, D2 = h.shape[1], h.shape[2], h.shape[3]
        h = self.c1d(h.view(B, W, Co, H2, D2).permute(0, 3, 2, 1, 4).reshape(B * H2, Co, W, D2))
        W2 = h.shape[2]
        return h.view(B, H2, Co, W2, D2).permute(0, 2, 1, 3, 4)


class _Conv1x1x1(nn.Module):
    """Pointwise 3D 1x1x1 convolution implemented via Conv2d for MPS/CUDA speed."""
    def __init__(self, ci: int, co: int):
        super().__init__()
        self.c = nn.Conv2d(ci, co, kernel_size=1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        B, C, H, W, D = x.shape
        return self.c(x.reshape(B, C, H, W * D)).reshape(B, -1, H, W, D)


def _make_conv(ci: int, co: int, stride: int, conv_mode: str) -> nn.Module:
    if conv_mode == "2p1d":
        return _Conv2p1D(ci, co, stride=stride)
    if conv_mode == "3d":
        k = 4 if stride == 2 else 3
        return nn.Conv3d(ci, co, kernel_size=k, stride=stride, padding=1)
    raise ValueError(f"conv_mode must be '2p1d' or '3d', got {conv_mode!r}.")


def _make_1x1(ci: int, co: int, conv_mode: str) -> nn.Module:
    return _Conv1x1x1(ci, co) if conv_mode == "2p1d" else nn.Conv3d(ci, co, kernel_size=1)


class _SmoothResBlock3D(nn.Module):
    def __init__(self, ch: int, conv_mode: str = "2p1d", groups: int = 8):
        super().__init__()
        g = min(groups, ch)
        self.net = nn.Sequential(
            nn.GroupNorm(g, ch),
            nn.SiLU(),
            _make_conv(ch, ch, stride=1, conv_mode=conv_mode),
            nn.GroupNorm(g, ch),
            nn.SiLU(),
            _make_conv(ch, ch, stride=1, conv_mode=conv_mode),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return x + self.net(x)


class SmoothConvAE3D(nn.Module):
    """Per-sample smooth (GroupNorm + SiLU, Sigmoid output) 3D convolutional autoencoder.

    Designed for exact Riemannian pullback geometry M(u) = J_f(u)^T J_f(u):
      * No BatchNorm (samples are strictly independent);
      * Smooth C^infty activations (SiLU, trilinear upsampling, Sigmoid head);
      * No skip connections across the d-dimensional bottleneck.
    """

    def __init__(
        self,
        in_channels: int = 2,
        latent_dim: int = 16,
        base_ch: int = 24,
        bottleneck_ch: int = 16,
        spatial_dims: Sequence[int] = (64, 40, 64),
        conv_mode: str = "2p1d",
        num_levels: int = 3,
        grad_checkpoint: bool = False,
        full_res_refine: bool = False,
    ):
        super().__init__()
        if num_levels not in (3, 4):
            raise ValueError(f"num_levels must be 3 or 4, got {num_levels}.")
        divisor = 2 ** int(num_levels)
        H, W, D = tuple(int(s) for s in spatial_dims)
        if any(s % divisor != 0 for s in (H, W, D)):
            raise ValueError(f"spatial_dims must be divisible by {divisor} for num_levels={num_levels}, got {(H, W, D)}.")
        self.in_channels = int(in_channels)
        self.latent_dim = int(latent_dim)
        self.base_ch = int(base_ch)
        self.bottleneck_ch = int(bottleneck_ch)
        self.spatial_dims = (H, W, D)
        self.conv_mode = conv_mode
        self.num_levels = int(num_levels)
        self.grad_checkpoint = bool(grad_checkpoint)
        self.full_res_refine = bool(full_res_refine)
        self.grid_shape = (bottleneck_ch, H // divisor, W // divisor, D // divisor)
        flat_dim = int(np.prod(self.grid_shape))

        c1, c2, c3 = base_ch, base_ch * 2, base_ch * 4
        enc_layers = [
            _make_conv(in_channels, c1, stride=2, conv_mode=conv_mode),
            _SmoothResBlock3D(c1, conv_mode=conv_mode),
            _make_conv(c1, c2, stride=2, conv_mode=conv_mode),
            _SmoothResBlock3D(c2, conv_mode=conv_mode),
            _make_conv(c2, c3, stride=2, conv_mode=conv_mode),
            _SmoothResBlock3D(c3, conv_mode=conv_mode),
        ]
        if self.num_levels == 4:
            c4 = c3
            enc_layers.extend([
                _make_conv(c3, c4, stride=2, conv_mode=conv_mode),
                _SmoothResBlock3D(c4, conv_mode=conv_mode),
            ])
            c_top = c4
        else:
            c_top = c3
        enc_layers.extend([
            nn.GroupNorm(min(8, c_top), c_top),
            nn.SiLU(),
            _make_1x1(c_top, bottleneck_ch, conv_mode=conv_mode),
        ])
        self.enc_conv = nn.Sequential(*enc_layers)
        self.enc_fc = nn.Linear(flat_dim, latent_dim)

        self.dec_fc = nn.Linear(latent_dim, flat_dim)
        self.dec_in = nn.Sequential(
            _make_1x1(bottleneck_ch, c_top, conv_mode=conv_mode),
            _SmoothResBlock3D(c_top, conv_mode=conv_mode),
        )
        if self.num_levels == 4:
            self.up0 = nn.Sequential(
                _make_conv(c_top, c3, stride=1, conv_mode=conv_mode),
                _SmoothResBlock3D(c3, conv_mode=conv_mode),
            )
        else:
            self.up0 = None
        self.up1 = nn.Sequential(
            _make_conv(c3, c2, stride=1, conv_mode=conv_mode),
            _SmoothResBlock3D(c2, conv_mode=conv_mode),
        )
        self.up2 = nn.Sequential(
            _make_conv(c2, c1, stride=1, conv_mode=conv_mode),
            _SmoothResBlock3D(c1, conv_mode=conv_mode),
        )
        mid_out = max(16, c1 // 2)
        if self.full_res_refine:
            self.dec_out = nn.Sequential(
                nn.GroupNorm(min(8, c1), c1),
                nn.SiLU(),
                _make_conv(c1, mid_out, stride=1, conv_mode=conv_mode),
                _SmoothResBlock3D(mid_out, conv_mode=conv_mode),
                nn.GroupNorm(min(8, mid_out), mid_out),
                nn.SiLU(),
                _make_1x1(mid_out, in_channels, conv_mode=conv_mode),
            )
        else:
            self.dec_out = nn.Sequential(
                nn.GroupNorm(min(8, c1), c1),
                nn.SiLU(),
                _make_1x1(c1, mid_out, conv_mode=conv_mode),
                nn.GroupNorm(min(8, mid_out), mid_out),
                nn.SiLU(),
                _make_1x1(mid_out, in_channels, conv_mode=conv_mode),
            )

    def _run_block(self, module: nn.Module, x: torch.Tensor) -> torch.Tensor:
        if self.grad_checkpoint and self.training and torch.is_grad_enabled():
            return grad_ckpt(module, x, use_reentrant=False)
        return module(x)

    def encode(self, x: torch.Tensor) -> torch.Tensor:
        h = x
        if self.grad_checkpoint and self.training and torch.is_grad_enabled():
            for layer in self.enc_conv:
                h = grad_ckpt(layer, h, use_reentrant=False)
        else:
            h = self.enc_conv(h)
        return self.enc_fc(h.flatten(1))

    def decode(self, u: torch.Tensor) -> torch.Tensor:
        h = self.dec_fc(u).view(-1, *self.grid_shape)
        h = self._run_block(self.dec_in, h)
        if self.up0 is not None:
            h = self._run_block(self.up0, F.interpolate(h, scale_factor=2, mode="trilinear", align_corners=False))
        h = self._run_block(self.up1, F.interpolate(h, scale_factor=2, mode="trilinear", align_corners=False))
        h = self._run_block(self.up2, F.interpolate(h, scale_factor=2, mode="trilinear", align_corners=False))
        h = F.interpolate(h, scale_factor=2, mode="trilinear", align_corners=False)
        return torch.sigmoid(self._run_block(self.dec_out, h))

    def forward(self, x: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        u = self.encode(x)
        return self.decode(u), u

    def config_dict(self) -> Dict[str, object]:
        cfg = {
            "in_channels": self.in_channels,
            "latent_dim": self.latent_dim,
            "base_ch": self.base_ch,
            "bottleneck_ch": self.bottleneck_ch,
            "spatial_dims": list(self.spatial_dims),
            "conv_mode": self.conv_mode,
        }
        if self.num_levels != 3:
            cfg["num_levels"] = self.num_levels
        if self.full_res_refine:
            cfg["full_res_refine"] = True
        return cfg


class RiemannianIPCF3D(nn.Module):
    """Composed 3D Riemannian iPCF: smooth 3D AE + exact bijective spline flow on R^d."""

    def __init__(
        self,
        ae: SmoothConvAE3D,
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

    def compute_pullback_metrics(self, u: torch.Tensor, batch_size: int = 8) -> torch.Tensor:
        """Compute exact 3D image-space pullback metrics M_i = J_{ae.decode}(u_i)^T J_{ae.decode}(u_i)."""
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
        epochs: int = 120,
        batch_size: int = 128,
        lr: float = 2e-3,
        weight_decay: float = 2e-2,
        warmup_epochs: int = 20,
        device: Union[str, torch.device] = "cpu",
        verbose: bool = True,
    ) -> Dict[str, object]:
        """Train Stage 2 spline flow on frozen AE codes with exact 3D Riemannian PCF penalty."""
        rpcf = _require_riemannian_pcf()
        d = self.ae.latent_dim
        dev = rpcf._resolve_device(device)
        self.flow.to(dev)
        R = self.R.detach().cpu()
        Utr = (u_train.detach().cpu().float() @ R.T).to(dev)
        Uva = (u_val.detach().cpu().float() @ R.T).to(dev)
        Atr, Atr_inv, ldM_tr, _ = self.rotate_metrics(M_train)
        Ava, Ava_inv, ldM_va, _ = self.rotate_metrics(M_val)
        Atr_inv_d, ldM_tr_d = Atr_inv.to(dev), ldM_tr.to(dev)
        Ava_inv_d, ldM_va_d = Ava_inv.to(dev), ldM_va.to(dev)

        self.flow.init_actnorm(Utr)
        opt = torch.optim.AdamW(self.flow.parameters(), lr=lr, weight_decay=weight_decay)
        sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs, eta_min=1e-4)

        best_score = float("inf")
        best_sd = None
        best_ep = 0
        warmup = warmup_epochs if alpha > 0 else 0
        n = len(Utr)

        for ep in range(1, epochs + 1):
            self.flow.train()
            perm = torch.randperm(n, device=dev)
            w_a = alpha * min(1.0, ep / float(warmup)) if alpha > 0 else 0.0
            for i0 in range(0, n, batch_size):
                ix = perm[i0:i0 + batch_size]
                opt.zero_grad()
                if w_a > 0.0:
                    lp, ni = rpcf.riemannian_pcf_penalty(self.flow, Utr[ix], Atr_inv_d[ix], ldM_tr_d[ix])
                    loss = (-lp.mean() + w_a * ni.mean()) / d
                else:
                    lp = self.flow.log_prob(Utr[ix]) - 0.5 * ldM_tr_d[ix]
                    loss = -lp.mean() / d
                loss.backward()
                torch.nn.utils.clip_grad_norm_(self.flow.parameters(), 5.0)
                opt.step()
            sched.step()

            if (alpha == 0.0) or (ep % 5 == 0) or (ep == epochs):
                self.flow.eval()
                with torch.no_grad():
                    lp_v, ni_v = rpcf.riemannian_pcf_penalty(self.flow, Uva, Ava_inv_d, ldM_va_d)
                    vnll = float(-lp_v.mean().item() / d)
                    vni = float(ni_v.mean().item() / d)
                    sc = vnll + alpha * vni
                    if ep >= warmup and sc < best_score:
                        best_score = sc
                        best_ep = ep
                        best_sd = {k: v.detach().cpu().clone() for k, v in self.flow.state_dict().items()}
                if verbose and (ep % 30 == 0 or ep == epochs):
                    print(f"  [iPCF d={d} a={alpha:g}] ep={ep:3d}/{epochs} | val_nll/d={vnll:.4f} | val_-Ihat3D/d={vni:.4f} | best_ep={best_ep}", flush=True)

        if best_sd is not None:
            self.flow.load_state_dict(best_sd)
        self.flow.cpu().eval()
        val_diag = rpcf.riemannian_pcf_diagnostics(self.flow, Uva.cpu(), Ava, Ava_inv, ldM_va)
        val_diag["best_ep"] = best_ep
        return val_diag

    @classmethod
    def fit_multiview_stage2(
        cls,
        models: Union[Mapping[str, "RiemannianIPCF3D"], Sequence["RiemannianIPCF3D"]],
        u_train: Union[Mapping[str, torch.Tensor], Sequence[torch.Tensor]],
        M_train: Union[Mapping[str, torch.Tensor], Sequence[torch.Tensor]],
        u_val: Union[Mapping[str, torch.Tensor], Sequence[torch.Tensor]],
        M_val: Union[Mapping[str, torch.Tensor], Sequence[torch.Tensor]],
        alpha: float = 5.0,
        gamma: float = 0.95,
        epochs: int = 120,
        batch_size: int = 128,
        lr: float = 1e-3,
        weight_decay: float = 1e-5,
        warmup_epochs: int = 25,
        copula_start_epoch: int = 10,
        copula_update_every: int = 5,
        train_mask: Optional[torch.Tensor] = None,
        val_mask: Optional[torch.Tensor] = None,
        device: Union[str, torch.device] = "auto",
        verbose: bool = True,
    ) -> Dict[str, object]:
        """Jointly train V RiemannianIPCF3D Stage-2 flows with the exact OAS Gaussian copula prior.

        Args:
          models: Dict ``{view_name: RiemannianIPCF3D}`` or ordered sequence of V models.
          u_train, M_train, u_val, M_val: Matching dicts/sequences of frozen Stage-1A codes & Stage-1B metrics.
          alpha: Exact per-view ambient orthogonality weight.
          gamma: Block-copula correlation damping in [0, 1) (0.0 recovers decoupled Stage 2).
          train_mask, val_mask: Optional (N, V) boolean masks for partially paired cohorts.

        Returns:
          Dict containing ``C_joint``, ``C_inv``, ``logdet_C``, ``best_ep``,
          ``val_joint_log_pM_per_dim``, ``view_names``, and per-view ``val_diagnostics``.
        """
        rpcf = _require_riemannian_pcf()
        if isinstance(models, Mapping):
            view_names = list(models.keys())
            model_list = [models[k] for k in view_names]
            utr_list = [u_train[k] for k in view_names]
            Mtr_list = [M_train[k] for k in view_names]
            uva_list = [u_val[k] for k in view_names]
            Mva_list = [M_val[k] for k in view_names]
        else:
            model_list = list(models)
            view_names = [f"view_{i}" for i in range(len(model_list))]
            utr_list = list(u_train)
            Mtr_list = list(M_train)
            uva_list = list(u_val)
            Mva_list = list(M_val)

        Utr_rot, Ainv_tr_rot, ldM_tr_list = [], [], []
        Uva_rot, Ava_rot, Ainv_va_rot, ldM_va_list = [], [], [], []
        for m, utr, Mtr, uva, Mva in zip(model_list, utr_list, Mtr_list, uva_list, Mva_list):
            R = m.R.detach().cpu().float()
            Utr_rot.append(utr.detach().cpu().float() @ R.T)
            Uva_rot.append(uva.detach().cpu().float() @ R.T)
            _, Ainv_tr, ldM_tr, _ = m.rotate_metrics(Mtr)
            Ava, Ainv_va, ldM_va, _ = m.rotate_metrics(Mva)
            Ainv_tr_rot.append(Ainv_tr)
            ldM_tr_list.append(ldM_tr)
            Ava_rot.append(Ava)
            Ainv_va_rot.append(Ainv_va)
            ldM_va_list.append(ldM_va)

        res = rpcf.fit_multiview_copula_stage2(
            flows=[m.flow for m in model_list],
            u_train=Utr_rot,
            A_inv_train=Ainv_tr_rot,
            logdet_M_train=ldM_tr_list,
            u_val=Uva_rot,
            A_inv_val=Ainv_va_rot,
            logdet_M_val=ldM_va_list,
            alpha=alpha,
            gamma=gamma,
            epochs=epochs,
            batch_size=batch_size,
            lr=lr,
            weight_decay=weight_decay,
            warmup_epochs=warmup_epochs,
            copula_start_epoch=copula_start_epoch,
            copula_update_every=copula_update_every,
            train_mask=train_mask,
            val_mask=val_mask,
            device=device,
            verbose=verbose,
        )

        val_diags: Dict[str, Dict[str, object]] = {}
        for v, name in enumerate(view_names):
            m = model_list[v]
            if val_mask is not None:
                obs = torch.nonzero(val_mask[:, v].cpu().bool(), as_tuple=False).squeeze(-1)
                vd = rpcf.riemannian_pcf_diagnostics(
                    m.flow, Uva_rot[v][obs], Ava_rot[v][obs], Ainv_va_rot[v][obs], ldM_va_list[v][obs]
                )
            else:
                vd = rpcf.riemannian_pcf_diagnostics(
                    m.flow, Uva_rot[v], Ava_rot[v], Ainv_va_rot[v], ldM_va_list[v]
                )
            vd["best_ep"] = res["best_ep"]
            val_diags[name] = vd

        res["view_names"] = view_names
        res["val_diagnostics"] = val_diags
        return res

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
    def load_checkpoint(cls, path: Path, map_location="cpu") -> "RiemannianIPCF3D":
        blob = torch.load(str(path), map_location=map_location, weights_only=False)
        ae = SmoothConvAE3D(**blob["ae_cfg"])
        ae.load_state_dict(blob["ae_state_dict"])
        model = cls(ae, rotation=blob["R"], **blob["flow_cfg"])
        model.flow.load_state_dict(blob["flow_state_dict"])
        return model
