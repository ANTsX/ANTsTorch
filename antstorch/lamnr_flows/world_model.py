"""Invertible Riemannian World Model coupling multiview iPCF manifolds with latent predictive dynamics.

Unites three modular components:
  1. **Multiview Orthogonal State Encoding**: one exact Riemannian iPCF manifold
     per modality (``RiemannianIPCF2D``, ``RiemannianIPCF3D``, or
     ``RiemannianIPCFTabular``) providing exact ambient decoding
     ``g_v o f_v^{-1}`` and exact pullback geometry ``M_v(u) = J_{g_v}^T J_{g_v}``.
  2. **Multiview Latent Coordination**: lightweight ``Projector`` heads aligned
     via VICReg (or Barlow Twins / InfoNCE / HSIC / Pearson / L2) from
     ``antstorch.lamnr_flows.misc.alignment_losses``, with optional pairwise
     missing-modality masking.
  3. **JEPA-Style Latent Predictive Dynamics**: ``LatentTransitionFlow`` from
     ``antsnormflows.dynamics`` modeling ``p_psi(z_{t+dt} | z_{t-k:t}, dt, a_t)``
     with combined exact conditional NLL + JEPA latent predictive objective,
     optional EMA target encoders, individualized trait-locked counterfactual
     rollouts, exact predictive normative surprise, and Riemannian trajectory
     biomarkers.
"""
from __future__ import annotations

from pathlib import Path
from typing import Dict, List, Mapping, Optional, Sequence, Tuple, Union

import torch
import torch.nn as nn

from antstorch.lamnr_flows.architectures.riemannian_ipcf_2d import (
    RiemannianIPCF2D,
    SmoothConvAE2D,
)
from antstorch.lamnr_flows.architectures.riemannian_ipcf_3d import (
    RiemannianIPCF3D,
    SmoothConvAE3D,
)
from antstorch.lamnr_flows.architectures.riemannian_ipcf_tabular import (
    RiemannianIPCFTabular,
    SmoothTabularAE,
)
from antstorch.lamnr_flows.misc import alignment_losses as al
from antstorch.lamnr_flows.misc.latent_alignment import Projector


def _require_dynamics():
    try:
        from antsnormflows import dynamics as nf_dyn
    except ImportError as exc:
        raise ImportError(
            "InvertibleRiemannianWorldModel requires antsnormflows with "
            "antsnormflows.dynamics; update the installed antsnormflows."
        ) from exc
    return nf_dyn


def _require_riemannian_pcf():
    try:
        from antsnormflows.utils import riemannian_pcf as rpcf
    except ImportError as exc:
        raise ImportError(
            "InvertibleRiemannianWorldModel requires antsnormflows with "
            "utils.riemannian_pcf; update the installed antsnormflows."
        ) from exc
    return rpcf


def _infer_view_latent_dim(view: nn.Module) -> int:
    if hasattr(view, "latent_dim") and isinstance(view.latent_dim, int):
        return view.latent_dim
    ae = getattr(view, "ae", None)
    if ae is not None and hasattr(ae, "latent_dim"):
        return int(ae.latent_dim)
    flow = getattr(view, "flow", None)
    if flow is not None and hasattr(flow, "dim"):
        return int(flow.dim)
    raise ValueError(
        f"Cannot infer latent_dim from view of type {type(view).__name__}; "
        "expected attribute 'latent_dim', 'ae.latent_dim', or 'flow.dim'."
    )


def _decode_latent_to_bottleneck(view: nn.Module, z: torch.Tensor) -> torch.Tensor:
    """Invert the bijective spline flow (and orthogonal rotation R) to bottleneck u."""
    if not hasattr(view, "flow"):
        raise ValueError(f"View {type(view).__name__} has no 'flow' attribute to invert to bottleneck u.")
    u_rot, _ = view.flow.forward_and_log_det(z)
    R = getattr(view, "R", None)
    return (u_rot @ R) if R is not None else u_rot


def _get_ambient_decoder(view: nn.Module):
    ae = getattr(view, "ae", None)
    if ae is not None and hasattr(ae, "decode"):
        return ae.decode
    if hasattr(view, "decode_bottleneck"):
        return view.decode_bottleneck
    return lambda u: u


def _dispatch_alignment_loss(
    feats: List[torch.Tensor],
    method: str,
    vicreg_inv: float = 25.0,
    vicreg_var: float = 25.0,
    vicreg_cov: float = 1.0,
    vicreg_gamma: float = 1.0,
    barlow_lambda: float = 5e-3,
    infonce_temp: float = 0.2,
    hsic_sigma: float = 0.0,
) -> torch.Tensor:
    if len(feats) < 2 or method == "none":
        return torch.tensor(0.0, device=feats[0].device, dtype=feats[0].dtype)
    feats_f32 = [f.float() for f in feats]
    if method == "vicreg":
        return al.vicreg_multi(
            feats_f32,
            w_inv=vicreg_inv,
            w_var=vicreg_var,
            w_cov=vicreg_cov,
            gamma=vicreg_gamma,
        )
    if method == "barlow":
        return al.barlow_twins_multi(feats_f32, lam=barlow_lambda)
    if method == "infonce":
        return al.info_nce_multi(feats_f32, T=infonce_temp)
    if method == "hsic":
        return al.hsic_multi(feats_f32, sigma=hsic_sigma)
    if method == "pearson":
        return al.pearson_multi(feats_f32)
    if method == "mse":
        return al.lpnorm_multi(feats_f32, p=2.0)
    raise ValueError(
        f"align_method must be one of 'vicreg', 'barlow', 'infonce', 'hsic', 'pearson', 'mse', 'none', "
        f"got {method!r}."
    )


def _serialize_view(view: nn.Module) -> Dict[str, object]:
    if isinstance(view, RiemannianIPCF2D):
        kind = "RiemannianIPCF2D"
        ae_cfg = view.ae.config_dict()
        ae_sd = {k: v.detach().cpu() for k, v in view.ae.state_dict().items()}
        extra = {}
    elif isinstance(view, RiemannianIPCF3D):
        kind = "RiemannianIPCF3D"
        ae_cfg = view.ae.config_dict()
        ae_sd = {k: v.detach().cpu() for k, v in view.ae.state_dict().items()}
        extra = {}
    elif isinstance(view, RiemannianIPCFTabular):
        kind = "RiemannianIPCFTabular"
        ae_cfg = view.ae.config_dict() if view.ae is not None else None
        ae_sd = (
            {k: v.detach().cpu() for k, v in view.ae.state_dict().items()}
            if view.ae is not None
            else None
        )
        extra = {"latent_dim": view.latent_dim}
    else:
        raise TypeError(
            f"Unsupported view type {type(view).__name__} for built-in checkpoint serialization. "
            "Supported types: RiemannianIPCF2D, RiemannianIPCF3D, RiemannianIPCFTabular."
        )
    return {
        "kind": kind,
        "ae_cfg": ae_cfg,
        "ae_state_dict": ae_sd,
        "flow_cfg": view.flow_cfg,
        "flow_state_dict": {k: v.detach().cpu() for k, v in view.flow.state_dict().items()},
        "R": view.R.detach().cpu(),
        "extra": extra,
    }


def _deserialize_view(blob: Dict[str, object]) -> nn.Module:
    kind = blob["kind"]
    if kind == "RiemannianIPCF2D":
        ae = SmoothConvAE2D(**blob["ae_cfg"])
        ae.load_state_dict(blob["ae_state_dict"])
        model = RiemannianIPCF2D(ae, rotation=blob["R"], **blob["flow_cfg"])
    elif kind == "RiemannianIPCF3D":
        ae = SmoothConvAE3D(**blob["ae_cfg"])
        ae.load_state_dict(blob["ae_state_dict"])
        model = RiemannianIPCF3D(ae, rotation=blob["R"], **blob["flow_cfg"])
    elif kind == "RiemannianIPCFTabular":
        ae = None
        if blob["ae_cfg"] is not None:
            ae = SmoothTabularAE(**blob["ae_cfg"])
            ae.load_state_dict(blob["ae_state_dict"])
        model = RiemannianIPCFTabular(
            ae=ae,
            latent_dim=blob["extra"]["latent_dim"],
            rotation=blob["R"],
            **blob["flow_cfg"],
        )
    else:
        raise ValueError(f"Unknown serialized view kind {kind!r}.")
    model.flow.load_state_dict(blob["flow_state_dict"])
    return model


class InvertibleRiemannianWorldModel(nn.Module):
    """Multiview Invertible Riemannian World Model for longitudinal biomedical data.

    Args:
      views: Mapping ``{view_name: manifold_module}`` (e.g. ``RiemannianIPCF2D``,
        ``RiemannianIPCF3D``, ``RiemannianIPCFTabular``). Order is preserved.
      dynamics_mode: ``"joint"`` (default, one coupled ``LatentTransitionFlow``
        over concatenated view latents) or ``"per_view"`` (one transition flow
        per view, coordinated via multiview alignment).
      action_dim: Dimension of external control/covariate vector ``a_t`` (0 if none).
      use_dt: Condition transitions on continuous elapsed time ``dt``.
      context_dim: Conditioning context width inside ``LatentTransitionFlow``.
      history_encoder: ``"last"``, ``"mlp"``, ``"gru"``, or ``"tcn"``.
      history_len: Window size when ``history_encoder="mlp"``.
      tcn_dilations: Dilations when ``history_encoder="tcn"``.
      tcn_kernel_size: Kernel size when ``history_encoder="tcn"``.
      num_flow_layers: Number of conditional spline layers in each transition flow.
      flow_hidden: Hidden width of residual blocks in each transition flow.
      flow_num_blocks: Residual blocks per coupling layer.
      num_bins: Spline bins in each transition flow.
      tail_bound: Linear tail bound for spline layers.
      flow_type: ``"coupled_rqs"`` or ``"autoregressive_rqs"``.
      mixing: ``"lu"``, ``"permute"``, or ``"none"``.
      predict_delta: Residual increment parameterization ``dz = z_{t+dt} - z_t``.
      shared_dim: Dimension of shared cross-view alignment projection ``h^{(v)}``
        (only created when ``len(views) >= 2`` and ``shared_dim > 0``).
      align_hidden: Hidden width of per-view ``Projector`` MLPs.
      align_method: Alignment objective (``"vicreg"``, ``"barlow"``, ``"infonce"``,
        ``"hsic"``, ``"pearson"``, ``"mse"``, or ``"none"``).
      align_kwargs: Optional keyword overrides for the chosen alignment loss.
      freeze_views: If True (default), freeze parameters of the pre-trained Stage-1/2
        iPCF view manifolds while training dynamics and projectors.
      use_ema_target: Maintain a stop-gradient EMA target copy of ``views`` (and
        ``projectors``) for JEPA target encoding during joint fine-tuning.
    """

    def __init__(
        self,
        views: Mapping[str, nn.Module],
        dynamics_mode: str = "joint",
        action_dim: int = 0,
        use_dt: bool = True,
        context_dim: int = 64,
        history_encoder: str = "last",
        history_len: int = 1,
        history_hidden: Optional[int] = None,
        tcn_dilations: Sequence[int] = (1, 2, 4),
        tcn_kernel_size: int = 3,
        num_flow_layers: int = 4,
        flow_hidden: int = 64,
        flow_num_blocks: int = 2,
        num_bins: int = 8,
        tail_bound: float = 5.0,
        flow_type: str = "coupled_rqs",
        mixing: str = "lu",
        predict_delta: bool = True,
        shared_dim: int = 16,
        align_hidden: int = 64,
        align_method: str = "vicreg",
        align_kwargs: Optional[Dict[str, float]] = None,
        freeze_views: bool = True,
        use_ema_target: bool = False,
    ):
        super().__init__()
        nf_dyn = _require_dynamics()
        if len(views) < 1:
            raise ValueError("views must contain at least one modality.")
        if dynamics_mode not in ("joint", "per_view"):
            raise ValueError(f"dynamics_mode must be 'joint' or 'per_view', got {dynamics_mode!r}.")

        self.view_names: List[str] = list(views.keys())
        self.views = nn.ModuleDict({name: views[name] for name in self.view_names})
        self.view_dims: Dict[str, int] = {
            name: _infer_view_latent_dim(self.views[name]) for name in self.view_names
        }
        self.total_latent_dim: int = sum(self.view_dims.values())

        # Exact slice mapping into concatenated joint latent vector
        self.view_slices: Dict[str, slice] = {}
        offset = 0
        for name in self.view_names:
            d_v = self.view_dims[name]
            self.view_slices[name] = slice(offset, offset + d_v)
            offset += d_v

        self.dynamics_mode = dynamics_mode
        self.shared_dim = int(shared_dim)
        self.align_hidden = int(align_hidden)
        self.align_method = align_method
        self.align_kwargs = dict(align_kwargs) if align_kwargs is not None else {}
        self.freeze_views = bool(freeze_views)
        self.use_ema_target = bool(use_ema_target)

        if self.freeze_views:
            self.set_views_trainable(False)

        dyn_common = dict(
            context_dim=context_dim,
            action_dim=action_dim,
            use_dt=use_dt,
            history_encoder=history_encoder,
            history_len=history_len,
            history_hidden=history_hidden,
            tcn_dilations=tcn_dilations,
            tcn_kernel_size=tcn_kernel_size,
            num_flow_layers=num_flow_layers,
            flow_hidden=flow_hidden,
            flow_num_blocks=flow_num_blocks,
            num_bins=num_bins,
            tail_bound=tail_bound,
            flow_type=flow_type,
            mixing=mixing,
            predict_delta=predict_delta,
        )
        self.dynamics_cfg = dict(dyn_common)

        if self.dynamics_mode == "joint":
            self.transition_flow: Optional[nn.Module] = nf_dyn.LatentTransitionFlow(
                latent_dim=self.total_latent_dim, **dyn_common
            )
            self.transition_flows: Optional[nn.ModuleDict] = None
        else:
            self.transition_flow = None
            self.transition_flows = nn.ModuleDict(
                {
                    name: nf_dyn.LatentTransitionFlow(latent_dim=self.view_dims[name], **dyn_common)
                    for name in self.view_names
                }
            )

        # Cross-view shared alignment projectors (VICReg / SiMLR coordination)
        if len(self.view_names) >= 2 and self.shared_dim > 0:
            self.projectors: Optional[nn.ModuleDict] = nn.ModuleDict(
                {
                    name: Projector(self.view_dims[name], self.align_hidden, self.shared_dim)
                    for name in self.view_names
                }
            )
        else:
            self.projectors = None

        # Optional JEPA EMA target encoder copies
        if self.use_ema_target:
            self.ema_views: Optional[nn.ModuleDict] = nf_dyn.create_ema_copy(self.views)
            self.ema_projectors: Optional[nn.ModuleDict] = (
                nf_dyn.create_ema_copy(self.projectors) if self.projectors is not None else None
            )
        else:
            self.ema_views = None
            self.ema_projectors = None

    # ------------------------------------------------------------------
    # View & latent packing helpers
    # ------------------------------------------------------------------

    def set_views_trainable(self, trainable: bool) -> None:
        """Freeze or unfreeze parameters of all view iPCF manifolds."""
        self.freeze_views = not trainable
        for p in self.views.parameters():
            p.requires_grad_(trainable)

    @torch.no_grad()
    def update_ema_targets(self, decay: float = 0.996) -> None:
        """Update EMA target view encoders (and projectors) when ``use_ema_target=True``."""
        if not self.use_ema_target or self.ema_views is None:
            return
        nf_dyn = _require_dynamics()
        nf_dyn.update_ema(self.ema_views, self.views, decay=decay)
        if self.ema_projectors is not None and self.projectors is not None:
            nf_dyn.update_ema(self.ema_projectors, self.projectors, decay=decay)

    def pack_latents(self, z_views: Mapping[str, torch.Tensor]) -> torch.Tensor:
        """Concatenate per-view latents ``(..., d_v)`` along the last axis."""
        return torch.cat([z_views[name] for name in self.view_names], dim=-1)

    def unpack_latents(self, z_joint: torch.Tensor) -> Dict[str, torch.Tensor]:
        """Split a joint latent tensor ``(..., sum d_v)`` back into per-view dict."""
        return {name: z_joint[..., self.view_slices[name]] for name in self.view_names}

    def encode_views(
        self,
        x_views: Mapping[str, torch.Tensor],
        use_ema: bool = False,
    ) -> Dict[str, Tuple[torch.Tensor, torch.Tensor]]:
        """Encode observations per view -> ``{name: (z_v, log_det_v)}``.

        Supports either single observations ``(B, *x_shape)`` or temporal
        sequences ``(B, T, *x_shape)`` (detected via extra leading dimension
        relative to the view's expected input rank when ``x`` has a sequence axis).
        """
        bank = self.ema_views if (use_ema and self.ema_views is not None) else self.views
        out: Dict[str, Tuple[torch.Tensor, torch.Tensor]] = {}
        for name, x in x_views.items():
            if name not in bank:
                raise KeyError(f"Unknown view {name!r}; expected one of {self.view_names}.")
            out[name] = bank[name].encode_latent(x)
        return out

    def encode_view_sequences(
        self,
        x_seq_views: Mapping[str, torch.Tensor],
        use_ema: bool = False,
    ) -> Dict[str, Tuple[torch.Tensor, torch.Tensor]]:
        """Encode temporal sequences ``(B, T, *x_shape)`` -> ``{name: ((B, T, d_v), (B, T))}``."""
        bank = self.ema_views if (use_ema and self.ema_views is not None) else self.views
        out: Dict[str, Tuple[torch.Tensor, torch.Tensor]] = {}
        for name, x_seq in x_seq_views.items():
            if name not in bank:
                raise KeyError(f"Unknown view {name!r}; expected one of {self.view_names}.")
            B, T = x_seq.shape[:2]
            flat = x_seq.reshape(B * T, *x_seq.shape[2:])
            z_flat, ld_flat = bank[name].encode_latent(flat)
            out[name] = (z_flat.view(B, T, -1), ld_flat.view(B, T))
        return out

    def decode_views(
        self, z_views: Mapping[str, torch.Tensor]
    ) -> Dict[str, torch.Tensor]:
        """Decode per-view latents ``(B, d_v)`` or trajectories ``(B, T, d_v)`` back to anatomy."""
        out: Dict[str, torch.Tensor] = {}
        for name, z in z_views.items():
            if name not in self.views:
                raise KeyError(f"Unknown view {name!r}; expected one of {self.view_names}.")
            view = self.views[name]
            if z.ndim == 3:
                B, T, d = z.shape
                dec = view.decode_latent(z.reshape(B * T, d))
                out[name] = dec.view(B, T, *dec.shape[1:])
            else:
                out[name] = view.decode_latent(z)
        return out

    # ------------------------------------------------------------------
    # Multiview shared alignment (VICReg / Barlow / InfoNCE / HSIC / ...)
    # ------------------------------------------------------------------

    def project_shared(
        self,
        z_views: Mapping[str, torch.Tensor],
        use_ema: bool = False,
    ) -> Dict[str, torch.Tensor]:
        """Project per-view latents ``(..., d_v)`` into the shared space ``(..., shared_dim)``."""
        if self.projectors is None:
            raise RuntimeError(
                "project_shared requires at least 2 views and shared_dim > 0."
            )
        projs = self.ema_projectors if (use_ema and self.ema_projectors is not None) else self.projectors
        return {name: projs[name](z_views[name]) for name in self.view_names if name in z_views}

    def alignment_loss(
        self,
        z_views: Mapping[str, torch.Tensor],
        view_masks: Optional[Mapping[str, torch.Tensor]] = None,
    ) -> torch.Tensor:
        """Compute cross-view alignment loss on projected latents (with optional missing-view masks)."""
        first_tensor = next(iter(z_views.values()))
        if self.projectors is None or self.align_method == "none" or len(z_views) < 2:
            return torch.tensor(0.0, device=first_tensor.device, dtype=first_tensor.dtype)

        proj_dict = self.project_shared(z_views)
        present = [name for name in self.view_names if name in proj_dict]
        if len(present) < 2:
            return torch.tensor(0.0, device=first_tensor.device, dtype=first_tensor.dtype)

        # Flatten leading batch/time dimensions into (N, shared_dim)
        feats = [proj_dict[n].reshape(-1, self.shared_dim) for n in present]

        if view_masks is None:
            return _dispatch_alignment_loss(feats, self.align_method, **self.align_kwargs)

        masks = [
            view_masks[n].reshape(-1).to(device=feats[0].device, dtype=torch.bool)
            for n in present
        ]
        pair_losses = []
        for i in range(len(present)):
            for j in range(i + 1, len(present)):
                paired = masks[i] & masks[j]
                if int(paired.sum().item()) < 2:
                    continue
                pair_losses.append(
                    _dispatch_alignment_loss(
                        [feats[i][paired], feats[j][paired]],
                        self.align_method,
                        **self.align_kwargs,
                    )
                )
        if not pair_losses:
            return torch.tensor(0.0, device=first_tensor.device, dtype=first_tensor.dtype)
        return torch.stack(pair_losses).mean()

    # ------------------------------------------------------------------
    # Training losses (single-step transitions & parallel sequences)
    # ------------------------------------------------------------------

    def compute_transition_loss(
        self,
        z_hist_views: Mapping[str, torch.Tensor],
        z_next_views: Mapping[str, torch.Tensor],
        dt: Optional[Union[float, int, torch.Tensor]] = None,
        action: Optional[torch.Tensor] = None,
        z_target_views: Optional[Mapping[str, torch.Tensor]] = None,
        nll_weight: float = 1.0,
        jepa_weight: float = 1.0,
        align_weight: float = 0.0,
        align_on: str = "predicted",
        jepa_loss_type: str = "smooth_l1",
        jepa_beta: float = 1.0,
        jepa_normalize: bool = False,
        dim_weights_views: Optional[Mapping[str, torch.Tensor]] = None,
        view_masks: Optional[Mapping[str, torch.Tensor]] = None,
        detach_target: bool = True,
    ) -> Dict[str, object]:
        """Compute combined conditional NLL + JEPA predictive + multiview alignment loss.

        Args:
          z_hist_views: Dict ``{view: (B, d_v) or (B, K, d_v)}``.
          z_next_views: Dict ``{view: (B, d_v)}`` observed next latent states.
          dt: Elapsed time.
          action: Optional control/covariate vector ``(B, action_dim)``.
          z_target_views: Optional EMA target latents; defaults to ``z_next_views``.
          nll_weight: Weight on exact conditional NLL (nats/dim).
          jepa_weight: Weight on JEPA predictive loss.
          align_weight: Weight on multiview alignment loss (VICReg / etc.).
          align_on: ``"predicted"`` (align predicted future latents), ``"observed"``
            (align ``z_next_views``), or ``"both"``.
          dim_weights_views: Optional per-view stretch weights ``{view: (d_v,)}``.
          view_masks: Optional per-view boolean masks ``{view: (B,)}`` for missing views.

        Returns:
          Dictionary containing ``"loss"``, ``"nll"``, ``"jepa"``, ``"align"``,
          and ``"z_pred_views"``.
        """
        nf_dyn = _require_dynamics()
        if align_on not in ("predicted", "observed", "both"):
            raise ValueError(f"align_on must be 'predicted', 'observed', or 'both', got {align_on!r}.")

        tgt_views = z_next_views if z_target_views is None else z_target_views

        if self.dynamics_mode == "joint":
            z_hist = self.pack_latents(z_hist_views)
            z_next = self.pack_latents(z_next_views)
            z_tgt = self.pack_latents(tgt_views)
            dim_w = (
                torch.cat([dim_weights_views[n] for n in self.view_names], dim=-1)
                if dim_weights_views is not None
                else None
            )
            out = nf_dyn.combined_world_model_loss(
                self.transition_flow,
                z_next=z_next,
                z_hist=z_hist,
                dt=dt,
                action=action,
                z_target=z_tgt,
                nll_weight=nll_weight,
                jepa_weight=jepa_weight,
                jepa_loss_type=jepa_loss_type,
                jepa_beta=jepa_beta,
                jepa_normalize=jepa_normalize,
                dim_weights=dim_w,
                detach_target=detach_target,
            )
            nll = out["nll"]
            jepa = out["jepa"]
            z_pred_views = self.unpack_latents(out["z_pred"])
            dyn_loss = out["loss"]
        else:
            assert self.transition_flows is not None
            nlls, jepas, z_pred_views = [], [], {}
            for name in self.view_names:
                if name not in z_hist_views or name not in z_next_views:
                    continue
                dw = dim_weights_views[name] if (dim_weights_views is not None and name in dim_weights_views) else None
                out_v = nf_dyn.combined_world_model_loss(
                    self.transition_flows[name],
                    z_next=z_next_views[name],
                    z_hist=z_hist_views[name],
                    dt=dt,
                    action=action,
                    z_target=tgt_views[name],
                    nll_weight=nll_weight,
                    jepa_weight=jepa_weight,
                    jepa_loss_type=jepa_loss_type,
                    jepa_beta=jepa_beta,
                    jepa_normalize=jepa_normalize,
                    dim_weights=dw,
                    detach_target=detach_target,
                )
                nlls.append(out_v["nll"])
                jepas.append(out_v["jepa"])
                z_pred_views[name] = out_v["z_pred"]
            nll = torch.stack(nlls).mean()
            jepa = torch.stack(jepas).mean()
            dyn_loss = float(nll_weight) * nll + float(jepa_weight) * jepa

        if float(align_weight) > 0.0 and self.projectors is not None:
            if align_on == "predicted":
                align = self.alignment_loss(z_pred_views, view_masks=view_masks)
            elif align_on == "observed":
                align = self.alignment_loss(z_next_views, view_masks=view_masks)
            else:
                align = 0.5 * (
                    self.alignment_loss(z_pred_views, view_masks=view_masks)
                    + self.alignment_loss(z_next_views, view_masks=view_masks)
                )
        else:
            align = torch.tensor(0.0, device=nll.device, dtype=nll.dtype)

        total = dyn_loss + float(align_weight) * align
        return {
            "loss": total,
            "nll": nll,
            "jepa": jepa,
            "align": align,
            "z_pred_views": z_pred_views,
        }

    def compute_sequence_loss(
        self,
        z_seq_views: Mapping[str, torch.Tensor],
        dt_seq: Optional[Union[float, int, torch.Tensor]] = None,
        action_seq: Optional[torch.Tensor] = None,
        seq_mask: Optional[torch.Tensor] = None,
        burn_in: int = 0,
        nll_weight: float = 1.0,
        jepa_weight: float = 1.0,
        align_weight: float = 0.0,
        jepa_loss_type: str = "smooth_l1",
        jepa_beta: float = 1.0,
        detach_target: bool = True,
    ) -> Dict[str, object]:
        """Parallel teacher-forced sequence loss on ``z_seq_views: {view: (B, T, d_v)}``.

        Args:
          seq_mask: Optional boolean/float mask of shape ``(B, T - 1)`` indicating
            valid transitions (e.g. for variable-length padded gait passes).
          burn_in: Number of initial transitions to exclude from loss averaging.
        """
        nf_dyn = _require_dynamics()
        first = next(iter(z_seq_views.values()))
        B, T = first.shape[:2]
        T1 = T - 1
        if T < 2:
            raise ValueError(f"z_seq_views must have T >= 2, got T={T}.")

        valid = torch.ones((B, T1), device=first.device, dtype=first.dtype)
        if burn_in > 0:
            valid[:, : min(burn_in, T1)] = 0.0
        if seq_mask is not None:
            valid = valid * seq_mask.to(device=first.device, dtype=first.dtype)
        denom = valid.sum().clamp_min(1.0)

        if self.dynamics_mode == "joint":
            z_seq = self.pack_latents(z_seq_views)
            lp = self.transition_flow.sequence_log_prob(z_seq, dt_seq=dt_seq, action_seq=action_seq)
            nll = -(lp * valid).sum() / (denom * float(self.total_latent_dim))
            z_pred = self.transition_flow.sequence_predict_mode(
                z_seq, dt_seq=dt_seq, action_seq=action_seq
            )
            z_tgt = z_seq[:, 1:, :]
            if float(jepa_weight) > 0.0:
                valid_bool = valid > 0.5
                jepa = nf_dyn.jepa_predictive_loss(
                    z_pred[valid_bool],
                    z_tgt[valid_bool],
                    loss_type=jepa_loss_type,
                    beta=jepa_beta,
                    detach_target=detach_target,
                )
            else:
                jepa = torch.tensor(0.0, device=first.device, dtype=first.dtype)
            z_pred_views = self.unpack_latents(z_pred)
        else:
            assert self.transition_flows is not None
            nlls, jepas, z_pred_views = [], [], {}
            valid_bool = valid > 0.5
            for name in self.view_names:
                z_s = z_seq_views[name]
                d_v = float(self.view_dims[name])
                lp_v = self.transition_flows[name].sequence_log_prob(
                    z_s, dt_seq=dt_seq, action_seq=action_seq
                )
                nlls.append(-(lp_v * valid).sum() / (denom * d_v))
                zp_v = self.transition_flows[name].sequence_predict_mode(
                    z_s, dt_seq=dt_seq, action_seq=action_seq
                )
                z_pred_views[name] = zp_v
                if float(jepa_weight) > 0.0:
                    jepas.append(
                        nf_dyn.jepa_predictive_loss(
                            zp_v[valid_bool],
                            z_s[:, 1:, :][valid_bool],
                            loss_type=jepa_loss_type,
                            beta=jepa_beta,
                            detach_target=detach_target,
                        )
                    )
            nll = torch.stack(nlls).mean()
            jepa = (
                torch.stack(jepas).mean()
                if jepas
                else torch.tensor(0.0, device=first.device, dtype=first.dtype)
            )

        if float(align_weight) > 0.0 and self.projectors is not None:
            valid_bool = valid > 0.5
            pred_masked = {n: z_pred_views[n][valid_bool] for n in self.view_names}
            align = self.alignment_loss(pred_masked)
        else:
            align = torch.tensor(0.0, device=first.device, dtype=first.dtype)

        loss = float(nll_weight) * nll + float(jepa_weight) * jepa + float(align_weight) * align
        return {
            "loss": loss,
            "nll": nll,
            "jepa": jepa,
            "align": align,
            "z_pred_views": z_pred_views,
        }

    # ------------------------------------------------------------------
    # Clinical & scientific readouts (Section 2.3)
    # ------------------------------------------------------------------

    def _resolve_lock_dims_joint(
        self, trait_dims: Optional[Union[Sequence[int], Mapping[str, Sequence[int]]]]
    ) -> Optional[List[int]]:
        if trait_dims is None:
            return None
        if isinstance(trait_dims, Mapping):
            locked: List[int] = []
            for name, dims in trait_dims.items():
                if name not in self.view_slices:
                    raise KeyError(f"Unknown view {name!r} in trait_dims.")
                start = self.view_slices[name].start
                locked.extend(start + int(i) for i in dims)
            return locked
        return [int(i) for i in trait_dims]

    def counterfactual_rollout(
        self,
        steps: int,
        x_init_views: Optional[Mapping[str, torch.Tensor]] = None,
        z_init_views: Optional[Mapping[str, torch.Tensor]] = None,
        dt: Optional[Union[float, int, torch.Tensor]] = None,
        actions: Optional[torch.Tensor] = None,
        mode: str = "deterministic",
        temperature: float = 1.0,
        trait_dims: Optional[Union[Sequence[int], Mapping[str, Sequence[int]]]] = None,
        decode: bool = True,
        return_log_probs: bool = True,
    ) -> Dict[str, object]:
        """Individualized counterfactual rollout with optional trait-contour locking and anatomical decoding.

        Provide either ``z_init_views`` or ``x_init_views``. Static morphological
        ``trait_dims`` (either ``{view: [idx, ...]}`` or flat indices) are held
        fixed to the individual's baseline coordinates while state contours evolve
        under counterfactual conditions ``(dt, actions)``.

        Returns:
          Dictionary with ``"z_traj"`` (``{view: (B, steps, d_v)}``),
          ``"x_traj"`` (``{view: (B, steps, *x_shape)}`` if ``decode=True`` else None),
          and ``"log_probs"`` (tensor ``(B, steps)`` in joint mode or per-view dict
          in ``per_view`` mode, if ``return_log_probs=True``).
        """
        if (x_init_views is None) == (z_init_views is None):
            raise ValueError("Provide exactly one of x_init_views or z_init_views.")

        if z_init_views is None:
            assert x_init_views is not None
            enc = self.encode_views(x_init_views)
            z0_views = {n: enc[n][0] for n in enc}
        else:
            z0_views = dict(z_init_views)

        if self.dynamics_mode == "joint":
            z0_joint = self.pack_latents(z0_views)
            lock_joint = self._resolve_lock_dims_joint(trait_dims)
            res = self.transition_flow.rollout(
                z0_joint,
                steps=steps,
                dt=dt,
                actions=actions,
                mode=mode,
                temperature=temperature,
                lock_dims=lock_joint,
                return_log_probs=return_log_probs,
            )
            if return_log_probs:
                z_traj_joint, log_probs = res
            else:
                z_traj_joint, log_probs = res, None
            z_traj_views = self.unpack_latents(z_traj_joint)
        else:
            assert self.transition_flows is not None
            z_traj_views = {}
            log_probs_dict: Dict[str, torch.Tensor] = {}
            for name in self.view_names:
                if name not in z0_views:
                    continue
                if isinstance(trait_dims, Mapping):
                    lock_v = trait_dims.get(name)
                elif len(self.view_names) == 1:
                    lock_v = trait_dims
                else:
                    lock_v = None
                res_v = self.transition_flows[name].rollout(
                    z0_views[name],
                    steps=steps,
                    dt=dt,
                    actions=actions,
                    mode=mode,
                    temperature=temperature,
                    lock_dims=lock_v,
                    return_log_probs=return_log_probs,
                )
                if return_log_probs:
                    z_traj_views[name], log_probs_dict[name] = res_v
                else:
                    z_traj_views[name] = res_v
            log_probs = log_probs_dict if return_log_probs else None

        x_traj_views = self.decode_views(z_traj_views) if decode else None
        return {
            "z_traj": z_traj_views,
            "x_traj": x_traj_views,
            "log_probs": log_probs,
        }

    def predictive_surprise(
        self,
        z_hist_views: Optional[Mapping[str, torch.Tensor]] = None,
        x_hist_views: Optional[Mapping[str, torch.Tensor]] = None,
        z_next_views: Optional[Mapping[str, torch.Tensor]] = None,
        x_next_views: Optional[Mapping[str, torch.Tensor]] = None,
        dt: Optional[Union[float, int, torch.Tensor]] = None,
        action: Optional[torch.Tensor] = None,
        log_det_next_views: Optional[Mapping[str, torch.Tensor]] = None,
        logdet_M_next_views: Optional[Mapping[str, torch.Tensor]] = None,
        compute_pullback: bool = False,
        pullback_batch_size: int = 16,
        per_dim: bool = True,
    ) -> Dict[str, object]:
        """Exact predictive normative surprise ``-log p_M(x_{t+dt} | z_{t-k:t}, dt, a_t)``.

        Can operate directly on raw follow-up observations ``x_next_views`` or on
        pre-encoded ``z_next_views`` (with optional precomputed ``log_det_next_views``
        and ``logdet_M_next_views``). When ``compute_pullback=True`` and
        ``logdet_M_next_views`` is omitted, computes exact pullback metrics
        ``M(u_{t+dt})`` using each view's ``compute_pullback_metrics`` and
        ``factorize_pullback_metric``.
        """
        nf_dyn = _require_dynamics()
        if (z_hist_views is None) == (x_hist_views is None):
            raise ValueError("Provide exactly one of z_hist_views or x_hist_views.")
        if (z_next_views is None) == (x_next_views is None):
            raise ValueError("Provide exactly one of z_next_views or x_next_views.")

        if z_hist_views is None:
            assert x_hist_views is not None
            enc_h = self.encode_views(x_hist_views)
            z_h = {n: enc_h[n][0] for n in enc_h}
        else:
            z_h = dict(z_hist_views)

        ld_map: Dict[str, torch.Tensor] = dict(log_det_next_views) if log_det_next_views is not None else {}
        ldM_map: Dict[str, torch.Tensor] = dict(logdet_M_next_views) if logdet_M_next_views is not None else {}

        if z_next_views is None:
            assert x_next_views is not None
            enc_n = self.encode_views(x_next_views)
            z_n = {n: enc_n[n][0] for n in enc_n}
            for n in enc_n:
                if n not in ld_map:
                    ld_map[n] = enc_n[n][1]
        else:
            z_n = dict(z_next_views)

        if compute_pullback:
            rpcf = _require_riemannian_pcf()
            for name in z_n:
                if name in ldM_map:
                    continue
                view = self.views[name]
                if x_next_views is not None and name in x_next_views and hasattr(view, "encode_bottleneck"):
                    u_next = view.encode_bottleneck(x_next_views[name])
                else:
                    u_next = _decode_latent_to_bottleneck(view, z_n[name])
                M_next = view.compute_pullback_metrics(u_next, batch_size=pullback_batch_size)
                _, _, ldm, _ = rpcf.factorize_pullback_metric(M_next, dtype=z_n[name].dtype)
                ldM_map[name] = ldm.to(device=z_n[name].device)

        if self.dynamics_mode == "joint":
            z_h_joint = self.pack_latents(z_h)
            z_n_joint = self.pack_latents(z_n)
            # Product manifold log-volumes add across views
            ld_total = (
                sum(ld_map[n] for n in self.view_names)
                if all(n in ld_map for n in self.view_names)
                else None
            )
            ldM_total = (
                sum(ldM_map[n] for n in self.view_names)
                if all(n in ldM_map for n in self.view_names)
                else None
            )
            return nf_dyn.predictive_surprise(
                self.transition_flow,
                z_next=z_n_joint,
                z_hist=z_h_joint,
                dt=dt,
                action=action,
                log_det_flow=ld_total,
                logdet_M=ldM_total,
                per_dim=per_dim,
            )

        assert self.transition_flows is not None
        per_view: Dict[str, Dict[str, torch.Tensor]] = {}
        for name in self.view_names:
            if name not in z_h or name not in z_n:
                continue
            per_view[name] = nf_dyn.predictive_surprise(
                self.transition_flows[name],
                z_next=z_n[name],
                z_hist=z_h[name],
                dt=dt,
                action=action,
                log_det_flow=ld_map.get(name),
                logdet_M=ldM_map.get(name),
                per_dim=per_dim,
            )
        # Aggregate joint summary across available views
        keys = ("predictive_surprise", "static_surprise", "information_gain")
        agg = {k: torch.stack([per_view[n][k] for n in per_view], dim=0).mean(dim=0) for k in keys}
        agg["per_view"] = per_view
        return agg

    @torch.no_grad()
    def trajectory_biomarkers(
        self,
        z_traj_views: Mapping[str, torch.Tensor],
        u_traj_views: Optional[Mapping[str, torch.Tensor]] = None,
        stretches_views: Optional[Mapping[str, torch.Tensor]] = None,
        M_traj_views: Optional[Mapping[str, torch.Tensor]] = None,
        compute_pullback: bool = False,
        num_substeps: int = 1,
    ) -> Dict[str, Dict[str, torch.Tensor]]:
        """Compute Riemannian trajectory biomarkers per view along latent trajectories.

        For each view with trajectory ``z_traj`` of shape ``(B, T, d_v)`` or ``(T, d_v)``:
          * Always reports Euclidean latent path length and straightness/tortuosity.
          * When ``stretches_views[name]`` is provided: reports closed-form
            ``stretch_path_length``, ``stretch_step_lengths``, ``stretch_per_dim``,
            and stretch-weighted ``straightness`` / ``tortuosity``.
          * When ``M_traj_views[name]`` is provided or ``compute_pullback=True``:
            reports exact Riemannian ``pullback_path_length``,
            ``pullback_step_lengths``, ``pullback_chord_length``, and pullback
            ``pullback_straightness`` / ``pullback_tortuosity``.
        """
        nf_dyn = _require_dynamics()
        results: Dict[str, Dict[str, torch.Tensor]] = {}

        for name, z_traj in z_traj_views.items():
            if name not in self.views:
                raise KeyError(f"Unknown view {name!r}; expected one of {self.view_names}.")
            view = self.views[name]
            d_v = z_traj.shape[-1]
            ones = torch.ones(d_v, device=z_traj.device, dtype=z_traj.dtype)
            lat_len, lat_steps = nf_dyn.stretch_weighted_path_length(
                z_traj, ones, return_steps=True
            )
            lat_chord = torch.linalg.norm(z_traj[..., -1, :] - z_traj[..., 0, :], dim=-1)
            lat_st = nf_dyn.trajectory_straightness(lat_len, lat_chord)
            entry: Dict[str, torch.Tensor] = {
                "latent_path_length": lat_len,
                "latent_step_lengths": lat_steps,
                "latent_chord_length": lat_chord,
                "latent_straightness": lat_st["straightness"],
                "latent_tortuosity": lat_st["tortuosity"],
            }

            if stretches_views is not None and name in stretches_views:
                s_v = stretches_views[name]
                s_len, s_steps, s_per_dim = nf_dyn.stretch_weighted_path_length(
                    z_traj, s_v, return_steps=True, return_per_dim=True
                )
                # Endpoint chord weighted by endpoint mean stretch
                endpoints = torch.stack([z_traj[..., 0, :], z_traj[..., -1, :]], dim=-2)
                if s_v.ndim == z_traj.ndim:
                    s_end = torch.stack([s_v[..., 0, :], s_v[..., -1, :]], dim=-2)
                else:
                    s_end = s_v
                s_chord = nf_dyn.stretch_weighted_path_length(endpoints, s_end)
                s_st = nf_dyn.trajectory_straightness(s_len, s_chord)
                entry.update(
                    {
                        "stretch_path_length": s_len,
                        "stretch_step_lengths": s_steps,
                        "stretch_per_dim": s_per_dim,
                        "stretch_chord_length": s_chord,
                        "stretch_straightness": s_st["straightness"],
                        "stretch_tortuosity": s_st["tortuosity"],
                    }
                )

            has_M = M_traj_views is not None and name in M_traj_views
            if has_M or compute_pullback:
                if u_traj_views is not None and name in u_traj_views:
                    u_traj = u_traj_views[name]
                else:
                    if z_traj.ndim == 3:
                        B, T, d = z_traj.shape
                        u_traj = _decode_latent_to_bottleneck(
                            view, z_traj.reshape(B * T, d)
                        ).view(B, T, d)
                    else:
                        u_traj = _decode_latent_to_bottleneck(view, z_traj)

                if has_M:
                    M_v = M_traj_views[name]
                    pb_len, pb_steps = nf_dyn.pullback_path_length(
                        u_traj, M_traj=M_v, return_steps=True
                    )
                    u_end = torch.stack([u_traj[..., 0, :], u_traj[..., -1, :]], dim=-2)
                    M_end = torch.stack([M_v[..., 0, :, :], M_v[..., -1, :, :]], dim=-3)
                    pb_chord = nf_dyn.pullback_path_length(u_end, M_traj=M_end)
                else:
                    dec = _get_ambient_decoder(view)
                    pb_len, pb_steps = nf_dyn.pullback_path_length(
                        u_traj, decoder=dec, num_substeps=num_substeps, return_steps=True
                    )
                    u_end = torch.stack([u_traj[..., 0, :], u_traj[..., -1, :]], dim=-2)
                    pb_chord = nf_dyn.pullback_path_length(
                        u_end, decoder=dec, num_substeps=num_substeps
                    )

                pb_st = nf_dyn.trajectory_straightness(pb_len, pb_chord)
                entry.update(
                    {
                        "pullback_path_length": pb_len,
                        "pullback_step_lengths": pb_steps,
                        "pullback_chord_length": pb_chord,
                        "pullback_straightness": pb_st["straightness"],
                        "pullback_tortuosity": pb_st["tortuosity"],
                    }
                )

            results[name] = entry
        return results

    # ------------------------------------------------------------------
    # Checkpointing
    # ------------------------------------------------------------------

    def save_checkpoint(self, path: Union[str, Path], extra: Optional[dict] = None) -> None:
        blob = {
            "view_names": list(self.view_names),
            "views": {name: _serialize_view(self.views[name]) for name in self.view_names},
            "world_cfg": {
                "dynamics_mode": self.dynamics_mode,
                "shared_dim": self.shared_dim,
                "align_hidden": self.align_hidden,
                "align_method": self.align_method,
                "align_kwargs": self.align_kwargs,
                "freeze_views": self.freeze_views,
                "use_ema_target": self.use_ema_target,
                **self.dynamics_cfg,
            },
            "transition_flow_sd": (
                {k: v.detach().cpu() for k, v in self.transition_flow.state_dict().items()}
                if self.transition_flow is not None
                else None
            ),
            "transition_flows_sd": (
                {
                    name: {k: v.detach().cpu() for k, v in mod.state_dict().items()}
                    for name, mod in self.transition_flows.items()
                }
                if self.transition_flows is not None
                else None
            ),
            "projectors_sd": (
                {k: v.detach().cpu() for k, v in self.projectors.state_dict().items()}
                if self.projectors is not None
                else None
            ),
            "ema_views_sd": (
                {k: v.detach().cpu() for k, v in self.ema_views.state_dict().items()}
                if self.ema_views is not None
                else None
            ),
            "ema_projectors_sd": (
                {k: v.detach().cpu() for k, v in self.ema_projectors.state_dict().items()}
                if self.ema_projectors is not None
                else None
            ),
        }
        if extra:
            blob["extra"] = extra
        p = Path(path)
        p.parent.mkdir(parents=True, exist_ok=True)
        torch.save(blob, str(p))

    @classmethod
    def load_checkpoint(
        cls, path: Union[str, Path], map_location="cpu"
    ) -> "InvertibleRiemannianWorldModel":
        blob = torch.load(str(path), map_location=map_location, weights_only=False)
        views = {name: _deserialize_view(blob["views"][name]) for name in blob["view_names"]}
        model = cls(views=views, **blob["world_cfg"])
        if blob["transition_flow_sd"] is not None and model.transition_flow is not None:
            model.transition_flow.load_state_dict(blob["transition_flow_sd"])
        if blob["transition_flows_sd"] is not None and model.transition_flows is not None:
            for name, sd in blob["transition_flows_sd"].items():
                model.transition_flows[name].load_state_dict(sd)
        if blob["projectors_sd"] is not None and model.projectors is not None:
            model.projectors.load_state_dict(blob["projectors_sd"])
        if blob["ema_views_sd"] is not None and model.ema_views is not None:
            model.ema_views.load_state_dict(blob["ema_views_sd"])
        if blob["ema_projectors_sd"] is not None and model.ema_projectors is not None:
            model.ema_projectors.load_state_dict(blob["ema_projectors_sd"])
        return model
