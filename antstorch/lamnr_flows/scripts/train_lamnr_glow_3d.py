"""
train_lamnr_glow_3d.py
======================
3D LAMNr Glow trainer — thin subclass of BaseLAMNrTrainer.

This script retains only 3D-specific concerns:
  - CLI argument definitions (adds --D, --spatial-dims)
  - 3D volumetric data loading via build_loaders_from_globs_3d()
  - LAMNrGlow3DTrainer.build_models()  → create_glow_normalizing_flow_model_3d
  - LAMNrGlow3DTrainer.extract_view()  → 3D volume view extraction + --intensity

``--intensity 0mean`` (or ``none``) keeps absolute intensities (e.g. CT in
HU): it disables the ANTs augmentation and the per-image min-max
(ImageDataset ``normalize_intensity=False``) and, for ``0mean``,
standardizes each view with statistics fit on the training batches.

All shared logic (training loop, gradient accumulation, alignment losses,
memory management, checkpoint save/load) lives in train_lamnr_glow_base.py.
"""

from __future__ import annotations

import argparse
import gc
import shutil
from concurrent.futures import ThreadPoolExecutor
from multiprocessing import Value
from pathlib import Path
from typing import List, Optional

import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader
from tqdm.auto import tqdm

import ants
import antstorch
import antsnormflows as nf

from torch.utils.data.distributed import DistributedSampler

from antstorch.lamnr_flows.core.train_lamnr_glow_base import (
    BaseLAMNrTrainer,
    add_stability_args,
    add_pcf_args,
    add_pcf_grad_clip_args,
    GlowDataParallel,
    GlowDDP,
    GlowStepWrapper,
    _check_hw_divisible,
    _extract_views_from_batch,
    set_deterministic,
    to01,
)


# ---------------------------------------------------------------------------
# 3D data loader
# ---------------------------------------------------------------------------

def build_loaders_from_globs_3d(
    view_specs,
    H, W, D,
    train_samples, val_samples,
    batch, num_workers,
    val_frac: float,
    subject_limit: Optional[int],
    do_aug: bool = True,
    aug_schedules=None,
    disable_aug_anneal: bool = False,
    seed: int = 0,
    split_seed: Optional[int] = None,
    is_ddp: bool = False,
    rank: int = 0,
    world_size: int = 1,
    intensity: str = "to01",
    channels_per_view: int = 1,
    split_manifest=None,
    allow_missing: bool = False,
):
    """Load 3D ANTs volumes for multi-view training."""
    if channels_per_view != 1 or split_manifest:
        from antstorch.lamnr_flows.core.image_channel_loaders import build_channel_loaders
        return build_channel_loaders(
            view_specs=view_specs, size=(H, W, D),
            train_samples=train_samples, val_samples=val_samples, batch=batch,
            num_workers=num_workers, val_frac=val_frac, subject_limit=subject_limit,
            channels_per_view=channels_per_view, split_manifest=split_manifest,
            allow_missing=allow_missing,
            do_aug=do_aug, aug_schedules=aug_schedules, disable_aug_anneal=disable_aug_anneal,
            seed=seed, split_seed=split_seed, is_ddp=is_ddp, rank=rank, world_size=world_size,
            intensity=intensity)
    raw_intensity = str(intensity).lower() != "to01"
    if raw_intensity:
        do_aug = False

    def _expand_globs_per_view(view_specs):
        import glob, os
        per_view_files = []
        for spec in view_specs:
            files = []
            for g in spec:
                g = os.path.expanduser(g)
                files.extend(sorted(glob.glob(g)))
            per_view_files.append([Path(f) for f in files])
        return per_view_files

    def _group_by_subject(per_view_files):
        import re
        from collections import defaultdict
        n_views     = len(per_view_files)
        subj_to_files = [defaultdict(list) for _ in range(n_views)]

        def _key(p: Path):
            match = re.search(r"(sub-[a-zA-Z0-9]+)", str(p))
            return match.group(1) if match else p.parent.name

        for vi, files in enumerate(per_view_files):
            for f in files:
                subj_to_files[vi][_key(f)].append(f)

        common = set(subj_to_files[0].keys())
        for vi in range(1, n_views):
            common &= set(subj_to_files[vi].keys())

        subj_map = {}
        for s in sorted(common):
            per_view_lists = []
            for vi in range(n_views):
                flist = sorted(subj_to_files[vi][s])
                if not flist:
                    break
                per_view_lists.append(flist)
            if len(per_view_lists) == n_views:
                subj_map[s] = list(zip(*per_view_lists))
        return subj_map

    def _read_volume(path: Path, H: int, W: int, D: int):
        img = ants.image_read(str(path))
        resize_factor = min(
            float(H) / img.shape[0],
            float(W) / img.shape[1],
            float(D) / img.shape[2],
        )
        spacing = (
            img.spacing[0] / resize_factor,
            img.spacing[1] / resize_factor,
            img.spacing[2] / resize_factor,
        )
        img = ants.resample_image(img, spacing, use_voxels=False, interp_type=0)
        img = ants.pad_or_crop_image_to_size(img, (H, W, D))
        return img

    per_view_files  = _expand_globs_per_view(view_specs)
    per_subj        = _group_by_subject(per_view_files)
    subjects        = list(sorted(per_subj.keys()))
    if subject_limit and subject_limit > 0:
        subjects = subjects[: int(subject_limit)]

    def _load_subject(s):
        return [
            [_read_volume(Path(f), H, W, D) for f in sample]
            for sample in per_subj[s]
        ]

    if num_workers > 0:
        if rank == 0:
            print(f"[info] Loading {len(subjects)} subjects using {num_workers} threads…")
        with ThreadPoolExecutor(max_workers=num_workers) as ex:
            images_by_subject = list(
                tqdm(ex.map(_load_subject, subjects), total=len(subjects),
                     desc="Loading 3D", disable=(rank != 0))
            )
    else:
        images_by_subject = [
            _load_subject(s) for s in tqdm(subjects, desc="Loading 3D", disable=(rank != 0))
        ]

    if not images_by_subject:
        raise RuntimeError("No 3D images assembled from --view globs.")

    n_subj = len(images_by_subject)
    rng    = np.random.default_rng(seed if split_seed is None else int(split_seed))
    idx    = np.arange(n_subj)
    rng.shuffle(idx)
    n_val  = min(max(0, int(round(float(val_frac) * n_subj))), n_subj - 1)
    val_set = set(idx[:n_val].tolist())

    images_train = [s for si, subj in enumerate(images_by_subject)
                    if si not in val_set for s in subj]
    images_val   = [s for si, subj in enumerate(images_by_subject)
                    if si in val_set for s in subj]
    if not images_train:
        raise RuntimeError("Split produced an empty training set.")

    tmpl = images_train[0][0]

    if aug_schedules and not disable_aug_anneal:
        sched = antstorch.MultiParamScheduler(antstorch.parse_schedules(aug_schedules))
        def aug_sched_fn(step: int):
            return sched.step(step)
    else:
        aug_sched_fn = None

    global_step = Value("i", 0)

    train_ds = antstorch.ImageDataset(
        images=images_train, template=tmpl, channels_per_view=1,
        do_data_augmentation=do_aug,
        data_augmentation_transform_type="affineAndDeformation",
        data_augmentation_sd_affine=0.05,
        data_augmentation_sd_deformation=10.0,
        data_augmentation_noise_model="additivegaussian",
        data_augmentation_noise_parameters=(0.0, 0.05),
        data_augmentation_sd_simulated_bias_field=0.00000001,
        data_augmentation_sd_histogram_warping=0.025,
        number_of_samples=int(train_samples),
        aug_scheduler=aug_sched_fn,
        normalize_intensity=not raw_intensity,
    )
    train_ds.global_step_ref = global_step

    val_ds = antstorch.ImageDataset(
        # val_frac=0.0 (or any rounding that yields zero held-out subjects)
        # means "no split requested" -- reuse the *entire* training pool
        # for validation instead of an arbitrary single subject, so the
        # eval/bpd metric reflects performance across all available data
        # (still meaningful when combined with heavy augmentation: train
        # and val draw independent augmented realizations of the same
        # images, since val's sd_* below are 0, so val scores near-clean
        # reconstructions of every subject rather than one noisy sample).
        images=(images_val if images_val else images_train),
        template=tmpl, channels_per_view=1,
        do_data_augmentation=not raw_intensity,
        normalize_intensity=not raw_intensity,
        data_augmentation_transform_type="affineAndDeformation",
        data_augmentation_sd_affine=0.0,
        data_augmentation_sd_deformation=0.0,
        data_augmentation_noise_model="additivegaussian",
        data_augmentation_noise_parameters=(0.0, 0.0),
        data_augmentation_sd_simulated_bias_field=0.0,
        data_augmentation_sd_histogram_warping=0.0,
        number_of_samples=int(val_samples),
    )

    if torch.cuda.is_available():
        dev_type = "cuda"
    elif torch.backends.mps.is_available():
        dev_type = "mps"
    else:
        dev_type = "cpu"
    use_pin_memory = (dev_type == "cuda")

    # Under DDP, each rank must see a disjoint shard of the (virtual,
    # number_of_samples-long) training indices, or every rank redundantly
    # trains on identical data each step -- DistributedSampler handles the
    # sharding; shuffle=True is passed to the sampler instead of the
    # DataLoader (the two are mutually exclusive). train_ds itself still
    # holds the full image pool on every rank (ImageDataset draws random
    # augmented samples from that pool per index), so this only shards
    # *which indices* each rank iterates, not the underlying data held in
    # memory. The val_loader is left unsharded/unchanged: only rank 0 runs
    # _run_eval (see train()), so other ranks simply never touch it.
    train_sampler = (
        DistributedSampler(
            train_ds, num_replicas=world_size, rank=rank, shuffle=True, seed=seed,
        )
        if is_ddp else None
    )
    train_loader = DataLoader(
        train_ds, batch_size=batch,
        shuffle=(train_sampler is None),
        sampler=train_sampler,
        num_workers=num_workers, pin_memory=use_pin_memory,
    )
    val_loader = DataLoader(
        val_ds, batch_size=min(16, batch), shuffle=False,
        num_workers=max(0, num_workers // 2), pin_memory=use_pin_memory,
    )
    return train_loader, val_loader, global_step


# ---------------------------------------------------------------------------
# 3D Trainer subclass
# ---------------------------------------------------------------------------

class LAMNrGlow3DTrainer(BaseLAMNrTrainer):
    """
    3D-specific subclass of BaseLAMNrTrainer.

    Overrides
    ---------
    build_models  → create_glow_normalizing_flow_model_2d or _3d depending on --spatial-dims
    build_loaders → build_loaders_from_globs_3d (full volumetric loading)
    extract_view  → handles (B, V, C, H, W, D) or standard channel-interleaved batches
    cleanup_checkpoints → 3D milestone = every 20 000 iterations + disk-space alert
    """

    def build_models(self, args) -> List[nn.Module]:
        try:
            from antstorch import create_glow_normalizing_flow_model_3d
        except Exception:
            create_glow_normalizing_flow_model_3d = None

        dev         = self.dev
        input_shape = self.input_shape
        models      = []

        for vi in range(args.num_views):
            if create_glow_normalizing_flow_model_3d is None:
                raise RuntimeError(
                    "antstorch.create_glow_normalizing_flow_model_3d not available; "
                    "update antstorch."
                )
            m = create_glow_normalizing_flow_model_3d(
                input_shape=input_shape, L=args.L, K=args.K,
                hidden_channels=args.hidden, base=args.base,
                glowbase_logscale_factor=args.glowbase_logscale_factor,
                glowbase_min_log=args.glowbase_min_log,
                glowbase_max_log=args.glowbase_max_log,
                split_mode="channel", scale=True, scale_map=args.scale_map,
                leaky=0.0, net_actnorm=bool(args.net_actnorm), scale_cap=args.scale_cap,
                actnorm_scale_cap=args.actnorm_scale_cap,
                legacy_conv_cap=args.legacy_conv_cap,
                grad_checkpoint={"auto": None, "on": True, "off": False}[args.grad_checkpoint],
            )

            m = m.to(dev).float().train()
            # Cast any non-float32 parameters
            for name, p in m.named_parameters():
                if p.dtype != torch.float32:
                    print(f"[warn] casting param {name} {p.dtype} → float32")
                    p.data = p.data.float()

            # Force ActNorm init on device. Under DDP every rank runs this
            # with the same seed on the same dummy shape, so each rank's
            # ActNorm buffers start identical before wrapping -- and DDP's
            # constructor broadcasts rank 0's params to all ranks anyway,
            # so this is belt-and-suspenders, not a correctness requirement.
            with torch.no_grad():
                dummy_shape = (1, *input_shape)
                dummy       = torch.randn(dummy_shape, device=dev, dtype=torch.float32)
                if self.rank == 0:
                    print(f"[init] Initializing ActNorm for view {vi} on {dev}…")
                try:
                    _ = m.log_prob(dummy)
                except Exception as e:
                    print(f"[warn] ActNorm init warning view {vi}: {e}")
                del dummy
                gc.collect()

            if not hasattr(m, "input_shape"):
                m.input_shape = input_shape

            if self.is_ddp:
                if self.rank == 0:
                    print(f"[info] Wrapping view {vi} in DistributedDataParallel "
                          f"(world_size={self.world_size}, device={dev})")
                models.append(
                    GlowDDP(
                        GlowStepWrapper(
                            m,
                            alignment_latents=args.alignment_latents,
                            alignment_pool_size=args.alignment_pool_size,
                        ),
                        device_ids=[self.local_rank],
                        output_device=self.local_rank,
                    )
                )
            elif torch.cuda.device_count() > 1 and len(args.devices.split(",")) > 1:
                print(f"[info] Wrapping view {vi} in DataParallel on {args.devices}")
                device_ids = [int(d.split(":")[-1]) for d in args.devices.split(",")]
                models.append(GlowDataParallel(
                    GlowStepWrapper(
                        m,
                        alignment_latents=args.alignment_latents,
                        alignment_pool_size=args.alignment_pool_size,
                    ),
                    device_ids=device_ids,
                ))
            else:
                models.append(m)

        return models

    def build_loaders(self, args):
        train_loader, val_loader, global_step = build_loaders_from_globs_3d(
            view_specs=args.view,
            channels_per_view=getattr(args, "channels_per_view", 1),
            split_manifest=getattr(args, "split_manifest", None),
            allow_missing=getattr(args, "allow_missing", False),
            H=args.H, W=args.W, D=args.D,
            train_samples=args.train_samples,
            val_samples=args.val_samples,
            batch=args.batch,
            num_workers=args.num_workers,
            val_frac=float(args.val_frac),
            subject_limit=(args.subject_limit if args.subject_limit > 0 else None),
            do_aug=True,
            intensity=str(getattr(args, "intensity", "to01")),
            aug_schedules=(args.aug_schedules if not args.disable_aug_anneal else None),
            disable_aug_anneal=args.disable_aug_anneal,
            seed=args.seed,
            split_seed=getattr(args, "split_seed", None),
            is_ddp=self.is_ddp,
            rank=self.rank,
            world_size=self.world_size,
        )
        sample_views = _extract_views_from_batch(next(iter(train_loader)), num_views=args.num_views)
        counts = [int(view.shape[1]) for view in sample_views]
        if len(set(counts)) != 1:
            raise ValueError(f"All 3D views must have equal channel counts: {counts}")
        C = counts[0]
        if args.spatial_dims == 2:
            self.input_shape = (C, args.H, args.W)
        else:
            self.input_shape = (C, args.H, args.W, args.D)
        args.C           = C
        args.channels    = C
        args.input_shape = self.input_shape
        from antstorch.lamnr_flows.core.image_channel_loaders import record_channel_selection
        record_channel_selection(args, getattr(train_loader, "dataset", None),
                                 getattr(val_loader, "dataset", None), self.rank)
        return train_loader, val_loader, global_step

    def extract_view(
        self, batch: object, vi: int, dev: torch.device
    ) -> torch.Tensor:
        """
        Extract view vi from a 3D batch and guarantee strict 5D format (B, 1, H, W, D)
        required by multi-scale Glow 3D coupling and squeeze operations.
        """
        if isinstance(batch, dict) and "views" in batch:
            x_v = batch["views"][vi].to(dev)
        elif torch.is_tensor(batch):
            x_v = batch[:, vi : vi + 1, ...].to(dev, dtype=self.model_dtype)
        else:
            xs  = _extract_views_from_batch(batch, num_views=self.args.num_views)
            x_v = xs[vi].to(dev)
            
            # --- ALIGNEMENT DIMENSIONNEL GLOW 3D ---
            # Si le déballage de la liste renvoie (B, H, W, D), 
            # on injecte le canal C=1 à l'index 1 -> (B, 1, H, W, D)
            if x_v.ndim == 4:
                x_v = x_v.unsqueeze(1)
            # ----------------------------------------
            
        return self.apply_intensity(x_v.to(dtype=torch.float32), vi, to01_fn=to01)

    def cleanup_checkpoints(self, keep_every: Optional[int] = None) -> None:
        """
        3D variant — milestone interval (defaults to args.eval_interval, so
        every saved checkpoint is kept; see base class docstring for why) +
        disk-space warning, since 3D checkpoints are large.
        """
        if keep_every is None:
            keep_every = (
                int(getattr(self.args, "keep_every", 0) or 0)
                or int(getattr(self.args, "eval_interval", 1000))
                or 1000
            )
        for f in self.run_dir.glob("training_state_it*.pt"):
            try:
                it_num = int(f.stem.split("it")[-1])
                if it_num % keep_every != 0:
                    f.unlink()
            except (ValueError, IndexError):
                continue
        # Alert if less than 50 GB remaining (3D checkpoints are large)
        total, used, free = shutil.disk_usage(self.run_dir)
        free_gb = free // (2 ** 30)
        if free_gb < 50:
            print(f"[DISK ALERT] Only {free_gb} GB remaining on partition!")


# ---------------------------------------------------------------------------
# main
# ---------------------------------------------------------------------------

def _build_args(argv=None) -> argparse.Namespace:
    ap = argparse.ArgumentParser("LAMNr Glow 3D trainer")

    # Input data
    ap.add_argument("--view", action="append", nargs="+", required=True,
        help="Path patterns for each modality. Use one --view per modality.")
    ap.add_argument("--channels-per-view", type=int, default=1,
        help="Group consecutive --view inputs as ordered channels of each model view.")
    ap.add_argument("--split-manifest", type=str, default=None,
        help="CSV with subject_id and training/validation/testing split; testing is excluded.")
    ap.add_argument("--allow-missing", action="store_true",
        help="Explicitly skip incomplete channel sets instead of failing.")
    ap.add_argument("--check-data", action="store_true",
        help="Build/check loaders without creating a model or launching training.")
    ap.add_argument("--H", type=int, default=128, help="Target height (voxels).")
    ap.add_argument("--W", type=int, default=128, help="Target width  (voxels).")
    ap.add_argument("--D", type=int, default=128, help="Target depth  (voxels, 3D only).")
    ap.add_argument("--spatial-dims", type=int, choices=[2, 3], default=2,
        help="2 = independent-slice training, 3 = full volumetric training.")

    # Architecture
    ap.add_argument("--L", type=int, default=4)
    ap.add_argument("--K", type=int, nargs="+", default=[32])
    ap.add_argument("--hidden", type=int, nargs="+", default=[96])
    ap.add_argument("--base", type=str, default="glow", choices=["glow", "diag"])
    ap.add_argument("--glowbase-logscale-factor", type=float, default=3.0)
    ap.add_argument("--glowbase-min-log",         type=float, default=-5.0)
    ap.add_argument("--glowbase-max-log",         type=float, default=5.0)
    ap.add_argument("--scale-map", default="tanh",
        choices=["tanh", "exp", "sigmoid", "sigmoid_inv"])
    ap.add_argument("--scale-cap",   type=float, default=2.0)
    ap.add_argument("--actnorm-scale-cap", type=float, default=None,
        help="Log-scale clamp for the per-block ActNorm layers. Defaults to "
             "--scale-cap. With deep multiscale flows (L*K blocks, one ActNorm "
             "each), even --scale-cap can be too large: a per-layer cap c with "
             "N sequential ActNorm layers permits a worst-case exp(c*N) blowup "
             "in the generative direction (sample()). Lower this independently "
             "of --scale-cap if sampling still produces non-finite output.")
    ap.add_argument("--legacy-conv-cap", type=float, default=None,
        help="Log-scale clamp override for the per-block Invertible1x1x1Conv "
             "layers. Leave unset (None) for new training runs -- the conv "
             "then uses --scale-cap like everything else, which is correct "
             "for antsnormflows built after commit 2249ecd (2026-07-26). Only "
             "set this when deliberately resuming/fine-tuning from a "
             "checkpoint trained before that commit, whose conv weights were "
             "calibrated against the old hardcoded default (2.5) instead of "
             "--scale-cap. Recorded into run_config.json either way so "
             "GlowTool3D.build_model can tell a legacy checkpoint (key "
             "absent) from one explicitly trained post-fix (key present, "
             "possibly None).")
    ap.add_argument("--net-actnorm", action="store_true")

    # Training loop
    ap.add_argument("--batch",          type=int,   default=32)
    ap.add_argument("--train-samples",  type=int,   default=6000)
    ap.add_argument("--val-samples",    type=int,   default=256)
    ap.add_argument("--max-iter",       type=int,   default=30000)
    ap.add_argument("--extra-iters",    type=int,   default=0)
    ap.add_argument("--eval-interval",  type=int,   default=1000)
    ap.add_argument("--plot-interval",  type=int,   default=1000)
    ap.add_argument("--num-workers",    type=int,   default=4)

    # Hardware & precision
    ap.add_argument("--devices",   type=str, default="cuda:0",
        help="Device(s) for single-process runs: 'cpu', 'cuda:0', or "
             "'cuda:0,cuda:1' for legacy nn.DataParallel. Ignored when "
             "launched under torchrun (RANK/LOCAL_RANK/WORLD_SIZE env vars "
             "present) -- DDP binds each process to its LOCAL_RANK GPU "
             "instead; see torchrun --nproc_per_node.")
    ap.add_argument("--precision", default="mixed", choices=["double","float","mixed"])
    ap.add_argument("--amp-dtype", default="bf16", choices=["bf16","fp16"])
    ap.add_argument("--seed",      type=int, default=0)
    ap.add_argument("--split-seed", type=int, default=None,
        help="Random seed for the internal train/val split when --split-manifest is not used "
             "(defaults to --seed). Keep fixed across training-seed replicates or when resuming with a new --seed.")
    ap.add_argument("--deterministic", action=argparse.BooleanOptionalAction, default=True,
        help="cuDNN deterministic kernels (default). --no-deterministic enables cuDNN autotuning (faster, not bit-reproducible).")

    # Optimizer & scheduler
    ap.add_argument("--lr",               type=float, default=1e-4)
    ap.add_argument("--weight-decay",     type=float, default=1e-5)
    ap.add_argument("--warmup-iters",     type=int,   default=800)
    ap.add_argument("--lr-decay-gamma",   type=float, default=1.0)
    ap.add_argument("--lr-decay-steps",   type=int,   default=0)
    ap.add_argument("--plateau-factor",   type=float, default=0.5)
    ap.add_argument("--plateau-patience", type=int,   default=4)
    ap.add_argument("--plateau-threshold",type=float, default=1e-4)
    ap.add_argument("--plateau-cooldown", type=int,   default=0)
    ap.add_argument("--min-lr",           type=float, default=1e-6)

    # Gradients & EMA
    ap.add_argument("--grad-clip",  type=float, default=2.0)
    ap.add_argument("--grad-accum", type=int,   default=1)
    ap.add_argument("--ema",        action="store_true")
    ap.add_argument("--ema-decay",  type=float, default=0.9995)

    # Checkpointing
    ap.add_argument("--resume",          type=str,  default="")
    ap.add_argument("--auto-resume",     action="store_true")
    ap.add_argument("--out-dir",         type=str,  default="runs_glow3d")
    ap.add_argument("--use-ckpt-config", action="store_true")

    # Dataset
    ap.add_argument("--slice-idx",     type=int,   default=120)
    ap.add_argument("--val-frac",      type=float, default=0.10)
    ap.add_argument("--subject-limit", type=int,   default=0)
    ap.add_argument("--smooth-alpha",  type=float, default=0.1)

    # Alignment
    ap.add_argument("--align", default="none",
        choices=["none","infonce","barlow","vicreg","hsic","pearson","mse"])
    ap.add_argument("--align-weight",      type=float, default=0.05)
    ap.add_argument("--align-warmup",      type=int,   default=500)
    ap.add_argument("--proj-dim",          type=int,   default=256)
    ap.add_argument("--proj-hidden",       type=int,   default=512)
    ap.add_argument("--alignment-latents", default="all-pooled",
        choices=["all-pooled", "all-flat"],
        help="Latent levels supplied to the alignment projector. 'all-pooled' "
             "pools and concatenates every level; 'all-flat' concatenates "
             "every latent coordinate.")
    ap.add_argument("--alignment-pool-size", type=int, default=2,
        help="Adaptive pooling size per spatial axis for 'all-pooled' "
             "alignment features.")
    ap.add_argument("--temperature",       type=float, default=0.1)
    ap.add_argument("--barlow-lambda",     type=float, default=5e-3)
    ap.add_argument("--weighting",         default="fixed", choices=["fixed","kendall"])
    ap.add_argument("--init-logvar-nll",   type=float, default=0.0)
    ap.add_argument("--init-logvar-align", type=float, default=0.0)
    ap.add_argument("--vicreg-inv",   type=float, default=25.0)
    ap.add_argument("--vicreg-cov",   type=float, default=1.0)
    ap.add_argument("--vicreg-var",   type=float, nargs="+", default=[25.0])
    ap.add_argument("--vicreg-gamma", type=float, nargs="+", default=[1.0])
    ap.add_argument("--hsic-sigma",   type=float, default=0.0)

    # Augmentation
    ap.add_argument("--aug-schedules", type=str,
        default=(
            "noise_std:cos:0.05->0.00@150k,"
            "sd_affine:linear:0.05->0.00@80k,"
            "sd_deformation:cos:0.20->0.00@100k,"
            "sd_simulated_bias_field:cos:1.00->0.00@120k,"
            "sd_histogram_warping:exp:0.05->0.00@120k"
        ))
    ap.add_argument("--disable-aug-anneal", action="store_true")
    ap.add_argument("--intensity", default="to01", choices=["to01", "0mean", "none"],
        help="Intensity handling. 'to01' (default): per-image min-max as before. "
             "'0mean': per-view z-score fit on training batches and saved in the "
             "checkpoint (absolute intensities, e.g. CT in HU). 'none': raw values. "
             "Non-'to01' modes disable data augmentation and ImageDataset's "
             "per-image normalization. Inference tools currently require 'to01'.")
    ap.add_argument("--dequantize", type=int, default=0, metavar="K",
        help="Uniform dequantization for inputs on the grid {0, 1/K, ..., 1} "
             "(e.g. K=255 for 8-bit images in [0, 1], K=49 for area fractions of "
             "7x7 blocks): training sees (n + u)/(K + 1), u ~ U(0, 1); validation "
             "uses u = 0.5. Requires --intensity none. 0 (default) disables it.")
    ap.add_argument("--intensity-fit-batches", type=int, default=64,
        help="Training batches used to fit the --intensity 0mean statistics.")

    # Previews
    ap.add_argument("--sample-mode", default="model", choices=["model","data","off"])
    ap.add_argument("--sample-temp", type=float, default=1.0)
    ap.add_argument("--sample-chunk-size", type=int, default=20,
        help="Max number of volumes generated per model.sample() call during "
             "preview grids. model.sample() runs on a single GPU (it bypasses "
             "DataParallel), so lower this if preview generation triggers OOM.")

    # Debugging
    ap.add_argument("--detect-anomaly", action="store_true",
        help="Enable torch.autograd.set_detect_anomaly(True) to pinpoint the "
             "exact forward op responsible for a NaN/Inf gradient (much "
             "slower — use for a short diagnostic run only, not full training).")
    add_stability_args(ap)
    add_pcf_args(ap)
    add_pcf_grad_clip_args(ap)
    ap.add_argument("--grad-checkpoint", default="auto", choices=["auto", "on", "off"],
        help="Control torch.utils.checkpoint on each level's flow sequence "
             "(trades compute for activation memory). 'auto' (default) "
             "checkpoints only levels with more than 10 flow steps -- with "
             "your K, that's on. 'on'/'off' force it regardless of depth, "
             "e.g. to A/B-test throughput vs. peak VRAM.")

    # Screening
    ap.add_argument("--screen",         default="none", choices=["none","cca","hsic"])
    ap.add_argument("--screen-warmup",  type=int,   default=1000)
    ap.add_argument("--screen-refresh", type=int,   default=0)
    ap.add_argument("--screen-frac",    type=float, default=0.5)
    ap.add_argument("--cca-ridge",      type=float, default=1e-3)
    ap.add_argument("--prefilter-frac", type=float, default=0.5)

    args = ap.parse_args(argv)
    if args.channels_per_view < 1 or len(args.view) % args.channels_per_view:
        ap.error("--channels-per-view must divide the number of --view inputs")
    args.num_views = len(args.view) // args.channels_per_view

    if isinstance(args.K, list):
        if len(args.K) == 1:
            args.K = args.K[0]
        elif len(args.K) != args.L:
            raise ValueError(f"len(K)={len(args.K)} must equal L={args.L}")
        else:
            args.K = tuple(args.K)
    if isinstance(args.hidden, list):
        if len(args.hidden) == 1:
            args.hidden = args.hidden[0]
        elif len(args.hidden) != args.L:
            raise ValueError(f"len(hidden)={len(args.hidden)} must equal L={args.L}")
        else:
            args.hidden = tuple(args.hidden)

    if args.spatial_dims == 2:
        _check_hw_divisible(args.H, args.W, args.L)
    else:
        _check_hw_divisible(args.H, args.W, args.L, D=args.D, spatial_dims=3)

    return args

def main():
    args    = _build_args()
    trainer = LAMNrGlow3DTrainer()
    if args.check_data:
        trainer.rank = 0
        trainer.world_size = 1
        trainer.is_ddp = False
        trainer.build_loaders(args)
        print("Data checks passed; no training launched.")
        return
    trainer.setup(args)  # already dumps run_config.json/.txt internally
    trainer.train()

if __name__ == "__main__":
    main()
