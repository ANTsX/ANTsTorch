"""Shared ANTsX-format transform export helpers.

This module is the one place ``antstorch`` writes real, file-based ANTs
transforms — the classic ``antsRegistration`` convention of a numbered
affine ``.mat`` plus forward/inverse displacement-field ``.nii.gz`` files,
rather than a single in-memory composed field. It exists so that
``antstorch.syn.syn_registration()`` (and, by explicit request, any other
ANTsTorch registration entry point that chooses to use it) can hand back
transforms that interoperate with the rest of the ANTsX ecosystem —
``ants.apply_transforms(transformlist=...)``, ``antsApplyTransforms`` on the
command line, or any other tool that expects real transform files — exactly
as ``ants.registration()`` itself does.

Ground truth for the conventions replicated here was taken directly from
``ants.registration()``'s own implementation (``antspyx``'s
``ants.core.ants_registration``), not guessed or inferred:

- File naming: ``{outprefix}0GenericAffine.mat``, ``{outprefix}1Warp.nii.gz``,
  ``{outprefix}1InverseWarp.nii.gz`` (the leading digit is antsRegistration's
  own stage counter; ``0`` = the affine stage, ``1`` = the deformable stage).
- List construction: ``fwdtransforms = [warp, affine]`` (deformation first,
  affine last) and ``invtransforms = [affine, inverse_warp]`` (affine first,
  inverse deformation last) — **the same affine file is reused in both
  lists**. This is deliberate on ANTs' part: ``ants.apply_transforms()``'s
  ``whichtoinvert`` parameter defaults to ``(True, False)`` precisely when a
  transform list is "a matrix followed by a warp field", so passing
  ``invtransforms`` to ``ants.apply_transforms()`` inverts the shared affine
  automatically, with no explicit ``whichtoinvert`` needed from the caller.
- Affine parameter layout: an ITK ``AffineTransform``'s parameters are the
  row-major-raveled linear matrix followed by the translation vector, with
  fixed parameters (the rotation center) left at the origin, since
  ``antstorch``'s affines are already expressed about the physical origin.

This mirrors (and was validated against) ``syntx``'s own
``export_ants_affine_transform`` helper in ``transform.py``, adjusted to
write only the forward affine file — the inverse direction is represented by
reusing that same file with ``whichtoinvert``, exactly like
``ants.registration()``, rather than writing a second redundant file.
"""

import os
import tempfile
from typing import List, Optional, Tuple, Union

import numpy as np
import torch

import ants


def write_affine_transform(
    matrix: Union[torch.Tensor, np.ndarray],
    translation: Union[torch.Tensor, np.ndarray],
    dim: int,
    filename: str,
) -> "ants.core.ants_transform.ANTsTransform":
    """Write a physical-space affine ``(matrix, translation)`` as an ITK ``...GenericAffine.mat`` file.

    ``matrix``/``translation`` follow the same convention used throughout
    ``antstorch.bspline_flows``/``antstorch.syn``: ``matrix`` maps a physical
    point ``p`` via ``p_mapped = matrix @ p + translation``, in ITK
    ``(x, y[, z])`` physical order. Only the forward direction is ever
    written to disk; callers needing the inverse should reuse this same file
    with ``ants.apply_transforms(..., whichtoinvert=[True, ...])`` (or rely
    on its default heuristic — see the module docstring) rather than writing
    a second file, matching ``ants.registration()``'s own convention.

    Parameters
    ----------
    matrix : Tensor or ndarray, shape ``(dim, dim)``
    translation : Tensor or ndarray, shape ``(dim,)``
    dim : int
        Spatial dimensionality (2 or 3).
    filename : str
        Destination path, e.g. ``f"{outprefix}0GenericAffine.mat"``. Parent
        directories are created if needed.

    Returns
    -------
    ants.ANTsTransform
        The forward transform object that was written.
    """
    if isinstance(matrix, torch.Tensor):
        matrix = matrix.detach().cpu().numpy()
    if isinstance(translation, torch.Tensor):
        translation = translation.detach().cpu().numpy()
    matrix = np.asarray(matrix, dtype=np.float64)
    translation = np.asarray(translation, dtype=np.float64)
    if matrix.shape != (dim, dim):
        raise ValueError(f"matrix must have shape ({dim}, {dim}), got {tuple(matrix.shape)}")
    if translation.shape != (dim,):
        raise ValueError(f"translation must have shape ({dim},), got {tuple(translation.shape)}")

    transform = ants.new_ants_transform(precision="float", dimension=dim, transform_type="AffineTransform")
    transform.set_parameters(np.concatenate([matrix.ravel(), translation]))
    transform.set_fixed_parameters(np.zeros(dim))

    directory = os.path.dirname(filename)
    if directory:
        os.makedirs(directory, exist_ok=True)
    ants.write_transform(transform, filename)
    return transform


def read_affine_transform(filename: str, dim: int) -> Tuple[np.ndarray, np.ndarray]:
    """Read an ITK ``...GenericAffine.mat`` file back into a physical-space ``(matrix, translation)`` pair.

    The exact inverse of :func:`write_affine_transform`: an ``AffineTransform``'s
    parameters are the row-major-raveled linear matrix followed by the
    translation vector, ITK ``(x, y[, z])`` physical order. The fixed
    parameters (rotation center ``c``) are folded into the returned
    translation (``t + c - M c``); :func:`write_affine_transform` always
    leaves them at the origin, so for its own files this is a no-op.

    This is the format any consumer that shares the canonical affine as a
    file (rather than in-memory tensors) needs to bridge back into
    ``antstorch``'s own ``(matrix, translation)`` convention — e.g. handing
    a pre-computed ``.mat`` affine (such as ``syntx.robust_affine``'s
    output) to :func:`antstorch.syn.syn_registration`'s or
    :func:`antstorch.bspline_flows.bspline_svf_registration.bspline_svf_registration`'s
    ``initial_affine`` parameter, both of which expect this exact
    ``(matrix, translation)`` ITK-order pair.

    Parameters
    ----------
    filename : str
        Path to an ITK ``AffineTransform`` ``.mat`` file (2-D or 3-D).
    dim : int
        Spatial dimensionality (2 or 3); validated against the file's own
        transform dimension.

    Returns
    -------
    matrix : ndarray, shape ``(dim, dim)``, float64
    translation : ndarray, shape ``(dim,)``, float64
    """
    transform = ants.read_transform(filename)
    if transform.dimension != dim:
        raise ValueError(
            f"transform at '{filename}' has dimension {transform.dimension}, expected {dim}"
        )
    if transform.transform_type != "AffineTransform":
        raise ValueError(
            f"transform at '{filename}' has type '{transform.transform_type}', expected 'AffineTransform'"
        )
    params = np.asarray(transform.parameters, dtype=np.float64)
    matrix = np.ascontiguousarray(params[: dim * dim].reshape(dim, dim))
    translation = np.ascontiguousarray(params[dim * dim: dim * dim + dim])
    # ITK AffineTransform: y = M (x - c) + c + t, with c the fixed parameters
    # (rotation center). Fold c into an equivalent pure (M, t_eff) pair:
    # y = M x + (t + c - M c). Files written by antstorch have c = 0 (no-op);
    # files from other tools (e.g. syntx.robust_affine) generally do not.
    fixed = np.asarray(transform.fixed_parameters, dtype=np.float64).reshape(-1)
    if fixed.size >= dim:
        center = fixed[:dim]
        translation = np.ascontiguousarray(translation + center - matrix @ center)
    return matrix, translation


def default_outprefix() -> str:
    """A fresh temporary-file prefix, matching ``ants.registration()``'s own default.

    ``ants.registration()`` itself falls back to ``tempfile.mktemp()`` when
    no ``outprefix`` is supplied; this is that exact same fallback, exposed
    so callers building an ``outprefix`` default do not have to duplicate
    the choice of temp-file mechanism.
    """
    return tempfile.mktemp()


def build_transform_lists(
    *,
    affine_path: Optional[str],
    warp_path: Optional[str],
    inverse_warp_path: Optional[str],
) -> Tuple[List[str], List[str]]:
    """Build ``(fwdtransforms, invtransforms)`` path lists matching ``ants.registration()``'s convention.

    Exactly reproduces the list construction found in ``ants.registration()``
    (moving-to-fixed forward list has the deformation first and the affine
    last; fixed-to-moving inverse list has the affine first and the inverse
    deformation last, with the *same* affine file reused in both lists —
    see the module docstring for why that specific ordering matters).

    Parameters
    ----------
    affine_path : str, optional
        Path a ``0GenericAffine.mat`` was written to, or ``None`` if no
        affine stage ran (e.g. ``'SyNOnly'`` with no ``initial_affine``).
    warp_path, inverse_warp_path : str, optional
        Paths the forward/inverse deformation fields were written to, or
        ``None`` if no deformable stage ran (a linear-only transform type).

    Returns
    -------
    fwdtransforms, invtransforms : list of str
    """
    if affine_path is None and warp_path is None:
        raise ValueError("at least one of affine_path/warp_path must be given")
    if warp_path is None:
        # Linear-only: the single affine file serves both directions.
        return [affine_path], [affine_path]
    if affine_path is None:
        # A pure deformable stage with no affine component at all.
        return [warp_path], [inverse_warp_path]
    return [warp_path, affine_path], [affine_path, inverse_warp_path]


def write_ants_images_fast(items, compresslevel: int = 1) -> None:
    """Write ``(ants_image, path)`` pairs, compressing ``.nii.gz`` with parallel zlib instead of ITK's gzip.

    Port of ``syntx.transforms._write_ants_images_fast`` (syntx v6.52, Apache-2.0). ``ants.image_write``
    compresses ``.nii.gz`` with ITK's single-threaded level-6 gzip (~1.5 s per 3-D displacement field of a
    Mindboggle-sized image). Here each large image is written as uncompressed NIfTI by ``ants.image_write``
    -- so the header and direction cosines are exactly ITK's -- and then compressed into a standard gzip
    file at ``compresslevel`` with C-level ``zlib`` in threads (which release the GIL): one file per thread
    for several images, or, for a single image, consecutive 8 MiB chunks in parallel, each a gzip member.
    A multi-member gzip file is valid gzip (RFC 1952), read transparently by ITK/``ants.image_read``,
    ``gzip`` and ``nibabel``. Images under 65,536 voxels and non-``.nii.gz`` paths use ``ants.image_write``.

    Parameters
    ----------
    items : sequence of ``(ants.ANTsImage, str)``
        Images and destination paths (``None`` entries are skipped).
    compresslevel : int
        zlib level, 1 (fastest; syntx's choice for temporary transforms) to 9.
    """
    import threading
    import uuid
    import zlib
    from collections import deque
    from concurrent.futures import ThreadPoolExecutor

    valid = [(img, str(p)) for img, p in items if img is not None and p]
    if not valid:
        return

    gz_jobs = []
    try:
        for img, p in valid:
            parent = os.path.dirname(p)
            if parent:
                os.makedirs(parent, exist_ok=True)
            n_vox = int(np.prod(getattr(img, "shape", (1,))))
            if p.endswith(".nii.gz") and n_vox >= 65_536:
                tag = f"{os.getpid()}_{threading.get_ident()}_{uuid.uuid4().hex[:8]}"
                tmp_nii = f"{p[:-7]}.tmp_{tag}.nii"
                ants.image_write(img, tmp_nii)
                gz_jobs.append((tmp_nii, p))
            else:
                ants.image_write(img, p)
    except Exception:
        for tmp_nii, _ in gz_jobs:
            if os.path.exists(tmp_nii):
                try:
                    os.remove(tmp_nii)
                except OSError:
                    pass
        raise
    if not gz_jobs:
        return

    lvl = max(1, min(9, int(compresslevel)))
    chunk_size = 8 * 1024 * 1024

    def _gz_chunk(chunk: bytes) -> bytes:
        comp = zlib.compressobj(lvl, zlib.DEFLATED, 16 + zlib.MAX_WBITS)
        return comp.compress(chunk) + comp.flush()

    def _compress_one(job, max_chunk_workers: int = 1) -> None:
        src_nii, dst_gz = job
        tag = f"{os.getpid()}_{threading.get_ident()}_{uuid.uuid4().hex[:8]}"
        tmp_gz = f"{dst_gz}.tmp_{tag}"
        try:
            if max_chunk_workers > 1 and os.path.getsize(src_nii) >= chunk_size:
                max_inflight = max(2, max_chunk_workers * 2)
                with open(src_nii, "rb") as fin, open(tmp_gz, "wb") as fout, \
                        ThreadPoolExecutor(max_workers=max_chunk_workers) as ex:
                    inflight = deque()
                    while True:
                        chunk = fin.read(chunk_size)
                        if not chunk:
                            break
                        inflight.append(ex.submit(_gz_chunk, chunk))
                        del chunk
                        if len(inflight) >= max_inflight:
                            fout.write(inflight.popleft().result())
                    while inflight:
                        fout.write(inflight.popleft().result())
            else:
                comp = zlib.compressobj(lvl, zlib.DEFLATED, 16 + zlib.MAX_WBITS)
                with open(src_nii, "rb") as fin, open(tmp_gz, "wb") as fout:
                    while True:
                        chunk = fin.read(chunk_size)
                        if not chunk:
                            break
                        data = comp.compress(chunk)
                        if data:
                            fout.write(data)
                    tail = comp.flush()
                    if tail:
                        fout.write(tail)
            os.replace(tmp_gz, dst_gz)
        finally:
            for stale in (src_nii, tmp_gz):
                if os.path.exists(stale):
                    try:
                        os.remove(stale)
                    except OSError:
                        pass

    n_cpus = min(os.cpu_count() or 4, 8)
    if len(gz_jobs) == 1:
        _compress_one(gz_jobs[0], max_chunk_workers=n_cpus)
    else:
        per_job_workers = max(1, n_cpus // len(gz_jobs))
        with ThreadPoolExecutor(max_workers=min(len(gz_jobs), 4)) as ex:
            list(ex.map(lambda job: _compress_one(job, max_chunk_workers=per_job_workers), gz_jobs))
