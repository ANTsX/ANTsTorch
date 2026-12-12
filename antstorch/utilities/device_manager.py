from __future__ import annotations

from contextlib import contextmanager
import os

import torch

# Variable privée
_GLOBAL_DEVICE = None
_VALID_INFERENCE_PRECISIONS = ("fp32", "bf16", "fp16")
_INFERENCE_PRECISION: str | None = None
_MPS_BF16_SUPPORTED: bool | None = None


def set_inference_precision(precision: str) -> str:
    """Set the default inference precision for ANTsTorch U-Net forward passes."""
    global _INFERENCE_PRECISION
    normalized = str(precision).strip().lower()
    if normalized not in _VALID_INFERENCE_PRECISIONS:
        raise ValueError(
            f"Unsupported inference precision {precision!r}; expected one of {_VALID_INFERENCE_PRECISIONS}."
        )
    _INFERENCE_PRECISION = normalized
    return normalized


def get_inference_precision() -> str:
    """Return the active inference precision ('fp32', 'bf16', or 'fp16')."""
    if _INFERENCE_PRECISION is not None:
        return _INFERENCE_PRECISION
    env_val = os.environ.get("ANTSTORCH_PRECISION", "fp32").strip().lower()
    if env_val not in _VALID_INFERENCE_PRECISIONS:
        raise ValueError(
            f"Unsupported ANTSTORCH_PRECISION={env_val!r}; expected one of {_VALID_INFERENCE_PRECISIONS}."
        )
    return env_val


def _probe_mps_bf16_conv3d() -> bool:
    """Return True iff Apple Silicon MPS supports bfloat16 3D convolution autocast (memoized)."""
    global _MPS_BF16_SUPPORTED
    if _MPS_BF16_SUPPORTED is None:
        try:
            import torch.nn.functional as F

            with torch.no_grad(), torch.amp.autocast(device_type="mps", dtype=torch.bfloat16):
                x = torch.ones((1, 1, 4, 4, 4), device="mps", dtype=torch.float32)
                w = torch.ones((1, 1, 3, 3, 3), device="mps", dtype=torch.float32)
                y = F.conv3d(x, w, padding=1)
                _ = float(y.float().sum().cpu().item())
            _MPS_BF16_SUPPORTED = True
        except (RuntimeError, TypeError, AssertionError):
            _MPS_BF16_SUPPORTED = False
    return bool(_MPS_BF16_SUPPORTED)


def _select_amp_dtype(device_type: str, prec: str):
    if prec == "bf16":
        if device_type == "cuda":
            if not torch.cuda.is_bf16_supported():
                raise RuntimeError(
                    "Explicit precision='bf16' requested on CUDA device without bfloat16 support; "
                    "pass precision='fp16' or 'fp32' explicitly."
                )
            return torch.bfloat16
        if device_type == "mps":
            if not _probe_mps_bf16_conv3d():
                raise RuntimeError(
                    "Explicit precision='bf16' requested on MPS device without bfloat16 3D convolution support; "
                    "pass precision='fp16' or 'fp32' explicitly."
                )
            return torch.bfloat16
        return torch.bfloat16
    return torch.float16


@contextmanager
def inference_context(device=None):
    """Wrap ``torch.no_grad()`` and opt-in AMP autocast on CUDA/MPS when precision != 'fp32'."""
    prec = get_inference_precision()
    if prec == "fp32":
        with torch.no_grad():
            yield
        return
    if device is None:
        resolved = get_default_device()
    elif isinstance(device, str):
        resolved = torch.device(device)
    else:
        resolved = device
    if resolved.type not in ("cuda", "mps"):
        with torch.no_grad():
            yield
        return
    amp_dtype = _select_amp_dtype(resolved.type, prec)
    with torch.no_grad(), torch.amp.autocast(device_type=resolved.type, dtype=amp_dtype):
        yield


def set_default_device(device_string):
    """
    Permet à l'utilisateur de forcer un appareil pour toute la session.
    Ex: antstorch.set_default_device('cpu') ou ('cuda:1')
    """
    global _GLOBAL_DEVICE
    _GLOBAL_DEVICE = torch.device(device_string)

def get_default_device():
    """
    Renvoie l'appareil défini par l'utilisateur, ou détecte automatiquement
    le meilleur accélérateur matériel disponible (CUDA -> MPS -> CPU).
    """
    global _GLOBAL_DEVICE
    if _GLOBAL_DEVICE is not None:
        return _GLOBAL_DEVICE
    
    if torch.cuda.is_available():
        return torch.device("cuda")
    elif torch.backends.mps.is_available():
        return torch.device("mps")
    else:
        return torch.device("cpu")


def get_user_default_device():
    """
    Renvoie l'appareil fixé explicitement via ``set_default_device``, ou
    ``None`` si l'utilisateur n'en a pas fixé. Contrairement à
    ``get_default_device``, ne fait aucune détection automatique : permet aux
    outils qui ont leur propre logique de repli (p. ex. SyN sur MPS) de
    respecter un choix explicite sans le deviner.
    """
    return _GLOBAL_DEVICE
