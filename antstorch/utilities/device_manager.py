from __future__ import annotations

from contextlib import contextmanager
import os

import torch

# Variable privée
_GLOBAL_DEVICE = None
_VALID_INFERENCE_PRECISIONS = ("fp32", "bf16", "fp16")
_INFERENCE_PRECISION: str | None = None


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
    amp_dtype = torch.bfloat16 if prec == "bf16" else torch.float16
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
