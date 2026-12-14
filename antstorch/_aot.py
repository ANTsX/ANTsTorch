"""Runtime loader and dispatch helper for the AOT native extension ``antstorch._C``."""

from __future__ import annotations

import os
from types import ModuleType
from typing import Callable, Optional

import torch

_C_EXT: Optional[ModuleType] = None
_C_LOADED: bool = False


def aot_kernels_enabled() -> bool:
    """Return True unless AOT or custom native kernels are disabled via environment variables."""
    no_ext = os.environ.get("ANTSTORCH_NO_EXTENSIONS", "0").strip().lower()
    if no_ext in ("1", "true", "yes", "on"):
        return False
    disable = os.environ.get("ANTSTORCH_DISABLE_CUSTOM_KERNELS", "0").strip().lower()
    return disable not in ("1", "true", "yes", "on")


def get_aot_ext() -> Optional[ModuleType]:
    """Return the pre-compiled ``antstorch._C`` module when available and enabled."""
    global _C_EXT, _C_LOADED
    if not aot_kernels_enabled():
        return None
    if not _C_LOADED:
        try:
            from . import _C as ext

            _C_EXT = ext
        except ImportError:
            _C_EXT = None
        _C_LOADED = True
    return _C_EXT


def get_aot_op(device: torch.device, base_name: str) -> Optional[Callable]:
    """Resolve ``<base_name>_{cpu,mps,cuda}`` on ``antstorch._C`` for ``device``."""
    ext = get_aot_ext()
    if ext is None:
        return None
    dev_type = device.type
    if dev_type == "cpu":
        return getattr(ext, f"{base_name}_cpu", None)
    if dev_type == "mps":
        if not ext.has_mps():
            return None
        return getattr(ext, f"{base_name}_mps", None)
    if dev_type == "cuda":
        if not ext.has_cuda():
            return None
        return getattr(ext, f"{base_name}_cuda", None)
    return None
