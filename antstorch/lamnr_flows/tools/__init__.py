"""Command-line tools of the LAMNr Glow models (``python -m antstorch.lamnr_flows.tools.lamnr_glow_tool_{2d,3d}``).

``GlowTool2D`` and ``GlowTool3D`` are imported lazily (PEP 562). An eager import here would load the tool module while
the package is imported, and ``python -m`` would then execute it a second time as ``__main__``, which runpy reports as
"found in sys.modules after import of package ... prior to execution". ``from antstorch.lamnr_flows.tools import
GlowTool3D`` keeps working. ``__all__`` is empty on purpose: a star import would otherwise trigger the lazy import.
"""
import importlib

_LAZY = {
    "GlowTool2D": ".lamnr_glow_tool_2d",
    "GlowTool3D": ".lamnr_glow_tool_3d",
}

__all__ = []


def __getattr__(name):
    if name in _LAZY:
        value = getattr(importlib.import_module(_LAZY[name], __name__), name)
        globals()[name] = value
        return value
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")


def __dir__():
    return sorted(list(globals()) + list(_LAZY))
