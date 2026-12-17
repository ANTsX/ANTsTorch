from .architectures import *
from .core import *
from .scripts import *
from .tools import *
from .lamnr_flows_whitener import lamnr_flows_whitener
from .apply_lamnr_flows_whitener import apply_lamnr_flows_whitener
from .world_model import InvertibleRiemannianWorldModel


def __getattr__(name):
    # GlowTool2D / GlowTool3D are loaded lazily; see tools/__init__.py.
    if name in ("GlowTool2D", "GlowTool3D"):
        from . import tools
        return getattr(tools, name)
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
