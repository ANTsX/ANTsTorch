try:
    from .version import __version__
except:
    pass

from .architectures import *
from .lamnr_flows import *
from .lamnr_flows import lamnr_flows_whitener, apply_lamnr_flows_whitener
from .utilities import *
from .bspline_flows import *
from . import syn
from . import registration
from . import direct
from . import socrates
from . import siam
from . import benchmark

from .siam import siam_brain_and_priors
from .socrates import atropos_socrates
from .syn import label_image_registration


def __getattr__(name):
    # GlowTool2D / GlowTool3D are loaded lazily; see lamnr_flows/tools/__init__.py.
    if name in ("GlowTool2D", "GlowTool3D"):
        from . import lamnr_flows
        return getattr(lamnr_flows, name)
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
