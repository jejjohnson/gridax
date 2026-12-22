"""gridax masks — base and Cartesian (used by spherical operators too)."""

from gridax._src.mask.base import (
    CoastGhosts,
    StencilCapability1D,
    StencilCapability2D,
    StencilCapability3D,
)
from gridax._src.mask.cartesian import Mask1D, Mask2D, Mask3D
from gridax._src.mask.utils import (
    count_contiguous,
    dilate_mask,
    distance_to_coast,
    h_from_pooled,
    make_sponge,
    pool_bool,
    ramp,
)


__all__ = [
    # Stencil capability
    "StencilCapability1D",
    "StencilCapability2D",
    "StencilCapability3D",
    # Concrete mask classes
    "Mask1D",
    "Mask2D",
    "Mask3D",
    # Coastal ghosts
    "CoastGhosts",
    # Mask construction primitives
    "count_contiguous",
    "dilate_mask",
    "distance_to_coast",
    "h_from_pooled",
    "make_sponge",
    "pool_bool",
    "ramp",
]
