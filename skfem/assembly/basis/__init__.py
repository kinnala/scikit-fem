from .abstract_basis import AbstractBasis  # noqa
from .cell_basis import CellBasis  # noqa
from .facet_basis import FacetBasis  # noqa
from .interior_facet_basis import InteriorFacetBasis  # noqa
from .edge_basis import EdgeBasis  # noqa
from .skeleton_basis import SkeletonBasis  # noqa
from skfem.generic_utils import Removed, deprecated_alias

# aliases
Basis = CellBasis
ExteriorFacetBasis = Removed("skfem.ExteriorFacetBasis",
                             version="13.0.0",
                             era="pre-4.0",
                             message=("Use FacetBasis instead of "
                                      "ExteriorFacetBasis."))

# deprecated aliases, warn on instantiation
InteriorBasis = deprecated_alias(CellBasis, "InteriorBasis", "Basis",
                                 "14.0.0")
BoundaryFacetBasis = deprecated_alias(FacetBasis, "BoundaryFacetBasis",
                                      "FacetBasis", "14.0.0")
