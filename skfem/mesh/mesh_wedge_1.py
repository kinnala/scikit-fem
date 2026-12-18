import warnings
from dataclasses import dataclass, field
from typing import Type

import numpy as np
from numpy import ndarray

from ..element import Element, ElementWedge1
from .mesh_3d import Mesh3D
from .mesh_tet_1 import MeshTet1


@dataclass(repr=False)
class MeshWedge1(Mesh3D):
    """A mesh of wedges (triangular prisms).

    .. deprecated::
        Due for removal in scikit-fem 14.0.0 together with
        :class:`~skfem.element.ElementWedge1` and the extrusion
        ``MeshTri1 * MeshLine1``.

    """

    doflocs: ndarray = field(
        default_factory=lambda: np.array(
            [
                [0.0, 0.0, 0.0],
                [0.0, 0.0, 1.0],
                [0.0, 1.0, 0.0],
                [1.0, 0.0, 0.0],
                [0.0, 1.0, 1.0],
                [1.0, 0.0, 1.0],
                [1.0, 1.0, 0.0],
                [1.0, 1.0, 1.0],
            ],
            dtype=np.float64,
        ).T
    )
    t: ndarray = field(
        default_factory=lambda: np.array(
            [[0, 2, 3, 1, 4, 5], [2, 3, 6, 4, 5, 7]], dtype=np.int32
        ).T
    )
    elem: Type[Element] = ElementWedge1

    def __post_init__(self):
        warnings.warn("MeshWedge1 (and MeshWedge, and the extrusion "
                      "MeshTri1 * MeshLine1) is deprecated and will be "
                      "removed in scikit-fem 14.0.0.", DeprecationWarning,
                      stacklevel=3)
        super().__post_init__()

    def to_meshtet(self):

        t = np.hstack((
            self.t[[0, 1, 2, 3]],
            self.t[[1, 2, 3, 4]],
            self.t[[2, 3, 4, 5]],
        ))

        return MeshTet1(self.doflocs, t)

    def element_finder(self, mapping=None):
        """Transform to :class:`skfem.MeshTet` and return its finder."""
        tet_finder = self.to_meshtet().element_finder()

        def finder(*args):
            return tet_finder(*args) % self.t.shape[1]

        return finder
