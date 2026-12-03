from dataclasses import dataclass, field
from typing import Type

import numpy as np
from numpy import ndarray

from ..element import Element, ElementWedge1
from .mesh_3d import Mesh3D
from .mesh_tet_1 import MeshTet1


@dataclass(repr=False)
class MeshWedge1(Mesh3D):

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

    def _init_facets(self):
        super()._init_facets()
        # The triangular ends are padded to four entries with a local
        # vertex that need not be the same on the other side of a facet.
        triangles = np.hstack((self.t[:3], self.t[3:]))
        _, first, inverse = np.unique(
            np.sort(triangles, axis=0), axis=1,
            return_index=True, return_inverse=True,
        )
        ends = self._t2f[3:].ravel()
        representatives = ends[first[inverse.ravel()]]
        if np.array_equal(ends, representatives):
            return
        numbering = np.arange(self._facets.shape[1])
        numbering[ends] = representatives
        keep, new = np.unique(numbering, return_inverse=True)
        self._facets = np.ascontiguousarray(self._facets[:, keep])
        self._t2f = new[self._t2f]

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
