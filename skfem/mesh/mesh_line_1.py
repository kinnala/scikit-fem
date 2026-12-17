from dataclasses import dataclass, replace, field
from typing import Type

import numpy as np
from numpy import ndarray

from ..element import Element, ElementLineP1

from .mesh import Mesh
from .mesh_quad_1 import MeshQuad1
from .mesh_simplex import MeshSimplex


@dataclass(repr=False)
class MeshLine1(MeshSimplex, Mesh):
    """A one-dimensional mesh."""

    doflocs: ndarray = field(
        default_factory=lambda: np.array([[0., 1.]], dtype=np.float64))
    t: ndarray = field(default_factory=lambda: np.array(
        [[0], [1]], dtype=np.int32))
    elem: Type[Element] = ElementLineP1
    affine: bool = True

    @classmethod
    def init_tensor(cls, p):
        from skfem.mesh import MeshLine
        return MeshLine(p)

    def __mul__(self, other):

        from .mesh_line_1 import MeshLine1

        if isinstance(other, MeshLine1):
            return MeshQuad1.init_tensor(self.p[0], other.p[0])

        return other * self

    def _uniform(self):
        p, t = self.doflocs, self.t

        newp = np.hstack((p, p[:, t].mean(axis=1)))
        mid = p.shape[1] + np.arange(t.shape[1], dtype=t.dtype)
        # the children of element i are i and i + nt, like for the other
        # mesh types, so that Mesh.refined can remap the subdomains
        newt = np.hstack((
            np.vstack((t[0], mid)),
            np.vstack((mid, t[1])),
        ))

        return replace(
            self,
            doflocs=newp,
            t=newt,
            _subdomains=None,
        )

    def _adaptive(self, marked):
        p, t = self.doflocs, self.t

        marked = np.asarray(marked)
        if marked.dtype == np.bool_:
            marked = np.nonzero(marked)[0]
        else:
            marked = np.unique(marked.astype(np.intp))
        mid = p.shape[1] + np.arange(len(marked), dtype=t.dtype)
        nonmarked = np.setdiff1d(np.arange(t.shape[1]), marked)
        newp = np.hstack((p, p[:, t[:, marked]].mean(1)))
        newt = np.hstack((
            t[:, nonmarked],
            np.vstack((t[0, marked], mid)),
            np.vstack((mid, t[1, marked])),
        ))

        if self._subdomains:
            parent_t = np.concatenate((nonmarked, marked, marked))
            subdomains = {
                name: np.nonzero(np.isin(parent_t, ixs))[0].astype(np.int32)
                for name, ixs in self._subdomains.items()
            }
        else:
            subdomains = None

        return replace(
            self,
            doflocs=newp,
            t=newt,
            _subdomains=subdomains,
        )

    def params(self) -> ndarray:
        return np.abs(self.p[0, self.t[1]] - self.p[0, self.t[0]])

    def param(self) -> float:
        return np.max(self.params())

    def element_finder(self, mapping=None):

        ix = np.argsort(self.p[0])
        maxt = self.t[np.argmax(self.p[0, self.t], 0),
                      np.arange(self.t.shape[1])]

        def finder(x):
            xin = x.copy()  # bring endpoint inside for np.digitize
            xin[x == self.p[0, ix[-1]]] = self.p[0, ix[-2:]].mean()
            elems = np.nonzero(ix[np.digitize(xin, self.p[0, ix])][:, None]
                               == maxt)[1].astype(np.int32)
            if len(elems) < len(x):
                raise ValueError("Point is outside of the mesh.")
            return elems

        return finder

    @staticmethod
    def strip_extra_coordinates(p: ndarray) -> ndarray:
        return p[:, :1]
