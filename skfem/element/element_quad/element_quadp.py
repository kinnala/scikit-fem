import logging
import numpy as np

from ...refdom import RefQuad
from ..element_line import ElementLinePp
from ..element_transforms import edge_moments


logger = logging.getLogger(__name__)


class ElementQuadP(ElementLinePp):
    """Piecewise :math:`p`'th order element."""

    nodal_dofs = 1
    refdom = RefQuad

    _transform_params = ('p',)

    def __init__(self, p):

        if p < 3:
            logger.warning(("Replace ElementQuadP({}) by ElementQuad{}() for "
                            "performance.").format(p, p))
        self.facet_dofs = p - 1
        self.interior_dofs = (p + 1) ** 2 - 4 * self.facet_dofs - 4
        self.maxdeg = p ** 2
        self.dofnames = (1 + self.facet_dofs + self.interior_dofs) * ['u']
        N = 4 * self.facet_dofs + self.interior_dofs
        self.doflocs = np.array([[0., 0.],
                                 [1., 0.],
                                 [1., 1.],
                                 [0., 1.]] +
                                [[np.nan, np.nan] for i in range(N)])
        self.Px, self.Py = np.zeros((0, 0)), np.zeros((0, 0))
        self.dPx, self.dPy = np.zeros((0, 0, 1)), np.zeros((0, 0, 1))
        self.p = p
        self._X = np.array([])

    def _entity_dof_matrix(self, kind, vertices, basis):
        # the moments of the derivative along the facet
        return edge_moments(self, vertices, basis, self.facet_dofs,
                            lambda phi, dphi, t: t @ dphi, shift=1)

    def lbasis(self, X, i):
        x, y = X

        if self._X.shape != X.shape or (self._X != X).any():
            self._X = X.copy()
            self.Px, self.dPx = self._reval_legendre(x, self.p)
            self.Py, self.dPy = self._reval_legendre(y, self.p)

        if i < 4:
            order = [(0, 0), (1, 0), (1, 1), (0, 1)]
            Px, Py = self.Px[order[i][0]], self.Py[order[i][1]]
            dPx, dPy = self.dPx[order[i][0]], self.dPy[order[i][1]]

        elif i < 4 + 4 * self.facet_dofs:
            ind = ((i - 4) % self.facet_dofs) + 2
            n = (i - 4) // self.facet_dofs
            if n == 0:
                Px, Py = self.Px[ind], self.Py[0]
                dPx, dPy = self.dPx[ind], self.dPy[0]
            elif n == 1:
                Px, Py = self.Px[1], self.Py[ind]
                dPx, dPy = self.dPx[1], self.dPy[ind]
            elif n == 2:
                # parametrize from the vertex 2 to the vertex 3, i.e. use
                # L_k(1 - x) = (-1) ** k L_k(x), as on the other facets
                sign = (-1.) ** ind
                Px, Py = sign * self.Px[ind], self.Py[1]
                dPx, dPy = sign * self.dPx[ind], self.dPy[1]
            elif n == 3:
                Px, Py = self.Px[0], self.Py[ind]
                dPx, dPy = self.dPx[0], self.dPy[ind]

        else:
            # go through rest of the dofs in arbitrary order
            j = i - 4 - 4 * self.facet_dofs
            ix = (j // (self.p - 1)) + 2
            iy = (j % (self.p - 1)) + 2
            Px, Py = self.Px[ix], self.Py[iy]
            dPx, dPy = self.dPx[ix], self.dPy[iy]

        return Px * Py, np.array([dPx[0] * Py, dPy[0] * Px])
