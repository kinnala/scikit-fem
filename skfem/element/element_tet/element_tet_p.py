import numpy as np

from ..element_h1 import ElementH1
from ..element_transforms import EntityTransforms
from ..orthogonal import dubiner_tet
from ...refdom import RefTet
from ...quadrature import get_quadrature


class ElementTetP(EntityTransforms, ElementH1):
    """Piecewise :math:`p`'th order element with equispaced nodes.

    The basis is the nodal basis of the equispaced points, computed using
    the orthonormal Dubiner polynomials on the reference element.  The DOFs
    on the edges and the faces are oriented using the global vertex indices,
    see :class:`~skfem.element.element_transforms.EntityTransforms`.

    """

    nodal_dofs = 1
    refdom = RefTet

    def __init__(self, p):
        if p < 1:
            raise ValueError("p < 1 not supported.")
        self.p = p
        self.maxdeg = p
        self.edge_dofs = p - 1
        self.facet_dofs = (p - 1) * (p - 2) // 2
        self.interior_dofs = (p - 1) * (p - 2) * (p - 3) // 6
        self.dofnames = ['u'] * (1 + self.edge_dofs + self.facet_dofs
                                 + self.interior_dofs)
        # normalize the Dubiner polynomials in L2
        Xq, Wq = get_quadrature(self.refdom, 2 * p)
        self._scale = 1. / np.sqrt(np.sum(dubiner_tet(p, Xq)[0] ** 2 * Wq,
                                          axis=1))
        P = self.refdom.p
        self.doflocs = np.array(
            [P[:, v] for v in range(4)]
            + [q for e in self.refdom.edges for q in self._points('edge', e)]
            + [q for f in self.refdom.facets
               for q in self._points('facet', f)]
            + self._points('interior', [0, 1, 2, 3])
        )
        self._coeffs = np.linalg.inv(self._eval_space(self.doflocs.T)[0].T).T
        self._X = np.array([])
        self._init_transforms()

    def _points(self, kind, vertices):
        """Equispaced points of an entity given the order of its vertices."""
        p = self.p
        w = [self.refdom.p[:, v] for v in vertices]
        if kind == 'edge':
            return [w[0] + k / p * (w[1] - w[0]) for k in range(1, p)]
        if kind == 'facet':
            return [w[0] + i / p * (w[1] - w[0]) + j / p * (w[2] - w[0])
                    for i in range(1, p) for j in range(1, p - i)]
        return [w[0] + i / p * (w[1] - w[0]) + j / p * (w[2] - w[0])
                + k / p * (w[3] - w[0])
                for i in range(1, p) for j in range(1, p - i)
                for k in range(1, p - i - j)]

    def _eval_space(self, X):
        """Evaluate the orthonormal Dubiner polynomials and their
        gradients."""
        psi, dpsi, _ = dubiner_tet(self.p, X)
        scale = self._scale.reshape((-1,) + (1,) * (X.ndim - 1))
        return scale * psi, scale[:, None] * dpsi

    def _entity_functionals(self, kind, vertices):
        # the point values of the polynomials
        return list(self._eval_space(
            np.array(self._points(kind, vertices)).T)[0].T)

    def lbasis(self, X, i):
        if i < 0 or i >= len(self._coeffs):
            self._index_error()
        if self._X.shape != X.shape or (self._X != X).any():
            self._X = X.copy()
            self._space = self._eval_space(X)
        psi, dpsi = self._space
        return (np.einsum('k,k...->...', self._coeffs[i], psi),
                np.einsum('k,kc...->c...', self._coeffs[i], dpsi))
