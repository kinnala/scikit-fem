import numpy as np

from ..element_hcurl import ElementHcurl
from ..element_dofs import (ElementDOFs, curl_from_jacobian,
                            entity_midpoints, orthonormal_combinations)
from ..element_transforms import edge_moments, face_tangential_moments
from ..orthogonal import dubiner_tet
from ...refdom import RefTet
from ...quadrature import get_quadrature


def _cross_matrix(e):
    """The Jacobian of x -> x times e."""
    return np.array([[0., e[2], -e[1]],
                     [-e[2], 0., e[0]],
                     [e[1], -e[0], 0.]])


class ElementTetN2(ElementDOFs, ElementHcurl):
    """The second order Nédélec element of the first kind.

    The DOFs are the moments of the tangential component against the
    Legendre polynomials of degree one on the edges and the mean values of
    the two tangential components on the faces.  The basis is computed from
    an L2 orthonormal basis of the polynomial space.

    """

    edge_dofs = 2
    facet_dofs = 2
    maxdeg = 2
    dofnames = ['u^t', 'u^t', 'u^t', 'u^t']
    refdom = RefTet

    # the polynomial degree
    k = 2

    _transform_params = ()

    def __init__(self):
        X, W = get_quadrature(self.refdom, 2 * self.maxdeg)
        self._R = orthonormal_combinations(self._candidates(X)[0], W)
        self.doflocs = entity_midpoints(self)
        self._init_dofs()

    def _eval_space(self, X):
        F, J = self._candidates(X)
        return (np.einsum('kc,ci...->ki...', self._R, F),
                curl_from_jacobian(np.einsum('kc,cij...->kij...', self._R, J)))

    def _entity_dofs(self, kind, vertices, basis, evaluate):
        if kind == 'edge':
            return edge_moments(self, vertices, basis, self.edge_dofs,
                                lambda phi, dphi, t: t @ phi,
                                evaluate=evaluate)
        return face_tangential_moments(self, vertices, basis,
                                       self.facet_dofs, evaluate)

    def _candidates(self, X):
        """The fields e_c psi and (x times e_c) psi where psi are the
        Dubiner polynomials, the latter only for the highest degree."""
        psi, dpsi, deg = dubiner_tet(self.k - 1, X)
        F, J = [], []
        for c in range(3):
            e = np.eye(3)[c]
            for m in range(len(psi)):
                F.append(np.einsum('i,...->i...', e, psi[m]))
                J.append(np.einsum('i,j...->ij...', e, dpsi[m]))
        for c in range(3):
            e = np.eye(3)[c]
            xe = np.cross(X, e, axis=0)
            for m in np.nonzero(deg == self.k - 1)[0]:
                F.append(xe * psi[m])
                J.append(np.einsum('i...,j...->ij...', xe, dpsi[m])
                         + np.einsum('ij,...->ij...', _cross_matrix(e),
                                     psi[m]))
        return np.array(F), np.array(J)
