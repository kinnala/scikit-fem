import numpy as np

from ..element_hcurl_moments import ElementHcurlMoments, _cross_matrix
from ..orthogonal import dubiner_tet
from ...refdom import RefTet


class ElementTetN2(ElementHcurlMoments):
    """The second order Nédélec element of the first kind.

    The DOFs are the moments of the tangential component against the
    Legendre polynomials of degree one on the edges and the mean values of
    the two tangential components on the faces.

    """

    edge_dofs = 2
    facet_dofs = 2
    maxdeg = 2
    dofnames = ['u^t', 'u^t', 'u^t', 'u^t']
    refdom = RefTet

    # the polynomial degree
    k = 2

    def __init__(self):
        self._init()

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
