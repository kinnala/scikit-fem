import numpy as np

from ..element_hcurl_moments import ElementHcurlMoments, _legendre
from ..orthogonal import legendre
from ...refdom import RefHex


class ElementHexN2(ElementHcurlMoments):
    """The second order Nédélec element of the first kind.

    The DOFs are the moments of the tangential component against the
    Legendre polynomials of degree one on the edges, the moments of the two
    tangential components against the Legendre polynomials of degree one in
    the same direction on the faces, and six moments in the interior.

    """

    edge_dofs = 2
    facet_dofs = 4
    interior_dofs = 6
    maxdeg = 5
    dofnames = ['u^t', 'u^t', 'u^t', 'u^t', 'u^t', 'u^t',
                'NA', 'NA', 'NA', 'NA', 'NA', 'NA']
    refdom = RefHex

    # the polynomial degree
    k = 2

    def __init__(self):
        self._init()

    def _candidates(self, X):
        """The fields e_c L_a(x) L_b(y) L_c(z) with tensor products of the
        Legendre polynomials of degree k - 1 in x_c and k in the others."""
        k = self.k
        L = [legendre(k, X[c]) for c in range(3)]
        F, J = [], []
        for c in range(3):
            e = np.eye(3)[c]
            bounds = [k - 1 if d == c else k for d in range(3)]
            for a in range(bounds[0] + 1):
                for b in range(bounds[1] + 1):
                    for g in range(bounds[2] + 1):
                        ix = (a, b, g)
                        f = np.prod([L[d][0][ix[d]] for d in range(3)],
                                    axis=0)
                        df = np.array([
                            np.prod([L[d][1 if d == j else 0][ix[d]]
                                     for d in range(3)], axis=0)
                            for j in range(3)])
                        F.append(np.einsum('i,...->i...', e, f))
                        J.append(np.einsum('i,j...->ij...', e, df))
        return np.array(F), np.array(J)

    def _interior_tests(self, X):
        tests = []
        for c in range(3):
            for j in range(2):
                q = np.zeros_like(X)
                q[c] = _legendre(j, X[c])
                tests.append(q)
        return tests
