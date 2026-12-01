import numpy as np

from numpy.polynomial.legendre import legval

from ..element_hcurl import ElementHcurl
from ..element_dofs import (ElementDOFs, curl_from_jacobian,
                            entity_midpoints, orthonormal_combinations)
from ..element_transforms import (edge_moments, face_tangential_moments,
                                  interior_moments)
from ..orthogonal import legendre
from ...refdom import RefHex
from ...quadrature import get_quadrature


class ElementHexN2(ElementDOFs, ElementHcurl):
    """The second order Nédélec element of the first kind.

    The DOFs are the moments of the tangential component against the
    Legendre polynomials of degree one on the edges, the moments of the two
    tangential components against the Legendre polynomials of degree one in
    the same direction on the faces, and six moments in the interior.  The
    basis is computed from an L2 orthonormal basis of the polynomial space.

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

    def _interior_dofs(self, basis, evaluate):
        return interior_moments(self, self._interior_tests,
                                2 * self.maxdeg + 2, basis, evaluate)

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
                q[c] = legval(2. * X[c] - 1., np.eye(j + 1)[j])
                tests.append(q)
        return tests
