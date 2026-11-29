import numpy as np

from ..element_hcurl_moments import ElementHcurlMoments, _legendre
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

    def __init__(self):
        self._init()

    def _monomial_ok(self, m):
        return max(m) <= 2

    def _space(self):
        ix = {m: k for k, m in enumerate(self._monomials)}
        nm = len(self._monomials)
        space = []
        # the component c is of degree one in x_c and two in the others
        for c in range(3):
            for m in self._monomials:
                if m[c] <= 1:
                    v = np.zeros((3, nm))
                    v[c, ix[m]] = 1.
                    space.append(v)
        return np.array(space)

    def _interior_tests(self, X):
        tests = []
        for c in range(3):
            for j in range(2):
                q = np.zeros_like(X)
                q[c] = _legendre(j, X[c])
                tests.append(q)
        return tests
