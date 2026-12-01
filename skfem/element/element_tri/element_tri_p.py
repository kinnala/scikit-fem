import numpy as np

from ..element_h1 import ElementH1
from ...refdom import RefTri
from ..element_transforms import edge_moments
from ..orthogonal import scaled_jacobi


def _scaled_legendre(n, s, t):
    """Evaluate the scaled Legendre polynomials t ** k P_k(s / t), k <= n.

    Returns the values and the derivatives with respect to s and t.

    """
    P = np.zeros((n + 1,) + s.shape)
    Ps = np.zeros_like(P)
    Pt = np.zeros_like(P)
    P[0] = 1.
    if n > 0:
        P[1] = s
        Ps[1] = 1.
    for k in range(1, n):
        P[k + 1] = ((2 * k + 1) * s * P[k] - k * t ** 2 * P[k - 1]) / (k + 1)
        Ps[k + 1] = ((2 * k + 1) * (P[k] + s * Ps[k])
                     - k * t ** 2 * Ps[k - 1]) / (k + 1)
        Pt[k + 1] = ((2 * k + 1) * s * Pt[k]
                     - k * (2 * t * P[k - 1] + t ** 2 * Pt[k - 1])) / (k + 1)
    return P, Ps, Pt


def _scaled_integrated_legendre(n, s, t):
    """Evaluate t ** k L_k(s / t), k <= n, with L_k the integral of P_{k-1}.

    Returns the values and the derivatives with respect to s and t.  The
    values for k < 2 are not used.

    """
    P, Ps, Pt = _scaled_legendre(n, s, t)
    L = np.zeros_like(P)
    Ls = np.zeros_like(P)
    Lt = np.zeros_like(P)
    for k in range(2, n + 1):
        L[k] = (P[k] - t ** 2 * P[k - 2]) / (2 * k - 1)
        Ls[k] = (Ps[k] - t ** 2 * Ps[k - 2]) / (2 * k - 1)
        Lt[k] = (Pt[k] - 2 * t * P[k - 2] - t ** 2 * Pt[k - 2]) / (2 * k - 1)
    return L, Ls, Lt


class ElementTriP(ElementH1):
    """Piecewise :math:`p`'th order element with a hierarchical basis.

    The vertex basis functions are the barycentric coordinates and the edge
    basis functions are scaled integrated Legendre polynomials.  The interior
    basis functions are products of an edge basis function and a Jacobi
    polynomial whose weight depends on the degree of the edge basis
    function, multiplied by the remaining barycentric coordinate, so that
    the condition numbers of the matrices grow slowly with the degree.  The
    basis of degree :math:`p` is contained in the basis of degree
    :math:`p + 1`.  Only the vertex DOFs are nodal.

    """

    nodal_dofs = 1
    refdom = RefTri

    _transform_params = ('p',)

    def __init__(self, p):
        if p < 1:
            raise ValueError("p < 1 not supported.")
        self.p = p
        self.maxdeg = p
        self.facet_dofs = p - 1
        self.interior_dofs = (p - 1) * (p - 2) // 2
        self.dofnames = ['u'] * (1 + self.facet_dofs + self.interior_dofs)
        self.doflocs = np.array(
            [[0., 0.], [1., 0.], [0., 1.]]
            + [[np.nan, np.nan]] * (3 * self.facet_dofs + self.interior_dofs)
        )
        # the degrees of the edge function and the Jacobi polynomial
        self._interior = [(i, d - 1 - i)
                          for d in range(3, p + 1)
                          for i in range(d - 1, 1, -1)]

    def _entity_dof_matrix(self, kind, vertices, basis):
        # the moments of the derivative along the facet
        return edge_moments(self, vertices, basis, self.facet_dofs,
                            lambda phi, dphi, t: t @ dphi, shift=1)

    def lbasis(self, X, i):
        x, y = X
        lam = np.array([1. - x - y, x, y])
        dlam = np.array([[-1., -1.], [1., 0.], [0., 1.]])
        zero = 0. * x

        if i < 3:
            phi = lam[i]
            dphi = np.array([zero + dlam[i, 0], zero + dlam[i, 1]])

        elif i < 3 + 3 * self.facet_dofs:
            facet, j = divmod(i - 3, self.facet_dofs)
            a, b = self.refdom.facets[facet]
            k = j + 2
            L, Ls, Lt = _scaled_integrated_legendre(k, lam[b] - lam[a],
                                                    lam[a] + lam[b])
            phi = L[k]
            dphi = np.array([Ls[k] * (dlam[b, d] - dlam[a, d])
                             + Lt[k] * (dlam[a, d] + dlam[b, d])
                             for d in range(2)])

        elif i < 3 + 3 * self.facet_dofs + self.interior_dofs:
            m, n = self._interior[i - 3 - 3 * self.facet_dofs]
            # the edge function of the degree m of the edge (0, 1)
            L, Ls, Lt = _scaled_integrated_legendre(m, lam[1] - lam[0],
                                                    lam[0] + lam[1])
            f = L[m]
            df = np.array([Ls[m] * (dlam[1, d] - dlam[0, d])
                           + Lt[m] * (dlam[0, d] + dlam[1, d])
                           for d in range(2)])
            # the Jacobi polynomial of the degree n with the weight 2m - 1
            P, Ps, _ = scaled_jacobi(n, 2 * m - 1, 2. * lam[2] - 1.,
                                     1. + zero)
            g = lam[2] * P[n]
            dg = np.array([dlam[2, d] * (P[n] + 2. * lam[2] * Ps[n])
                           for d in range(2)])
            phi = f * g
            dphi = df * g + f * dg

        else:
            self._index_error()

        return phi, dphi
