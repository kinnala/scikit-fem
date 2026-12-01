import numpy as np

from ..element_h1 import ElementH1
from ..element_tri.element_tri_p import _scaled_integrated_legendre
from ..element_transforms import (edge_moments, entity_tangents,
                                  _entity_quadrature)
from ..orthogonal import scaled_jacobi
from ...refdom import RefTet


# the barycentric coordinates and their gradients on the reference element
_DLAM = np.array([[-1., -1., -1.],
                  [1., 0., 0.],
                  [0., 1., 0.],
                  [0., 0., 1.]])


def _barycentric(X):
    x, y, z = X
    return np.array([1. - x - y - z, x, y, z])


def _edge(k, lam, a, b):
    """The edge function of degree k of the edge (a, b) and its gradient."""
    L, Ls, Lt = _scaled_integrated_legendre(k, lam[b] - lam[a],
                                            lam[a] + lam[b])
    return L[k], np.einsum('d,...->d...', _DLAM[b] - _DLAM[a], Ls[k]) \
        + np.einsum('d,...->d...', _DLAM[a] + _DLAM[b], Lt[k])


def _jacobi(n, alpha, lam, c, s, ds):
    """The function lam_c s ** n P_n^(alpha, 0)((2 lam_c - s) / s) and its
    gradient, where s is a sum of barycentric coordinates with the gradient
    ds; it vanishes on the face lam_c = 0."""
    P, Ps, Pt = scaled_jacobi(n, alpha, 2. * lam[c] - s, s)
    return (lam[c] * P[n],
            np.einsum('d,...->d...', _DLAM[c], P[n])
            + lam[c] * (np.einsum('d,...->d...', 2. * _DLAM[c] - ds, Ps[n])
                        + np.einsum('d,...->d...', ds, Pt[n])))


class ElementTetP(ElementH1):
    """Piecewise :math:`p`'th order element with a hierarchical basis.

    The vertex basis functions are the barycentric coordinates and the edge
    basis functions are scaled integrated Legendre polynomials.  The face and
    the interior basis functions are products of an edge basis function and
    scaled Jacobi polynomials whose weights depend on the degrees of the
    preceding factors, multiplied by the remaining barycentric coordinates,
    so that the condition numbers of the matrices grow slowly with the
    degree.  The traces on the faces are the basis functions of
    :class:`~skfem.element.ElementTriP`.  The basis of degree
    :math:`p` is contained in the basis of degree :math:`p + 1`.  Only the
    vertex DOFs are nodal.

    The DOFs of an edge are the moments of the derivative along the edge and
    the DOFs of a face are the coefficients of the face basis functions in
    the trace, both defined using the order of the vertices given by their
    global indices.

    """

    nodal_dofs = 1
    refdom = RefTet

    _transform_params = ('p',)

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
        self.doflocs = np.array(
            [[0., 0., 0.], [1., 0., 0.], [0., 1., 0.], [0., 0., 1.]]
            + [[np.nan, np.nan, np.nan]] * (6 * self.edge_dofs
                                            + 4 * self.facet_dofs
                                            + self.interior_dofs)
        )
        # the degrees of the edge function and the Jacobi polynomials
        self._face = [(i, d - 1 - i)
                      for d in range(3, p + 1)
                      for i in range(d - 1, 1, -1)]
        self._interior = [(i, j, d - 2 - i - j)
                          for d in range(4, p + 1)
                          for i in range(d - 2, 1, -1)
                          for j in range(d - 2 - i, -1, -1)]

    def _face_function(self, lam, vertices, i, j):
        """The face function of the face with the given order of the
        vertices and its gradient."""
        a, b, c = vertices
        f, df = _edge(i, lam, a, b)
        g, dg = _jacobi(j, 2 * i - 1, lam, c, lam[a] + lam[b] + lam[c],
                        _DLAM[a] + _DLAM[b] + _DLAM[c])
        return f * g, df * g + f * dg

    def _entity_dof_matrix(self, kind, vertices, basis):
        if kind == 'edge':
            # the moments of the derivative along the edge
            return edge_moments(self, vertices, basis, self.edge_dofs,
                                lambda phi, dphi, t: t @ dphi, shift=1)
        # the coefficients of the face functions in the trace, with respect
        # to a basis of the trace space consisting of the vertex and the edge
        # functions of the face and the face functions defined using the
        # given order of the vertices
        Y, W = _entity_quadrature(3, 2 * self.p)
        X = (self.refdom.p[:, vertices[0]][:, None]
             + entity_tangents(self.refdom, vertices) @ Y)
        lam = _barycentric(X)
        a, b, c = vertices
        M = [lam[v] for v in vertices]
        M += [_edge(k, lam, u, v)[0]
              for u, v in [(a, b), (b, c), (a, c)]
              for k in range(2, self.p + 1)]
        M += [self._face_function(lam, vertices, m, n)[0]
              for m, n in self._face]
        M = np.array(M) * np.sqrt(W)
        U = np.array([self.lbasis(X, i)[0] for i in basis]) * np.sqrt(W)
        C = np.linalg.lstsq(M.T, U.T, rcond=None)[0]
        return C[-self.facet_dofs:]

    def lbasis(self, X, i):
        lam = _barycentric(X)
        zero = 0. * X[0]
        ne, nf = 6 * self.edge_dofs, 4 * self.facet_dofs
        if i < 4:
            return lam[i], np.einsum('d,...->d...', _DLAM[i], 1. + zero)
        i -= 4
        if i < ne:
            edge, j = divmod(i, self.edge_dofs)
            a, b = self.refdom.edges[edge]
            return _edge(j + 2, lam, a, b)
        i -= ne
        if i < nf:
            facet, j = divmod(i, self.facet_dofs)
            m, n = self._face[j]
            return self._face_function(lam, self.refdom.facets[facet], m, n)
        i -= nf
        if i < self.interior_dofs:
            k, m, n = self._interior[i]
            f, df = _edge(k, lam, 0, 1)
            g, dg = _jacobi(m, 2 * k - 1, lam, 2, lam[0] + lam[1] + lam[2],
                            _DLAM[0] + _DLAM[1] + _DLAM[2])
            h, dh = _jacobi(n, 2 * (k + m + 1) - 1, lam, 3, 1. + zero,
                            np.zeros(3))
            return f * g * h, df * g * h + f * dg * h + f * g * dh
        self._index_error()
