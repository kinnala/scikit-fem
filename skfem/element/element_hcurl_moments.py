import itertools

import numpy as np
from numpy.polynomial.legendre import leggauss, legval

from .element import Element
from .element_hcurl import ElementHcurl
from ..quadrature import get_quadrature


def _legendre(j, s):
    """Legendre polynomial of degree j on [0, 1]."""
    c = np.zeros(j + 1)
    c[j] = 1.
    return legval(2. * s - 1., c)


def _gauss(n):
    """Gauss-Legendre rule on [0, 1] with n points."""
    s, w = leggauss(n)
    return (s + 1.) / 2., w / 2.


class ElementHcurlMoments(ElementHcurl):
    """Three-dimensional :math:`H(curl)` element defined through moments.

    The DOFs are moments of the tangential component over the edges and the
    faces and moments over the interior.  The basis is computed by inverting
    the matrix of the DOFs evaluated for a basis of the polynomial space.

    The DOFs of an edge or a face depend on the order of its vertices.  The
    basis functions of the entities shared by several elements are
    transformed in each element so that the DOFs are defined using the
    vertices ordered by their global indices.  The transformations are
    computed once for each orientation of the entities.

    Subclasses define the polynomial space through ``_space``, the number
    of the moments through ``edge_dofs``, ``facet_dofs`` and
    ``interior_dofs``, and the test functions of the interior moments
    through ``_interior_tests``.

    """

    def _init(self):
        P = self.refdom.p
        self._monomials = [m for m in itertools.product(
            range(self.maxdeg + 1), repeat=3) if self._monomial_ok(m)]
        self._space_coeffs = self._space()
        nspace = len(self._space_coeffs)
        D = self._dof_matrix()
        if D.shape != (nspace, nspace):
            raise ValueError("The DOFs are not unisolvent.")
        self._coeffs = np.linalg.inv(D).T
        self._X = np.array([])
        # transformations of the entity DOFs for each orientation
        self._transforms = {}
        for kind, entities in [('edge', self.refdom.edges),
                               ('facet', self.refdom.facets)]:
            for e, vertices in enumerate(entities):
                ix = self._entity_dofs(kind, e)
                for state in self._states(len(vertices)):
                    if state == tuple(range(len(vertices))):
                        continue
                    rows = self._entity_functionals(
                        kind, [vertices[k] for k in state])
                    A = np.array(rows) @ self._coeffs.T
                    other = np.delete(A, ix, axis=1)
                    if np.abs(other).max() > 1e-8 * np.abs(A).max():
                        raise ValueError("The DOFs of an entity are not "
                                         "invariant under its symmetries.")
                    self._transforms[(kind, e, state)] = (
                        np.linalg.inv(A[:, ix]).T)
        self.doflocs = np.array(
            [P[:, edge].mean(axis=1)
             for edge in self.refdom.edges
             for _ in range(self.edge_dofs)]
            + [P[:, facet].mean(axis=1)
               for facet in self.refdom.facets
               for _ in range(self.facet_dofs)]
            + [P.mean(axis=1)] * self.interior_dofs
        )

    def _monomial_ok(self, m):
        """Include the monomial in the representation of the space."""
        return sum(m) <= self.maxdeg

    def _space(self):
        """Return a basis of the polynomial space as an array of shape
        (dimension of the space, 3, number of monomials)."""
        raise NotImplementedError

    def _interior_tests(self, X):
        """Evaluate the vector valued test functions of the interior DOFs."""
        raise NotImplementedError

    @staticmethod
    def _states(nverts):
        """Orientations of an entity as the orders of its vertices."""
        if nverts == 4:
            # the symmetries of a square, the vertices are in a cycle
            return [tuple((k0 + d * m) % 4 for m in range(4))
                    for k0 in range(4) for d in (1, -1)]
        return list(itertools.permutations(range(nverts)))

    @staticmethod
    def _global_state(g):
        """The orientation of an entity given the global indices of its
        vertices, shape (number of vertices, number of elements)."""
        if g.shape[0] == 4:
            k0 = np.argmin(g, axis=0)
            ix = np.arange(g.shape[1])
            d = np.where(g[(k0 + 1) % 4, ix] < g[(k0 - 1) % 4, ix], 1, -1)
            return np.array([(k0 + d * m) % 4 for m in range(4)])
        return np.argsort(g, axis=0)

    def _entity_dofs(self, kind, e):
        if kind == 'edge':
            return list(range(e * self.edge_dofs, (e + 1) * self.edge_dofs))
        offset = self.refdom.nedges * self.edge_dofs
        return list(range(offset + e * self.facet_dofs,
                          offset + (e + 1) * self.facet_dofs))

    def _eval_monomials(self, X):
        x = [[np.ones_like(X[0])] for _ in range(3)]
        for c in range(3):
            for _ in range(self.maxdeg):
                x[c].append(x[c][-1] * X[c])

        def deriv(m, c):
            if m[c] == 0:
                return 0. * X[0]
            return m[c] * np.prod([x[k][m[k] - (k == c)] for k in range(3)],
                                  axis=0)

        M = np.array([np.prod([x[k][m[k]] for k in range(3)], axis=0)
                      for m in self._monomials])
        dM = np.array([[deriv(m, c) for m in self._monomials]
                       for c in range(3)])
        return M, dM

    def _eval_space(self, X):
        """Evaluate the basis of the polynomial space and its curl."""
        M, dM = self._eval_monomials(X)
        S = self._space_coeffs
        phi = np.einsum('kim,m...->ki...', S, M)
        # dphi[k, i, j] = d phi_i / d x_j
        dphi = np.einsum('kim,jm...->kij...', S, dM)
        curl = np.array([dphi[:, 2, 1] - dphi[:, 1, 2],
                         dphi[:, 0, 2] - dphi[:, 2, 0],
                         dphi[:, 1, 0] - dphi[:, 0, 1]]).swapaxes(0, 1)
        return phi, curl

    def _entity_functionals(self, kind, vertices):
        """Evaluate the DOFs of an entity for the basis of the space; the
        DOFs depend on the order of the vertices."""
        P = self.refdom.p
        w = [P[:, v] for v in vertices]
        rows = []
        if kind == 'edge':
            s, ws = _gauss(self.maxdeg + 2)
            tangent = w[1] - w[0]
            phi, _ = self._eval_space(w[0][:, None] + tangent[:, None] * s)
            ut = np.einsum('i,kiq->kq', tangent, phi)
            for j in range(self.edge_dofs):
                rows.append(np.sum(ut * _legendre(j, s) * ws, axis=1))
        elif len(vertices) == 3:
            Xf, Wf = get_quadrature(self.refdom.brefdom, 2 * self.maxdeg + 2)
            Wf = Wf / np.sum(Wf)
            pts = (w[0][:, None] + (w[1] - w[0])[:, None] * Xf[0]
                   + (w[2] - w[0])[:, None] * Xf[1])
            phi, _ = self._eval_space(pts)
            for tangent in [w[1] - w[0], w[2] - w[0]]:
                rows.append(np.sum(np.einsum('i,kiq->kq', tangent, phi) * Wf,
                                   axis=1))
        else:
            s, ws = _gauss(self.maxdeg + 2)
            s1, s2 = (a.flatten() for a in np.meshgrid(s, s))
            Wf = np.outer(ws, ws).flatten()
            t1, t2 = w[1] - w[0], w[3] - w[0]
            pts = (w[0][:, None] + t1[:, None] * s1 + t2[:, None] * s2)
            phi, _ = self._eval_space(pts)
            # the tangential component in the direction of t1 is tested
            # against polynomials in the corresponding coordinate s1
            for tangent, coord in [(t1, s1), (t2, s2)]:
                ut = np.einsum('i,kiq->kq', tangent, phi)
                for j in range(self.facet_dofs // 2):
                    rows.append(np.sum(ut * _legendre(j, coord) * Wf,
                                       axis=1))
        return rows

    def _dof_matrix(self):
        rows = []
        for edge in self.refdom.edges:
            rows += self._entity_functionals('edge', edge)
        for facet in self.refdom.facets:
            rows += self._entity_functionals('facet', facet)
        if self.interior_dofs > 0:
            X, W = get_quadrature(self.refdom, 2 * self.maxdeg + 2)
            phi, _ = self._eval_space(X)
            for q in self._interior_tests(X):
                rows.append(np.sum(np.einsum('kiq,iq->kq', phi, q) * W,
                                   axis=1))
        return np.array(rows)

    def orient(self, mapping, i, tind=None):
        """The orientation is included in the transformation of the basis,
        see ``_oriented_lbasis``."""
        return Element.orient(self, mapping, i, tind)

    def _oriented_lbasis(self, mapping, X, i, tind=None):
        """Transform the basis functions of the edges and the faces so that
        their DOFs are defined using the global vertex indices."""
        phi, curl = self.lbasis(X, i)
        nedge = self.refdom.nedges * self.edge_dofs
        nfacet = self.refdom.nfacets * self.facet_dofs
        if i < nedge:
            kind, (e, j) = 'edge', divmod(i, self.edge_dofs)
            vertices = self.refdom.edges[e]
        elif i < nedge + nfacet:
            kind, (e, j) = 'facet', divmod(i - nedge, self.facet_dofs)
            vertices = self.refdom.facets[e]
        else:
            return phi, curl, None
        t = mapping.mesh.t if tind is None else mapping.mesh.t[:, tind]
        g = t[np.array(vertices)]
        states = self._global_state(g)
        identity = np.all(states == np.arange(len(vertices))[:, None], axis=0)
        if identity.all():
            return phi, curl, None
        ix = self._entity_dofs(kind, e)
        # the coefficients of the entity basis functions for each element
        W = np.zeros((g.shape[1], len(ix)))
        W[identity, j] = 1.
        for state in self._states(len(vertices)):
            mask = np.all(states == np.array(state)[:, None], axis=0)
            if mask.any() and state != tuple(range(len(vertices))):
                W[mask] = self._transforms[(kind, e, state)][j]
        fields = [self.lbasis(X, k) for k in ix]
        if X.ndim == 2:
            return (np.einsum('em,miq->ieq', W,
                              np.array([f[0] for f in fields])),
                    np.einsum('em,miq->ieq', W,
                              np.array([f[1] for f in fields])),
                    None)
        return (np.einsum('em,mieq->ieq', W, np.array([f[0] for f in fields])),
                np.einsum('em,mieq->ieq', W, np.array([f[1] for f in fields])),
                None)

    def lbasis(self, X, i):
        if i < 0 or i >= len(self._coeffs):
            self._index_error()
        if self._X.shape != X.shape or (self._X != X).any():
            self._X = X.copy()
            self._space_eval = self._eval_space(X)
        phi, curl = self._space_eval
        return (np.einsum('k,k...->...', self._coeffs[i], phi),
                np.einsum('k,k...->...', self._coeffs[i], curl))
