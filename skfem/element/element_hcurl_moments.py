import numpy as np
from numpy.polynomial.legendre import leggauss, legval

from .element import Element
from .element_hcurl import ElementHcurl
from .element_transforms import EntityTransforms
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


def _cross_matrix(e):
    """The Jacobian of x -> x times e."""
    return np.array([[0., e[2], -e[1]],
                     [-e[2], 0., e[0]],
                     [e[1], -e[0], 0.]])


class ElementHcurlMoments(EntityTransforms, ElementHcurl):
    """Three-dimensional :math:`H(curl)` element defined through moments.

    The DOFs are moments of the tangential component over the edges and the
    faces and moments over the interior.  The basis is computed by inverting
    the matrix of the DOFs evaluated for a basis of the polynomial space.
    The polynomial space is spanned by fields built from orthogonal
    polynomials, see ``_candidates``, and its basis is orthonormalized in
    L2 so that the matrix of the DOFs is well-conditioned.

    The DOFs of an edge or a face depend on the order of its vertices; they
    are oriented using
    :class:`~skfem.element.element_transforms.EntityTransforms`.

    Subclasses define the spanning fields through ``_candidates``, the
    number of the moments through ``edge_dofs``, ``facet_dofs`` and
    ``interior_dofs``, and the test functions of the interior moments
    through ``_interior_tests``.

    """

    def _init(self):
        P = self.refdom.p
        # an orthonormal basis of the polynomial space
        X, W = get_quadrature(self.refdom, 2 * self.maxdeg)
        F = self._candidates(X)[0]
        lam, vec = np.linalg.eigh(np.einsum('aiq,biq,q->ab', F, F, W))
        keep = lam > 1e-10 * lam.max()
        self._R = (vec[:, keep] / np.sqrt(lam[keep])).T
        D = self._dof_matrix()
        if D.shape[0] != D.shape[1]:
            raise ValueError("The DOFs are not unisolvent.")
        self._coeffs = np.linalg.inv(D).T
        self._X = np.array([])
        self.doflocs = np.array(
            [P[:, edge].mean(axis=1)
             for edge in self.refdom.edges
             for _ in range(self.edge_dofs)]
            + [P[:, facet].mean(axis=1)
               for facet in self.refdom.facets
               for _ in range(self.facet_dofs)]
            + [P.mean(axis=1)] * self.interior_dofs
        )
        self._init_transforms()

    def _candidates(self, X):
        """Evaluate the fields spanning the polynomial space and their
        Jacobians, shapes (number of fields, 3, ...) and
        (number of fields, 3, 3, ...)."""
        raise NotImplementedError

    def _interior_tests(self, X):
        """Evaluate the vector valued test functions of the interior DOFs."""
        raise NotImplementedError

    def _eval_space(self, X):
        """Evaluate the orthonormal basis of the polynomial space and its
        curl."""
        F, J = self._candidates(X)
        phi = np.einsum('kc,ci...->ki...', self._R, F)
        # J[k, i, j] = d phi_i / d x_j
        J = np.einsum('kc,cij...->kij...', self._R, J)
        curl = np.array([J[:, 2, 1] - J[:, 1, 2],
                         J[:, 0, 2] - J[:, 2, 0],
                         J[:, 1, 0] - J[:, 0, 1]]).swapaxes(0, 1)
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

    def lbasis(self, X, i):
        if i < 0 or i >= len(self._coeffs):
            self._index_error()
        if self._X.shape != X.shape or (self._X != X).any():
            self._X = X.copy()
            self._space_eval = self._eval_space(X)
        phi, curl = self._space_eval
        return (np.einsum('k,k...->...', self._coeffs[i], phi),
                np.einsum('k,k...->...', self._coeffs[i], curl))
