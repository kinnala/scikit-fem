import numpy as np
from numpy.polynomial.legendre import leggauss, legval
from scipy.special import eval_jacobi

from ..element_hdiv import ElementHdiv
from ..discrete_field import DiscreteField
from ...refdom import RefTri
from ...quadrature import get_quadrature
from .element_tri_p import _scaled_legendre


def _dubiner(X, n):
    """Evaluate the Dubiner polynomials of degree at most n.

    Returns the values, the partial derivatives and the degrees.  The
    polynomials are orthogonal over the reference triangle.

    """
    x, y = X
    s, t = 2. * x + y - 1., 1. - y
    A, As, At = _scaled_legendre(n, s, t)
    vals, dxs, dys, degs = [], [], [], []
    for d in range(n + 1):
        for i in range(d, -1, -1):
            j = d - i
            B = eval_jacobi(j, 2 * i + 1, 0, 2. * y - 1.)
            dB = (0. * y if j == 0 else
                  (j + 2 * i + 2) * eval_jacobi(j - 1, 2 * i + 2, 1,
                                                2. * y - 1.))
            vals.append(A[i] * B)
            dxs.append(2. * As[i] * B)
            dys.append((As[i] - At[i]) * B + A[i] * dB)
            degs.append(d)
    return np.array(vals), np.array(dxs), np.array(dys), np.array(degs)


def _vector_dubiner(v, vx, vy, with_grad):
    """Return the vector valued polynomials with one nonzero component."""
    zero = 0. * v[0]
    phi, div, grad = [], [], []
    for k in range(len(v)):
        phi += [np.array([v[k], zero]), np.array([zero, v[k]])]
        div += [vx[k], vy[k]]
        if with_grad:
            grad += [np.array([[vx[k], vy[k]], [zero, zero]]),
                     np.array([[zero, zero], [vx[k], vy[k]]])]
    return phi, div, grad


class _ElementTriHdiv(ElementHdiv):
    """Common parts of the triangular H(div) elements of degree p.

    The facet DOFs are the moments of the normal component against the
    Legendre polynomials.  The polynomial space is evaluated in the
    subclasses using the normalized Dubiner polynomials of degree ``_deg``.

    """

    refdom = RefTri

    def _init(self, p, facet_dofs, interior_dofs, deg, derivatives):
        if derivatives not in (0, 1):
            raise ValueError("derivatives must be 0 or 1.")
        self.derivatives = derivatives
        self.p = p
        self.maxdeg = p
        self.facet_dofs = facet_dofs
        self.interior_dofs = interior_dofs
        self.dofnames = ['u^n'] * facet_dofs + ['NA'] * interior_dofs
        s = (np.arange(facet_dofs) + 1.) / (facet_dofs + 1.)
        P = self.refdom.p
        self.doflocs = np.array(
            [P[:, a] + sj * (P[:, b] - P[:, a])
             for a, b in self.refdom.facets
             for sj in s]
            + [[1. / 3., 1. / 3.]] * interior_dofs
        )
        # normalize the Dubiner polynomials in L2
        self._deg = deg
        Xq, Wq = get_quadrature(self.refdom, 2 * p)
        self._scale = 1. / np.sqrt(np.sum(_dubiner(Xq, deg)[0] ** 2 * Wq,
                                          axis=1))
        self._coeffs = np.linalg.inv(self._dof_matrix()).T
        self._X = np.array([])

    def _eval_dubiner(self, X):
        v, vx, vy, deg = _dubiner(X, self._deg)
        scale = self._scale[(slice(None),) + (None,) * (X.ndim - 1)]
        return scale * v, scale * vx, scale * vy, deg

    def _eval_space(self, X):
        """Evaluate a basis of the polynomial space, its divergence and, if
        ``derivatives=1``, its gradient."""
        raise NotImplementedError

    def _interior_tests(self, X):
        """Evaluate the vector valued test functions of the interior DOFs."""
        raise NotImplementedError

    def _dof_matrix(self):
        """Evaluate the DOFs for the basis of the polynomial space."""
        rows = []
        # normal moments on the facets
        s, w = leggauss(self.p + 1)
        s, w = (s + 1.) / 2., w / 2.
        P = self.refdom.p
        for a, b in self.refdom.facets:
            tangent = P[:, b] - P[:, a]
            length = np.linalg.norm(tangent)
            normal = np.array([tangent[1], -tangent[0]]) / length
            if np.dot(normal, P[:, a] - P.mean(axis=1)) < 0:
                normal = -normal
            phi = self._eval_space(P[:, [a]] + tangent[:, None] * s)[0]
            un = np.einsum('i,kiq->kq', normal, phi)
            for j in range(self.facet_dofs):
                c = np.zeros(j + 1)
                c[j] = 1.
                rows.append(np.sum(un * legval(2. * s - 1., c) * w,
                                   axis=1) * length)
        # moments against vector valued test functions in the interior
        if self.interior_dofs > 0:
            X, W = get_quadrature(self.refdom, 2 * self.p)
            phi = self._eval_space(X)[0]
            for q in self._interior_tests(X):
                rows.append(np.sum(np.einsum('kiq,iq->kq', phi, q) * W,
                                   axis=1))
        return np.array(rows)

    def reversed_facet_dof(self, j):
        # P_j(-s) = (-1) ** j P_j(s)
        return j, (-1.) ** j

    def _space_at(self, X, i, components):
        """Evaluate the given components of the i'th basis function, i.e.
        0 for the value, 1 for the divergence and 2 for the gradient."""
        if i < 0 or i >= 3 * self.facet_dofs + self.interior_dofs:
            self._index_error()
        if self._X.shape != X.shape or (self._X != X).any():
            self._X = X.copy()
            self._space = self._eval_space(X)
        return tuple(np.einsum('k,k...->...', self._coeffs[i],
                               self._space[c])
                     for c in components)

    def lbasis(self, X, i):
        return self._space_at(X, i, (0, 1))

    def gbasis(self, mapping, X, i, tind=None):
        """Contravariant Piola transformation.

        The gradient is included if ``derivatives=1`` and the mapping is
        affine.

        """
        field = super().gbasis(mapping, X, i, tind)[0]
        if self.derivatives == 0:
            return (field,)
        from ...mapping import MappingAffine
        if not isinstance(mapping, MappingAffine):
            return (field,)
        # the facet DOFs only change sign, see reversed_facet_dof
        _, _, sign = self._oriented_lbasis(mapping, X, i, tind)
        orient = self.orient(mapping, i, tind)
        if sign is not None:
            orient = orient * sign
        G, = self._space_at(X, i, (2,))
        DF = mapping.DF(X, tind)
        invDF = mapping.invDF(X, tind)
        detDF = mapping.detDF(X, tind)
        weight = orient[:, None] / np.abs(detDF)
        if G.ndim == 3:
            grad = np.einsum('iakl,abl,bjkl,kl->ijkl', DF, G, invDF, weight)
        else:
            grad = np.einsum('iakl,abkl,bjkl,kl->ijkl', DF, G, invDF,
                             weight)
        return (DiscreteField(value=np.asarray(field), div=field.div,
                              grad=grad),)


class ElementTriRT(_ElementTriHdiv):
    """The Raviart-Thomas element of degree :math:`p`.

    The DOFs are the moments of the normal component against the Legendre
    polynomials of degree :math:`p - 1` on the facets, and the moments
    against the vector valued polynomials of degree :math:`p - 2` in the
    interior.  ``ElementTriRT(1)`` is the lowest order element.

    Parameters
    ----------
    p
        The polynomial degree.
    derivatives
        Use ``1`` to include the gradient in the global basis, e.g., for
        discontinuous Galerkin methods.  Supported only for affine
        mappings.  By default ``0``, i.e. only the values and the
        divergence.

    """

    def __init__(self, p, derivatives=0):
        if p < 1:
            raise ValueError("p < 1 not supported.")
        self._init(p, p, p * (p - 1), p - 1, derivatives)

    def _eval_space(self, X):
        v, vx, vy, deg = self._eval_dubiner(X)
        with_grad = self.derivatives > 0
        phi, div, grad = _vector_dubiner(v, vx, vy, with_grad)
        x, y = X
        for k in np.nonzero(deg == self.p - 1)[0]:
            phi.append(np.array([x * v[k], y * v[k]]))
            div.append(2. * v[k] + x * vx[k] + y * vy[k])
            if with_grad:
                grad.append(np.array([[v[k] + x * vx[k], x * vy[k]],
                                      [y * vx[k], v[k] + y * vy[k]]]))
        return (np.array(phi), np.array(div),
                np.array(grad) if with_grad else None)

    def _interior_tests(self, X):
        q = _dubiner(X, self.p - 2)[0]
        zero = 0. * q[0]
        return [t for qm in q for t in (np.array([qm, zero]),
                                        np.array([zero, qm]))]


class ElementTriBDM(_ElementTriHdiv):
    """The Brezzi-Douglas-Marini element of degree :math:`p`.

    The polynomial space consists of the vector valued polynomials of degree
    :math:`p`.  The DOFs are the moments of the normal component against the
    Legendre polynomials of degree :math:`p` on the facets, and the moments
    against the Nedelec space of the first kind and of degree :math:`p - 1`
    in the interior.  ``ElementTriBDM(1)`` is the lowest order element.

    Parameters
    ----------
    p
        The polynomial degree.
    derivatives
        Use ``1`` to include the gradient in the global basis, e.g., for
        discontinuous Galerkin methods.  Supported only for affine
        mappings.  By default ``0``, i.e. only the values and the
        divergence.

    """

    def __init__(self, p, derivatives=0):
        if p < 1:
            raise ValueError("p < 1 not supported.")
        self._init(p, p + 1, (p - 1) * (p + 1), p, derivatives)

    def _eval_space(self, X):
        v, vx, vy, _ = self._eval_dubiner(X)
        with_grad = self.derivatives > 0
        phi, div, grad = _vector_dubiner(v, vx, vy, with_grad)
        return (np.array(phi), np.array(div),
                np.array(grad) if with_grad else None)

    def _interior_tests(self, X):
        # Nedelec of the first kind is rotated Raviart-Thomas
        phi = ElementTriRT(self.p - 1)._eval_space(X)[0]
        return [np.array([-f[1], f[0]]) for f in phi]
