import numpy as np

from ..element_hdiv import ElementHdiv
from ..element_dofs import ElementDOFs
from ...refdom import RefTri
from ...quadrature import get_quadrature
from ..orthogonal import dubiner_tri
from ..element_transforms import (edge_moments, entity_normal,
                                  interior_moments)


def _vector_dubiner(v, vx, vy):
    """Return the vector valued polynomials with one nonzero component."""
    zero = 0. * v[0]
    phi, div = [], []
    for k in range(len(v)):
        phi += [np.array([v[k], zero]), np.array([zero, v[k]])]
        div += [vx[k], vy[k]]
    return phi, div


class _ElementTriHdiv(ElementDOFs, ElementHdiv):
    """Common parts of the triangular H(div) elements of degree p.

    The facet DOFs are the moments of the normal component against the
    Legendre polynomials.  The polynomial space is evaluated in the
    subclasses using the normalized Dubiner polynomials of degree ``_deg``.

    """

    refdom = RefTri

    def _init(self, p, facet_dofs, interior_dofs, deg):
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
        self._scale = 1. / np.sqrt(np.sum(dubiner_tri(deg, Xq)[0] ** 2 * Wq,
                                          axis=1))
        self._init_dofs()

    def _eval_dubiner(self, X):
        v, dv, deg = dubiner_tri(self._deg, X)
        vx, vy = dv[:, 0], dv[:, 1]
        scale = self._scale[(slice(None),) + (None,) * (X.ndim - 1)]
        return scale * v, scale * vx, scale * vy, deg

    def _eval_space(self, X):
        """Evaluate a basis of the polynomial space and its divergence."""
        raise NotImplementedError

    def _interior_tests(self, X):
        """Evaluate the vector valued test functions of the interior DOFs."""
        raise NotImplementedError

    def _entity_dofs(self, kind, vertices, basis, evaluate):
        # the moments of the normal component
        n = entity_normal(self.refdom, vertices)
        return edge_moments(self, vertices, basis, self.facet_dofs,
                            lambda phi, dphi, t: n @ phi, evaluate=evaluate)

    def _interior_dofs(self, basis, evaluate):
        # the moments against vector valued test functions
        return interior_moments(self, self._interior_tests, 2 * self.p,
                                basis, evaluate)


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

    """

    _transform_params = ('p',)

    def __init__(self, p):
        if p < 1:
            raise ValueError("p < 1 not supported.")
        self._init(p, p, p * (p - 1), p - 1)

    def _eval_space(self, X):
        v, vx, vy, deg = self._eval_dubiner(X)
        phi, div = _vector_dubiner(v, vx, vy)
        x, y = X
        for k in np.nonzero(deg == self.p - 1)[0]:
            phi.append(np.array([x * v[k], y * v[k]]))
            div.append(2. * v[k] + x * vx[k] + y * vy[k])
        return np.array(phi), np.array(div)

    def _interior_tests(self, X):
        q = dubiner_tri(self.p - 2, X)[0]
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

    """

    _transform_params = ('p',)

    def __init__(self, p):
        if p < 1:
            raise ValueError("p < 1 not supported.")
        self._init(p, p + 1, (p - 1) * (p + 1), p)

    def _eval_space(self, X):
        v, vx, vy, _ = self._eval_dubiner(X)
        phi, div = _vector_dubiner(v, vx, vy)
        return np.array(phi), np.array(div)

    def _interior_tests(self, X):
        # Nedelec of the first kind is rotated Raviart-Thomas
        phi = ElementTriRT(self.p - 1)._eval_space(X)[0]
        return [np.array([-f[1], f[0]]) for f in phi]
