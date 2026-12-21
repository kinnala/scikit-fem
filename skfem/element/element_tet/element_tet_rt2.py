import numpy as np

from ..element_hdiv import ElementHdiv
from ..element_dofs import ElementDOFs, orthonormal_combinations
from ..element_transforms import face_normal_moments, interior_moments
from ..orthogonal import dubiner_tet
from ...refdom import RefTet
from ...quadrature import get_quadrature


class _ElementTetHdiv(ElementDOFs, ElementHdiv):
    """Common parts of the tetrahedral H(div) elements.

    The facet DOFs are the moments of the normal component against the
    barycentric coordinates of the facet vertices, so that a reordering of
    the vertices permutes the DOFs and changes their signs.  The interior
    DOFs are the means of the three components.  The basis is computed from
    an L2 orthonormal basis of the polynomial space spanned by
    ``_candidates``.

    """

    facet_dofs = 3
    refdom = RefTet

    _transform_params = ()

    def __init__(self):
        X, W = get_quadrature(self.refdom, 2 * self.maxdeg)
        self._R = orthonormal_combinations(self._candidates(X)[0], W)
        # the j'th DOF of a facet is located near its j'th vertex
        P = self.refdom.p
        self.doflocs = np.array(
            [(P[:, f].sum(axis=1) + P[:, f[j]]) / 4.
             for f in self.refdom.facets
             for j in range(3)]
            + [P.mean(axis=1)] * self.interior_dofs
        )
        self._init_dofs()

    def _eval_space(self, X):
        F, D = self._candidates(X)
        return (np.einsum('kc,ci...->ki...', self._R, F),
                np.einsum('kc,c...->k...', self._R, D))

    def _entity_dofs(self, kind, vertices, basis, evaluate):
        return face_normal_moments(self, vertices, basis, evaluate)

    def _interior_dofs(self, basis, evaluate):
        return interior_moments(self, lambda X: list(np.eye(3)[:, :, None]
                                                     + 0. * X[0]),
                                2 * self.maxdeg, basis, evaluate)

    def _candidates(self, X):
        """The fields e_c psi where psi are the Dubiner polynomials of degree
        at most ``_deg``, and the fields x psi for the highest degree if
        ``_rt``; and their divergences."""
        psi, dpsi, deg = dubiner_tet(self._deg, X)
        F, D = [], []
        for c in range(3):
            e = np.eye(3)[c]
            for m in range(len(psi)):
                F.append(np.einsum('i,...->i...', e, psi[m]))
                D.append(dpsi[m, c])
        if self._rt:
            for m in np.nonzero(deg == self._deg)[0]:
                F.append(X * psi[m])
                D.append(3. * psi[m]
                         + np.einsum('i...,i...->...', X, dpsi[m]))
        return np.array(F), np.array(D)


class ElementTetRT2(_ElementTetHdiv):
    """The quadratic Raviart-Thomas element.

    The polynomial space is :math:`P_1^3 + x P_1`.  The DOFs are the moments
    of the normal component against the barycentric coordinates of the
    vertices on the facets, and the means of the three components in the
    interior.  The basis is computed from an L2 orthonormal basis of the
    polynomial space.

    """

    interior_dofs = 3
    maxdeg = 2
    dofnames = ['u^n', 'u^n', 'u^n', 'NA', 'NA', 'NA']

    # P_1^3 + x P_1
    _deg = 1
    _rt = True

    _transform_params = ()
