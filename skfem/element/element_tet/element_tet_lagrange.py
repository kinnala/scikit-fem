import numpy as np

from ..element_h1 import ElementH1
from ..element_dofs import ElementDOFs
from ..element_transforms import lattice_points, lattice_values, point_values
from ..orthogonal import dubiner_tet
from ...refdom import RefTet
from ...quadrature import get_quadrature


class ElementTetLagrange(ElementDOFs, ElementH1):
    """Piecewise :math:`p`'th order Lagrange element with equispaced nodes.

    The basis is the nodal basis of the equispaced points, computed using
    the orthonormal Dubiner polynomials on the reference element.  The DOFs
    on the edges and the faces are oriented using the global vertex indices,
    see :mod:`~skfem.element.element_transforms`.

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
        # normalize the Dubiner polynomials in L2
        Xq, Wq = get_quadrature(self.refdom, 2 * p)
        self._scale = 1. / np.sqrt(np.sum(dubiner_tet(p, Xq)[0] ** 2 * Wq,
                                          axis=1))
        P = self.refdom.p
        self.doflocs = np.array(
            [P[:, v] for v in range(4)]
            + [q for e in self.refdom.edges
               for q in lattice_points(self.refdom, e, p)]
            + [q for f in self.refdom.facets
               for q in lattice_points(self.refdom, f, p)]
            + lattice_points(self.refdom, [0, 1, 2, 3], p)
        )
        self._init_dofs()

    def _eval_space(self, X):
        """Evaluate the orthonormal Dubiner polynomials and their
        gradients."""
        psi, dpsi, _ = dubiner_tet(self.p, X)
        scale = self._scale.reshape((-1,) + (1,) * (X.ndim - 1))
        return scale * psi, scale[:, None] * dpsi

    def _dof_matrix(self, basis, evaluate):
        # the values at the nodes, evaluated at once
        return point_values(self, list(self.doflocs), basis, evaluate)

    def _nodal_dofs(self, basis, evaluate):
        return point_values(self, list(self.refdom.p.T), basis, evaluate)

    def _entity_dofs(self, kind, vertices, basis, evaluate):
        return lattice_values(self, vertices, basis, self.p, evaluate)

    def _interior_dofs(self, basis, evaluate):
        return lattice_values(self, [0, 1, 2, 3], basis, self.p, evaluate)
