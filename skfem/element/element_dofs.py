import numpy as np

from .element_transforms import _entities


class ElementDOFs:
    """A basis dual to the DOFs of the element.

    The basis is computed by inverting the matrix of the DOFs evaluated for
    the functions spanning the polynomial space.  A class using this mixin
    defines:

    - ``_eval_space(X)`` which evaluates the spanning functions, returning a
      tuple of the values, the derivatives (e.g. the gradient, the
      divergence or the curl) and, optionally, other components, each with
      the spanning functions along the first axis.
    - ``_entity_dofs(kind, vertices, basis, evaluate)`` which evaluates the
      DOFs of an edge or a facet, given the order of its vertices, for the
      functions ``basis`` evaluated by ``evaluate(X, k)``, see the helpers in
      :mod:`~skfem.element.element_transforms`.
    - ``_nodal_dofs(basis, evaluate)`` and ``_interior_dofs(basis,
      evaluate)`` if the element has nodal or interior DOFs.

    and calls ``_init_dofs()`` when the numbers of the DOFs are set.  The
    DOFs of the edges and the facets are oriented using
    :mod:`~skfem.element.element_transforms`.  A class may override
    ``_dof_matrix(basis, evaluate)`` which evaluates all the DOFs, e.g., if
    they can be evaluated at once.

    """

    def _init_dofs(self):
        self._X = np.array([])
        space = range(len(self._eval_space(self.refdom.p[:, :1])[0]))
        D = self._dof_matrix(space, self._space_function)
        if D.shape[0] != D.shape[1]:
            raise ValueError("The DOFs are not unisolvent.")
        self._coeffs = np.linalg.inv(D).T
        self._X = np.array([])

    def _dof_matrix(self, basis, evaluate):
        """Evaluate all the DOFs for the given functions."""
        rows = []
        if self.nodal_dofs > 0:
            rows += list(self._nodal_dofs(basis, evaluate))
        for kind, _, vertices, _ in _entities(self):
            rows += list(self._entity_dofs(kind, list(vertices), basis,
                                           evaluate))
        if self.interior_dofs > 0:
            rows += list(self._interior_dofs(basis, evaluate))
        return np.array(rows)

    def _eval_space(self, X):
        raise NotImplementedError

    def _entity_dofs(self, kind, vertices, basis, evaluate):
        raise NotImplementedError

    def _nodal_dofs(self, basis, evaluate):
        raise NotImplementedError

    def _interior_dofs(self, basis, evaluate):
        raise NotImplementedError

    def _cached_space(self, X):
        if self._X.shape != X.shape or (self._X != X).any():
            self._X = X.copy()
            self._space = self._eval_space(X)
        return self._space

    def _space_function(self, X, k):
        """Evaluate the k'th spanning function."""
        return tuple(None if c is None else c[k]
                     for c in self._cached_space(X))

    def _space_at(self, X, i, components):
        """Evaluate the given components of the i'th basis function."""
        if i < 0 or i >= len(self._coeffs):
            self._index_error()
        space = self._cached_space(X)
        return tuple(np.einsum('k,k...->...', self._coeffs[i], space[c])
                     for c in components)

    def lbasis(self, X, i):
        return self._space_at(X, i, (0, 1))

    def _entity_dof_matrix(self, kind, vertices, basis):
        return self._entity_dofs(kind, vertices, basis, self.lbasis)


def orthonormal_combinations(F, W):
    """The coefficients of an L2 orthonormal basis of the span of the
    vector valued functions ``F``, evaluated at the quadrature points with
    the weights ``W``; linearly dependent functions are dropped."""
    lam, vec = np.linalg.eigh(np.einsum('aiq,biq,q->ab', F, F, W))
    keep = lam > 1e-10 * lam.max()
    return (vec[:, keep] / np.sqrt(lam[keep])).T


def curl_from_jacobian(J):
    """The curl of vector fields given their Jacobians ``J[k, i, j] = d
    phi_i / d x_j``, shape (number of fields, 3, 3, ...)."""
    return np.array([J[:, 2, 1] - J[:, 1, 2],
                     J[:, 0, 2] - J[:, 2, 0],
                     J[:, 1, 0] - J[:, 0, 1]]).swapaxes(0, 1)


def entity_midpoints(elem):
    """The locations of the DOFs of an element with moments on the edges,
    the facets and in the interior, i.e. the midpoints of the entities."""
    P = elem.refdom.p
    return np.array(
        [P[:, list(vertices)].mean(axis=1)
         for _, _, vertices, ix in _entities(elem)
         for _ in ix]
        + [P.mean(axis=1)] * elem.interior_dofs
    )
