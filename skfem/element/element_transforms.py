import itertools

import numpy as np


class EntityTransforms:
    """Orient the DOFs of the edges and faces of three-dimensional elements.

    The DOFs of an edge or a face may depend on the order of its vertices,
    e.g., the moments of the tangential component or the point values at
    several points.  For each orientation of the entities, the basis
    functions of the entity are transformed so that the DOFs are defined
    using the vertices ordered by their global indices.  The transformations
    are computed once from the DOFs evaluated for the basis.

    A class using this mixin defines ``_coeffs``, the coefficients of the
    basis functions in a basis of the polynomial space, and
    ``_entity_functionals(kind, vertices)`` which evaluates the DOFs of an
    entity, given the order of its vertices, for the basis of the space.

    """

    def _init_transforms(self):
        self._transforms = {}
        for kind, entities in [('edge', self.refdom.edges),
                               ('facet', self.refdom.facets)]:
            for e, vertices in enumerate(entities):
                ix = self._entity_dofs(kind, e)
                if len(ix) == 0:
                    continue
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
        """The local indices of the DOFs of an edge or a facet."""
        offset = self.refdom.nnodes * self.nodal_dofs
        if kind == 'edge':
            return list(range(offset + e * self.edge_dofs,
                              offset + (e + 1) * self.edge_dofs))
        offset += self.refdom.nedges * self.edge_dofs
        return list(range(offset + e * self.facet_dofs,
                          offset + (e + 1) * self.facet_dofs))

    def _dof_sources(self, mesh):
        """The local DOF of the reference element whose location corresponds
        to each local DOF in each element, or None if they are the same.

        Only the transformations which permute the DOFs, e.g., point values
        at several points, change the locations.

        """
        src = None
        nbfun = len(self.doflocs)
        for kind, entities in [('edge', self.refdom.edges),
                               ('facet', self.refdom.facets)]:
            for e, vertices in enumerate(entities):
                ix = self._entity_dofs(kind, e)
                if len(ix) == 0:
                    continue
                states = self._global_state(mesh.t[np.array(vertices)])
                for state in self._states(len(vertices)):
                    if state == tuple(range(len(vertices))):
                        continue
                    mask = np.all(states == np.array(state)[:, None], axis=0)
                    if not mask.any():
                        continue
                    T = self._transforms[(kind, e, state)]
                    for j, row in enumerate(T):
                        nonzero = np.nonzero(np.abs(row) > 1e-10)[0]
                        if len(nonzero) != 1:
                            continue
                        k = ix[nonzero[0]]
                        if np.array_equal(self.doflocs[ix[j]],
                                          self.doflocs[k]):
                            continue
                        if src is None:
                            src = np.tile(np.arange(nbfun)[:, None],
                                          (1, mesh.t.shape[1]))
                        src[ix[j], mask] = k
        return src

    def _oriented_lbasis(self, mapping, X, i, tind=None):
        """Transform the basis functions of the edges and the faces so that
        their DOFs are defined using the global vertex indices."""
        phi, dphi = self.lbasis(X, i)
        offset = self.refdom.nnodes * self.nodal_dofs
        nedge = self.refdom.nedges * self.edge_dofs
        nfacet = self.refdom.nfacets * self.facet_dofs
        if offset <= i < offset + nedge:
            kind, (e, j) = 'edge', divmod(i - offset, self.edge_dofs)
            vertices = self.refdom.edges[e]
        elif offset + nedge <= i < offset + nedge + nfacet:
            kind, (e, j) = 'facet', divmod(i - offset - nedge,
                                           self.facet_dofs)
            vertices = self.refdom.facets[e]
        else:
            return phi, dphi, None
        t = mapping.mesh.t if tind is None else mapping.mesh.t[:, tind]
        g = t[np.array(vertices)]
        states = self._global_state(g)
        identity = np.all(states == np.arange(len(vertices))[:, None], axis=0)
        if identity.all():
            return phi, dphi, None
        ix = self._entity_dofs(kind, e)
        # the coefficients of the entity basis functions for each element
        W = np.zeros((g.shape[1], len(ix)))
        W[identity, j] = 1.
        for state in self._states(len(vertices)):
            mask = np.all(states == np.array(state)[:, None], axis=0)
            if mask.any() and state != tuple(range(len(vertices))):
                W[mask] = self._transforms[(kind, e, state)][j]
        fields = [self.lbasis(X, k) for k in ix]
        # with X shared by the elements, the result differs per element
        sub = 'em,m...q->...eq' if X.ndim == 2 else 'em,m...eq->...eq'
        return (np.einsum(sub, W, np.array([f[0] for f in fields])),
                np.einsum(sub, W, np.array([f[1] for f in fields])),
                None)
