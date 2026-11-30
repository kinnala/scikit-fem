import numpy as np
from .element import Element
from .element_transforms import entity_means, entity_tangents
from .discrete_field import DiscreteField


class ElementHcurl(Element):
    """:math:`H(curl)`-conforming basis defined through a reference element."""

    def _entity_dof_matrix(self, kind, vertices, basis):
        """The mean of the tangential component over an edge; the tangent
        changes sign with the order of the vertices."""
        ndofs = self.edge_dofs if self.dim == 3 else self.facet_dofs
        if kind != ('edge' if self.dim == 3 else 'facet') or ndofs != 1:
            raise NotImplementedError("{} must define _entity_dof_matrix."
                                      .format(type(self).__name__))
        t = entity_tangents(self.refdom, vertices)[:, 0]
        return entity_means(self, vertices, basis, lambda phi: t @ phi)

    def gbasis(self, mapping, X, i, tind=None):
        """Covariant Piola transformation."""
        phi, dphi, sign = self._oriented_lbasis(mapping, X, i, tind)
        DF = mapping.DF(X, tind)
        invDF = mapping.invDF(X, tind)
        detDF = mapping.detDF(X, tind)
        sign = np.ones(DF.shape[2]) if sign is None else sign
        if mapping.mesh.dim() == 3:
            if len(X.shape) == 2 and phi.ndim == 2:
                return (DiscreteField(
                    value=np.einsum('ijkl,il,k->jkl', invDF, phi, sign),
                    curl=np.einsum('ijkl,jl,kl->ikl', DF, dphi,
                                   1. / detDF * sign[:, None]),
                ),)
            elif len(X.shape) == 3 or phi.ndim == 3:
                return (DiscreteField(
                    value=np.einsum('ijkl,ikl,k->jkl', invDF, phi, sign),
                    curl=np.einsum('ijkl,jkl,kl->ikl', DF, dphi,
                                   1. / detDF * sign[:, None]),
                ),)
        else:
            if len(X.shape) == 2 and phi.ndim == 2:
                return (DiscreteField(
                    value=np.einsum('ijkl,il,k->jkl', invDF, phi, sign),
                    curl=dphi / detDF * sign[:, None],
                ),)
            elif len(X.shape) == 3 or phi.ndim == 3:
                return (DiscreteField(
                    value=np.einsum('ijkl,ikl,k->jkl', invDF, phi, sign),
                    curl=dphi / detDF * sign[:, None],
                ),)
        raise NotImplementedError

    def lbasis(self, X, i):
        raise NotImplementedError
