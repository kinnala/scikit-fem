import numpy as np
from .element import Element
from .element_transforms import entity_means, entity_normal
from .discrete_field import DiscreteField


class ElementHdiv(Element):
    """:math:`H(div)`-conforming basis defined through a reference element."""

    def _entity_dof_matrix(self, kind, vertices, basis):
        """The mean of the normal component over a facet; the normal changes
        sign with the orientation of the vertices."""
        if kind != 'facet' or self.facet_dofs != 1:
            raise NotImplementedError("{} must define _entity_dof_matrix."
                                      .format(type(self).__name__))
        n = entity_normal(self.refdom, vertices)
        return entity_means(self, vertices, basis, lambda phi: n @ phi)

    def gbasis(self, mapping, X, i, tind=None):
        """Contravariant Piola transformation.

        The determinant is not taken in absolute value so that the normal
        components are preserved on the facets with the normals given by
        the order of their vertices.

        """
        phi, dphi, sign = self._oriented_lbasis(mapping, X, i, tind)
        DF = mapping.DF(X, tind)
        detDF = mapping.detDF(X, tind)
        weight = 1. / detDF
        if sign is not None:
            weight = weight * sign[:, None]
        if len(X.shape) == 2 and phi.ndim == 2:
            return (DiscreteField(
                value=np.einsum('ijkl,jl,kl->ikl', DF, phi, weight),
                div=dphi * weight
            ),)
        elif len(X.shape) == 3 or phi.ndim == 3:
            return (DiscreteField(
                value=np.einsum('ijkl,jkl,kl->ikl', DF, phi, weight),
                div=dphi * weight
            ),)
        raise NotImplementedError

    def lbasis(self, X, i):
        raise NotImplementedError
