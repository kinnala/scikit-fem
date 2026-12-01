import numpy as np
from .element import Element
from .element_transforms import entity_means, entity_normal
from .discrete_field import DiscreteField


class ElementMatrix(Element):
    """Matrix Piola mapping."""

    def _entity_dof_matrix(self, kind, vertices, basis):
        """The mean of the normal-normal component over a facet."""
        if kind != 'facet' or self.facet_dofs != 1:
            raise NotImplementedError("{} must define _entity_dof_matrix."
                                      .format(type(self).__name__))
        n = entity_normal(self.refdom, vertices)
        return entity_means(self, vertices, basis, lambda phi: n @ (n @ phi))

    def gbasis(self, mapping, X, i, tind=None):
        """Matrix Piola transformation."""
        phi, _, sign = self._oriented_lbasis(mapping, X, i, tind)
        DF = mapping.DF(X, tind)
        detDF = mapping.detDF(X, tind)
        weight = 1 / (np.abs(detDF) ** 2)
        if sign is not None:
            weight = weight * sign[:, None]
        if len(X.shape) == 2 and phi.ndim == 3:
            return (DiscreteField(
                value=np.einsum('ijkl,jal,bakl,kl->ibkl', DF, phi, DF,
                                weight),
            ),)
        elif len(X.shape) == 3 or phi.ndim == 4:
            return (DiscreteField(
                value=np.einsum('ijkl,jakl,bakl,kl->ibkl', DF, phi, DF,
                                weight),
            ),)
        raise NotImplementedError

    def lbasis(self, X, i):
        raise NotImplementedError
