from warnings import warn
from typing import Optional, List, Type, Tuple
from types import MethodType
from copy import deepcopy

import numpy as np
from numpy import ndarray

from ..refdom import Refdom
from .discrete_field import DiscreteField


class Element:
    """Evaluate finite element basis.

    This class should not be initialized directly.  Use different subclasses,
    e.g.,

    - :class:`ElementLineP1`
    - :class:`ElementTriP1`
    - :class:`ElementQuad1`
    - :class:`ElementTetP1`
    - :class:`ElementHex1`

    Attributes
    ----------
    nodal_dofs
        Number of DOFs per node.  Used to define the global DOF numbering.
    facet_dofs
        Number of DOFs per facet.  Used to define the global DOF numbering.
    interior_dofs
        Number of DOFs inside the element.  Used to define the global DOF
        numbering.
    edge_dofs
        Number of DOFs per edge.  Used to define the global DOF numbering.
    dim
        The spatial dimension.
    maxdeg
        Polynomial degree of the basis.  Used to automatically find quadrature
        rules.
    dofnames
        A list of strings indicating the DOF types. See :ref:`finddofs`.
        Contains the names of the DOFs of a single node, edge, facet and
        the interior, in this order, i.e. the same order as the local basis
        functions.  Its length is ``nodal_dofs + edge_dofs + facet_dofs +
        interior_dofs``.

    """
    nodal_dofs: int = 0
    facet_dofs: int = 0
    interior_dofs: int = 0
    edge_dofs: int = 0
    maxdeg: int = -1
    dofnames: List[str] = []
    refdom: Type[Refdom] = Refdom
    doflocs: ndarray

    @property
    def dim(self):
        return self.refdom.dim()

    def orient(self, mapping, i, tind=None):
        """Orient basis functions. By default all = 1."""
        if tind is None:
            return 1 + 0 * mapping.mesh.t[0]
        else:
            return 1 + 0 * tind

    def __call__(self):
        return self

    def reversed_facet_dof(self, j):
        """Return the facet DOF replacing the j'th one on a reversed facet.

        Elements with several DOFs per facet, which depend on the direction
        of the facet, override this.  The facet of an element is reversed if
        its local direction is opposite to the direction of increasing global
        vertex indices.  Returns a tuple ``(j', sign)`` meaning that the basis
        function corresponding to the local facet DOF ``j'``, multiplied by
        ``sign``, is used.  The default ``None`` means no reordering.

        """
        return None

    def _dof_sources(self, mesh):
        """The local DOF of the reference element whose location corresponds
        to each local DOF in each element, or None if they are the same.

        The basis functions of the DOFs on reversed facets are reordered,
        see ``reversed_facet_dof``, so their locations are reordered
        accordingly.

        """
        offset = self.refdom.nnodes * self.nodal_dofs
        if self.dim != 2 or self.facet_dofs < 2:
            return None
        nbfun = len(self.doflocs)
        src = None
        for facet, (a, b) in enumerate(self.refdom.facets):
            reverse = mesh.t[a] > mesh.t[b]
            for j in range(self.facet_dofs):
                rev = self.reversed_facet_dof(j)
                if rev is None or rev[0] == j or not reverse.any():
                    continue
                i = offset + facet * self.facet_dofs
                if np.array_equal(self.doflocs[i + j],
                                  self.doflocs[i + rev[0]]):
                    continue
                if src is None:
                    src = np.tile(np.arange(nbfun)[:, None],
                                  (1, mesh.t.shape[1]))
                src[i + j, reverse] = i + rev[0]
        return src

    def _oriented_lbasis(self, mapping, X, i, tind=None):
        """Evaluate lbasis and reorder the DOFs of the reversed facets.

        Returns the basis function, its derivative and an optional array of
        signs for each element which must be applied after the mapping.

        """
        phi, dphi = self.lbasis(X, i)
        offset = self.refdom.nnodes * self.nodal_dofs
        if (self.dim != 2
                or self.facet_dofs < 2
                or not offset <= i < offset + self.refdom.nfacets
                * self.facet_dofs):
            return phi, dphi, None
        facet, j = divmod(i - offset, self.facet_dofs)
        rev = self.reversed_facet_dof(j)
        if rev is None:
            return phi, dphi, None
        t = mapping.mesh.t if tind is None else mapping.mesh.t[:, tind]
        a, b = self.refdom.facets[facet]
        reverse = t[a] > t[b]
        if not reverse.any():
            return phi, dphi, None
        if rev[0] == j:
            # only the sign changes
            return phi, dphi, np.where(reverse, rev[1], 1.)
        phi_r, dphi_r = self.lbasis(X, offset + facet * self.facet_dofs
                                    + rev[0])

        def select(f, f_r):
            if f is None:
                return None
            if X.ndim == 2:
                # evaluate per element
                f, f_r = np.expand_dims(f, -2), np.expand_dims(f_r, -2)
            return np.where(reverse[:, None], rev[1] * f_r, f)

        return select(phi, phi_r), select(dphi, dphi_r), None

    def gbasis(self,
               mapping,
               X: ndarray,
               i: int,
               tind: Optional[ndarray] = None) -> Tuple[DiscreteField, ...]:
        """Evaluate the global basis functions, given local points ``X``.

        The global points corresponding to ``X`` are obtained through the
        local-to-global mapping given by the parameter ``mapping``.

        Parameters
        ----------
        mapping
            Local-to-global mapping, an object of type
            :class:`~skfem.mapping.Mapping`.
        X
            An array of local points. The following shapes are supported:
            ``(Ndim, Npoints)`` and ``(Ndim, Nelems, Npoints)``, i.e. local
            points shared by all elements or different local points in each
            element.
        i
            Only the ``i`` th basis function is evaluated.
        tind
            Optionally, choose a subset of elements at which to evaluate the
            basis.

        Returns
        -------
        Tuple[DiscreteField, ...]]
            The global basis function evaluted at the quadrature points.

        """
        raise NotImplementedError("Element must implement gbasis.")

    @classmethod
    def _index_error(cls):
        raise ValueError("Index larger than the number of basis functions.")

    def condensed(self):
        """Return two elements: one for interior and one for other DOFs."""
        warn("Element.condensed is deprecated. "
             "Use instead Form.elemental_blocks and "
             "separate Element classes.", DeprecationWarning)
        eo = deepcopy(self)
        eo.interior_dofs = 0

        if hasattr(eo, 'elems'):
            for i in range(len(eo.elems)):
                eo.elems[i].interior_dofs = 0

        ei = deepcopy(self)
        # keep only the names of the interior DOFs
        ei.dofnames = list(self.dofnames[(self.nodal_dofs
                                          + self.edge_dofs
                                          + self.facet_dofs):])
        ei.nodal_dofs = 0
        ei.facet_dofs = 0
        ei.edge_dofs = 0

        if hasattr(ei, 'elems'):
            for i in range(len(ei.elems)):
                ei.elems[i].nodal_dofs = 0
                ei.elems[i].facet_dofs = 0
                ei.elems[i].edge_dofs = 0

        def gbasis(obj,
                   mapping,
                   X: ndarray,
                   i: int,
                   tind: Optional[ndarray] = None):
            return self.gbasis(mapping,
                               X,
                               i + self._bfun_counts()[:3].sum(),
                               tind)

        ei.gbasis = MethodType(gbasis, ei)

        return ei, eo

    def _bfun_counts(self) -> ndarray:
        """Count number of nodal/edge/facet/interior basis functions."""
        return np.array([self.nodal_dofs * self.refdom.nnodes,
                         self.edge_dofs * self.refdom.nedges,
                         self.facet_dofs * self.refdom.nfacets,
                         self.interior_dofs])

    def __mul__(self, other):

        from .element_composite import ElementComposite

        a = self.elems if isinstance(self, ElementComposite) else [self]
        b = other.elems if isinstance(other, ElementComposite) else [other]

        return ElementComposite(*a, *b)
