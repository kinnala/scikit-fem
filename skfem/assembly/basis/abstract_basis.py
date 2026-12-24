import logging
import warnings
from typing import Any, List, Optional, Tuple, Type, Union

import numpy as np
from numpy import ndarray
from skfem.assembly.dofs import Dofs
from skfem.element import (DiscreteField, Element, ElementComposite,
                           ElementVector)
from skfem.element.block_array import BlockArray
from skfem.mapping import Mapping
from skfem.mesh import Mesh
from skfem.quadrature import get_quadrature
from skfem.refdom import Refdom


logger = logging.getLogger(__name__)


class AbstractBasis:
    """Finite element basis at global quadrature points.

    Please see the following implementations:

    - :class:`~skfem.assembly.CellBasis`, basis functions inside elements
    - :class:`~skfem.assembly.FacetBasis`, basis functions on boundary
    - :class:`~skfem.assembly.InteriorFacetBasis`, basis functions on facets
      inside the domain
    - :class:`~skfem.assembly.EdgeBasis`, basis functions on edges of a 3D
      mesh
    - :class:`~skfem.assembly.SkeletonBasis`, pairs of element traces and
      functions on the facets for hybridized methods

    """

    mesh: Mesh
    elem: Element
    mapping: Mapping
    tind: Optional[ndarray] = None
    tind_normals: Optional[ndarray] = None
    dx: ndarray
    basis: List[Tuple[DiscreteField, ...]] = []
    X: ndarray
    W: ndarray
    dofs: Dofs
    _mesh_parameters: Optional[DiscreteField] = None
    _global_coordinates: Optional[DiscreteField] = None

    def __init__(self,
                 mesh: Mesh,
                 elem: Element,
                 mapping: Optional[Mapping] = None,
                 intorder: Optional[int] = None,
                 quadrature: Optional[Tuple[ndarray, ndarray]] = None,
                 refdom: Type[Refdom] = Refdom,
                 dofs: Optional[Dofs] = None,
                 disable_doflocs: bool = False):

        if mesh.refdom != elem.refdom:
            raise ValueError("Incompatible Mesh and Element.")

        self.mapping = mesh.mapping() if mapping is None else mapping
        self.dofs = Dofs(mesh, elem) if dofs is None else dofs

        # global degree-of-freedom location
        if not disable_doflocs:
            try:
                src = elem._dof_sources(mesh)
                if src is None:
                    doflocs = self.mapping.F(elem.doflocs.T)
                else:
                    # the DOFs of reoriented entities are reordered
                    doflocs = self.mapping.F(
                        elem.doflocs[src].transpose(2, 1, 0))
                self.doflocs = np.zeros((doflocs.shape[0], self.N))

                # match mapped dofs and global dof numbering
                for itr in range(doflocs.shape[0]):
                    for jtr in range(self.dofs.element_dofs.shape[0]):
                        self.doflocs[itr, self.dofs.element_dofs[jtr]] =\
                            doflocs[itr, :, jtr]
            except Exception:
                logger.warning("Unable to calculate global DOF locations.")

        self.mesh = mesh
        self.elem = elem

        self.Nbfun = self.dofs.element_dofs.shape[0]

        self.nelems = 0  # subclasses should overwrite

        if quadrature is not None:
            self.X, self.W = quadrature
        else:
            self.X, self.W = get_quadrature(
                refdom,
                intorder if intorder is not None else 2 * self.elem.maxdeg
            )

    @property
    def nodal_dofs(self):
        return self.dofs.nodal_dofs

    @property
    def facet_dofs(self):
        return self.dofs.facet_dofs

    @property
    def edge_dofs(self):
        return self.dofs.edge_dofs

    @property
    def interior_dofs(self):
        return self.dofs.interior_dofs

    @property
    def N(self):
        return self.dofs.N

    @property
    def element_dofs(self):
        if not hasattr(self, '_element_dofs'):
            if self.tind is None:
                self._element_dofs = self.dofs.element_dofs
            else:
                self._element_dofs = self.dofs.element_dofs[:, self.tind]
        return self._element_dofs

    def complement_dofs(self, *D):
        if isinstance(D[0], dict):
            warnings.warn("Passing dict to complement_dofs is deprecated and "
                          "will be removed in scikit-fem 14.0.0. Pass the "
                          "DOFs as separate arguments instead.",
                          DeprecationWarning, stacklevel=2)
            D = tuple(D[0][key].all() for key in D[0])
        return np.setdiff1d(np.arange(self.N), np.concatenate(D))

    def get_dofs(self,
                 facets: Optional[Any] = None,
                 elements: Optional[Any] = None,
                 nodes: Optional[Any] = None,
                 skip: Optional[List[str]] = None,
                 edges: Optional[Any] = None) -> Any:
        """Find global DOF numbers.

        Accepts an array of facet/element indices.  However, various argument
        types can be turned into an array of facet/element indices.

        Get all boundary DOFs:

        >>> import numpy as np
        >>> from skfem import MeshTri, Basis, ElementTriP1
        >>> m = MeshTri().refined()
        >>> basis = Basis(m, ElementTriP1())
        >>> basis.get_dofs().flatten()
        array([0, 1, 2, 3, 4, 5, 7, 8], dtype=int32)

        Get DOFs via a function query:

        >>> import numpy as np
        >>> from skfem import MeshTri, Basis, ElementTriP1
        >>> m = MeshTri().refined()
        >>> basis = Basis(m, ElementTriP1())
        >>> basis.get_dofs(lambda x: np.isclose(x[0], 0)).flatten()
        array([0, 2, 5], dtype=int32)

        Get DOFs via named boundaries:

        >>> import numpy as np
        >>> from skfem import MeshTri, Basis, ElementTriP1
        >>> m = (MeshTri()
        ...      .refined()
        ...      .with_boundaries({'left': lambda x: np.isclose(x[0], 0)}))
        >>> basis = Basis(m, ElementTriP1())
        >>> basis.get_dofs('left').flatten()
        array([0, 2, 5], dtype=int32)

        Get DOFs via named subdomains:

        >>> from skfem import MeshTri, Basis, ElementTriP1
        >>> m = (MeshTri()
        ...      .refined()
        ...      .with_subdomains({'left': lambda x: x[0] < .5}))
        >>> basis = Basis(m, ElementTriP1())
        >>> basis.get_dofs(elements='left').flatten()
        array([0, 2, 4, 5, 6, 8], dtype=int32)

        Further reduce the set of DOFs:

        >>> import numpy as np
        >>> from skfem import MeshTri, Basis, ElementTriArgyris
        >>> m = MeshTri().refined()
        >>> basis = Basis(m, ElementTriArgyris())
        >>> basis.get_dofs(lambda x: np.isclose(x[0], 0)).nodal.keys()
        dict_keys(['u', 'u_x', 'u_y', 'u_xx', 'u_xy', 'u_yy'])
        >>> basis.get_dofs(lambda x: np.isclose(x[0], 0)).all(['u', 'u_x'])
        array([ 0,  1, 12, 13, 30, 31], dtype=int32)

        Skip some DOF names altogether:

        >>> import numpy as np
        >>> from skfem import MeshTri, Basis, ElementTriArgyris
        >>> m = MeshTri().refined()
        >>> basis = Basis(m, ElementTriArgyris())
        >>> basis.get_dofs(lambda x: np.isclose(x[0], 0),
        ...                skip=['u_x', 'u_y']).nodal.keys()
        dict_keys(['u', 'u_xx', 'u_xy', 'u_yy'])

        Get DOFs via named paths of a 3D mesh:

        >>> import numpy as np
        >>> from skfem import MeshTet, Basis, ElementTetP2
        >>> m = (MeshTet()
        ...      .with_paths({'axis': lambda x: (np.isclose(x[0], 0)
        ...                                      & np.isclose(x[1], 0))}))
        >>> basis = Basis(m, ElementTetP2())
        >>> basis.get_dofs(edges='axis').flatten()
        array([0, 1, 8], dtype=int32)

        Combine several boundaries into one call:

        >>> import numpy as np
        >>> from skfem import MeshTri, Basis, ElementTriP1
        >>> m = (MeshTri()
        ...      .with_boundaries({'left': lambda x: np.isclose(x[0], 0),
        ...                        'right': lambda x: np.isclose(x[0], 1)}))
        >>> basis = Basis(m, ElementTriP1())
        >>> basis.get_dofs({'left', 'right'}).flatten()
        array([0, 1, 2, 3], dtype=int32)

        Parameters
        ----------
        facets
            An array of facet indices.  If ``None``, find facets by
            ``self.mesh.boundary_facets()``.  If callable, call
            ``self.mesh.facets_satisfying(facets)`` to get the facets.  If
            string, use ``self.mesh.boundaries[facets]`` to get the facets.
            If list, tuple or set, use the combined facet indices.
        elements
            An array of element indices.  See above.
        nodes
            An array of node indices.
        skip
            List of dofnames to skip.
        edges
            An array of edge indices of a 3D mesh, or anything accepted by
            :meth:`~skfem.mesh.Mesh.normalize_edges`, e.g., the name of a
            path in ``self.mesh.paths``.  The DOFs of the edges and their
            vertices are returned.

        """
        if isinstance(facets, dict):
            warnings.warn("Passing dict to get_dofs is deprecated and will "
                          "be removed in scikit-fem 14.0.0. Call get_dofs "
                          "separately for each boundary instead.",
                          DeprecationWarning, stacklevel=2)
            return {k: self.get_dofs(facets[k], skip=skip) for k in facets}

        if elements is not None:
            elements = self.mesh.normalize_elements(elements)
            return self.dofs.get_element_dofs(elements,
                                              skip_dofnames=skip,
                                              doflocs=self.doflocs)
        elif nodes is not None:
            nodes = self.mesh.normalize_nodes(nodes)
            return self.dofs.get_vertex_dofs(nodes,
                                             skip_dofnames=skip,
                                             doflocs=self.doflocs)
        elif edges is not None:
            edges = self.mesh.normalize_edges(edges)
            return self.dofs.get_edge_dofs(edges,
                                           skip_dofnames=skip,
                                           doflocs=self.doflocs)

        facets = self.mesh.normalize_facets(facets)
        return self.dofs.get_facet_dofs(facets,
                                        skip_dofnames=skip,
                                        doflocs=self.doflocs)

    def __repr__(self):
        size = sum([sum([y.size if hasattr(y, 'size') else 0
                         for y in x.astuple])
                    for x in self.basis[0]]) * 8 * len(self.basis)
        rep = ""
        rep += "<skfem {}({}, {}) object>\n".format(type(self).__name__,
                                                    type(self.mesh).__name__,
                                                    type(self.elem).__name__)
        rep += "  Number of elements: {}\n".format(self.nelems)
        rep += "  Number of DOFs: {}\n".format(self.N)
        rep += "  Size: {} B".format(size)
        return rep

    def __str__(self):
        return self.__repr__()

    def default_parameters(self):
        """This is used by :func:`skfem.assembly.asm` to get the default
        parameters for 'w'."""
        raise NotImplementedError("Default parameters not implemented.")

    def interpolate(self, w: ndarray) -> Union[DiscreteField,
                                               Tuple[DiscreteField, ...]]:
        """Interpolate a solution vector to quadrature points.

        Useful when a solution vector is needed in the forms, e.g., when
        evaluating functionals or when solving nonlinear problems.

        Parameters
        ----------
        w
            A solution vector.

        """
        if w.shape[0] != self.N:
            raise ValueError("Input array has wrong size.")

        # gather the local DOF values only once
        values = w[self.element_dofs][..., None]
        dfs: List[DiscreteField] = []

        # loop over solution components
        for c in range(len(self.basis[0])):
            ref = self.basis[0][c].astuple

            def linear_combination(n):
                """Global discrete function at quadrature points."""
                out = None
                for i in range(self.Nbfun):
                    phi = self.basis[i][c].get(n)
                    if out is None:
                        out = np.zeros(phi.shape,
                                       dtype=np.result_type(w.dtype,
                                                            phi.dtype))
                    if isinstance(phi, BlockArray):
                        # skip the structurally zero components
                        for k, block in phi.blocks.items():
                            out[k] += values[i] * block
                    else:
                        out += values[i] * phi
                return out

            # interpolate DiscreteField
            fs = []
            for n in range(len(ref)):
                if ref[n] is not None:
                    fs.append(linear_combination(n))
                else:
                    fs.append(None)

            dfs.append(DiscreteField(*fs))

        if len(dfs) > 1:
            return tuple(dfs)
        return dfs[0]

    def interpolate_multiple(self, w: ndarray) -> Union[ndarray,
                                                        Tuple[ndarray, ...]]:
        """Interpolate multiple solution vectors to quadrature points.

        Parameters
        ----------
        w
            An array of shape ``(N, nfields)`` whose columns are solution
            vectors.

        Returns
        -------
        ndarray or tuple of ndarray
            Values of a scalar element have shape ``(nelems, nqp, nfields)``.
            Vector or tensor component axes precede these axes.  A tuple is
            returned for a composite element.

        """
        if w.ndim != 2 or w.shape[0] != self.N:
            raise ValueError("Input array must have shape (N, nfields).")

        values = w[self.element_dofs]
        out = [
            np.einsum('ief,i...eq->...eqf',
                      values,
                      np.asarray([b[c].get(0) for b in self.basis]),
                      optimize=True)
            for c in range(len(self.basis[0]))
        ]
        return tuple(out) if len(out) > 1 else out[0]

    def split_indices(self) -> List[ndarray]:
        """Return indices for the solution components."""
        output: List[ndarray] = []
        if isinstance(self.elem, ElementComposite):
            nelems = len(self.elem.elems)
            o = np.zeros(4, dtype=np.int32)
            for k in range(nelems):
                e = self.elem.elems[k]
                output.append(np.concatenate((
                    self.nodal_dofs[o[0]:(o[0] + e.nodal_dofs)].flatten('F'),
                    self.edge_dofs[o[1]:(o[1] + e.edge_dofs)].flatten('F'),
                    self.facet_dofs[o[2]:(o[2] + e.facet_dofs)].flatten('F'),
                    (self.interior_dofs[o[3]:(o[3] + e.interior_dofs)]
                     .flatten('F'))
                )).astype(np.int32))
                o += np.array([e.nodal_dofs,
                               e.edge_dofs,
                               e.facet_dofs,
                               e.interior_dofs])
            return output
        elif isinstance(self.elem, ElementVector):
            ndims = self.elem.dim
            e = self.elem.elem
            for k in range(ndims):
                output.append(np.concatenate((
                    self.nodal_dofs[k::ndims].flatten('F'),
                    self.edge_dofs[k::ndims].flatten('F'),
                    self.facet_dofs[k::ndims].flatten('F'),
                    self.interior_dofs[k::ndims].flatten('F'),
                )).astype(np.int32))
            return output
        return [np.unique(self.dofs.element_dofs)]

    def split_bases(self) -> List['AbstractBasis']:
        """Return Basis objects for the solution components."""
        if isinstance(self.elem, ElementComposite):
            return [type(self)(self.mesh, e, self.mapping,
                               quadrature=self.quadrature)
                    for e in self.elem.elems]
        elif isinstance(self.elem, ElementVector):
            return [type(self)(self.mesh, self.elem.elem, self.mapping,
                               quadrature=self.quadrature)
                    for _ in range(self.elem.dim)]
        return [self]

    @property
    def quadrature(self):
        return self.X, self.W

    def split(self, x: ndarray) -> List[Tuple[ndarray, 'AbstractBasis']]:
        """Split a solution vector into components."""
        xs = [x[ix] for ix in self.split_indices()]
        return list(zip(xs, self.split_bases()))

    def zero_w(self, dtype=None) -> ndarray:
        """Return a zero array with correct dimensions for
        :func:`~skfem.assembly.asm`."""
        return np.zeros((self.nelems, 0 if self.W is None else len(self.W)),
                        dtype=dtype)

    def zeros(self, dtype=None) -> ndarray:
        """Return a zero array with same dimensions as the solution."""
        return np.zeros(self.N, dtype=dtype)

    def ones(self, dtype=None) -> ndarray:
        """Return a ones array with same dimensions as the solution."""
        return np.ones(self.N, dtype=dtype)

    def with_element(self, elem: Element) -> 'AbstractBasis':
        """Create a copy of ``self`` that uses different element."""
        raise NotImplementedError

    def global_coordinates(self) -> ndarray:
        raise NotImplementedError

    def _normalize_interp(self, interp) -> Tuple[ndarray, ...]:

        if isinstance(interp, (tuple, list)):
            interp = tuple(self._normalize_interp(c)[0] for c in interp)

        if callable(interp):
            interp = self._normalize_interp(interp(self.global_coordinates()))

        if isinstance(interp, (float, int)):
            interp = interp + self.zero_w()

        if isinstance(interp, ndarray):
            interp = (interp,)

        return interp

    def _projection(self, interp, dtype=None):

        from skfem.assembly import BilinearForm, LinearForm
        from skfem.helpers import inner

        interp = self._normalize_interp(interp)
        assert isinstance(interp, tuple)
        assert len(interp) == len(self.basis[0])

        return (
            (BilinearForm(lambda *args: inner(args[:(len(args) - 1) // 2],
                                              args[(len(args) - 1) // 2:-1]),
                          dtype=dtype)
             .assemble(self)),
            (LinearForm(lambda *args: inner(interp,
                                            args[:(len(args) - 1)]),
                        dtype=dtype)
             .assemble(self)),
        )

    def project(self, interp, **kwargs):
        """Perform :math:`L^2` projection onto the basis.

        See :ref:`l2proj` for more information.

        """
        raise NotImplementedError

    def plot(self, x, visuals=None, **kwargs):
        """Convenience wrapper for :mod:`skfem.visuals`.

        Parameters
        ----------
        x
            The field(s) to plot; see :func:`skfem.visuals.data.sample`.
        visuals
            The backend, e.g. ``'matplotlib'``, ``'svg'`` or ``'web'``.
            Defaults to :func:`skfem.visuals.get_default_backend`.

        """
        from skfem.visuals import get_backend
        return get_backend(visuals).plot(self, x, **kwargs)

    def plot3(self, x, visuals=None, **kwargs):
        """Convenience wrapper for :mod:`skfem.visuals`.

        Parameters
        ----------
        x
            The field(s) to plot; see :func:`skfem.visuals.data.sample`.
        visuals
            The backend, e.g. ``'matplotlib'``, ``'svg'`` or ``'web'``.
            Defaults to :func:`skfem.visuals.get_default_backend`.

        """
        from skfem.visuals import get_backend
        return get_backend(visuals).plot3(self, x, **kwargs)

    def draw(self, visuals=None, **kwargs):
        """Convenience wrapper for :mod:`skfem.visuals`.

        Parameters
        ----------
        visuals
            The backend, e.g. ``'matplotlib'``, ``'svg'`` or ``'web'``.
            Defaults to :func:`skfem.visuals.get_default_backend`.

        """
        from skfem.visuals import get_backend
        return get_backend(visuals).draw(self, **kwargs)

    def __matmul__(self, other):
        from .composite_basis import CompositeBasis
        return CompositeBasis(self, other, equal_dofnum=True)

    def __mul__(self, other):
        from .composite_basis import CompositeBasis
        return CompositeBasis(self, other)
