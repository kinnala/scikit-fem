import logging
from typing import Optional, Tuple, Any

import numpy as np
from numpy import ndarray
from skfem.element import DiscreteField, Element
from skfem.mapping import Mapping
from skfem.generic_utils import OrientedBoundary, Removed
from skfem.mesh import Mesh
from skfem.quadrature import get_quadrature
from skfem.refdom import RefTri, RefWedge

from .abstract_basis import AbstractBasis
from ..dofs import Dofs


logger = logging.getLogger(__name__)


class FacetBasis(AbstractBasis):
    """For integrating over facets of the mesh.  Usually over the boundary."""

    _mixed_facet_quadrature: Optional[Tuple[ndarray, ndarray]] = None

    def __init__(self,
                 mesh: Mesh,
                 elem: Element,
                 mapping: Optional[Mapping] = None,
                 intorder: Optional[int] = None,
                 quadrature: Optional[Tuple[ndarray, ndarray]] = None,
                 facets: Optional[Any] = None,
                 dofs: Optional[Dofs] = None,
                 side: int = 0,
                 disable_doflocs: bool = False):
        """Precomputed global basis on boundary facets.

        Parameters
        ----------
        mesh
            An object of type :class:`~skfem.mesh.Mesh`.
        elem
            An object of type :class:`~skfem.element.Element`.
        mapping
            An object of type :class:`skfem.mapping.Mapping`. If `None`, uses
            `mesh.mapping`.
        intorder
            Optional integration order, i.e. the degree of polynomials that are
            integrated exactly by the used quadrature. Not used if `quadrature`
            is specified.
        quadrature
            Optional tuple of quadrature points and weights.
        facets
            Optional subset of facet indices.
        dofs
            Optional :class:`~skfem.assembly.Dofs` object.
        disable_doflocs
            If `True`, the computation of global DOF locations is
            disabled.  This may save memory on large meshes if DOF
            locations are not required.

        """
        typestr = ("{}({}, {})".format(type(self).__name__,
                                       type(mesh).__name__,
                                       type(elem).__name__))
        logger.info("Initializing {}".format(typestr))

        # workaround for wedge mesh
        mixed = mesh.refdom is RefWedge
        if mixed:
            # triangle rule gets duplicated for quads
            if quadrature is None:
                quadrature = get_quadrature(
                    RefTri,
                    intorder if intorder is not None else 2 * elem.maxdeg
                )
            self._mixed_facet_quadrature = quadrature
            quadrature = _mixed_split_quadrature(*quadrature)

        super(FacetBasis, self).__init__(
            mesh,
            elem,
            mapping,
            intorder,
            quadrature,
            mesh.brefdom,
            dofs,
            disable_doflocs,
        )

        # by default use boundary facets
        if facets is None:
            self.find = self.mesh.boundary_facets()
        else:
            self.find = mesh.normalize_facets(facets)

        # fix the orientation
        if isinstance(self.find, OrientedBoundary):
            self.tind = self.mesh.f2t[(-1) ** side * self.find.ori - side,
                                      self.find]
            self.tind_normals = self.mesh.f2t[self.find.ori, self.find]
        else:
            self.tind = self.mesh.f2t[side, self.find]
            self.tind_normals = self.mesh.f2t[0, self.find]

        if len(self.find) == 0:
            logger.warning("Initializing {} with no facets.".format(typestr))

        if mixed:
            self._init_mixed()
            logger.info("Initializing finished.")
            return

        # boundary refdom to global facet
        x = self.mapping.G(self.X, find=self.find)
        # global facet to refdom facet
        Y = self.mapping.invF(x, tind=self.tind)

        # calculate normals
        Y0 = self.mapping.invF(x, tind=self.tind_normals)
        assert self.tind_normals is not None  # satisfy mypy
        self.normals = DiscreteField(
            value=self.mapping.normals(Y0,
                                       self.tind_normals,
                                       self.find,
                                       self.mesh.t2f)
        )

        self.nelems = len(self.find)

        self.basis = [self.elem.gbasis(self.mapping, Y, j, tind=self.tind)
                      for j in range(self.Nbfun)]

        self.dx = (np.abs(self.mapping.detDG(self.X, find=self.find))
                   * np.broadcast_to(self.W, (self.nelems, self.W.shape[-1])))
        logger.info("Initializing finished.")

    def _init_mixed(self):
        """Initialize for meshes with mixed triangle and quad facets."""

        Y, T = _mixed_facet_points(self.mesh, self.X, self.find, self.tind)
        DF = self.mapping.DF(Y, tind=self.tind)
        jac = np.linalg.norm(np.cross(np.einsum('ijkl,jk->ikl', DF, T[0]),
                                      np.einsum('ijkl,jk->ikl', DF, T[1]),
                                      axis=0),
                             axis=0)

        # triangular facets use only the lower half of the unit square
        tri = _mixed_local_facets(self.mesh, self.find, self.tind)[1] == 3
        mask = np.ones_like(jac)
        mask[tri] = ((self.X[0] > self.X[1])
                     + .5 * (self.X[0] == self.X[1]))
        self.nelems = len(self.find)
        self.dx = jac * mask * self.W
        self._global_coordinates = DiscreteField(
            self.mapping.F(Y, tind=self.tind)
        )
        self._mesh_parameters = DiscreteField(np.sqrt(jac))
        Y0 = (Y if np.array_equal(self.tind_normals, self.tind)
              else _mixed_facet_points(self.mesh, self.X, self.find,
                                       self.tind_normals)[0])
        self.normals = DiscreteField(
            value=self.mapping.normals(Y0,
                                       self.tind_normals,
                                       self.find,
                                       self.mesh.t2f)
        )
        self.basis = [self.elem.gbasis(self.mapping, Y, j, tind=self.tind)
                      for j in range(self.Nbfun)]

    @property
    def quadrature(self):
        if self._mixed_facet_quadrature is not None:
            # for mixed meshes
            # return triangle quadrature only
            return self._mixed_facet_quadrature
        return self.X, self.W

    def default_parameters(self):
        """Return default parameters for `~skfem.assembly.asm`."""
        return {
            'x': self.global_coordinates(),
            'h': self.mesh_parameters(),
            'n': self.normals,
        }

    def global_coordinates(self) -> DiscreteField:
        if self._global_coordinates is None:
            self._global_coordinates = DiscreteField(
                self.mapping.G(self.X, find=self.find)
            )
        return self._global_coordinates

    def mesh_parameters(self) -> DiscreteField:
        if self._mesh_parameters is None:
            self._mesh_parameters = DiscreteField(
                (np.abs(self.mapping.detDG(self.X, self.find))
                 ** (1. / (self.mesh.dim() - 1.)))
                if self.mesh.dim() != 1 else np.array([0.]))
        return self._mesh_parameters

    trace = Removed(
        version="13.0.0",
        message=("Use Basis.interpolator together with Basis.project "
                 "for the same functionality."))

    def with_element(self, elem: Element) -> 'FacetBasis':
        """Return a similar basis using a different element."""
        return type(self)(
            self.mesh,
            elem,
            mapping=self.mapping,
            quadrature=self.quadrature,
            facets=self.find,
        )

    def project(self, interp, facets=None, dtype=None):
        """Perform :math:`L^2` projection onto the basis on the boundary.

        The values of the interior DOFs remain zero.

        Parameters
        ----------
        interp
            An object of type :class:`~skfem.element.DiscreteField` which is a
            function (to be projected) evaluated at global quadrature points at
            the boundary of the domain.  If a function is given, then
            :class:`~skfem.element.DiscreteField` is created by passing
            an array of global quadrature point locations to the function.
        facets
            Optionally perform the projection on a subset of facets.  The
            values of the remaining DOFs are zero.
        dtype
            Set to `np.complex64` or similar to use complex numbers.

        """
        from skfem.utils import solve, condense

        M, f = self._projection(interp, dtype=dtype)

        if facets is not None:
            return solve(*condense(M, f, I=self.get_dofs(facets=facets)))
        return solve(*condense(M, f, I=self.get_dofs(facets=self.find)))


# helpers for meshes with mixed triangle and quad facets


def _mixed_split_quadrature(X, W):
    """Triangle rule repeated on both halves of the unit square."""
    return (np.hstack((np.array([X[0] + X[1], X[1]]),
                       np.array([X[0], X[0] + X[1]]))),
            np.concatenate((W, W)))


def _mixed_local_facets(mesh, find, tind):
    """Local vertices of the facets in cyclic order, and their number."""
    lf = np.argmax(mesh.t2f[:, tind] == find, axis=0)
    loc = np.array([list(dict.fromkeys(f)) + [-1] * (4 - len(set(f)))
                    for f in mesh.refdom.facets])[lf].T
    return loc, (loc >= 0).sum(axis=0)


def _mixed_facet_points(mesh, X, find, tind):
    """Map points on the unit square to the facets of the reference element.

    The facet vertices are ordered starting from the smallest global vertex
    index, towards its smaller neighbour, so that both elements sharing a
    facet get the same physical points.

    """
    loc, nv = _mixed_local_facets(mesh, find, tind)
    cols = np.arange(len(find))
    glob = np.where(loc >= 0,
                    mesh.t[np.maximum(loc, 0), tind],
                    np.iinfo(mesh.t.dtype).max)
    start = np.argmin(glob, axis=0)
    after = glob[(start + 1) % nv, cols]
    before = glob[(start - 1) % nv, cols]
    step = np.where(after < before, 1, -1)
    R = np.array([mesh.refdom.p[:, loc[(start + step * k) % nv, cols]]
                  for k in range(4)])  # (vertex, dim, facet)
    tri = nv == 3
    # quadrilaterals: (x, y) -> R0 + x (R1 - R0) + y (R3 - R0)
    # triangles: (x, y) -> R0 + x (R1 - R0) + y (R2 - R1) for x >= y, and
    # points above the diagonal are reflected below it (zero weight)
    T = np.array([R[1] - R[0],
                  np.where(tri, R[2] - R[1], R[3] - R[0])])
    x = np.where(tri[:, None], np.maximum(X[0], X[1]), X[0])
    y = np.where(tri[:, None], np.minimum(X[0], X[1]), X[1])
    Y = (R[0][:, :, None]
         + T[0][:, :, None] * x[None]
         + T[1][:, :, None] * y[None])
    return Y, T
