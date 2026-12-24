"""Hybridizable discontinuous Galerkin method.

This example solves the Poisson equation with unit load using a technique
where the finite element basis is first discontinuous across element edges and
then the continuity is recovered with the help of Lagrange multipliers defined
on the mesh skeleton, i.e. a mesh consisting only of the edges of the original
mesh.  The forms are integrated over the edges of each element so that an
interior edge is included twice, once from each side.

As usual for these so-called "hybridizable" methods, the discontinuous unknowns
are eliminated element-by-element (static condensation) so that the resulting
linear system is defined on the mesh skeleton only.

"""

import numpy as np
from skfem import *
from skfem.generic_utils import OrientedBoundary
from skfem.helpers import grad, dot

m = MeshTri().refined(3)
basis = Basis(m, ElementTriP1DG())

# the edge k of 'm' is the element k of the skeleton mesh
skeleton, _ = m.trace(np.arange(m.nfacets), mtype=MeshLine)
utbasis = Basis(skeleton, ElementLineP1DG())

# all element-edge pairs: interior edges twice, boundary edges once
side, edges = np.nonzero(m.f2t >= 0)
fbasis = FacetBasis(m, basis.elem, facets=OrientedBoundary(edges, side))
tbasis = Basis(skeleton, utbasis.elem, elements=edges,
               quadrature=fbasis.quadrature)


@BilinearForm
def laplace(u, v, w):
    return dot(grad(u), grad(v))


@BilinearForm
def hdg(u, ut, v, vt, w):
    # w.n is the outward normal of each element
    return (dot(w.n, grad(u)) * (vt - v) + dot(w.n, grad(v)) * (ut - u)
            + 1e1 / w.h * (ut - u) * (vt - v))


@LinearForm
def load(v, w):
    return 1. * v


# blocks of the discontinuous (u) and the skeleton (ut) unknowns
(Ah, B), (C, D) = hdg.elemental_blocks(fbasis * tbasis)
lap = laplace.elemental(basis)

# the block of u is block diagonal: invert element-by-element
Ainv = lap.fromlocal(lap.tolocal() + Ah.tolocal(fbasis)).inverse().tocsr()
B, C, D = B.tocsr(), C.tocsr(), D.tocsr()
f = load.assemble(basis)

# solve for ut on the mesh skeleton; then recover u element-by-element
ut = solve(*condense(D - C @ Ainv @ B,
                     -C @ (Ainv @ f),
                     D=utbasis.get_dofs(elements=m.boundary_facets())))
u = Ainv @ (f - B @ ut)


def visualize():
    from skfem.visuals.web import plot
    return plot(utbasis, ut)


if __name__ == '__main__':
    visualize().show()
