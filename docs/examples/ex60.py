r"""Divergence-free Stokes flow using H(div)-conforming elements.

This example solves the lid-driven cavity problem for the Stokes equations

.. math::
    -\Delta \boldsymbol{u} + \nabla p = \boldsymbol{f}, \quad
    \nabla \cdot \boldsymbol{u} = 0,

using an H(div)-conforming discontinuous Galerkin method.  The velocity is
discretized using the Brezzi-Douglas-Marini element of degree :math:`k`, see
:class:`~skfem.element.ElementTriBDM`, and the pressure using discontinuous
polynomials of degree :math:`k - 1`.  The divergence of the discrete
velocity belongs to the pressure space and, hence, the incompressibility
constraint holds pointwise, i.e. :math:`\nabla \cdot \boldsymbol{u}_h = 0`.

The normal component of the velocity is continuous across the facets, while
the tangential component is not.  The continuity of the tangential component
is enforced weakly using the symmetric interior penalty method.

"""
import numpy as np
from scipy.sparse import bmat
from skfem import *
from skfem.helpers import ddot, dot, div, grad, mul

k = 2  # polynomial degree of the velocity
eta = 20.  # penalty parameter
m = MeshTri.init_sqsymmetric().refined(3)

e = ElementTriBDM(k, derivatives=1)  # include the gradient
basis = Basis(m, e, intorder=2 * k)
pbasis = Basis(m, ElementDG(ElementTriP(k - 1)), intorder=2 * k)
fbasis = (InteriorFacetBasis(m, e, side=0)
          @ InteriorFacetBasis(m, e, side=1))
bbasis = FacetBasis(m, e)


def lid(x):
    """The velocity of the lid at the top of the cavity."""
    return np.array([1. * np.isclose(x[1], 1.), 0. * x[0]])


def gradphi(x):
    """A gradient load, i.e. the gradient of 1e3 (x^3 - 3 x y^2)."""
    return 1e3 * np.array([3. * x[0] ** 2 - 3. * x[1] ** 2,
                           -6. * x[0] * x[1]])


@BilinearForm
def viscous(u, v, w):
    return ddot(grad(u), grad(v))


@BilinearForm
def interior_penalty(u1, u2, v1, v2, w):
    ju, jv = u1 - u2, v1 - v2
    mu = .5 * (mul(grad(u1), w.n) + mul(grad(u2), w.n))
    mv = .5 * (mul(grad(v1), w.n) + mul(grad(v2), w.n))
    return eta / w.h * dot(ju, jv) - dot(mu, jv) - dot(mv, ju)


@BilinearForm
def boundary_penalty(u, v, w):
    return (eta / w.h * dot(u, v)
            - dot(mul(grad(u), w.n), v)
            - dot(mul(grad(v), w.n), u))


@LinearForm
def boundary_load(v, w):
    g = lid(w.x)
    return eta / w.h * dot(g, v) - dot(mul(grad(v), w.n), g)


@BilinearForm
def divergence(u, q, w):
    return -div(u) * q


@LinearForm
def load(v, w):
    return dot(gradphi(w.x), v)


@LinearForm
def mean(q, w):
    return q


# H(div)-conforming discontinuous Galerkin method
A = (viscous.assemble(basis)
     + interior_penalty.assemble(fbasis)
     + boundary_penalty.assemble(bbasis))
B = divergence.assemble(basis, pbasis)
c = mean.assemble(pbasis)[:, None]

K = bmat([[A, B.T, None],
          [B, None, c],
          [None, c.T, None]], 'csr')

f = np.concatenate((boundary_load.assemble(bbasis), np.zeros(pbasis.N + 1)))
D = basis.get_dofs().all()  # zero normal velocity on the boundary

x = solve(*condense(K, f, D=D))
u, p = x[:basis.N], x[basis.N:-1]


# check that div(u) is zero
divu = np.sqrt(np.sum(np.asarray(basis.interpolate(u).div) ** 2 * basis.dx))
print("||div u_h||: {:.1e}".format(divu))


def visualize():
    return basis.plot({'velocity': u, 'pressure': (pbasis, p)}, 'web',
                      component='magnitude', cmap='magma', nrefs=3)


if __name__ == "__main__":
    visualize().show()
