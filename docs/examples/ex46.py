r"""Waveguide cutoff analysis and cavity resonances.

This example solves the eigenvalue problem

.. math::
    \nabla \times \nabla \times E = k^2 E \quad \text{in $\Omega$},
    \qquad E \times n = 0 \quad \text{on $\partial \Omega$},

using Nédélec elements.  In two dimensions, :math:`\Omega` is the cross
section of a rectangular waveguide, :math:`(0, 1) \times (0, 0.5)`, with
perfectly conducting walls and the eigenvalues are the squared cutoff
wavenumbers of the TE modes.  In three dimensions, :math:`\Omega` is the unit
cube, i.e. a resonant cavity, and the eigenvalues
:math:`\pi^2 (l^2 + m^2 + n^2)` give the resonance frequencies; the lowest
are :math:`2 \pi^2` and :math:`3 \pi^2` with the multiplicities three and two.

The curl-curl operator vanishes for all gradients.  To exclude the
corresponding zero eigenvalues, the constraint :math:`\nabla \cdot E = 0`
is imposed weakly using a Lagrange multiplier.

"""

import numpy as np
from skfem import *
from skfem.helpers import *


# Four different mesh and element types

mesh_elem = [
    (
        MeshQuad.init_tensor(np.linspace(0, 1, 40) ** 0.9,
                             np.linspace(0, .5, 20)),
        ElementQuadN1() * ElementQuad1(),
        "2nd Order Bilinear"
    ),
    (
        MeshTri.init_tensor(np.linspace(0, 1, 40),
                            np.linspace(0, .5, 20)),
        ElementTriN1() * ElementTriP1(),
        "1st Order Nedelec"
    ),
    (
        MeshTri.init_tensor(np.linspace(0, 1, 20),
                            np.linspace(0, .5, 10)),
        ElementTriN2() * ElementTriP2(),
        "2nd Order Nedelec"
    ),
    (
        MeshTri.init_tensor(np.linspace(0, 1, 20),
                            np.linspace(0, .5, 10)),
        ElementTriN3() * ElementTriP3(),
        "3rd Order Nedelec"
    ),
]


for mesh, elem, name in mesh_elem:
    basis = Basis(mesh, elem)

    epsilon = lambda x: 1. + 0. * x[0]
    # epsilon = lambda x: 3 * (x[1] < 0.25) + 1
    one_over_u_r = 1


    @BilinearForm
    def aform(E, lam, v, mu, w):
        return one_over_u_r * curl(E) * curl(v)


    @BilinearForm
    def gauge(E, lam, v, mu, w):
        # set div E = 0 using a Lagrange multiplier
        return dot(grad(lam), v) + dot(E, grad(mu))


    @BilinearForm
    def bform(E, lam, v, mu, w):
        return epsilon(w.x) * dot(E, v)


    A = aform.assemble(basis)
    B = bform.assemble(basis)
    C = gauge.assemble(basis)

    lams, xs = solve(*condense(A + C, B, D=basis.get_dofs()),
                     solver=solver_eigen_scipy_sym(k=6))


    # compare against analytical eigenvalues
    err1 = np.abs(lams[0] - np.pi ** 2)
    err2 = np.abs(lams[1] - 4. * np.pi ** 2)
    err3 = np.abs(lams[2] - 4. * np.pi ** 2)


    if __name__ == "__main__":
        print(f'{name}:')
        print('TE10 error: {}'.format(err1))
        print('TE01 error: {}'.format(err2))
        print('TE20 error: {}'.format(err3))


# Cavity resonances in three dimensions

mesh_elem3 = [
    (
        MeshTet.init_tensor(*(np.linspace(0, 1, 7),) * 3),
        ElementTetN1() * ElementTetP1(),
        "1st Order Nedelec (tetrahedra)"
    ),
    (
        MeshTet.init_tensor(*(np.linspace(0, 1, 4),) * 3),
        ElementTetN2() * ElementTetP2(),
        "2nd Order Nedelec (tetrahedra)"
    ),
    (
        MeshHex.init_tensor(*(np.linspace(0, 1, 7),) * 3),
        ElementHexN1() * ElementHex1(),
        "1st Order Nedelec (hexahedra)"
    ),
    (
        MeshHex.init_tensor(*(np.linspace(0, 1, 4),) * 3),
        ElementHexN2() * ElementHex2(),
        "2nd Order Nedelec (hexahedra)"
    ),
]

exact3 = np.pi ** 2 * np.array([2., 2., 2., 3., 3.])
errs3 = {}


@BilinearForm
def aform3(E, lam, v, mu, w):
    return dot(curl(E), curl(v))


@BilinearForm
def gauge3(E, lam, v, mu, w):
    return dot(grad(lam), v) + dot(E, grad(mu))


@BilinearForm
def bform3(E, lam, v, mu, w):
    return dot(E, v)


for mesh3, elem3, name3 in mesh_elem3:
    # the default quadrature of the composite element is unnecessarily
    # accurate
    basis3 = Basis(mesh3, elem3, intorder=6)
    lams3, _ = solve(*condense(aform3.assemble(basis3)
                               + gauge3.assemble(basis3),
                               bform3.assemble(basis3),
                               D=basis3.get_dofs()),
                     solver=solver_eigen_scipy_sym(k=5, sigma=25.))
    lams3 = np.sort(lams3)
    errs3[name3] = np.max(np.abs(lams3 - exact3) / exact3)

    if __name__ == "__main__":
        print(f'{name3}:')
        print('Eigenvalues / pi^2: {}'.format(lams3 / np.pi ** 2))


if __name__ == "__main__":
    import matplotlib.pyplot as plt
    fig, axs = plt.subplots(4, 1)
    for itr in range(4):
        (E, Ebasis), _ = basis.split(xs[:, itr])
        Ei = Ebasis.interpolate(E)
        plotbasis = Ebasis.with_element(ElementDG(ElementTriP2()))
        Emag = plotbasis.project(np.sqrt(dot(Ei, Ei)))
        plotbasis.plot(Emag,
                       colorbar=True,
                       ax=axs[itr],
                       shading='gouraud',
                       nrefs=2)
    plt.show()
