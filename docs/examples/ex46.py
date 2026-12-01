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


# Different mesh and element types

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
errs = {}


for mesh, elem, name in mesh_elem:

    basis = Basis(mesh, elem)

    @BilinearForm
    def aform(E, lam, v, mu, w):
        if elem.dim == 2:
            # 2d-curl is scalar
            return curl(E) * curl(v)
        return dot(curl(E), curl(v))


    @BilinearForm
    def gauge(E, lam, v, mu, w):
        # set div E = 0 using a Lagrange multiplier
        return dot(grad(lam), v) + dot(E, grad(mu))


    @BilinearForm
    def bform(E, lam, v, mu, w):
        return dot(E, v)


    A = aform.assemble(basis)
    B = bform.assemble(basis)
    C = gauge.assemble(basis)

    lams, xs = solve(*condense(A + C, B, D=basis.get_dofs()),
                     solver=solver_eigen_scipy_sym(k=5))

    # analytical eigenvalues are multiples of pi^2
    print('{}, eigenvalues / pi^2: {}'.format(name, lams / np.pi ** 2))

    # total error, how close all of them are to the multiples
    errs[name] = np.sum(np.abs(np.abs(lams / np.pi ** 2 % 1 - .5) - .5))


def visualize():
    (E, Ebasis), _ = basis.split(xs[:, 4])
    return Ebasis.plot(E, 'web', nrefs=2, clip='z', cmap='turbo')


if __name__ == "__main__":
    visualize().show()
