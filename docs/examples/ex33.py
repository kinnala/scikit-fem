r"""Nédélec elements.

This example solves the vector-valued problem

.. math::
   \nabla \curl \nabla \curl E + E  = f \quad \text{in $\Omega$},
in domain :math:`\Omega = [-1, 1]^3` with the boundary condition :math:`E \times
n|_{\partial \Omega} = 0` using the lowest order Nédélec edge element.

.. note::

   The loading is from https://www.dealii.org/reports/nedelec/nedelec.pdf.

"""
import numpy as np

from skfem import *

m = MeshTet.init_tensor(
    np.linspace(-1, 1, 10),
    np.linspace(-1, 1, 10),
    np.linspace(-1, 1, 10)
)
e = ElementTetN1()
basis = Basis(m, e)


@BilinearForm
def dudv(E, v, w):
    from skfem.helpers import curl, dot
    return dot(curl(E), curl(v)) + dot(E, v)

def f(x, y, z):
    return np.array([
        x * y * (1 - y**2) * (1 - z**2) + 2 * x * y * (1 - z**2),
        y**2 * (1 - x**2) * (1 - z**2) + (1 - y**2) * (2 - x**2 - z**2),
        y * z * (1 - x**2) * (1 - y**2) + 2 * y * z * (1 - x**2),
    ])

@LinearForm
def fv(v, w):
    from skfem.helpers import dot
    return dot(f(*w.x), v)


A = asm(dudv, basis)
f = asm(fv, basis)

D = basis.get_dofs()

x = solve(*condense(A, f, D=D))

ybasis = basis.with_element(ElementVector(ElementTetP1()))
y = ybasis.project(basis.interpolate(x))

if __name__ == '__main__':

    from os.path import splitext
    from sys import argv
    name = splitext(argv[0])[0]

    m.save_vtk('{}_solution.vtu'.format(name),
               {'field': y[ybasis.nodal_dofs].T})
