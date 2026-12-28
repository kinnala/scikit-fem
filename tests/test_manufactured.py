"""Solve problems that have manufactured solutions."""

from skfem.utils import penalize
from unittest import TestCase
from pathlib import Path

import pytest

import numpy as np
from numpy.testing import assert_almost_equal

from skfem import LinearForm, Functional, condense, solve, enforce
from skfem.assembly import FacetBasis, Basis
from skfem.element import (ElementHex1, ElementHex2,
                           ElementLineP1,
                           ElementQuad1, ElementQuad2, ElementTetP1,
                           ElementTetP2, ElementTriP1, ElementTriP2,
                           ElementLinePp)
from skfem.mesh import (MeshHex, MeshLine, MeshQuad, MeshQuad2, MeshTet,
                        MeshTet2, MeshTri, MeshTri2, MeshTri1DG,
                        MeshHex1DG, MeshLine1DG, MeshQuad1DG)
from skfem.models.poisson import laplace, mass, unit_load
from skfem.helpers import dot


class SolveCirclePoisson(TestCase):

    mesh_type = MeshTri2
    element_type = ElementTriP1
    filename = "quadratic_tri.msh"
    maxval = 0.06243516822727334

    def init_mesh(self):
        path = Path(__file__).parents[1] / 'docs' / 'examples' / 'meshes'
        return self.mesh_type.load_gmsh(path / self.filename)

    def runTest(self):
        m = self.init_mesh()
        basis = Basis(m, self.element_type())

        A = laplace.assemble(basis)
        b = unit_load.assemble(basis)
        x = solve(*condense(A, b, D=basis.get_dofs()))

        self.assertAlmostEqual(np.max(x), self.maxval, places=3)


class SolveCirclePoissonQuad(SolveCirclePoisson):

    mesh_type = MeshQuad2
    element_type = ElementQuad1
    filename = "quadratic_quad.msh"


class SolveCirclePoissonQuad2(SolveCirclePoisson):

    mesh_type = MeshQuad2
    element_type = ElementQuad2
    filename = "quadratic_quad.msh"


class SolveCirclePoissonTri2(SolveCirclePoisson):

    mesh_type = MeshTri2
    element_type = ElementTriP2
    filename = "quadratic_tri.msh"


class SolveCirclePoissonTri2Init(SolveCirclePoissonTri2):

    def init_mesh(self):
        return self.mesh_type.init_circle().scaled(0.5)


class SolveCirclePoissonTet(SolveCirclePoisson):

    mesh_type = MeshTet
    element_type = ElementTetP1
    maxval = 0.0405901240018571

    def init_mesh(self):
        return self.mesh_type.init_ball().scaled(0.5)


class SolveCirclePoissonTet2(SolveCirclePoisson):

    mesh_type = MeshTet2
    element_type = ElementTetP2
    filename = "quadratic_sphere_tet.msh"
    maxval = 0.041655619826791175


@pytest.mark.parametrize(
    "mesh_elem", [(MeshTri, ElementTriP2()), (MeshQuad, ElementQuad2())]
)
@pytest.mark.parametrize("impose", [enforce, penalize])
def test_solving_inhomogeneous_laplace(mesh_elem, impose):
    """Adapted from example 14."""

    mesh, elem = mesh_elem

    m = mesh().refined(4)
    basis = Basis(m, elem)
    boundary_basis = FacetBasis(m, elem)
    boundary_dofs = boundary_basis.get_dofs().flatten()

    def dirichlet(x):
        """return a harmonic function"""
        return ((x[0] + 1.j * x[1]) ** 2).real

    u = basis.zeros()
    A = laplace.assemble(basis)
    u = boundary_basis.project(dirichlet)
    u = solve(*impose(A, x=u, D=boundary_dofs))


    @Functional
    def gradu(w):
        gradu = w['sol'].grad
        return dot(gradu, gradu)

    np.testing.assert_almost_equal(
        gradu.assemble(basis, sol=basis.interpolate(u)),
        8 / 3,
        decimal=9
    )


@pytest.mark.parametrize(
    "m,mdgtype,etype,check1,check2",
    [
        (
            MeshTri.init_tensor(np.linspace(0, 1, 7),
                                np.linspace(0, 1, 7)),
            MeshTri1DG,
            ElementTriP1,
            lambda x: x[0] == 1,
            lambda x: x[0] == 0,
        ),
        (
            MeshTri.init_tensor(np.linspace(0, 1, 5),
                                np.linspace(0, 1, 5)),
            MeshTri1DG,
            ElementTriP1,
            lambda x: x[0] == 1,
            lambda x: x[0] == 0,
        ),
        (
            MeshTri().refined(2),
            MeshTri1DG,
            ElementTriP1,
            lambda x: x[0] == 1,
            lambda x: x[0] == 0,
        ),
        (
            MeshTri().refined(3),
            MeshTri1DG,
            ElementTriP1,
            lambda x: x[0] == 1,
            lambda x: x[0] == 0,
        ),
        (
            MeshQuad().refined(2),
            MeshQuad1DG,
            ElementQuad1,
            lambda x: x[0] == 1,
            lambda x: x[0] == 0,
        ),
        (
            MeshQuad().refined(2),
            MeshQuad1DG,
            ElementQuad2,
            lambda x: x[0] == 1,
            lambda x: x[0] == 0,
        ),
        (
            MeshTri().refined(2),
            MeshTri1DG,
            ElementTriP2,
            lambda x: x[0] == 0,
            lambda x: x[0] == 1,
        ),
        (
            MeshTri().refined(2),
            MeshTri1DG,
            ElementTriP2,
            lambda x: x[1] == 0,
            lambda x: x[1] == 1,
        ),
        (
            MeshHex().refined(4),
            MeshHex1DG,
            ElementHex1,
            lambda x: x[1] == 0,
            lambda x: x[1] == 1,
        ),
        (
            MeshHex().refined(3),
            MeshHex1DG,
            ElementHex2,
            lambda x: x[2] == 0,
            lambda x: x[2] == 1,
        ),
    ]
)
def test_periodic_mesh_assembly(m, mdgtype, etype, check1, check2):

    def _sort(ix):
        # sort index arrays so that ix[0] matches
        return ix[np.argsort(np.sum(m.p, axis=0)[ix])]

    mp = mdgtype.periodic(m,
                          _sort(m.nodes_satisfying(check1)),
                          _sort(m.nodes_satisfying(check2)))
    basis = Basis(mp, etype())
    A = laplace.assemble(basis)

    f = unit_load.assemble(basis)
    D = basis.get_dofs()
    x = solve(*condense(A, f, D=D))

    if m.dim() == 2:
        assert_almost_equal(x.max(), 0.125)
    else:
        assert_almost_equal(x.max(), 0.07389930610869411, decimal=3)
    assert not np.isnan(x).any()


@pytest.mark.parametrize(
    "m,mdgtype,e",
    [
        (
            MeshTri.init_tensor(np.linspace(0, 1, 7),
                                np.linspace(0, 1, 7)),
            MeshTri1DG,
            ElementTriP1(),
        ),
        (
            MeshTri.init_tensor(np.linspace(0, 1, 5),
                                np.linspace(0, 1, 5)),
            MeshTri1DG,
            ElementTriP1(),
        ),
        (
            MeshTri().refined(2),
            MeshTri1DG,
            ElementTriP1(),
        ),
        (
            MeshTri().refined(3),
            MeshTri1DG,
            ElementTriP1(),
        ),
        (
            MeshQuad().refined(2),
            MeshQuad1DG,
            ElementQuad1(),
        ),
        (
            MeshQuad().refined(2),
            MeshQuad1DG,
            ElementQuad2(),
        ),
        (
            MeshTri().refined(2),
            MeshTri1DG,
            ElementTriP2(),
        ),
        (
            MeshLine().refined(5),
            MeshLine1DG,
            ElementLineP1(),
        ),
        (
            MeshHex().refined(3),
            MeshHex1DG,
            ElementHex1(),
        ),
        (
            MeshLine().refined(),
            MeshLine1DG,
            ElementLinePp(5),
        ),
    ]
)
def test_periodic_loading(m, mdgtype, e):

    def _sort(ix):
        # sort index arrays so that ix[0] matches
        return ix[np.argsort(np.sum(m.p, axis=0)[ix])]

    mp = mdgtype.periodic(m,
                          _sort(m.nodes_satisfying(lambda x: x[0] == 0)),
                          _sort(m.nodes_satisfying(lambda x: x[0] == 1)))
    basis = Basis(mp, e)
    A = laplace.assemble(basis)
    M = mass.assemble(basis)

    @LinearForm
    def linf(v, w):
        return np.sin(2. * np.pi * w.x[0]) * v

    f = linf.assemble(basis)
    x = solve(A + 1e-6 * M, f)

    def uexact(x):
        return (1. / (2. * np.pi) ** 2) * np.sin(2. * np.pi * x[0])

    @Functional
    def func(w):
        uexact = (1. / (2. * np.pi) ** 2) * np.sin(2. * np.pi * w.x[0])
        return (uexact - w['u']) ** 2

    assert_almost_equal(func.assemble(basis, u=x), 0, decimal=5)


if __name__ == "__main__":
    import pytest
    pytest.main()    
