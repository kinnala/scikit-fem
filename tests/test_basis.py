import pickle
from unittest import TestCase
from pathlib import Path

import pytest
import numpy as np
from numpy.testing import (assert_allclose, assert_almost_equal,
                           assert_array_equal)

from skfem import BilinearForm, LinearForm, asm, solve, condense
from skfem.mesh import (Mesh, MeshTri, MeshTet, MeshHex,
                        MeshQuad, MeshLine1, MeshWedge1,
                        MeshTri2)
from skfem.assembly import (CellBasis, FacetBasis, Functional,
                            InteriorFacetBasis, Basis)
from skfem.mapping import MappingIsoparametric
from skfem.element import (ElementVector, ElementTriP2, ElementTriP1,
                           ElementTetP2, ElementHexS2, ElementHex2,
                           ElementQuad2, ElementLineP2, ElementTriP0,
                           ElementQuad1, ElementTetP1, ElementHex1,
                           ElementLineP1, ElementLineMini, ElementWedge1,
                           ElementTriRT1, ElementQuadRT1, ElementTriMorley)
from skfem.helpers import dot, grad
from skfem.utils import enforce
from skfem.io.meshio import to_meshio, from_meshio
from skfem.models.poisson import laplace
from skfem.quadrature import get_quadrature
from skfem.refdom import RefTri


MESH_PATH = Path(__file__).parents[1] / 'docs' / 'examples' / 'meshes'


class TestCompositeSplitting(TestCase):

    def runTest(self):
        """Solve Stokes problem, try splitting and other small things."""

        m = MeshTri().refined()
        m = m.refined(3).with_boundaries({
            'up': lambda x: x[1] == 1.,
            'rest': lambda x: x[1] != 1.,
        })

        e = ElementVector(ElementTriP2()) * ElementTriP1()

        basis = CellBasis(m, e)

        @BilinearForm
        def bilinf(u, p, v, q, w):
            from skfem.helpers import grad, ddot, div
            return (ddot(grad(u), grad(v)) - div(u) * q - div(v) * p
                    - 1e-2 * p * q)

        S = asm(bilinf, basis)

        D = basis.get_dofs(skip=['u^2'])
        Dup = basis.get_dofs('up', skip=['u^2'])
        x = basis.zeros()
        x[Dup.all('u^1^1')] = .1

        x = solve(*condense(S, x=x, D=D))

        (u, u_basis), (p, p_basis) = basis.split(x)

        self.assertEqual(len(u), m.p.shape[1] * 2 + m.facets.shape[1] * 2)
        self.assertEqual(len(p), m.p.shape[1])

        self.assertTrue(np.sum(p - x[basis.nodal_dofs[2]]) < 1e-8)

        U, P = basis.interpolate(x)
        self.assertTrue(isinstance(U, np.ndarray))
        self.assertTrue(isinstance(P, np.ndarray))
        self.assertTrue(P.shape[0] == m.nelements)

        self.assertTrue((basis.doflocs[:, Dup.all()][1] == 1.).all())

        # test blocks splitting of forms while at it
        C1 = asm(bilinf.block(1, 1), CellBasis(m, ElementTriP1()))
        C2 = S[basis.nodal_dofs[-1]].T[basis.nodal_dofs[-1]].T
        self.assertTrue(abs((C1 - C2).min()) < 1e-10)
        self.assertTrue(abs((C1 - C2).max()) < 1e-10)

        # test splitting ElementVector
        (ux, uxbasis), (uy, uybasis) = u_basis.split(u)
        assert_allclose(ux[uxbasis.nodal_dofs[0]], u[u_basis.nodal_dofs[0]])
        assert_allclose(ux[uxbasis.facet_dofs[0]], u[u_basis.facet_dofs[0]])
        assert_allclose(uy[uybasis.nodal_dofs[0]], u[u_basis.nodal_dofs[1]])
        assert_allclose(uy[uybasis.facet_dofs[0]], u[u_basis.facet_dofs[1]])


class TestCompositeFacetAssembly(TestCase):

    def runTest(self):

        m = MeshTri().with_defaults()

        fbasis1 = FacetBasis(m, ElementTriP1() * ElementTriP1(),
                             facets=m.facets_satisfying(lambda x: x[0] == 0))
        fbasis2 = FacetBasis(m, ElementTriP1(),
                             facets=lambda x: x[0] == 0)
        FacetBasis(m, ElementTriP1(), facets='left')

        @BilinearForm
        def uv1(u, p, v, q, w):
            return u * v + p * q

        @BilinearForm
        def uv2(u, v, w):
            return u * v

        A = asm(uv1, fbasis1)
        B = asm(uv2, fbasis2)
        C = asm(uv2, fbasis2)

        assert_allclose(A[0].todense()[0, ::2],
                        B[0].todense()[0])

        assert_allclose(A[0].todense()[0, ::2],
                        C[0].todense()[0])

        y = fbasis1.zeros()
        y[fbasis1.get_dofs('left')] = 1
        assert_allclose(
            fbasis1.project(fbasis1.interpolate(fbasis1.ones())),
            y,
        )


class TestFacetExpansion(TestCase):

    mesh_type = MeshTet
    elem_type = ElementTetP2

    def runTest(self):

        m = self.mesh_type().refined(2)

        basis = CellBasis(m, self.elem_type())

        for fun in [lambda x: x[0] == 0,
                    lambda x: x[0] == 1,
                    lambda x: x[1] == 0,
                    lambda x: x[1] == 1,
                    lambda x: x[2] == 0,
                    lambda x: x[2] == 1]:
            arr1 = basis.get_dofs(m.facets_satisfying(fun)).edge['u']
            arr2 = basis.edge_dofs[:, m.edges_satisfying(fun)]

            assert_allclose(arr1, arr2.flatten())


class TestFacetExpansionHexS2(TestFacetExpansion):

    mesh_type = MeshHex
    elem_type = ElementHexS2


class TestFacetExpansionHex2(TestFacetExpansionHexS2):

    elem_type = ElementHex2


class TestInterpolatorTet(TestCase):

    mesh_type = MeshTet
    element_type = ElementTetP2
    nrefs = 1

    def prepare_mesh(self):
        return self.mesh_type().refined(self.nrefs)

    def runTest(self):
        m = self.prepare_mesh()
        basis = CellBasis(m, self.element_type())
        x = basis.project(lambda x: x[0] ** 2)
        fun = basis.interpolator(x)
        X = np.linspace(0, 1, 10)
        dim = m.dim()
        if dim == 3:
            y = fun(np.array([X, [0.31] * 10, [0.62] * 10]))
        elif dim == 2:
            y = fun(np.array([X, [0.31] * 10]))
        else:
            y = fun(np.array([X]))
        assert_allclose(y, X ** 2, atol=1e-10)


class TestInterpolatorTet2(TestInterpolatorTet):

    mesh_type = MeshTet
    element_type = ElementTetP2
    nrefs = 3


class TestInterpolatorTri(TestInterpolatorTet):

    mesh_type = MeshTri
    element_type = ElementTriP2


class TestInterpolatorQuad(TestInterpolatorTet):

    mesh_type = MeshQuad
    element_type = ElementQuad2


class TestInterpolatorHex(TestInterpolatorTet):

    mesh_type = MeshHex
    element_type = ElementHex2


class TestInterpolatorLine(TestInterpolatorTet):

    mesh_type = MeshLine1
    element_type = ElementLineP2


class TestInterpolatorLine2(TestInterpolatorTet):

    mesh_type = MeshLine1
    element_type = ElementLineP2
    nrefs = 5


class TestIncompatibleMeshElement(TestCase):

    def runTest(self):

        with self.assertRaises(ValueError):
            m = MeshTri()
            e = ElementTetP2()
            CellBasis(m, e)


@pytest.mark.parametrize(
    "mtype,e,nrefs,npoints",
    [
        (MeshTri, ElementTriP1(), 0, 10),
        (MeshTri, ElementTriP2(), 1, 10),
        (MeshTri, ElementTriP1(), 5, 10),
        (MeshTri, ElementTriP1(), 1, 3e5),
        (MeshTet, ElementTetP2(), 1, 10),
        (MeshTet, ElementTetP1(), 4, 10),
        (MeshTet, ElementTetP1(), 1, 3e4),
        (MeshQuad, ElementQuad1(), 1, 10),
        (MeshQuad, ElementQuad1(), 1, 3e5),
        (MeshHex, ElementHex1(), 1, 1e5),
        (MeshWedge1, ElementWedge1(), 0, 10),
    ]
)
def test_interpolator_probes(mtype, e, nrefs, npoints):

    m = mtype()
    if nrefs > 0:
        m = m.refined(nrefs)

    np.random.seed(0)
    X = np.random.rand(m.p.shape[0], int(npoints))

    basis = CellBasis(m, e)

    y = basis.project(lambda x: x[0] + x[1])

    assert_allclose(basis.probes(X) @ y, basis.interpolator(y)(X))
    assert_allclose(basis.probes(X) @ y, X[0] + X[1])


@pytest.mark.parametrize(
    "element,components",
    [
        (ElementTriP1(), ()),
        (ElementVector(ElementTriP1()), (2,)),
        (ElementVector(ElementVector(ElementTriP1())), (2, 2)),
    ],
)
@pytest.mark.parametrize("dtype", [np.float64, np.complex128])
@pytest.mark.parametrize("split_elements", [False, True])
def test_interpolator_shaped_points(element, components, dtype, split_elements):
    basis = CellBasis(MeshTri().refined(), element)

    def field(x):
        result = (1. + 2.j if dtype == np.complex128 else 1.) * (
            1. + x[0] + 2. * x[1]
        )
        if components:
            factors = np.arange(1, np.prod(components) + 1).reshape(
                components + (1,) * (x.ndim - 1)
            )
            result = factors * result
        return result

    y = basis.project(field, dtype=dtype)
    fun = basis.interpolator(y)
    points = basis.global_coordinates()
    if split_elements:
        points = points.reshape(2, 2, basis.nelems // 2, -1)

    assert_allclose(fun(points), field(points))
    assert_allclose(basis.project(fun, dtype=dtype), y)


@pytest.mark.parametrize(
    "mtype,e1",
    [
        (MeshTri, ElementTriP1()),
        (MeshQuad, ElementQuad1()),
        (MeshQuad, ElementQuad2()),
        (MeshTet, ElementTetP1()),
        (MeshTet, ElementTetP2()),
        (MeshHex, ElementHex1()),
        (MeshHex, ElementHex2()),
    ],
)
def test_trace(mtype, e1):

    m = mtype().refined(3)

    # use the boundary where last coordinate is zero
    fbasis = FacetBasis(m, e1, facets=m.facets_satisfying(lambda x: x[-1] == 0.0))
    basis = CellBasis(m, e1)
    xfun = basis.project(lambda x: x[0])
    y = fbasis.project(basis.interpolator(xfun))

    @Functional
    def integ(w):
        return w.y

    # integrate f(x) = x_1 over trace mesh
    assert_almost_equal(integ.assemble(fbasis, y=fbasis.interpolate(y)), .5)


@pytest.mark.parametrize(
    "etype",
    [ElementLineP1, ElementLineP2, ElementLineMini]
)
def test_point_source(etype):

    mesh = MeshLine1().refined()
    basis = CellBasis(mesh, etype())
    source = np.array([0.7])
    u = solve(*condense(asm(laplace, basis), basis.point_source(source), D=basis.get_dofs()))
    exact = np.stack([(1 - source) * mesh.p, (1 - mesh.p) * source]).min(0)
    assert_almost_equal(u[basis.nodal_dofs], exact)


def test_pickling():
    # some simple checks for pickle
    mesh = MeshQuad()
    elem = ElementQuad1()
    mapping = MappingIsoparametric(mesh, elem)
    basis = CellBasis(mesh, elem, mapping)

    pickled_mesh = pickle.dumps(mesh)
    pickled_elem = pickle.dumps(elem)
    pickled_mapping = pickle.dumps(mapping)
    pickled_basis = pickle.dumps(basis)

    mesh1 = pickle.loads(pickled_mesh)
    elem1 = pickle.loads(pickled_elem)
    mapping1 = pickle.loads(pickled_mapping)
    basis1 = pickle.loads(pickled_basis)

    assert_almost_equal(
        laplace.assemble(basis).toarray(),
        laplace.assemble(basis1).toarray(),
    )
    assert_almost_equal(
        mesh.doflocs,
        mesh1.doflocs,
    )
    assert_almost_equal(
        mapping.J(0, 0, np.array([[.3], [.3]])),
        mapping1.J(0, 0, np.array([[.3], [.3]])),
    )
    assert_almost_equal(
        elem.doflocs,
        elem1.doflocs,
    )


@pytest.mark.parametrize(
    "m, e, fun",
    [
        (MeshTri(), ElementTriP1(), lambda x: x[0]),
        (MeshTri(), ElementTriRT1(), lambda x: x),
        (MeshQuad(), ElementQuadRT1(), lambda x: x),
    ]
)
def test_basis_project(m, e, fun):

    basis = CellBasis(m, e)
    y = basis.project(fun)

    @Functional
    def int_y_1(w):
        return w.y ** 2

    @Functional
    def int_y_2(w):
        return fun(w.x) ** 2

    assert_almost_equal(int_y_1.assemble(basis, y=y),
                        int_y_2.assemble(basis))



@pytest.mark.parametrize(
    "m, e, p1, p2",
    [
        (
            MeshTri(),
            ElementTriP1() * ElementTriP1(),
            (1, 1),
            np.ones(8),
        ),
        (
            MeshTri(),
            ElementTriP1() * ElementTriP1(),
            (lambda x: x[0] * 0 + 1, 1),
            np.ones(8),
        ),
        (
            MeshTri(),
            ElementTriP1() * ElementTriP1(),
            lambda x: (x[0] * 0 + 1, x[0] * 0 + 1),
            np.ones(8),
        ),
        (
            MeshTri(),
            ElementTriP1() * ElementTriP1(),
            lambda x: [x[0] * 0 + 1, x[0] * 0 + 1],
            np.ones(8),
        ),
        (
            MeshTri(),
            ElementTriP1() * ElementTriP1(),
            lambda x: [x[0] * 0 + 1, 1],
            np.ones(8),
        ),
    ]
)
def test_basis_project_composite(m, e, p1, p2):

    basis = CellBasis(m, e)
    y = basis.project(p1)
    assert_almost_equal(y, p2)


def test_basis_project_grad():

    m, e = (MeshTri(), ElementTriP1())
    basis = CellBasis(m, e)
    Y = basis.interpolate(m.p[0])
    y = basis.project(Y.grad[0])

    @Functional
    def int_y(w):
        return w.y ** 2

    assert_almost_equal(int_y.assemble(basis, y=y), 1.)


@pytest.mark.parametrize(
    "m, e",
    [
        (MeshTri(), ElementTriP1()),
        (MeshTri(), ElementTriRT1()),
        (MeshQuad(), ElementQuadRT1()),
        (MeshTri(), ElementTriP2() * ElementTriP1()),
    ]
)
def test_basis_interpolate_project(m, e):

    basis = CellBasis(m, e)
    x = basis.zeros() + 1
    Y = basis.interpolate(x)
    X = basis.project(Y)
    # check that interpolate and project are inverses
    assert_almost_equal(x, X)


@pytest.mark.parametrize(
    "e",
    [
        ElementTriP2(),
        ElementVector(ElementTriP1()),
        ElementTriP2() * ElementTriP1(),
    ],
)
def test_basis_interpolate_multiple(e):

    basis = CellBasis(MeshTri().refined(), e)
    x = (np.arange(3 * basis.N).reshape(basis.N, 3)
         * (1. + 1.j))
    actual = basis.interpolate_multiple(x)
    expected = [basis.interpolate(x[:, k]) for k in range(x.shape[1])]

    if isinstance(actual, tuple):
        for c, component in enumerate(actual):
            assert_allclose(component,
                            np.stack([y[c] for y in expected], axis=-1))
    else:
        assert_allclose(actual, np.stack(expected, axis=-1))


def test_basis_interpolate_multiple_input_shape():

    basis = CellBasis(MeshTri(), ElementTriP1())
    with pytest.raises(ValueError):
        basis.interpolate_multiple(basis.zeros())
    with pytest.raises(ValueError):
        basis.interpolate_multiple(np.empty((basis.N + 1, 2)))


def test_basis_interpolate_multiple_assembly():

    basis = CellBasis(MeshTri(), ElementTriP1())

    @LinearForm
    def sum_fields(v, w):
        return np.sum(w.x, axis=-1) * v

    actual = sum_fields.assemble(
        basis,
        x=basis.interpolate_multiple(np.ones((basis.N, 3))),
    )
    expected = 3. * LinearForm(lambda v, _: v).assemble(basis)
    assert_allclose(actual, expected)


def test_subdomain_facet_assembly():

    def subdomain(x):
        return np.logical_and(
            np.logical_and(x[0]>.25, x[0]<.75),
            np.logical_and(x[1]>.25, x[1]<.75),
        )

    m, e = MeshTri().refined(4), ElementTriP2()
    cbasis = CellBasis(m, e)
    cbasis_p0 = cbasis.with_element(ElementTriP0())

    sfbasis = FacetBasis(m, e, facets=m.facets_around(subdomain, flip=True))
    sfbasis_p0 = sfbasis.with_element(ElementTriP0())
    sigma = cbasis_p0.zeros() + 1

    @BilinearForm
    def laplace(u, v, w):
        return dot(w.sigma * grad(u), grad(v))

    A = laplace.assemble(cbasis, sigma=cbasis_p0.interpolate(sigma))
    u0 = cbasis.zeros()
    u0[cbasis.get_dofs(elements=subdomain)] = 1
    u0_dofs = np.hstack((cbasis.get_dofs(), cbasis.get_dofs(elements=subdomain)))
    A, b = enforce(A, D=u0_dofs, x=u0)
    u = solve(A, b)

    @Functional
    def measure_current(w):
        return dot(w.n, w.sigma * grad(w.u))

    meas = measure_current.assemble(sfbasis,
                                    sigma=sfbasis_p0.interpolate(sigma),
                                    u=sfbasis.interpolate(u))

    assert_almost_equal(meas, 9.751915526759191)


def test_subdomain_facet_assembly_2():

    m = MeshTri().refined(4).with_subdomains({'all': lambda x: x[0] * 0 + 1})
    e = ElementTriP1()

    @Functional
    def boundary_integral(w):
        return dot(w.n, grad(w.u))

    sfbasis = FacetBasis(m, e, facets=m.facets_around('all'))
    fbasis = FacetBasis(m, e)

    assert_almost_equal(
        boundary_integral.assemble(sfbasis, u=m.p[0] * m.p[1]),
        boundary_integral.assemble(fbasis, u=m.p[0] * m.p[1]),
    )


@pytest.mark.parametrize(
    "m, e, facets, fun",
    [
        (
            MeshTri.load(MESH_PATH / 'interface.msh'),
            ElementTriP1(),
            'interfacee',
            lambda m: m.p[1],
        ),
        (
            MeshTet.load(MESH_PATH / 'cuubat.msh'),
            ElementTetP1(),
            'interface',
            lambda m: m.p[0],
        )
    ]
)
def test_oriented_interface_integral(m, e, facets, fun):

    fb = FacetBasis(m, e, facets=facets)
    assert_almost_equal(
        Functional(lambda w: dot(w.fun.grad, w.n)).assemble(fb, fun=fun(m)),
        1.0,
    )


@pytest.mark.parametrize(
    "m, e, facets, normal",
    [
        (
            MeshTri().refined(2) + MeshTri().translated((1.0, 0.0)).refined(2),
            ElementTriP1(),
            lambda x: x[0] == 1.0,
            np.array([1, 0]),
        ),
        (
            MeshHex().refined(2) + MeshHex().translated((1., 0., 0.)).refined(2),
            ElementHex1(),
            lambda x: x[0] == 1.0,
            np.array([1, 0, 0]),
        ),
    ]
)
def test_oriented_interface_integral2(m, e, facets, normal):

    m = m.remove_duplicate_nodes()
    fb = FacetBasis(m, e, facets=m.facets_satisfying(facets, normal=normal))
    assert_almost_equal(
        Functional(lambda w: dot(w.fun.grad, w.n)).assemble(fb, fun=m.p[0]),
        1.0,
    )


@pytest.mark.parametrize(
    "m, e",
    [
        (
            MeshTri().refined(6).with_subdomains({
                'mid': lambda x: (x[0] - .5) ** 2 + (x[1] - .5) ** 2 < .5 ** 2,
            }),
            ElementTriP1(),
        ),
        (
            MeshTet().refined(4).with_subdomains({
                'mid': lambda x: ((x[0] - .5) ** 2
                                  + (x[1] - .5) ** 2
                                  + (x[2] - .5) ** 2) < .5 ** 2,
            }),
            ElementTetP1(),
        ),
        (
            MeshHex().refined(4).with_subdomains({
                'mid': lambda x: ((x[0] - .5) ** 2
                                  + (x[1] - .5) ** 2
                                  + (x[2] - .5) ** 2) < .5 ** 2,
            }),
            ElementHex1(),
        ),
    ]
)
def test_oriented_gauss_integral(m, e):

    facets = m.facets_around('mid')
    fb = FacetBasis(m, e, facets=facets)
    cb = CellBasis(m, e, elements='mid')
    assert_almost_equal(
        Functional(lambda w: w.x[0] * w.n[0]).assemble(fb),
        Functional(lambda w: 1. + 0. * w.x[0]).assemble(cb),
        decimal=5,
    )

@pytest.mark.parametrize(
    "m", [MeshLine1(), MeshTri(), MeshQuad(), MeshTet(), MeshHex()]
)
def test_oriented_saveload(m: Mesh):

    m = m.refined(4)
    m = m.with_boundaries({"mid": m.facets_around([5]),})
    assert len(m.boundaries["mid"].ori) == m.refdom.nfacets

    M = from_meshio(to_meshio(m))

    assert_array_equal(
        m.boundaries["mid"].ori, M.boundaries["mid"].ori,
    )


class TestZerosOnes(TestCase):

    def runTest(self):
        basis = CellBasis(MeshTri(), ElementTriP0())
        a = basis.zeros(dtype=int) + 1
        b = basis.ones(dtype=float) * 2.
        self.assertEqual(len(b), basis.N)
        self.assertTrue(a.dtype == int)
        self.assertTrue(b.dtype == float)
        assert_array_equal(
            a.astype(float) + b, np.array([3., 3.])
        )


def test_with_elements():
    mesh = MeshTri().refined(3).with_subdomains({'a': lambda x: x[0] < .5})
    basis = CellBasis(mesh, ElementTriP0())
    with pytest.warns(DeprecationWarning):
        basis_half = basis.with_elements('a')

    assert basis.mesh == basis_half.mesh
    assert basis.elem == basis_half.elem
    assert basis.mapping == basis_half.mapping
    assert basis.quadrature == basis_half.quadrature
    assert all(basis_half.tind == basis.mesh.normalize_elements('a'))


def test_disable_doflocs():
    mesh = MeshTri().refined(3)
    basis = CellBasis(mesh, ElementTriP1())
    basisd = CellBasis(mesh, ElementTriP1(), disable_doflocs=True)
    fbasis = FacetBasis(mesh, ElementTriP1())
    fbasisd = FacetBasis(mesh, ElementTriP1(), disable_doflocs=True)
    ifbasis = InteriorFacetBasis(mesh, ElementTriP1())
    ifbasisd = InteriorFacetBasis(mesh, ElementTriP1(),
                                  disable_doflocs=True)
    assert not hasattr(fbasisd, 'doflocs')
    assert hasattr(fbasis, 'doflocs')
    assert not hasattr(basisd, 'doflocs')
    assert hasattr(basis, 'doflocs')
    assert not hasattr(ifbasisd, 'doflocs')
    assert hasattr(ifbasis, 'doflocs')


def test_composite_basis_different_elements():
    """Basis * Basis with different elements agrees with ElementComposite."""
    from skfem import Basis, ElementVector
    from skfem.helpers import ddot, div
    from skfem.autodiff import NonlinearForm
    import skfem.autodiff.helpers as ad

    m = MeshTri().refined(2)
    ub = Basis(m, ElementVector(ElementTriP2()), intorder=4)
    pb = Basis(m, ElementTriP1(), intorder=4)
    cb = Basis(m, ElementVector(ElementTriP2()) * ElementTriP1(),
               intorder=4)
    perm = np.concatenate(cb.split_indices())

    # zeros have the shape of the corresponding field
    assert (ub * pb).basis[0][1].shape == pb.basis[0][0].shape
    assert (ub * pb).basis[-1][0].shape == ub.basis[0][0].shape

    @BilinearForm
    def stokes(u, p, v, q, w):
        return (ddot(grad(u), grad(v)) - div(u) * q - div(v) * p
                - 1e-2 * p * q)

    A = stokes.assemble(ub * pb)
    B = stokes.assemble(cb)
    assert_allclose(A.toarray(), B[perm][:, perm].toarray(), atol=1e-12)

    @NonlinearForm
    def navierstokes(u, p, v, q, w):
        return (ad.ddot(ad.grad(u), ad.grad(v))
                + ad.dot(ad.mul(ad.grad(u), u), v)
                - ad.div(u) * q - ad.div(v) * p + p ** 2 * q)

    x = np.random.RandomState(0).rand(cb.N)
    J1, r1 = navierstokes.assemble(ub * pb, x=x[perm])
    J2, r2 = navierstokes.assemble(cb, x=x)
    assert_allclose(J1.toarray(), J2[perm][:, perm].toarray(), atol=1e-12)
    assert_allclose(r1, r2[perm], atol=1e-12)


def test_composite_basis_equal_dofnum():
    """Bases combined with @ share the DOFs."""
    from skfem import Basis
    from skfem.autodiff import NonlinearForm
    import skfem.autodiff.helpers as ad

    m = MeshTri().refined(2)
    b1, b2 = Basis(m, ElementTriP1()), Basis(m, ElementTriP1())
    basis = b1 @ b2
    x = np.random.RandomState(0).rand(basis.N)
    u1, u2 = basis.interpolate(x)
    assert_allclose(u1, u2)
    assert all(y is x for y, _ in basis.split(x))

    @NonlinearForm(hessian=True)
    def energy(u1, u2, w):
        return .5 * ad.dot(ad.grad(u1), ad.grad(u1)) * u2 ** 2

    @NonlinearForm(hessian=True)
    def single(u, w):
        return .5 * ad.dot(ad.grad(u), ad.grad(u)) * u ** 2

    # the variations w.r.t. the shared DOFs: u1 and u2 vary together
    J1, r1 = energy.assemble(basis, x=x)
    J2, r2 = single.assemble(b1, x=x)
    assert_allclose(J1.toarray(), J2.toarray(), atol=1e-12)
    assert_allclose(r1, r2, atol=1e-12)


def test_curved_boundary_normal_projection():
    mesh = MeshTri2.init_circle(1)
    element = ElementTriMorley()
    basis = Basis(mesh, element)
    boundary = FacetBasis(mesh, mesh.elem(), intorder=0)
    vertices = mesh.mapping().F(element.refdom.p)
    # A quadratic polynomial has exactly reproducible Morley DOFs.
    coefficients = np.empty((6, mesh.nelements))
    for local in range(3):
        x, y = vertices[:, :, local]
        coefficients[local] = x*x + 2.*x*y + 3.*y*y
        edge = element.refdom.facets[local]
        tangent = vertices[:, :, edge[0]] - vertices[:, :, edge[1]]
        normal = np.array([tangent[1], -tangent[0]])
        normal /= np.linalg.norm(normal, axis=0)
        for position, facet in enumerate(boundary.find):
            cell = boundary.tind[position]
            if mesh.t2f[local, cell] == facet:
                normal[:, cell] *= (normal[:, cell]
                                    @ boundary.normals[:, position, 0])
        x, y = vertices[:, :, edge].mean(axis=2)
        coefficients[local + 3] = (normal[0] * (2.*x + 2.*y)
                                   + normal[1] * (2.*x + 6.*y))
    value = sum(c[:, None] * shape
                for c, (shape,) in zip(coefficients, basis.basis))
    x, y = basis.global_coordinates()
    assert_allclose(value, x*x + 2.*x*y + 3.*y*y, rtol=1e-12, atol=1e-12)


def _twisted_wedge_mesh(eps, seed=1):
    m = MeshTri().refined(2) * MeshLine1(np.linspace(0, 1, 5)[None, :])
    t = m.t.copy()
    # mix the local vertex orderings of neighbouring wedges
    n = m.nelements // 2
    t[:, n:] = t[[1, 2, 0, 4, 5, 3]][:, n:]
    rng = np.random.default_rng(seed)
    return MeshWedge1(m.p + eps * rng.standard_normal(m.p.shape), t)


@pytest.mark.parametrize("eps", [0., .01, .04])
def test_wedge_facet_basis_divergence_theorem(eps):
    m = _twisted_wedge_mesh(eps)
    e = ElementWedge1()
    fbasis = FacetBasis(m, e)
    basis = CellBasis(m, e, intorder=6)

    vol = Functional(lambda w: 1. + 0. * w.x[0]).assemble(basis)
    assert_almost_equal(
        Functional(lambda w: dot(w.x, w.n)).assemble(fbasis),
        3. * vol,
    )

    y = basis.project(lambda x: np.sin(x[0]) * x[2] ** 2 + x[1])
    assert_almost_equal(
        Functional(lambda w: w.y * w.n[2]).assemble(
            fbasis, y=fbasis.interpolate(y)),
        Functional(lambda w: grad(w.y)[2]).assemble(
            basis, y=basis.interpolate(y)),
    )


def test_wedge_interior_facet_basis():
    m = _twisted_wedge_mesh(.04)
    e = ElementWedge1()
    fb = [InteriorFacetBasis(m, e, side=i) for i in [0, 1]]
    assert_allclose(fb[0].global_coordinates().value,
                    fb[1].global_coordinates().value)
    assert_allclose(fb[0].normals.value, fb[1].normals.value)
    assert_allclose(fb[0].dx, fb[1].dx)

    # a continuous function has no jump
    y = CellBasis(m, e).project(lambda x: np.cos(x[0]) + x[1] * x[2])
    assert_almost_equal(
        Functional(lambda w: (w.y0 - w.y1) ** 2).assemble(
            fb[0], y0=fb[0].interpolate(y), y1=fb[1].interpolate(y)),
        0.,
    )
    # penalty terms remain finite
    assert np.isfinite(Functional(lambda w: 1. / w.h).assemble(fb[0]))


def test_wedge_facet_basis_robin():
    m = MeshTri().refined(2) * MeshLine1(np.linspace(0, 1, 4)[None, :])
    basis = CellBasis(m, ElementWedge1())
    fbasis = FacetBasis(m, ElementWedge1())
    A = (laplace.assemble(basis)
         + BilinearForm(lambda u, v, w: u * v).assemble(fbasis))
    f = LinearForm(lambda v, w: (w.x[0] + w.n[0]) * v).assemble(fbasis)
    assert_allclose(solve(A, f), m.p[0], atol=1e-12)

    # facet subset, with_element and project
    top = FacetBasis(m, ElementWedge1(),
                     facets=m.facets_satisfying(lambda x: x[2] == 1))
    assert_almost_equal(
        Functional(lambda w: 1. + 0. * w.x[0]).assemble(top), 1.)
    vtop = top.with_element(ElementVector(ElementWedge1()))
    assert_almost_equal(
        Functional(lambda w: w.n[2]).assemble(vtop), 1.)
    d = top.get_dofs(facets=top.find).flatten()
    assert_allclose(top.project(lambda x: x[0] + x[1])[d],
                    (m.p[0] + m.p[1])[d], atol=1e-12)


def test_wedge_facet_basis_quadrature():
    m = MeshTri().refined(2) * MeshLine1(np.linspace(0, 1, 4)[None, :])
    e = ElementWedge1()
    tri_rule = get_quadrature(RefTri, 4)
    fb = FacetBasis(m, e, quadrature=tri_rule)
    # a custom triangle rule gives the same basis as the default
    assert_allclose(fb.dx, FacetBasis(m, e).dx)
    # the triangle rule is kept so that rebuilding does not split it again
    assert fb.quadrature is tri_rule
    fv = fb.with_element(ElementVector(e))
    assert fv.X.shape == fb.X.shape
    assert_allclose(fv.dx, fb.dx)
