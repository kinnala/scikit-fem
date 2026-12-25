import itertools
from unittest import TestCase

import numpy as np
from numpy.testing import assert_allclose, assert_array_equal
import pytest

from skfem.element import (
    ElementHex1,
    ElementHexS2,
    ElementLineP0,
    ElementLineP1,
    ElementLineP2,
    ElementLinePp,
    ElementLineMini,
    ElementQuad0,
    ElementQuad1,
    ElementQuad2,
    ElementQuadP,
    ElementQuadRT1,
    ElementQuadN1,
    ElementTetRT1,
    ElementTetRT2,
    ElementTetBDM1,
    ElementHexRT1,
    ElementTriHHJ0,
    ElementQuadS2,
    ElementTetMini,
    ElementTetP0,
    ElementTetP1,
    ElementTetP2,
    ElementTriP1B,
    ElementTriP0,
    ElementTriP1,
    ElementTriP2,
    ElementTriP3,
    ElementTriP4,
    ElementTriP,
    ElementTriRT,
    ElementTriBDM,
    ElementTetN2,
    ElementTetP,
    ElementHexN1,
    ElementHexN2,
    ElementTetN1,
    ElementLineHermite,
    ElementTriP1G,
    ElementTriP2G,
    ElementTri15ParamPlate,
    ElementQuad2G,
    ElementHexC1,
    ElementTriRT1,
    ElementTriRT2,
    ElementTriBDM1,
    ElementTriN1,
    ElementTriN2,
    ElementTriN3,
    ElementTriHHJ1,
    ElementVector,
    ElementHex2,
    ElementQuadBFS,
    ElementTriCR,
    ElementTriP2B,
    ElementTetCR,
    ElementTetCCR,
    ElementTriHermite,
    ElementTriMorley,
    ElementTriArgyris,
    ElementDG,
    ElementWedge1,
    ElementQuadDPC,
    ElementHexDPC,
    ElementLineBubble,
    ElementTriBubble,
    ElementTetBubble,
    ElementTetMorley,
    ElementTetMWX3,
)
from skfem.mesh import MeshHex, MeshLine, MeshQuad, MeshTet, MeshTri, MeshTri2
from skfem.assembly import (Basis, FacetBasis, Functional, BilinearForm,
                            LinearForm, InteriorFacetBasis)
from skfem.helpers import dot, grad, div
from skfem.models.poisson import laplace, unit_load
from skfem.utils import solve, condense
from skfem.mapping import MappingAffine
from skfem.refdom import RefTri, RefTet, RefHex
from skfem.quadrature import get_quadrature


class TestNodality(TestCase):
    """Test for Element.doflocs."""

    elems = [
        ElementLineP0(),
        ElementLineP1(),
        ElementLineP2(),
        ElementLinePp(1),
        ElementLinePp(3),
        ElementLineMini(),
        ElementTriP0(),
        ElementTriP1(),
        ElementTriP2(),
        ElementTriP3(),
        ElementTriP4(),
        ElementTriP1B(),
        ElementQuad0(),
        ElementQuad1(),
        ElementQuad2(),
        ElementQuadS2(),
        ElementQuadP(1),
        ElementQuadP(3),
        ElementTetP0(),
        ElementTetP1(),
        ElementTetP2(),
        ElementTetMini(),
        ElementHex1(),
        ElementHexS2(),
        ElementHex2(),
        ElementTetCR(),
        ElementTetCCR(),
        ElementTriCR(),
        ElementTriP2B(),
        ElementWedge1(),
        ElementLineBubble(),
        ElementTriBubble(),
        ElementTetBubble(),
        ElementTriP(1),
        ElementTriP(5),
    ]

    def runTest(self):
        for e in self.elems:
            N = e.doflocs.shape[0]
            Ih = np.zeros((N, N))
            for itr in range(N):
                Ih[itr] = e.lbasis(e.doflocs.T, itr)[0]

            # Remove nan-rows: test nodality only on non-nan doflocs.
            #
            # Some elements, such as ElementTriP1B might have a combination
            # of nodal dofs and non-nodal dofs.
            #
            # Nodal dof is defined so that there exists a point where the
            # corresponding basis function is one, and other basis functions
            # are zero. Non-nodal dof does not satisfy this property.
            ix = np.isnan(np.sum(Ih, axis=1))
            Nnan = np.sum(ix)
            ixs = np.nonzero(~ix)[0]
            Ih = Ih[ixs].T[ixs].T

            assert_allclose(Ih, np.eye(N - Nnan), atol=1e-13,
                            err_msg="{}".format(type(e)))


class TestNodalityTriRT0(TestCase):

    elem = ElementTriRT1()

    def runTest(self):
        e = self.elem
        N = e.doflocs.shape[0]
        Ih = np.zeros((N, N))
        normals = np.array([[0., -1.],
                            [1 / np.sqrt(2), 1 / np.sqrt(2)],
                            [-1., 0.]]).T
        for itr in range(N):
            # calculate integral of normal component over edge
            A = np.sum(e.lbasis(e.doflocs.T, itr)[0] * normals, axis=0)
            n = np.array([1., np.sqrt(2), 1.])
            Ih[itr] = A * n

        assert_allclose(Ih, np.eye(N),
                        err_msg="{}".format(type(e)))


class TestNodalityQuadRT0(TestCase):

    elem = ElementQuadRT1()

    def runTest(self):
        e = self.elem
        N = e.doflocs.shape[0]
        Ih = np.zeros((N, N))
        normals = np.array([[0., -1.],
                            [1., 0.],
                            [0., 1.],
                            [-1., 0.]]).T
        for itr in range(N):
            # calculate integral of normal component over edge
            A = np.sum(e.lbasis(e.doflocs.T, itr)[0] * normals, axis=0)
            n = np.ones(4)
            Ih[itr] = A * n

        assert_allclose(Ih, np.eye(N),
                        err_msg="{}".format(type(e)))


class TestComposite(TestCase):

    def runTest(self):
        from skfem.element.element_composite import ElementComposite

        self.check_equivalence(
            ElementComposite(ElementTriP1(),
                             ElementTriP1()),
            ElementVector(ElementTriP1())
        )

    def check_equivalence(self, ec, ev):
        X = np.array([[0.125, 0.1111], [0.0555, 0.6]])
        m = MeshTri.init_refdom()
        mapping = MappingAffine(m)

        for k in range(6):
            for i in [0, 1]:
                # accessing i'th component looks slightly different
                assert_array_equal(
                    np.asarray(ev.gbasis(mapping, X, k)[0])[i],
                    np.asarray(ec.gbasis(mapping, X, k)[i])
                )
                for j in [0, 1]:
                    assert_array_equal(
                        ev.gbasis(mapping, X, k)[0].grad[i][j],
                        ec.gbasis(mapping, X, k)[i].grad[j]
                    )


class TestCompositeMul(TestComposite):

    def runTest(self):

        self.check_equivalence(
            ElementTriP1() * ElementTriP1(),
            ElementVector(ElementTriP1())
        )


class TestCompatibilityWarning(TestCase):

    meshes = [
        MeshTet,
        MeshQuad,
        MeshHex,
        MeshLine,
    ]
    elem = ElementTriP1

    def runTest(self):

        for m in self.meshes:

            def init_incompatible():
                return Basis(m(), self.elem())

            self.assertRaises(ValueError, init_incompatible)


class TestDerivatives(TestCase):
    """Test values of derivatives."""

    elems = [
        ElementLineP0(),
        ElementLineP1(),
        ElementLineP2(),
        ElementLineMini(),
        ElementTriP0(),
        ElementTriP1(),
        ElementTriP2(),
        ElementTriP3(),
        ElementTriP4(),
        ElementTriP1B(),
        ElementQuad0(),
        ElementQuad1(),
        ElementQuad2(),
        ElementQuadS2(),
        ElementTetP0(),
        ElementTetP1(),
        ElementTetP2(),
        ElementTetMini(),
        ElementHex1(),
        ElementHexS2(),
        ElementHex2(),
        ElementTriCR(),
        ElementTriP2B(),
        ElementTetCR(),
        ElementTetCCR(),
        ElementWedge1(),
        ElementQuadDPC(0),
        ElementQuadDPC(3),
        ElementHexDPC(2),
        ElementLineBubble(),
        ElementTriBubble(),
        ElementTetBubble(),
        ElementTriP(2),
        ElementTriP(6),
    ]

    def runTest(self):
        for elem in self.elems:
            eps = 1e-6
            for base in [0., .3, .6, .9]:
                if elem.dim == 1:
                    y = np.array([[base, base + eps]])
                elif elem.dim == 2:
                    y = np.array([[base, base + eps, base, base],
                                  [base, base, base, base + eps]])
                elif elem.dim == 3:
                    y = np.array([[base, base + eps, base, base, base, base],
                                  [base, base, base, base + eps, base, base],
                                  [base, base, base, base, base, base + eps]])
                i = 0
                while True:
                    try:
                        out = elem.lbasis(y, i)
                    except ValueError:
                        break
                    diff = (out[0][1] - out[0][0]) / eps
                    errmsg = 'x-derivative for {}th bfun failed for {}'
                    self.assertAlmostEqual(diff, out[1][0][0], delta=1e-3,
                                           msg=errmsg.format(i, elem))
                    if elem.dim > 1:
                        diff = (out[0][3] - out[0][2]) / eps
                        errmsg = 'y-derivative for {}th bfun failed for {}'
                        self.assertAlmostEqual(diff, out[1][1][3], delta=1e-3,
                                               msg=errmsg.format(i, elem))
                    if elem.dim == 3:
                        diff = (out[0][5] - out[0][4]) / eps
                        errmsg = 'z-derivative for {}th bfun failed for {}'
                        self.assertAlmostEqual(diff, out[1][2][4], delta=1e-3,
                                               msg=errmsg.format(i, elem))
                    i += 1


class TestPartitionofUnity(TestCase):
    """Test that elements form a partition of unity."""

    elems = [
        ElementLineP1(),
        ElementLineP2(),
        ElementTriP1(),
        ElementTriP2(),
        ElementTriP3(),
        ElementTriP4(),
        ElementQuad1(),
        ElementQuad2(),
        ElementQuadS2(),
        ElementTetP1(),
        ElementTetP2(),
        ElementHex1(),
        ElementHexS2(),
        ElementHex2(),
        ElementTetCR(),
        ElementTetCCR(),
        ElementTriCR(),
        ElementTriP1B(),
        ElementTriP2B(),
        ElementWedge1(),
        ElementTriP(5),
    ]

    def runTest(self):
        for elem in self.elems:
            if elem.dim == 1:
                y = np.array([[.15]])
            elif elem.dim == 2:
                y = np.array([[.15],
                              [.15]])
            elif elem.dim == 3:
                y = np.array([[.15],
                              [.15],
                              [.15]])
            out = 0.
            for i in range(elem.doflocs.shape[0]):
                if np.isnan(elem.doflocs[i]).any():
                    continue
                out += elem.lbasis(y, i)[0][0]
            self.assertAlmostEqual(out, 1, msg='failed for {}'.format(elem))


class TestElementLinePp(TestCase):

    def test_p_less_than_1_error(self):
        """Tests that exception is thrown when initializing with p < 1."""
        with self.assertRaises(ValueError):
            ElementLinePp(0)


class TestElementQuadBFS(TestCase):

    def test_throw_index_error(self):
        """Tests that exception is thrown when i % 4 not in (0, 1, 2, 3)."""
        element = ElementQuadBFS()
        with self.assertRaises(ValueError):
            element.gdof(0, 0, -1)
        with self.assertRaises(ValueError):
            element.gdof(0, 0, 16)


@pytest.mark.parametrize(
    "m,e,edg",
    [
        (MeshTri().refined(), ElementTriP1(), ElementDG),
        (MeshTri().refined(), ElementTriP2(), ElementDG),
        (MeshTet().refined(), ElementTetP1(), ElementDG),
        (MeshTet().refined(), ElementTetP2(), ElementDG),
        (MeshTri().refined(), ElementTriArgyris(), ElementDG),
        (MeshTri().refined(), ElementTriMorley(), ElementDG),
        (MeshTri().refined(), ElementTriHermite(), ElementDG),
        (MeshHex().refined(), ElementHex1(), ElementDG),
        (MeshQuad().refined(), ElementQuad1(), ElementDG),
    ]
)
def test_dg_element(m, e, edg):

    edg = edg(e)

    @Functional
    def square(w):
        return w['random'] ** 2

    basis = Basis(m, e)
    basisdg = Basis(m, edg)

    assert_allclose(
        square.assemble(
            basis,
            random=basis.interpolate(
                basis.zeros() + 1)),
        square.assemble(
                basisdg,
                random=basisdg.interpolate(
                    basisdg.zeros() + 1)),
                     )


@pytest.mark.parametrize(
    "e,edg",
    [
        (ElementTriP1(), ElementDG),
        (ElementTetP2(), ElementDG),
        (ElementTriArgyris(), ElementDG),
        (ElementQuad1(), ElementDG),
        (ElementQuadP(4), ElementDG),
        (ElementHex2(), ElementDG),
    ]
)
def test_initialize_dg_composite_elements(e, edg):
    edg(e) * e


@pytest.mark.parametrize(
    "m,e,ndofs",
    [
        (MeshQuad(), ElementQuadDPC(0), 1),
        (MeshQuad(), ElementQuadDPC(1), 3),
        (MeshQuad(), ElementQuadDPC(3), 10),
        (MeshHex(), ElementHexDPC(0), 1),
        (MeshHex(), ElementHexDPC(1), 4),
        (MeshHex(), ElementHexDPC(3), 20),
    ]
)
def test_dpc_orthonormal(m, e, ndofs):
    """The basis is orthonormal over the reference element."""
    basis = Basis(m, e)
    assert basis.N == ndofs

    @BilinearForm
    def mass(u, v, w):
        return u * v

    assert_allclose(mass.assemble(basis).toarray(), np.eye(ndofs),
                    atol=1e-12)


@pytest.mark.parametrize(
    "m,e",
    [
        (MeshQuad().refined(1), ElementQuadDPC(1)),
        (MeshQuad().refined(1), ElementQuadDPC(2)),
        (MeshHex().refined(1), ElementHexDPC(1)),
        (MeshHex().refined(1), ElementHexDPC(2)),
    ]
)
def test_dpc_polynomial_reproduction(m, e):
    """Total degree p is reproduced exactly while the degree p tensor
    product monomial is not."""
    basis = Basis(m, e)
    dim = m.dim()
    p = e.p

    def error(exps):
        def fun(x):
            return np.prod([x[i] ** exps[i] for i in range(dim)], axis=0)
        y = basis.project(fun)
        X = np.asarray(basis.global_coordinates())
        return np.max(np.abs(np.asarray(basis.interpolate(y)) - fun(X)))

    for exps in np.ndindex(*(dim * (p + 1,))):
        if sum(exps) <= p:
            assert error(exps) < 1e-12, exps
    assert error(dim * (p,)) > 1e-3

@pytest.mark.parametrize(
    "m,e",
    [
        (MeshLine().refined(2), ElementLineBubble()),
        (MeshTri().refined(2), ElementTriBubble()),
        (MeshTet().refined(1), ElementTetBubble()),
    ]
)
def test_bubble_vanishes_on_facets(m, e):
    basis = Basis(m, e)
    assert basis.N == m.nelements
    assert len(basis.get_dofs()) == 0
    fbasis = FacetBasis(m, e, facets=np.arange(m.nfacets))
    for i in range(e.interior_dofs):
        assert_allclose(fbasis.basis[i][0], 0., atol=1e-13)


@pytest.mark.parametrize(
    "m,e1,eb,emini",
    [
        (MeshLine().refined(3), ElementLineP1(), ElementLineBubble(),
         ElementLineMini()),
        (MeshTri().refined(3), ElementTriP1(), ElementTriBubble(),
         ElementTriP1B()),
        (MeshTet().refined(2), ElementTetP1(), ElementTetBubble(),
         ElementTetMini()),
    ]
)
def test_bubble_enrichment_equals_mini(m, e1, eb, emini):
    """Composite P1 * bubble spans the same space as the MINI element."""

    @BilinearForm
    def bilinf(u, ub, v, vb, w):
        return dot(grad(u) + grad(ub), grad(v) + grad(vb))

    @LinearForm
    def linf(v, vb, w):
        return v + vb

    basis = Basis(m, e1 * eb, intorder=2 * emini.maxdeg)
    x = solve(*condense(bilinf.assemble(basis),
                        linf.assemble(basis),
                        D=basis.get_dofs()))
    (x1, _), (xb, _) = basis.split(x)

    mbasis = Basis(m, emini)
    y = solve(*condense(laplace.assemble(mbasis),
                        unit_load.assemble(mbasis),
                        D=mbasis.get_dofs()))

    assert_allclose(x1, y[mbasis.nodal_dofs[0]], atol=1e-12)
    assert_allclose(xb, y[mbasis.interior_dofs[0]], atol=1e-12)


def _distorted_tet():
    m = MeshTet().refined(1)
    rng = np.random.default_rng(0)
    p = m.p + .2 * m.param() * (rng.random(m.p.shape) - .5)
    A = np.array([[1., .3, .2],
                  [0., 1., .4],
                  [0., 0., 1.]])
    return MeshTet(A @ p, m.t)


@pytest.mark.parametrize("e", [ElementTetMorley(), ElementTetMWX3()])
def test_mwx_dofs(e):
    """Evaluate the DOF functionals of a random function in each element and
    compare to the global DOF values.  This verifies the DOF definitions and
    the orientation of the normals."""
    m = _distorted_tet()

    # normals defined using the global vertex indices, sorted in mesh.edges
    # and mesh.facets
    a, b = m.p[:, m.edges[0]], m.p[:, m.edges[1]]
    t = (b - a) / np.linalg.norm(b - a, axis=0)
    ax = np.zeros_like(t)
    ax[np.argmin(np.abs(t), axis=0), np.arange(t.shape[1])] = 1.
    en1 = np.cross(t, ax, axis=0)
    en1 /= np.linalg.norm(en1, axis=0)
    en2 = np.cross(t, en1, axis=0)
    a, b, c = (m.p[:, m.facets[i]] for i in range(3))
    fn = np.cross(b - a, c - a, axis=0)
    fn /= np.linalg.norm(fn, axis=0)

    # evaluate at vertices, edge (start, midpoint, end), face centroids
    P = RefTet.p
    X = [P[:, i] for i in range(4)]
    for i, j in RefTet.edges:
        X += [P[:, i], .5 * (P[:, i] + P[:, j]), P[:, j]]
    X += [P[:, f].mean(axis=1) for f in RefTet.facets]
    X = np.array(X).T
    basis = Basis(m, e, quadrature=(X, np.ones(X.shape[1])))
    x = np.random.default_rng(1).random(basis.N)
    u = basis.interpolate(x)
    val, grad, hess = np.asarray(u), np.asarray(u.grad), np.asarray(u.hess)

    def edge_mean(f, k):
        j = 4 + 3 * k
        return (f[..., j] + 4. * f[..., j + 1] + f[..., j + 2]) / 6.

    dofs = []
    if e.nodal_dofs > 0:
        dofs += [val[:, i] for i in range(4)]
    for k in range(6):
        if e.edge_dofs == 1:
            dofs += [edge_mean(val, k)]
        else:
            g = edge_mean(grad, k)
            dofs += [np.einsum('ik,ik->k', g, en1[:, m.t2e[k]]),
                     np.einsum('ik,ik->k', g, en2[:, m.t2e[k]])]
    for k in range(4):
        n = fn[:, m.t2f[k]]
        if e.maxdeg == 2:
            dofs += [np.einsum('ik,ik->k', grad[..., 22 + k], n)]
        else:
            dofs += [np.einsum('ijk,ik,jk->k', hess[..., 22 + k], n, n)]

    assert_allclose(np.array(dofs), x[basis.element_dofs], atol=1e-11)


@pytest.mark.parametrize(
    "e,maxdeg",
    [
        (ElementTetMorley(), 2),
        (ElementTetMWX3(), 3),
    ]
)
def test_mwx_polynomial_reproduction(e, maxdeg):
    """Polynomials of degree k are reproduced, degree k + 1 are not."""
    basis = Basis(_distorted_tet(), e)
    X = np.asarray(basis.global_coordinates())

    @BilinearForm
    def mass(u, v, w):
        return u * v

    @LinearForm
    def load(v, w):
        return w['f'] * v

    M = mass.assemble(basis)

    def error(exps):
        f = np.prod([X[i] ** exps[i] for i in range(3)], axis=0)
        y = solve(M, load.assemble(basis, f=f))
        return np.max(np.abs(np.asarray(basis.interpolate(y)) - f))

    for exps in np.ndindex(*(3 * (maxdeg + 1,))):
        if sum(exps) <= maxdeg:
            assert error(exps) < 1e-10, exps
    assert error((maxdeg + 1, 0, 0)) > 1e-4


def _gbasis_reference(e, mapping, X, i):
    """Unoptimized evaluation of ElementGlobal basis function."""
    import itertools
    x = mapping.F(X)
    h = e._h[:, None]
    y = (x - e._c[:, :, None]) / h
    V = e.V
    U = [np.zeros((e.dim,) * k + x[0].shape)
         for k in range(e.derivatives + 1)]
    for k in range(e.derivatives + 1):
        for diff in itertools.product(*((list(range(e.dim)),) * k)):
            for itr, p in enumerate(e._pbasis[diff]):
                U[k][diff] += V[:, itr, i][:, None] * p(*y) / h ** k
    return U


@pytest.mark.parametrize(
    "m,e",
    [
        (MeshTri().refined(2), ElementTriArgyris()),
        (MeshQuad().refined(2), ElementQuadBFS()),
        (_distorted_tet(), ElementTetMorley()),
        (_distorted_tet(), ElementTetMWX3()),
    ]
)
def test_element_global_gbasis(m, e):
    """Compare the vectorized and cached ElementGlobal.gbasis to the
    unoptimized loop, also when the calls are interleaved."""
    mapping = m.mapping()
    X1 = Basis(m, e).X
    X2 = X1[:, ::-1].copy()
    N = len(e.doflocs)
    for i in list(range(N - 1, -1, -2)) + list(range(0, N, 2)):
        for X in [X1, X2]:
            U = _gbasis_reference(e, mapping, X, i)
            field = e.gbasis(mapping, X, i)[0]
            fields = [np.asarray(field), field.grad, field.hess]
            fields += [getattr(field, 'grad{}'.format(k + 3))
                       for k in range(e.derivatives - 2)]
            for u, v in zip(U, fields):
                assert_allclose(v, u, rtol=1e-8,
                                atol=1e-8 * np.abs(u).max())


@pytest.mark.parametrize(
    "m1,m2,e",
    [
        (MeshTri().refined(2), MeshTri().refined(2).scaled(2.),
         ElementTriMorley),
        (MeshTet().refined(1), _distorted_tet(), ElementTetMorley),
    ]
)
def test_element_global_reuse(m1, m2, e):
    """The same instance of ElementGlobal can be used with several
    meshes."""
    elem = e()
    Basis(m1, elem)
    basis = Basis(m2, elem)
    basis_fresh = Basis(m2, e())
    for f, g in zip(basis.basis, basis_fresh.basis):
        assert_allclose(f[0].hess, g[0].hess)


@pytest.mark.parametrize(
    "m,e,fun",
    [
        (MeshTri().refined(5), ElementTriArgyris(),
         lambda x: x[0] ** 5 - 3. * x[0] ** 2 * x[1] ** 3 + x[1]),
        (MeshQuad().refined(5), ElementQuadBFS(),
         lambda x: x[0] ** 3 * x[1] ** 3 - x[0] * x[1] ** 2),
    ]
)
def test_element_global_conditioning(m, e, fun):
    """Polynomials are reproduced accurately also on fine meshes."""
    basis = Basis(m, e)
    y = basis.project(fun)
    X = np.asarray(basis.global_coordinates())
    assert_allclose(np.asarray(basis.interpolate(y)), fun(X), atol=1e-11)


@pytest.mark.parametrize(
    "e",
    [
        ElementTriP(2),
        ElementTriP(5),
        ElementTriP3(),
        ElementTriP4(),
        ElementQuadP(5),
        ElementTriRT(1),
        ElementTriRT(3),
        ElementTriRT2(),
        ElementTriBDM1(),
        ElementTriBDM(3),
        ElementTriN2(),
        ElementTriN3(),
        ElementTriHHJ1(),
        ElementTetP(4),
        ElementTetP(6),
        ElementTetN2(),
        ElementTetRT2(),
        ElementTetBDM1(),
        ElementHexN2(),
    ]
)
def test_entity_dof_transforms(e):
    """The DOFs of each edge and facet, in any order of its vertices, vanish
    for the other basis functions."""
    from skfem.element.element_transforms import check_transforms
    check_transforms(e)


def _unsorted_tri():
    """A triangle mesh where the element vertices are not sorted."""
    m = MeshTri().refined(2)
    rot = np.random.default_rng(1).integers(0, 3, m.t.shape[1])
    t = np.array([np.roll(m.t[:, k], r) for k, r in enumerate(rot)]).T
    return MeshTri(m.p, t, sort_t=False)


@pytest.mark.parametrize(
    "m",
    [
        MeshTri().refined(2),
        _unsorted_tri(),
    ]
)
@pytest.mark.parametrize(
    "e",
    [
        ElementTriP3(),
        ElementTriP4(),
        ElementTriP(3),
        ElementTriP(5),
        ElementTriP(6),
    ]
)
def test_tri_facet_dof_orientation(m, e):
    """The basis is continuous also if the element vertices are not
    sorted."""
    fbasis = [InteriorFacetBasis(m, e, side=i) for i in range(2)]
    x = np.random.default_rng(0).random(fbasis[0].N)
    assert_allclose(np.asarray(fbasis[0].interpolate(x)),
                    np.asarray(fbasis[1].interpolate(x)),
                    atol=1e-12)


@pytest.mark.parametrize("p", [1, 2, 3, 4, 7])
def test_tri_p_hierarchical(p):
    """The basis of degree p is contained in the basis of degree p + 1."""
    e1, e2 = ElementTriP(p), ElementTriP(p + 1)
    assert (e1.doflocs.shape[0]
            == 3 + 3 * e1.facet_dofs + e1.interior_dofs
            == (p + 1) * (p + 2) // 2)
    X = np.random.default_rng(0).random((2, 10)) / 2.
    for i in range(e1.doflocs.shape[0]):
        if i < 3:
            j = i
        elif i < 3 + 3 * e1.facet_dofs:
            facet, k = divmod(i - 3, e1.facet_dofs)
            j = 3 + facet * e2.facet_dofs + k
        else:
            ix = e1._interior[i - 3 - 3 * e1.facet_dofs]
            j = 3 + 3 * e2.facet_dofs + e2._interior.index(ix)
        for f1, f2 in zip(e1.lbasis(X, i), e2.lbasis(X, j)):
            assert_allclose(f1, f2, atol=1e-14)


@pytest.mark.parametrize(
    "p,elem",
    [
        (3, ElementTriP3),
        (4, ElementTriP4),
    ]
)
def test_tri_p_same_space(p, elem):
    """The hierarchical and the nodal bases give the same solution."""
    m = _unsorted_tri()

    def solve_poisson(e):
        basis = Basis(m, e)
        x = solve(*condense(laplace.assemble(basis),
                            unit_load.assemble(basis),
                            D=basis.get_dofs()))
        return np.asarray(basis.interpolate(x))

    assert_allclose(solve_poisson(ElementTriP(p)), solve_poisson(elem()),
                    atol=1e-13)


def _rotated_quad():
    """A quadrilateral mesh where the element vertices are rotated."""
    m = MeshQuad().refined(2)
    rot = np.random.default_rng(1).integers(0, 4, m.t.shape[1])
    t = np.array([np.roll(m.t[:, k], r) for k, r in enumerate(rot)]).T
    return MeshQuad(m.p, t)


@pytest.mark.parametrize("p", [3, 4, 5])
def test_quad_p_facet_dof_orientation(p):
    """ElementQuadP is continuous and gives the same solution also if the
    element vertices are rotated."""
    pts = np.random.default_rng(3).random((2, 20))
    sols = []
    for m in [MeshQuad().refined(2), _rotated_quad()]:
        e = ElementQuadP(p)
        fbasis = [InteriorFacetBasis(m, e, side=i) for i in range(2)]
        x = np.random.default_rng(0).random(fbasis[0].N)
        assert_allclose(np.asarray(fbasis[0].interpolate(x)),
                        np.asarray(fbasis[1].interpolate(x)),
                        atol=1e-12)
        basis = Basis(m, e)
        x = solve(*condense(laplace.assemble(basis),
                            unit_load.assemble(basis),
                            D=basis.get_dofs()))
        sols.append(basis.probes(pts) @ x)
    assert_allclose(sols[0], sols[1], atol=1e-12)


def test_tri_n3_facet_basis():
    """ElementTriN3 can be used with FacetBasis."""
    m = MeshTri().refined(1)
    fbasis = FacetBasis(m, ElementTriN3())
    x = np.random.default_rng(0).random(fbasis.N)
    assert np.asarray(fbasis.interpolate(x)).shape[1] == len(fbasis.find)


@pytest.mark.parametrize(
    "e",
    [
        ElementTriRT(1),
        ElementTriRT(2),
        ElementTriRT(3),
        ElementTriRT(4),
        ElementTriRT(6),
        ElementTriBDM(1),
        ElementTriBDM(2),
        ElementTriBDM(4),
    ]
)
def test_tri_rt_facet_moments(e):
    """The facet DOFs are the moments of the normal component against the
    Legendre polynomials, defined using the direction of increasing global
    vertex indices and the normal given by it."""
    m = _unsorted_tri()
    m = MeshTri(m.p + .05 * np.sin(5. * m.p[::-1]), m.t, sort_t=False)
    basis = Basis(m, e)
    x = np.random.default_rng(0).random(basis.N)
    fbasis = [InteriorFacetBasis(m, e, side=i, intorder=2 * e.p + 1)
              for i in range(2)]
    find = fbasis[0].find
    X = np.asarray(fbasis[0].global_coordinates())
    p0, p1 = m.p[:, m.facets[0, find]], m.p[:, m.facets[1, find]]
    s = (np.einsum('i...,i...', X - p0[:, :, None], (p1 - p0)[:, :, None])
         / np.sum((p1 - p0) ** 2, axis=0)[:, None])
    assert (m.facets[0] < m.facets[1]).all()
    n = (np.array([p1[1] - p0[1], p0[0] - p1[0]])
         / np.sqrt(np.sum((p1 - p0) ** 2, axis=0)))[:, :, None]
    for fb in fbasis:
        un = np.einsum('i...,i...', np.asarray(fb.interpolate(x)), n)
        for j in range(e.facet_dofs):
            c = np.zeros(j + 1)
            c[j] = 1.
            moment = np.sum(un * np.polynomial.legendre.legval(2. * s - 1.,
                                                               c)
                            * fbasis[0].dx, axis=1)
            assert_allclose(moment, x[basis.facet_dofs[j, find]],
                            atol=1e-10)


@pytest.mark.parametrize(
    "e",
    [ElementTriRT(p) for p in [1, 2, 3, 4, 5]]
    + [ElementTriBDM(p) for p in [1, 2, 3, 4, 5]]
)
def test_tri_rt_divergence(e):
    """The divergence matches central finite differences."""
    X = np.array([[.2, .3, .1, .6],
                  [.1, .25, .7, .2]])
    eps = 1e-6
    for i in range(3 * e.facet_dofs + e.interior_dofs):
        _, d = e.lbasis(X, i)
        fd = sum((e.lbasis(X + eps * np.eye(2)[:, [c]], i)[0][c]
                  - e.lbasis(X - eps * np.eye(2)[:, [c]], i)[0][c])
                 / (2. * eps) for c in range(2))
        assert_allclose(fd, d, atol=1e-6 * max(1., np.abs(d).max()))


@pytest.mark.parametrize(
    "e,elem",
    [
        (ElementTriRT(1), ElementTriRT1),
        (ElementTriRT(2), ElementTriRT2),
        (ElementTriBDM(1), ElementTriBDM1),
    ]
)
def test_tri_rt_same_space(e, elem):
    """ElementTriRT and ElementTriBDM give the same mixed Poisson solution as
    the existing elements of the same degree."""
    p = e.p
    m = _unsorted_tri()

    @BilinearForm
    def mixed(sig, u, tau, v, w):
        return dot(sig, tau) - div(tau) * u - div(sig) * v

    @LinearForm
    def load(tau, v, w):
        return -np.sin(np.pi * w.x[0]) * v

    sols = []
    for E in [e, elem()]:
        basis = Basis(m, E * ElementDG(ElementTriP(p - 1) if p > 1
                                       else ElementTriP0()),
                      intorder=4)
        x = solve(mixed.assemble(basis), load.assemble(basis))
        sols.append([np.asarray(f) for f in basis.interpolate(x)])
    for f, g in zip(*sols):
        assert_allclose(f, g, atol=1e-12)


@pytest.mark.parametrize(
    "m,e",
    [
        (MeshLine().refined(2), ElementLineHermite),
        (MeshTri().refined(1), ElementTriHermite),
        (MeshTri().refined(1), ElementTriMorley),
        (MeshTri().refined(1), ElementTriP1G),
        (MeshTri().refined(1), ElementTriP2G),
        (MeshTri().refined(1), ElementTriArgyris),
        (MeshTri().refined(1), ElementTri15ParamPlate),
        (MeshQuad().refined(1), ElementQuadBFS),
        (MeshQuad().refined(1), ElementQuad2G),
        (MeshHex(), ElementHexC1),
        (MeshTet(), ElementTetMorley),
        (MeshTet(), ElementTetMWX3),
    ]
)
def test_element_global_derivatives(m, e):
    """The highest order of derivatives can be changed without changing the
    basis; the DOFs use their own derivatives, see min_derivatives."""
    names = ['grad', 'hess', 'grad3']
    basis = Basis(m, e())
    for derivatives in [0, 1, 2, 3]:
        other = Basis(m, e(derivatives=derivatives))
        for f, g in zip(basis.basis, other.basis):
            assert_allclose(np.asarray(g[0]), np.asarray(f[0]), atol=1e-10)
            for k, name in enumerate(names, start=1):
                if k > derivatives:
                    assert getattr(g[0], name) is None
                elif getattr(f[0], name) is not None:
                    assert_allclose(getattr(g[0], name),
                                    getattr(f[0], name),
                                    atol=1e-10)


def test_element_global_min_derivatives():
    """A too low min_derivatives is reported."""

    class ElementTriArgyrisBroken(ElementTriArgyris):
        min_derivatives = 0

    with pytest.raises(ValueError):
        Basis(MeshTri(), ElementTriArgyrisBroken(derivatives=0))


def _permuted_tet(m, seed=0):
    """Permute the vertices of each tetrahedron randomly."""
    rng = np.random.default_rng(seed)
    perms = list(itertools.permutations(range(4)))
    t = np.array([m.t[list(perms[rng.integers(24)]), k]
                  for k in range(m.nelements)]).T
    return MeshTet(m.p, t)


def _permuted_hex(m, proper=True, seed=0):
    """Apply a random symmetry of the cube to the vertices of each
    hexahedron."""
    P = RefHex.p
    syms = []
    for perm in itertools.permutations(range(3)):
        for flips in itertools.product([1., -1.], repeat=3):
            M = np.zeros((3, 3))
            for i, j in enumerate(perm):
                M[i, j] = flips[i]
            if proper and np.linalg.det(M) < 0:
                continue
            Q = M @ (P - .5) + .5
            syms.append([int(np.argmin(np.sum((P - Q[:, [k]]) ** 2, axis=0)))
                         for k in range(8)])
    rng = np.random.default_rng(seed)
    t = np.array([m.t[syms[rng.integers(len(syms))], k]
                  for k in range(m.nelements)]).T
    return MeshHex(m.p, t)


@pytest.mark.parametrize(
    "m,e",
    [
        (MeshTet().refined(1), ElementTetN1()),
        (_permuted_tet(MeshTet().refined(1)), ElementTetN1()),
        (MeshTet().refined(1), ElementTetN2()),
        (_permuted_tet(MeshTet().refined(1)), ElementTetN2()),
        (MeshHex().refined(1), ElementHexN1()),
        (_permuted_hex(MeshHex().refined(1)), ElementHexN1()),
        (_permuted_hex(MeshHex().refined(1), proper=False), ElementHexN1()),
        (MeshHex().refined(1), ElementHexN2()),
        (_permuted_hex(MeshHex().refined(1)), ElementHexN2()),
        (_permuted_hex(MeshHex().refined(1), proper=False), ElementHexN2()),
    ]
)
def test_hcurl_3d_tangential_continuity(m, e):
    """The tangential component is continuous for any order of the element
    vertices."""
    fbasis = [InteriorFacetBasis(m, e, side=i) for i in range(2)]
    x = np.random.default_rng(1).random(fbasis[0].N)
    du = (np.asarray(fbasis[0].interpolate(x))
          - np.asarray(fbasis[1].interpolate(x)))
    n = fbasis[0].normals
    assert_allclose(du - np.einsum('i...,i...', du, n) * n, 0., atol=1e-11)


@pytest.mark.parametrize(
    "m,e",
    [
        (_permuted_tet(MeshTet().refined(1)), ElementTetN1()),
        (_permuted_tet(MeshTet().refined(1)), ElementTetN2()),
        (_permuted_hex(MeshHex().refined(1)), ElementHexN1()),
        (_permuted_hex(MeshHex().refined(1), proper=False), ElementHexN2()),
    ]
)
def test_hcurl_3d_edge_moments(m, e):
    """The edge DOFs are the moments of the tangential component against the
    Legendre polynomials, using the direction of increasing global vertex
    indices."""
    x = np.random.default_rng(0).random(Basis(m, e).N)
    s, ws = np.polynomial.legendre.leggauss(4)
    s, ws = (s + 1.) / 2., ws / 2.
    P = e.refdom.p
    for k, (a, b) in enumerate(e.refdom.edges):
        for forward in [True, False]:
            elements = np.nonzero((m.t[a] < m.t[b]) == forward)[0]
            if len(elements) == 0:
                continue
            # points from the vertex with the lower global index
            lo, hi = (a, b) if forward else (b, a)
            X = P[:, [lo]] + (P[:, hi] - P[:, lo])[:, None] * s
            basis = Basis(m, e, quadrature=(X, ws), elements=elements)
            tangent = m.p[:, m.t[hi, elements]] - m.p[:, m.t[lo, elements]]
            ut = np.einsum('ieq,ie->eq', np.asarray(basis.interpolate(x)),
                           tangent)
            for j in range(e.edge_dofs):
                c = np.zeros(j + 1)
                c[j] = 1.
                moment = np.sum(ut * np.polynomial.legendre.legval(
                    2. * s - 1., c) * ws, axis=1)
                assert_allclose(moment,
                                x[basis.element_dofs[k * e.edge_dofs + j]],
                                atol=1e-11)


@pytest.mark.parametrize(
    "m,e",
    [(m, e)
     for m in (MeshTet().refined(1), _permuted_tet(MeshTet().refined(1)))
     for e in (ElementTetRT2(), ElementTetBDM1())]
)
def test_tet_hdiv_face_moments(m, e):
    """The facet DOFs are the moments of the normal component against the
    barycentric coordinates of the facet vertices, using the vertices and
    the normal in the order of increasing global vertex indices."""
    x = np.random.default_rng(0).random(Basis(m, e).N)
    P = e.refdom.p
    Y, W = get_quadrature(RefTri, 6)
    W = W / np.sum(W)
    lam = np.array([1. - Y[0] - Y[1], Y[0], Y[1]])
    for k, f in enumerate(e.refdom.facets):
        g = m.t[f]
        order = np.argsort(g, axis=0)
        for state in set(map(tuple, order.T)):
            elements = np.nonzero(np.all(order.T == state, axis=1))[0]
            v = [f[i] for i in state]
            X = P[:, [v[0]]] + (P[:, v[1:]] - P[:, [v[0]]]) @ Y
            basis = Basis(m, e, quadrature=(X, W), elements=elements)
            gv = m.t[v][:, elements]
            n = np.cross(m.p[:, gv[1]] - m.p[:, gv[0]],
                         m.p[:, gv[2]] - m.p[:, gv[0]], axis=0)
            un = np.einsum('ieq,ie->eq', np.asarray(basis.interpolate(x)), n)
            for j in range(3):
                assert_allclose(
                    un @ (lam[j] * W),
                    x[basis.element_dofs[k * e.facet_dofs + j]],
                    atol=1e-11)


@pytest.mark.parametrize("e", [ElementTetRT2(), ElementTetBDM1()])
def test_tet_hdiv_divergence(e):
    """The divergence matches central finite differences."""
    X = np.array([[.1, .2, .3, .15],
                  [.2, .1, .25, .3],
                  [.3, .4, .1, .2]])
    eps = 1e-6
    for i in range(len(e.doflocs)):
        _, div = e.lbasis(X, i)
        fd = sum((e.lbasis(X + eps * np.eye(3)[:, [c]], i)[0][c]
                  - e.lbasis(X - eps * np.eye(3)[:, [c]], i)[0][c])
                 / (2. * eps) for c in range(3))
        assert_allclose(fd, div, atol=1e-6 * max(1., np.abs(div).max()))


@pytest.mark.parametrize(
    "e,fun",
    [
        (e, lambda x: np.array([1. + x[1], x[0] * 0. + 2., x[2] - x[0]]))
        for e in (ElementTetRT2(), ElementTetBDM1())
    ]
    + [
        (ElementTetRT2(),
         lambda x: np.array([x[0] * x[1], x[1] * x[1], x[2] * x[1]])),
        (ElementTetRT2(),
         lambda x: np.array([x[0] * (1. - x[2]), x[1] * (1. - x[2]),
                             x[2] * (1. - x[2])])),
    ]
)
def test_tet_hdiv_space(e, fun):
    """The space of ElementTetBDM1 contains the vector valued linear
    polynomials and the space of ElementTetRT2 also the position vector
    times the linear polynomials."""
    basis = Basis(_permuted_tet(MeshTet().refined(1)), e, intorder=6)
    u = basis.interpolate(basis.project(fun))
    assert_allclose(np.asarray(u), fun(basis.global_coordinates()),
                    atol=1e-11)


@pytest.mark.parametrize("e", [ElementTetRT2(), ElementTetBDM1()])
def test_tet_hdiv_doflocs(e):
    """The elements sharing a facet DOF map it to the same location."""
    m = _permuted_tet(MeshTet().refined(1))
    basis = Basis(m, e)
    src = e._dof_sources(m)
    assert src is not None
    local = m.mapping().F(e.doflocs[src].transpose(2, 1, 0))
    for i in range(basis.element_dofs.shape[0]):
        assert_allclose(local[:, :, i],
                        basis.doflocs[:, basis.element_dofs[i]],
                        atol=1e-12)


@pytest.mark.parametrize(
    "e",
    [ElementTetN1(), ElementTetN2(), ElementHexN1(), ElementHexN2()]
)
def test_hcurl_3d_curl(e):
    """The curl matches central finite differences."""
    X = np.array([[.1, .2, .3, .15],
                  [.2, .1, .25, .3],
                  [.3, .4, .1, .2]])
    eps = 1e-6
    for i in range(len(e.doflocs)):
        _, curl = e.lbasis(X, i)
        d = np.array([[(e.lbasis(X + eps * np.eye(3)[:, [c]], i)[0][r]
                        - e.lbasis(X - eps * np.eye(3)[:, [c]], i)[0][r])
                       / (2. * eps) for c in range(3)] for r in range(3)])
        fd = np.array([d[2, 1] - d[1, 2],
                       d[0, 2] - d[2, 0],
                       d[1, 0] - d[0, 1]])
        assert_allclose(fd, curl, atol=1e-6 * max(1., np.abs(curl).max()))


@pytest.mark.parametrize(
    "e,p",
    [
        (ElementTriP3(), 3),
        (ElementTriP4(), 4),
        (ElementVector(ElementTriP3()), 3),
        (ElementTriP3() * ElementTriP4(), 3),
    ]
)
def test_doflocs_reversed_facets(e, p):
    """Nodal interpolation using Basis.doflocs is exact also if the DOFs of
    reversed facets are reordered."""
    basis = Basis(_unsorted_tri(), e)

    def fun(x):
        return x[0] ** p - x[0] * x[1] ** (p - 1) + x[1]

    y = fun(basis.doflocs)
    X = np.asarray(basis.global_coordinates())
    for u in (basis.interpolate(y) if hasattr(e, 'elems')
              else [basis.interpolate(y)]):
        assert_allclose(np.asarray(u), fun(X) * np.ones_like(np.asarray(u)),
                        atol=1e-12)


@pytest.mark.parametrize(
    "e",
    [
        ElementTriP3(),
        ElementTriP4(),
        ElementTriRT2(),
        ElementTriBDM1(),
        ElementTriN2(),
        ElementTriN3(),
        ElementTriHHJ1(),
    ]
)
def test_doflocs_agree_between_elements(e):
    """The elements sharing a DOF map it to the same location."""
    m = _unsorted_tri()
    basis = Basis(m, e)
    src = e._dof_sources(m)
    if src is None:
        local = m.mapping().F(e.doflocs.T)
    else:
        local = m.mapping().F(e.doflocs[src].transpose(2, 1, 0))
    for i in range(basis.element_dofs.shape[0]):
        assert_allclose(local[:, :, i],
                        basis.doflocs[:, basis.element_dofs[i]],
                        atol=1e-12)


@pytest.mark.parametrize("e", [ElementTriP3(), ElementTriP4()])
def test_doflocs_curved_mesh(e):
    """The DOF locations on a quadratic mesh do not depend on the order of
    the element vertices."""
    m = MeshTri2.init_circle(2)
    rot = np.random.default_rng(1).integers(0, 3, m.t.shape[1])
    t = np.array([np.roll(m.t[:, k], r) for k, r in enumerate(rot)]).T
    basis = Basis(m, e)
    rotated = Basis(MeshTri2(m.doflocs, t), e)
    shared = np.concatenate((basis.nodal_dofs.flatten(),
                             basis.facet_dofs.flatten()))
    assert_allclose(rotated.doflocs[:, shared], basis.doflocs[:, shared],
                    atol=1e-12)


@pytest.mark.parametrize("p", [1, 2, 3, 4, 5])
def test_tet_p_basis(p):
    """The basis is hierarchical, the gradients agree with finite
    differences, and the traces on the faces are the basis functions of
    ElementTriP."""
    e = ElementTetP(p)
    N = len(e.doflocs)
    assert N == (p + 1) * (p + 2) * (p + 3) // 6
    X = np.array([[.1, .2, .3], [.2, .3, .1], [.3, .1, .25]])
    eps = 1e-6
    for i in range(N):
        _, grad = e.lbasis(X, i)
        fd = np.array([(e.lbasis(X + eps * np.eye(3)[:, [c]], i)[0]
                        - e.lbasis(X - eps * np.eye(3)[:, [c]], i)[0])
                       / (2. * eps) for c in range(3)])
        assert_allclose(fd, grad, atol=1e-6 * max(1., np.abs(grad).max()))
    if p > 1:
        lower = ElementTetP(p - 1)
        values = [e.lbasis(X, i)[0] for i in range(N)]
        for i in range(len(lower.doflocs)):
            v = lower.lbasis(X, i)[0]
            assert any(np.allclose(v, w, atol=1e-14) for w in values)
    # the face (x, y, 0) with the vertices (0, 1, 2) of the tetrahedron
    tri = ElementTriP(p)
    Y = np.array([[.1, .5, .2], [.3, .2, .6]])
    Z = np.vstack((Y, 0. * Y[0]))
    for i in range(3 + 3 * tri.facet_dofs + tri.interior_dofs):
        if i < 3:
            j = i
        elif i < 3 + 3 * tri.facet_dofs:
            facet, k = divmod(i - 3, tri.facet_dofs)
            edge = [list(ed) for ed in e.refdom.edges].index(
                list(tri.refdom.facets[facet]))
            j = 4 + edge * e.edge_dofs + k
        else:
            j = 4 + 6 * e.edge_dofs + i - 3 - 3 * tri.facet_dofs
        assert_allclose(e.lbasis(Z, j)[0], tri.lbasis(Y, i)[0], atol=1e-14)


def test_nedelec_conditioning():
    """The DOF matrices of the Nedelec elements are well-conditioned."""
    for elem in [ElementTetN2(), ElementHexN2()]:
        assert np.linalg.cond(np.linalg.inv(elem._coeffs.T)) < 1e2


@pytest.mark.parametrize(
    "m",
    [
        MeshTet().refined(1),
        _permuted_tet(MeshTet().refined(1)),
    ]
)
@pytest.mark.parametrize("p", [2, 3, 4, 5])
def test_tet_p_continuity(m, p):
    e = ElementTetP(p)
    fbasis = [InteriorFacetBasis(m, e, side=i) for i in range(2)]
    x = np.random.default_rng(1).random(fbasis[0].N)
    assert_allclose(np.asarray(fbasis[0].interpolate(x)),
                    np.asarray(fbasis[1].interpolate(x)), atol=1e-11)


@pytest.mark.parametrize(
    "p,u,f",
    [
        (3,
         lambda x: x[0] ** 3 - 2 * x[0] * x[1] * x[2] + x[2] ** 2 * x[1],
         lambda x: -(6 * x[0] + 2 * x[1])),
        (4,
         lambda x: x[0] ** 4 + x[1] ** 2 * x[2] ** 2 - x[0] * x[1] ** 3,
         lambda x: -(12 * x[0] ** 2 + 2 * x[2] ** 2 + 2 * x[1] ** 2
                     - 6 * x[0] * x[1])),
        (5,
         lambda x: x[0] ** 5 - x[1] ** 3 * x[2] ** 2 + x[0] * x[1] * x[2],
         lambda x: -(20 * x[0] ** 3 - 6 * x[1] * x[2] ** 2
                     - 2 * x[1] ** 3)),
    ]
)
def test_tet_p_exact(p, u, f):
    """A solution in the finite element space is reproduced exactly, for any
    order of the element vertices."""
    for m in [MeshTet().refined(1), _permuted_tet(MeshTet().refined(1))]:
        basis = Basis(m, ElementTetP(p))

        @LinearForm
        def load(v, w):
            return f(w.x) * v

        D = basis.get_dofs()
        x = basis.project(u)
        y = solve(*condense(laplace.assemble(basis), load.assemble(basis),
                            x=x, D=D))
        assert_allclose(np.asarray(basis.interpolate(y)),
                        u(np.asarray(basis.global_coordinates())),
                        atol=1e-11)


def _inverted_tri():
    """A triangle mesh where the vertices of the elements are permuted, so
    that some of the elements are inverted."""
    m = MeshTri().refined(2)
    rng = np.random.default_rng(2)
    t = np.array([m.t[rng.permutation(3), k]
                  for k in range(m.nelements)]).T
    return MeshTri(m.p, t, sort_t=False)


def _inverted_quad():
    """A quadrilateral mesh where the cycles of the element vertices are
    rotated and reversed in some elements."""
    m = _rotated_quad()
    return MeshQuad(m.p, np.array([c[::-1] if k % 3 == 0 else c
                                   for k, c in enumerate(m.t.T)]).T)


def _conformity_jump(m, e):
    """The largest jump of the conserved component across the interior
    facets of a random finite element function."""
    x = np.random.default_rng(0).random(Basis(m, e).N)
    fbasis = [InteriorFacetBasis(m, e, side=i) for i in range(2)]
    u = [np.asarray(fb.interpolate(x)) for fb in fbasis]
    n = fbasis[0].normals
    ju = u[0] - u[1]
    if ju.ndim == n.ndim + 1:
        # matrix valued, the normal-normal component
        jump = np.einsum('i...,ij...,j...', n, ju, n)
    elif isinstance(e, (ElementTriN1, ElementTriN2, ElementTriN3,
                        ElementQuadN1)):
        jump = np.einsum('i...,i...', ju, np.array([-n[1], n[0]]))
    elif isinstance(e, (ElementTetN1, ElementTetN2, ElementHexN1,
                        ElementHexN2)):
        jump = np.cross(n, ju, axis=0)
    else:
        jump = np.einsum('i...,i...', ju, n)
    return np.abs(jump).max() / np.abs(np.asarray(u[0])).max()


_TRI_CONFORMING = [
    ElementTriRT1(),
    ElementTriRT2(),
    ElementTriBDM1(),
    ElementTriN1(),
    ElementTriN2(),
    ElementTriN3(),
    ElementTriHHJ0(),
    ElementTriHHJ1(),
    ElementTriRT(3),
    ElementTriRT(5),
    ElementTriBDM(2),
    ElementTriBDM(4),
]


@pytest.mark.parametrize(
    "m,e",
    [(m, e)
     for m in (MeshTri().refined(2), _unsorted_tri(), _inverted_tri())
     for e in _TRI_CONFORMING]
    + [
        (_rotated_quad(), ElementQuadRT1()),
        (_rotated_quad(), ElementQuadN1()),
        (_inverted_quad(), ElementQuadRT1()),
        (_inverted_quad(), ElementQuadN1()),
        (_permuted_tet(MeshTet().refined(1)), ElementTetRT1()),
        (_permuted_tet(MeshTet().refined(1)), ElementTetN1()),
        (_permuted_tet(MeshTet().refined(1)), ElementTetN2()),
        (MeshTet().refined(1), ElementTetRT2()),
        (_permuted_tet(MeshTet().refined(1)), ElementTetRT2()),
        (MeshTet().refined(1), ElementTetBDM1()),
        (_permuted_tet(MeshTet().refined(1)), ElementTetBDM1()),
        (_permuted_hex(MeshHex().refined(1)), ElementHexRT1()),
        (_permuted_hex(MeshHex().refined(1), proper=False), ElementHexRT1()),
        (_permuted_hex(MeshHex().refined(1), proper=False), ElementHexN1()),
        (_permuted_hex(MeshHex().refined(1), proper=False), ElementHexN2()),
    ]
)
def test_conformity_with_permuted_vertices(m, e):
    """The normal, tangential or normal-normal component is continuous, also
    if the element vertices are not sorted or are permuted so that some of
    the elements are inverted."""
    assert _conformity_jump(m, e) < 1e-10


@pytest.mark.parametrize(
    "e,ref,mass,stiffness",
    [
        (ElementTriP(9), RefTri, 5e4, 2e3),
        (ElementTetP(6), RefTet, 1e5, 1e4),
    ]
)
def test_hierarchical_conditioning(e, ref, mass, stiffness):
    """The condition numbers of the diagonally scaled mass and stiffness
    matrices of the reference element grow slowly with the degree."""
    X, W = get_quadrature(ref, 2 * e.maxdeg)
    N = len(e.doflocs)
    V = np.array([e.lbasis(X, i)[0] for i in range(N)])
    G = np.array([e.lbasis(X, i)[1] for i in range(N)])
    for A, bound, nullity in [((V * W) @ V.T, mass, 0),
                              (np.einsum('aiq,biq,q->ab', G, G, W),
                               stiffness, 1)]:
        d = 1. / np.sqrt(np.diag(A))
        lam = np.sort(np.linalg.eigvalsh(d[:, None] * A * d))[nullity:]
        assert lam[-1] / lam[0] < bound


def test_pickle_composite():
    import pickle
    m = MeshTri().refined(1)
    e = ElementTriP2() * ElementTriP1()
    basis = Basis(m, e)  # calls gbasis
    basis2 = pickle.loads(pickle.dumps(basis))
    e2 = pickle.loads(pickle.dumps(e))
    M = BilinearForm(lambda u, p, v, q, w: u * v + p * v + u * q)
    for b in (basis2, Basis(m, e2), Basis(m, e)):
        assert_allclose(M.assemble(b).toarray(), M.assemble(basis).toarray())
