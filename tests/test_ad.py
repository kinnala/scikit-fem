import pytest
import numpy as np
from numpy.testing import (assert_array_almost_equal,
                           assert_almost_equal,
                           assert_allclose)

from skfem import (Basis, MeshTri, MeshQuad, MeshTet, ElementTriP1, ElementTriP2,
                   ElementTetP1, ElementTetP2, ElementVector, solve,
                   condense)
from skfem.ad import NonlinearForm
from skfem.helpers import (grad, dot, ddot, mul, div, sym_grad,
                                    transpose, eye, trace, det, inv,
                                    cross, prod, identity, inner, stack)


def test_linear_poisson():

    m = MeshTri().refined(4)
    basis = Basis(m, ElementTriP1())
    x = basis.zeros()
    xe = basis.project(lambda x: (1 / (2. * np.pi ** 2)
                                  * (np.sin(np.pi * x[0])
                                     * np.sin(np.pi * x[1]))))

    @NonlinearForm
    def poisson(u, v, w):
        f = np.sin(np.pi * w.x[0]) * np.sin(np.pi * w.x[1])
        return dot(grad(u), grad(v)) - f * v

    for itr in range(10):
        xp = x.copy()
        x += solve(*condense(*poisson.assemble(basis, x=x),
                             D=basis.get_dofs()))
        if np.linalg.norm(x - xp) < 1e-8:
            break

    assert_array_almost_equal(x, xe, decimal=3)


def test_obstacle_problem():

    m = MeshTri().refined(3)
    basis = Basis(m, ElementTriP1())
    x = basis.zeros()

    @NonlinearForm
    def poisson(u, v, w):
        f = np.sin(np.pi * w.x[0]) * np.sin(np.pi * w.x[1])
        return (dot(grad(u), grad(v))
                + 1e5 * np.maximum(u - 0.01, 0) * v
                - f * v)

    for itr in range(10):
        xp = x.copy()
        x += solve(*condense(*poisson.assemble(basis, x=x),
                             D=basis.get_dofs()))
        if np.linalg.norm(x - xp) < 1e-8:
            break

    assert np.sum(x[x > 0.01] - 0.01) < 3e-4


def test_navier_stokes():

    m = MeshTri.init_sqsymmetric().refined(2).with_defaults()
    basis = Basis(m, ElementVector(ElementTriP2()) * ElementTriP1())
    x = basis.zeros()

    @NonlinearForm
    def navierstokes(u, p, v, q, w):
        return (ddot(sym_grad(u), sym_grad(v))
                + dot(mul(grad(u), u), v)
                - div(u) * q - div(v) * p - 1e-3 * p * q)

    x[basis.get_dofs('top').all('u^1^1')] = 100.

    for itr in range(50):
        xp = x.copy()
        x += solve(*condense(*navierstokes.assemble(basis, x=x),
                             D=basis.get_dofs().all(['u^1^1', 'u^2^1'])))
        if np.linalg.norm(x - xp) < 1e-8:
            break

    (u, ubasis), (p, pbasis) = basis.split(x)

    assert_almost_equal(np.max(p), 5212.45466, decimal=5)


def test_nonlin_elast():

    m = (MeshQuad
         .init_tensor(np.linspace(0, 5, 20),
                      np.linspace(0, 0.5, 5))
         .to_meshtri(style='x')
         .with_defaults())
    e = ElementVector(ElementTriP1())
    basis = Basis(m, e)
    x = basis.zeros()

    @NonlinearForm
    def elast(u, v, w):
        epsu = .5 * (grad(u) + transpose(grad(u))
                     + mul(transpose(grad(u)), grad(u)))
        epsv = .5 * (grad(v) + transpose(grad(v)))
        sigu = 2 * 10 * epsu + 1. * eye(trace(epsu), 2)
        return ddot(sigu, epsv) - w.t * 2e-2 * v[1]

    for itr in range(50):
        xp = x.copy()
        x += solve(*condense(*elast.assemble(basis,
                                             x=x,
                                             t=np.minimum((itr + 1) / 5, 1)),
                             D=basis.get_dofs({'left'}).all()))
        if np.linalg.norm(x - xp) < 1e-8:
            break

    assert_almost_equal(np.max(x), 2.83411524813795)


def _scalar_form(u, v, w):
    U = u * 1.
    return (np.exp(U) * dot((1. + U ** 2) * grad(u), grad(v))
            + np.sin(U) / (2. + U) * v
            + np.sqrt(1. + U * U) * np.cos(w.x[0]) * v
            + np.arctan(U) ** 3 * v
            + 2. ** U * np.log1p(U ** 2) * v)


def _vector_form(u, v, w):
    F = grad(u) + identity(grad(u))
    C = mul(transpose(F), F)
    S = (inv(C) * det(F) ** 2
         + np.tanh(trace(C)) * eye(np.ones_like(u[0]), 3)
         + prod(u, u) / (1. + inner(u, u)))
    return (ddot(mul(F, S), grad(v))
            + dot(cross(u, grad(u)[0]), v)
            + np.maximum(u[2], 0.) ** 2 * v[2])


def _vector_energy(u, w):
    F = grad(u) + identity(grad(u))
    J = det(F)
    return (.5 * (trace(mul(transpose(F), F)) - 3.)
            - np.log(J) + .5 * np.log(J) ** 2
            + 1e-2 * dot(u, u) ** 1.5 + np.abs(u[0] - 1.) * u[1])


def _fd_check(form, basis, x, hessian=False):
    form = NonlinearForm(hessian=hessian)(form)
    jac, rhs = form.assemble(basis, x=x)
    dx = np.random.RandomState(1).rand(basis.N)
    eps = 1e-6
    _, rhsp = form.assemble(basis, x=x + eps * dx)
    _, rhsm = form.assemble(basis, x=x - eps * dx)
    # rhs is the negative residual
    assert_allclose(jac @ dx, -(rhsp - rhsm) / (2 * eps),
                    rtol=1e-6, atol=1e-6 * np.abs(jac @ dx).max())
    return jac, rhs


@pytest.mark.parametrize(
    "form,basis,hessian",
    [
        (_scalar_form, Basis(MeshTri().refined(2), ElementTriP2()), False),
        (_vector_form,
         Basis(MeshTet().refined(1), ElementVector(ElementTetP1())),
         False),
        (_vector_energy,
         Basis(MeshTet().refined(1), ElementVector(ElementTetP1())),
         True),
    ]
)
def test_finite_difference(form, basis, hessian):
    x = .05 * np.random.RandomState(0).rand(basis.N) - .02
    jac, _ = _fd_check(form, basis, x, hessian=hessian)
    if hessian:
        # second variation of an energy is symmetric
        assert_allclose(jac.toarray(), jac.T.toarray(), atol=1e-12)


def test_mixed_finite_difference():
    basis = Basis(MeshTri().refined(2),
                  ElementVector(ElementTriP2()) * ElementTriP1())

    def form(u, p, v, q, w):
        return (ddot(sym_grad(u), sym_grad(v))
                + dot(mul(grad(u), u), v)
                + np.exp(p) * dot(u, grad(q))
                - div(u) * q - div(v) * p ** 3)

    x = .1 * np.random.RandomState(0).rand(basis.N)
    _fd_check(form, basis, x)


def _sparse_dual(shape, K, offset, nq=(2, 3), hessian=True, seed=0):
    """A field with sparse seed derivatives, and the same with dense."""
    from skfem.ad.dual import Dual
    from skfem.element.block_array import BlockArray
    rng = np.random.RandomState(seed)
    val = rng.rand(*(shape + nq))
    ga = BlockArray((K,) + shape + (1, 1),
                    1 + len(shape),
                    {(offset + j,) + ix: np.ones((1, 1))
                     for j, ix in enumerate(np.ndindex(*shape))})
    sparse = Dual(val, ga=ga, gb=ga if hessian else None)
    dense = Dual(val,
                 ga=np.asarray(ga),
                 gb=np.asarray(ga) if hessian else None)
    return sparse, dense


@pytest.mark.parametrize("expr", [
    lambda u, G: ddot(G, G) * dot(u, u),
    lambda u, G: trace(mul(transpose(G), G)) ** 2,
    lambda u, G: det(G + identity(G)),
    lambda u, G: np.sum(inv(G + 3. * identity(G)), axis=(0, 1)),
    lambda u, G: np.sum(G * G, axis=0)[1] * u[2],
    lambda u, G: dot(cross(u, G[:, 0]), u),
    lambda u, G: dot(mul(G, u), u) / (1. + dot(u, u)),
    lambda u, G: ddot(sym_grad_like(G), prod(u, u)),
    lambda u, G: np.sum(stack([u[0] * G[1, 1], u[2], 2. * u[1]], axis=0)
                        * u, axis=0),
    lambda u, G: np.where(u[0] > .5, u[0] ** 3, np.exp(u[1])) * G[0, 2],
    lambda u, G: np.maximum(trace(G), 1.) * np.sqrt(1. + dot(u, u)),
    lambda u, G: np.trace(G, axis1=0, axis2=1) * u[0],
    lambda u, G: ddot(G.T.T, eye(u[0], 3)) * u[1],  # full transpose
    lambda u, G: np.sum(G[0:2, 1] * u[:2], axis=0),  # slicing
    lambda u, G: np.einsum('i...,i...', u, u) * np.einsum('ii...', G),
])
def test_sparse_dual_matches_dense(expr):
    """Sparse seed derivatives give the same result as dense ones."""
    from skfem.element.block_array import BlockArray
    K = 12
    u, ud = _sparse_dual((3,), K, 0, seed=0)
    G, Gd = _sparse_dual((3, 3), K, 3, seed=1)
    out, ref = expr(u, G), expr(ud, Gd)
    assert_allclose(out.val, ref.val)
    for attr in ('ga', 'gb', 'hab'):
        d, r = getattr(out, attr), getattr(ref, attr)
        assert (d is None) == (r is None)
        if d is not None:
            assert_allclose(np.broadcast_to(np.asarray(d), r.shape), r,
                            atol=1e-13)
    assert isinstance(out.hab, (BlockArray, np.ndarray))


def sym_grad_like(G):
    return .5 * (G + transpose(G))


def test_sparse_dual_stays_sparse():
    from skfem.element.block_array import BlockArray
    K = 12
    u, _ = _sparse_dual((3,), K, 0)
    G, _ = _sparse_dual((3, 3), K, 3)
    F = G + identity(G)
    E = .5 * (mul(transpose(F), F) - identity(G))
    W = ddot(E, E) + trace(E) ** 2 + dot(u, u)
    assert isinstance(E.hab, BlockArray)
    assert isinstance(W.hab, BlockArray)
    assert W._sym_hab
    # internally only the upper triangle is stored, while .hab is full
    assert len(W._hab.blocks) == 9 * 10 // 2 + 3
    assert len(W.hab.blocks) == 9 * 9 + 3
    # column slicing stays sparse
    assert isinstance(G[:, 0].ga, BlockArray)
    assert isinstance(E[:, 0]._hab, BlockArray)


def test_where_nan_safe():
    basis = Basis(MeshTri().refined(2), ElementTriP1())

    def form(u, w):
        with np.errstate(divide='ignore', invalid='ignore'):
            return np.where(u > 0., np.sqrt(u) * u ** 2, 0.)

    x = np.random.RandomState(0).rand(basis.N) - .5
    x[0] = 0.
    jac, rhs = NonlinearForm(hessian=True)(form).assemble(basis, x=x)
    assert np.isfinite(jac.data).all()
    assert np.isfinite(rhs).all()
    _fd_check(form, basis, x, hessian=True)


def test_sum_kwargs_and_equality():
    u, ud = _sparse_dual((3,), 3, 0, seed=0)
    s = np.sum(u * u, axis=0, keepdims=True)
    sd = np.sum(ud * ud, axis=0, keepdims=True)
    assert s.shape == (1, 2, 3)
    assert_allclose(s.val, sd.val)
    assert_allclose(np.asarray(s.ga), sd.ga, atol=1e-13)
    assert_allclose(np.asarray(s.hab), sd.hab, atol=1e-13)

    s0 = np.sum(u, axis=())
    assert s0.shape == u.shape
    assert_allclose(s0.val, u.val)

    assert np.array_equal(u == u.val, np.ones_like(u.val, dtype=bool))
    assert np.array_equal(u != u.val, np.zeros_like(u.val, dtype=bool))


def test_vector_p2_finite_difference():
    basis = Basis(MeshTet(), ElementVector(ElementTetP2()))

    def form(u, v, w):
        G = grad(u)
        return (ddot(G + G.T.T, grad(v)) * (1. + np.sum(G * G, axis=(0, 1)))
                + dot(stack([u[1] * u[2], u[0], np.exp(u[2])]), v)
                + np.where(u[0] > .03, u[0], 0.) * np.einsum('ii...', G)
                * v[1])

    x = .05 * np.random.RandomState(0).rand(basis.N)
    _fd_check(form, basis, x)


@pytest.mark.parametrize("hessian", [False, True])
def test_cache_sparsity(hessian):
    basis = Basis(MeshTet().refined(1), ElementVector(ElementTetP1()))
    fn = _vector_energy if hessian else _vector_form
    f_ref = NonlinearForm(hessian=hessian)(fn)
    f_cached = NonlinearForm(hessian=hessian, cache_sparsity=True)(fn)

    rng = np.random.RandomState(0)
    for _ in range(3):
        x = .05 * rng.rand(basis.N) - .02
        J_ref, r_ref = f_ref.assemble(basis, x=x)
        J_c, r_c = f_cached.assemble(basis, x=x)
        assert np.array_equal(J_c.indptr, J_ref.indptr)
        assert np.array_equal(J_c.indices, J_ref.indices)
        assert_allclose(J_c.data, J_ref.data, atol=1e-13)
        assert_allclose(r_c, r_ref, atol=1e-13)

    # empty FacetBasis edge case
    from skfem import FacetBasis
    m = MeshTri()
    fb = FacetBasis(m, ElementTriP1(), facets=np.array([], dtype=np.int32))
    @NonlinearForm(hessian=True, cache_sparsity=True)
    def empty_form(u, w):
        return u * u
    J_e, r_e = empty_form.assemble(fb)
    assert J_e.shape == (fb.N, fb.N)
    assert J_e.nnz == 0
    assert_allclose(r_e, 0.)


def test_det_inv_1x1():
    A = np.random.default_rng(0).random((1, 1, 3, 2)) + 1.
    assert_allclose(det(A), A[0, 0])
    assert_allclose(inv(A), 1. / A)


@pytest.mark.parametrize("stress", [
    lambda G: identity(G) + G,
    lambda G: identity(G) - G,
    lambda G: identity(G) / (2. + G ** 2),
    lambda G: identity(G) * G,
    lambda G: np.maximum(identity(G), G),
    lambda G: ddot(identity(G), G) * G,
    lambda G: mul(identity(G), G),
    lambda G: np.where(identity(G) < G, G, 2. * G),
    lambda G: np.stack([identity(G)[0], G[1]]),
])
def test_block_array_on_the_left(stress):
    basis = Basis(MeshTri().refined(1), ElementVector(ElementTriP2()))
    x = np.random.RandomState(0).rand(basis.N)
    _fd_check(lambda u, v, w: ddot(stress(grad(u)), grad(v)), basis, x)


def test_transpose_negative_axes():
    basis = Basis(MeshTri().refined(1), ElementVector(ElementTriP2()))
    x = np.random.RandomState(0).rand(basis.N)

    def form(axes):
        return NonlinearForm(lambda u, v, w: ddot(
            np.transpose(grad(u) * grad(u), axes), grad(v)))

    J, r = form((1, 0, -2, -1)).assemble(basis, x=x)
    J_ref, r_ref = form((1, 0, 2, 3)).assemble(basis, x=x)
    assert_allclose(J.toarray(), J_ref.toarray())
    assert_allclose(r, r_ref)


@pytest.mark.parametrize("subscripts,coeff", [
    ('...,...->...', np.ones((2, 1, 1))),
    ('...,...->...', np.array(1.)),
    ('i...,i...->i...', np.ones((2, 1, 1))),
])
def test_hessian_einsum_ellipsis(subscripts, coeff):
    # the component axis is inside the ellipsis: evaluated densely
    basis = Basis(MeshTri().refined(1), ElementVector(ElementTriP1()))
    x = np.random.RandomState(0).rand(basis.N)

    def energy(u, w):
        s = np.einsum(subscripts, coeff, u * u * grad(u)[:, 0])
        return s[0] + s[1]

    def energy_ref(u, w):
        s = u * u * grad(u)[:, 0]
        return s[0] + s[1]

    J, _ = _fd_check(energy, basis, x, hessian=True)
    J_ref, _ = NonlinearForm(hessian=True)(energy_ref).assemble(basis, x=x)
    assert_allclose(J.toarray(), J.T.toarray(), atol=1e-14)
    assert_allclose(J.toarray(), J_ref.toarray(), atol=1e-14)


def test_cache_sparsity_is_not_modified():
    basis = Basis(MeshTri().refined(2), ElementTriP1())

    @NonlinearForm(cache_sparsity=True)
    def form(u, v, w):
        return u ** 2 * v * (w.x[0] > .5)

    x = np.ones(basis.N)
    J_ref = form.assemble(basis, x=x)[0].toarray()
    J = form.assemble(basis, x=x)[0]
    J.eliminate_zeros()
    assert J.nnz < form.assemble(basis, x=x)[0].nnz
    assert_allclose(form.assemble(basis, x=x)[0].toarray(), J_ref)
