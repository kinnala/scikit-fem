import os
import shutil
import warnings

import numpy as np
import pytest
import scipy.sparse as sp

from skfem import (Basis, BilinearForm, ElementHex2, ElementTetP1,
                   ElementTriP1, ElementTriP2, ElementVector, MeshHex,
                   MeshTet, MeshTri, condense, solve)
from skfem.models.elasticity import lame_parameters, linear_elasticity
from skfem.models.poisson import laplace, unit_load

pytestmark = pytest.mark.skipif(shutil.which('cc') is None,
                                reason="No C compiler")

with warnings.catch_warnings():
    warnings.simplefilter("ignore")
    import skfem.experimental.csolvers as csolvers
    from skfem.experimental.csolvers import Cholesky, solver_cholesky


ORDERINGS = ['auto', 'nd', 'amd', 'natural']


def poisson(mesh, elem):
    basis = Basis(mesh, elem)
    return condense(laplace.assemble(basis), D=basis.get_dofs(),
                    expand=False).tocsr()


def elasticity():
    basis = Basis(MeshTet().refined(3), ElementVector(ElementTetP1()))
    form = BilinearForm(linear_elasticity(*lame_parameters(1., .3)))
    return condense(form.assemble(basis),
                    D=basis.get_dofs(lambda x: x[0] == 0),
                    expand=False).tocsr()


def random_spd(n, degree, seed):
    """Random pattern, often with several connected components."""
    rng = np.random.default_rng(seed)
    i, j = rng.integers(0, n, (2, int(n * degree)))
    G = sp.coo_matrix((rng.standard_normal(len(i)), (i, j)), shape=(n, n))
    G = (G + G.T).tocsr()
    return (G + sp.diags(np.asarray(abs(G).sum(axis=0)).ravel() + 1.)).tocsr()


def check(A, x, b):
    r = A @ x - b
    assert np.abs(r).max() <= 1e-11 * (abs(A).max() * np.abs(x).max()
                                       + np.abs(b).max())


@pytest.mark.parametrize("ordering", ORDERINGS)
@pytest.mark.parametrize("nthreads", [1, 4])
@pytest.mark.parametrize("make", [
    lambda: poisson(MeshTri().refined(5), ElementTriP2()),
    lambda: poisson(MeshTet().refined(4), ElementTetP1()),
    lambda: poisson(MeshHex().refined(3), ElementHex2()),
    elasticity,
])
def test_cholesky_fem(make, nthreads, ordering):
    A = make()
    rng = np.random.default_rng(0)
    chol = Cholesky(A, nthreads=nthreads, ordering=ordering)
    assert np.array_equal(np.sort(chol.perm), np.arange(A.shape[0]))
    for shape in [(A.shape[0],), (A.shape[0], 1), (A.shape[0], 5)]:
        b = rng.standard_normal(shape)
        x = chol.solve(b)
        assert x.shape == shape
        check(A, x, b)


@pytest.mark.parametrize("ordering", ORDERINGS)
@pytest.mark.parametrize("n", [1, 2, 3, 10, 100, 1000])
@pytest.mark.parametrize("degree", [0, .5, 1.5, 4])
def test_cholesky_random(n, degree, ordering):
    for seed in range(5):
        A = random_spd(n, degree, seed)
        b = np.arange(n) + 1.
        check(A, Cholesky(A, nthreads=2, ordering=ordering).solve(b), b)


@pytest.mark.parametrize("n", [5, 47, 191, 192, 193, 400, 777])
@pytest.mark.parametrize("level", [0, 1, 2])
def test_cholesky_dense(n, level, monkeypatch):
    # one front; the sizes are around those of the blocks
    monkeypatch.setattr(csolvers, '_LEVEL', level)
    G = np.random.default_rng(n).standard_normal((n, n))
    A = sp.csr_matrix(G @ G.T + n * np.eye(n))
    b = np.ones(n)
    check(A, Cholesky(A, nthreads=2).solve(b), b)


@pytest.mark.parametrize("ordering", ['nd', 'amd'])
def test_cholesky_dense_row(ordering):
    n = 2000
    A = sp.lil_matrix(sp.diags([-np.ones(n - 1), 4. * np.ones(n),
                                -np.ones(n - 1)], [-1, 0, 1]))
    A[7] = A[7].toarray() + 1.
    A[:, 7] = A[7].T
    A[7, 7] = 2. * n
    A = A.tocsr()
    b = np.ones(n)
    chol = Cholesky(A, ordering=ordering)
    assert chol.nnz < 20 * n
    check(A, chol.solve(b), b)


def test_cholesky_deterministic():
    A = poisson(MeshTet.init_tensor(*(np.linspace(0, 1, 22),) * 3),
                ElementTetP1())
    chols = [Cholesky(A, nthreads=t, ordering='nd') for t in (1, 2, 3, 8)]
    for chol in chols[1:]:
        assert np.array_equal(chols[0].perm, chol.perm)
        assert np.array_equal(chols[0]._panels, chol._panels)


def test_cholesky_ordering_quality():
    # catches regressions which would only show up as a slow solver
    A = poisson(MeshTri().refined(7), ElementTriP1())
    assert Cholesky(A, ordering='amd').nnz < 46 * A.shape[0]
    assert Cholesky(A, ordering='nd').nnz < 49 * A.shape[0]
    A = poisson(MeshTet.init_tensor(*(np.linspace(0, 1, 22),) * 3),
                ElementTetP1())
    amd = Cholesky(A, ordering='amd')
    nd = Cholesky(A, ordering='nd')
    assert nd.flops < .8 * amd.flops


def test_cholesky_given_ordering():
    A = poisson(MeshTri().refined(4), ElementTriP1())
    b = np.ones(A.shape[0])
    p = np.random.default_rng(0).permutation(A.shape[0])
    check(A, Cholesky(A, ordering=p).solve(b), b)
    with pytest.raises(ValueError):
        Cholesky(A, ordering=p[:-1])
    with pytest.raises(ValueError):
        Cholesky(A, ordering=np.zeros_like(p))
    with pytest.raises(ValueError):
        Cholesky(A, ordering='metis')


def test_cholesky_reuse():
    A = poisson(MeshTri().refined(4), ElementTriP2())
    b = np.ones(A.shape[0])
    chol = Cholesky(A)
    symbolic = chol._symbolic
    B = A.copy()
    B.data *= 3.
    check(B, chol.factor(B).solve(b), b)
    assert chol._symbolic is symbolic
    # different pattern and size
    A = poisson(MeshTri().refined(3), ElementTriP2())
    b = np.ones(A.shape[0])
    check(A, chol.factor(A).solve(b), b)


@pytest.mark.parametrize("nthreads", [1, 4])
def test_cholesky_indefinite(nthreads):
    A = poisson(MeshTet().refined(4), ElementTetP1())
    chol = Cholesky(A, nthreads=nthreads)
    B = A - 30. * abs(A).max() * sp.eye(A.shape[0], format='csr')
    with pytest.raises(np.linalg.LinAlgError):
        chol.factor(B)
    with pytest.raises(RuntimeError):
        chol.solve(np.ones(A.shape[0]))
    b = np.ones(A.shape[0])
    check(A, chol.factor(A).solve(b), b)
    # zero and missing diagonal, only the last pivot is bad
    for B in [sp.csr_matrix((3, 3)),
              sp.csr_matrix([[1., 1.], [1., 1.]]),
              sp.diags([1., 1., -1.]).tocsr()]:
        with pytest.raises(np.linalg.LinAlgError):
            Cholesky(B)


def test_cholesky_unsymmetric():
    # one of the triangles is missing or different
    for B in [[[2., 0.], [1., 2.]], [[2., 1.], [0., 2.]],
              [[2., 1.], [.5, 2.]]]:
        with pytest.raises(ValueError, match="symmetric"):
            Cholesky(sp.csr_matrix(B))
    # negligible entry without a counterpart
    A = poisson(MeshTri().refined(3), ElementTriP1()).tolil()
    A[3, 40] = 1e-17
    A = A.tocsr()
    b = np.ones(A.shape[0])
    check(A, Cholesky(A).solve(b), b)


def test_cholesky_input():
    A = poisson(MeshTri().refined(3), ElementTriP1())
    n = A.shape[0]
    b = np.arange(n) + 1.
    x = Cholesky(A).solve(b)
    for B in [A.tocsc(), A.tocoo(), A.astype(np.float32).astype(float)]:
        np.testing.assert_allclose(Cholesky(B).solve(b), x)
    # duplicates are summed and the input is not modified
    B = sp.csr_matrix((np.repeat(A.data, 2) / 2, np.repeat(A.indices, 2),
                       2 * A.indptr), shape=A.shape)
    np.testing.assert_allclose(Cholesky(B).solve(b), x)
    assert B.nnz == 2 * A.nnz
    chol = Cholesky(A)
    np.testing.assert_allclose(chol.solve(b + 2j * b), x + 2j * x)
    np.testing.assert_allclose(chol.solve(np.arange(n) + 1), x)
    np.testing.assert_allclose(chol.solve(np.asfortranarray(
        np.array([b, 2. * b]).T)), np.array([x, 2. * x]).T)
    assert Cholesky(sp.csr_matrix((0, 0))).solve(np.zeros(0)).shape == (0,)
    with pytest.raises(ValueError):
        chol.solve(b[:-1])
    with pytest.raises(ValueError):
        Cholesky(A[:-1])
    with pytest.raises(ValueError):
        Cholesky(A.toarray())
    with pytest.raises(ValueError):
        Cholesky(1j * A)
    with pytest.raises(ValueError):
        Cholesky(np.nan * A)


def test_solver_cholesky():
    solver = solver_cholesky(nthreads=2)
    for refs in [3, 4]:
        basis = Basis(MeshTri().refined(refs), ElementTriP2())
        A, b = laplace.assemble(basis), unit_load.assemble(basis)
        D = basis.get_dofs()
        for scale in [1., 2.]:
            np.testing.assert_allclose(
                solve(*condense(scale * A, b, D=D), solver=solver),
                solve(*condense(scale * A, b, D=D)),
                atol=1e-12,
            )


def test_solver_cholesky_nthreads(monkeypatch):
    used = []
    threads = Cholesky._threads
    monkeypatch.setattr(Cholesky, '_threads',
                        lambda self: used.append(threads(self)) or used[-1])
    A = poisson(MeshTri().refined(3), ElementTriP1())
    b = np.ones(A.shape[0])
    solver = solver_cholesky(nthreads=3)
    for kwargs, expected in [({}, 3), ({'nthreads': 2}, 2), ({}, 3),
                             ({'nthreads': 0}, os.cpu_count())]:
        used.clear()
        check(A, solve(A, b, solver=solver, **kwargs), b)
        assert set(used) == {expected}
    with pytest.raises(TypeError):
        solve(A, b, solver=solver, unknown=1)


@pytest.fixture
def nfactor(monkeypatch):
    """Matrices factored so far."""
    factored = []
    factor = Cholesky.factor
    monkeypatch.setattr(Cholesky, 'factor',
                        lambda self, A: factored.append(A) or factor(self, A))
    return lambda: len(factored)


def test_solver_cholesky_cache_factor(nfactor):
    basis = Basis(MeshTri().refined(4), ElementTriP2())
    A, b = laplace.assemble(basis), unit_load.assemble(basis)
    D = basis.get_dofs()
    solver = solver_cholesky(cache_factor=True)
    # condense creates a new matrix every time
    for scale in [1., 2., 3.]:
        np.testing.assert_allclose(
            solve(*condense(A, scale * b, D=D), solver=solver),
            solve(*condense(A, scale * b, D=D)),
            atol=1e-12,
        )
    assert nfactor() == 1

    A = poisson(MeshTri().refined(4), ElementTriP2())
    b = np.ones(A.shape[0])
    check(A, solver(A, b), b)
    assert nfactor() == 1
    # the number of threads does not change the factor
    check(A, solver(A, b, nthreads=2), b)
    assert nfactor() == 1
    # modified in place, only one entry
    A[5, 5] *= 1.5
    check(A, solver(A, b), b)
    check(A, solver(A, b), b)
    assert nfactor() == 2
    # another format, another size
    check(A, solver(A.tocoo(), b), b)
    check(A, solver(A.tocoo(), b), b)
    assert nfactor() == 3
    A = poisson(MeshTri().refined(3), ElementTriP1())
    check(A, solver(A, np.ones(A.shape[0])), np.ones(A.shape[0]))
    assert nfactor() == 4


def test_solver_cholesky_cache_factor_off(nfactor):
    A = poisson(MeshTri().refined(3), ElementTriP1())
    b = np.ones(A.shape[0])
    solver = solver_cholesky()
    for _ in range(2):
        check(A, solver(A, b), b)
    assert nfactor() == 2


def test_solver_cholesky_cache_factor_failure():
    A = poisson(MeshTri().refined(3), ElementTriP1())
    b = np.ones(A.shape[0])
    solver = solver_cholesky(cache_factor=True)
    check(A, solver(A, b), b)
    for _ in range(2):  # must fail also when repeated
        with pytest.raises(np.linalg.LinAlgError):
            solver(-A, b)
    check(A, solver(A, b), b)
    with pytest.raises(ValueError):
        solver(A.toarray(), b)
    check(A, solver(A, b), b)


def test_solver_cholesky_without_compiler(monkeypatch):
    monkeypatch.setattr(csolvers, '_compiler_available', lambda: False)
    A = poisson(MeshTri().refined(3), ElementTriP1())
    b = np.ones(A.shape[0])
    with pytest.warns(UserWarning, match="falls back to SciPy"):
        x = solver_cholesky()(A, b)
    check(A, x, b)


def test_only_common_headers():
    source = csolvers.Path(csolvers.__file__).with_name('csolvers.c')
    headers = {line.split('<')[1].split('>')[0]
               for line in source.read_text('utf-8').splitlines()
               if line.startswith('#include')}
    assert headers == {'pthread.h', 'sched.h', 'stdint.h', 'stdlib.h',
                       'string.h', 'math.h'}
