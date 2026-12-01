import numpy as np
from numpy.testing import assert_allclose
import pytest
from scipy.special import eval_jacobi

from skfem.element.orthogonal import (scaled_jacobi, legendre, dubiner_tri,
                                      dubiner_tet)
from skfem.quadrature import get_quadrature
from skfem.refdom import RefTri, RefTet


@pytest.mark.parametrize("a", [0, 1, 4])
def test_scaled_jacobi(a):
    s, t = np.linspace(-.9, .9, 7), np.linspace(.2, 1., 7)
    P, Ps, Pt = scaled_jacobi(6, a, s, t)
    for k in range(7):
        assert_allclose(P[k], t ** k * eval_jacobi(k, a, 0, s / t),
                        atol=1e-12)
    eps = 1e-6
    for k in range(7):
        assert_allclose(Ps[k], (scaled_jacobi(6, a, s + eps, t)[0][k]
                                - scaled_jacobi(6, a, s - eps, t)[0][k])
                        / (2 * eps), atol=1e-6)
        assert_allclose(Pt[k], (scaled_jacobi(6, a, s, t + eps)[0][k]
                                - scaled_jacobi(6, a, s, t - eps)[0][k])
                        / (2 * eps), atol=1e-6)


def test_legendre_orthonormal():
    x, w = np.polynomial.legendre.leggauss(8)
    x, w = (x + 1.) / 2., w / 2.
    L, _ = legendre(5, x)
    assert_allclose(np.einsum('aq,bq,q->ab', L, L, w), np.eye(6), atol=1e-13)


@pytest.mark.parametrize(
    "dubiner,refdom,dim,n",
    [
        (dubiner_tri, RefTri, 2, 3),
        (dubiner_tri, RefTri, 2, 8),
        (dubiner_tet, RefTet, 3, 2),
        (dubiner_tet, RefTet, 3, 5),
    ]
)
def test_dubiner(dubiner, refdom, dim, n):
    X, W = get_quadrature(refdom, 2 * n)
    psi, dpsi, deg = dubiner(n, X)
    assert len(psi) == np.prod(np.arange(n + 1, n + dim + 1)) // (
        2 if dim == 2 else 6)
    assert np.all(np.diff(deg) >= 0)
    G = np.einsum('aq,bq,q->ab', psi, psi, W)
    assert_allclose(G - np.diag(np.diag(G)), 0., atol=1e-13)
    Y = np.array([[.1, .2, .15], [.2, .1, .3], [.3, .25, .2]])[:dim]
    eps = 1e-6
    _, dpsi, _ = dubiner(n, Y)
    for c in range(dim):
        fd = (dubiner(n, Y + eps * np.eye(dim)[:, [c]])[0]
              - dubiner(n, Y - eps * np.eye(dim)[:, [c]])[0]) / (2 * eps)
        assert_allclose(fd, dpsi[:, c], atol=1e-6 * np.abs(dpsi).max())
