import itertools
from math import factorial, prod

import numpy as np
import pytest

from skfem.quadrature import get_quadrature
from skfem.refdom import RefTri, RefTet


@pytest.mark.parametrize(
    "refdom,norder",
    [(RefTri, n) for n in [17, 19, 20, 25]]
    + [(RefTet, n) for n in [6, 8, 9, 12]]
)
def test_simplex_quadrature(refdom, norder):
    """The rules are exact for the monomials of degree norder, also above
    the highest tabulated order."""
    X, W = get_quadrature(refdom, norder)
    d = X.shape[0]
    for e in itertools.product(range(norder + 1), repeat=d):
        if sum(e) > norder:
            continue
        exact = prod(factorial(k) for k in e) / factorial(sum(e) + d)
        assert abs(np.sum(np.prod([X[i] ** e[i] for i in range(d)], axis=0)
                          * W) - exact) < 1e-14


@pytest.mark.parametrize(
    "refdom,norder,npoints",
    [(RefTri, 19, 73), (RefTet, 8, 45)]
)
def test_simplex_quadrature_tabulated(refdom, norder, npoints):
    """The tabulated rules are used up to the highest tabulated order."""
    assert len(get_quadrature(refdom, norder)[1]) == npoints
