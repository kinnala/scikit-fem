"""Test that the deprecated features, due for removal in 14.0.0, work."""

import warnings

import numpy as np
import pytest
from numpy.testing import assert_allclose, assert_array_equal

import skfem
from skfem import (Basis, CellBasis, ElementDG, ElementTriP1,
                   ElementTriP2, ElementTriRT1, ElementVector, FacetBasis,
                   MeshTri)


ALIASES = [
    ('BoundaryFacetBasis', FacetBasis, (MeshTri(), ElementTriP1())),
    ('ExteriorFacetBasis', FacetBasis, (MeshTri(), ElementTriP1())),
    ('ElementTriRT0', ElementTriRT1, ()),
    ('ElementVectorH1', ElementVector, (ElementTriP1(),)),
    ('ElementTriDG', ElementDG, (ElementTriP1(),)),
    ('ElementQuadDG', ElementDG, (skfem.ElementQuad1(),)),
    ('ElementTetDG', ElementDG, (skfem.ElementTetP1(),)),
    ('ElementHexDG', ElementDG, (skfem.ElementHex1(),)),
]


@pytest.fixture
def basis():
    return Basis(MeshTri().refined(2), ElementTriP2())


def left(x):
    return x[0] == 0


def right(x):
    return x[0] == 1


@pytest.mark.parametrize("name,target,args", ALIASES)
def test_alias(name, target, args):
    alias = getattr(skfem, name)
    assert name in skfem.__all__

    with pytest.warns(DeprecationWarning, match='14.0.0') as record:
        obj = alias(*args)
    assert record[0].filename == __file__
    assert type(obj) is target

    # the alias and the target are interchangeable in type checks
    with warnings.catch_warnings():
        warnings.simplefilter('error')
        assert isinstance(target(*args), alias)
        assert issubclass(target, alias)
        assert not isinstance(1, alias)
        assert not issubclass(int, alias)


def test_interior_basis_does_not_warn():
    with warnings.catch_warnings():
        warnings.simplefilter('error')
        assert skfem.InteriorBasis is CellBasis
        skfem.InteriorBasis(MeshTri(), ElementTriP1())


def test_alias_subclass():

    class Sub(skfem.ElementTriRT0):
        pass

    with pytest.warns(DeprecationWarning, match='14.0.0'):
        obj = Sub()
    assert type(obj) is Sub
    assert isinstance(obj, Sub)
    assert isinstance(obj, skfem.ElementTriRT0)
    assert not isinstance(ElementTriRT1(), Sub)
    assert not issubclass(ElementTriRT1, Sub)


def test_get_dofs_dict(basis):
    with pytest.warns(DeprecationWarning, match='14.0.0') as record:
        dofs = basis.get_dofs({'left': left,
                               'right': basis.mesh.facets_satisfying(right)})
    assert record[0].filename == __file__
    assert_array_equal(dofs['left'], basis.get_dofs(left))
    assert_array_equal(dofs['right'], basis.get_dofs(right))

    with pytest.warns(DeprecationWarning, match='14.0.0') as record:
        I = basis.complement_dofs(dofs)
    assert record[0].filename == __file__
    assert_array_equal(I, basis.complement_dofs(basis.get_dofs(left),
                                                basis.get_dofs(right)))


@pytest.mark.parametrize("op", [lambda a, b: a | b, lambda a, b: a + b])
def test_merge_dofs(basis, op):
    D1, D2 = basis.get_dofs(left), basis.get_dofs(right)
    with pytest.warns(DeprecationWarning, match='14.0.0') as record:
        D = op(D1, D2)
    assert record[0].filename == __file__
    # the replacements mentioned in the warning
    assert_array_equal(np.sort(D.flatten()), np.union1d(D1, D2))
    assert_array_equal(D.flatten(), basis.get_dofs([left, right]).flatten())


def test_refinterp_nrefs(basis):
    x = basis.project(lambda x: x[0])
    with pytest.warns(DeprecationWarning, match='14.0.0') as record:
        M, X = basis.refinterp(x, Nrefs=2)
    assert record[0].filename == __file__
    M2, X2 = basis.refinterp(x, nrefs=2)
    assert_allclose(M.p, M2.p)
    assert_allclose(X, X2)


@pytest.mark.filterwarnings("ignore:skfem.io.meshio:DeprecationWarning")
def test_ignore_interior_facets(tmp_path):
    fname = str(tmp_path / 'mesh.vtk')
    MeshTri().save(fname)
    m = MeshTri.load(fname, ignore_interior_facets=True)
    assert m.nelements == 2


def test_join_meshes_warning():
    m = MeshTri().refined(1)

    # common nodes, also up to a small perturbation
    for dx in [1., 1. + 1e-12]:
        with pytest.warns(UserWarning, match='remove_dup') as record:
            M = m + m.translated((dx, 0.))
        assert record[0].filename == __file__
        assert M.nvertices == 18
    with pytest.warns(UserWarning, match='remove_dup'):
        M = (m + m.translated((1., 0.))).remove_duplicate_nodes()
    assert M.nvertices == 15

    # no common nodes, both separate and overlapping bounding boxes
    with warnings.catch_warnings():
        warnings.simplefilter('error')
        assert (m + m.translated((2., 0.))).nvertices == 18
        assert (m + m.translated((.1, 0.))).nvertices == 18
