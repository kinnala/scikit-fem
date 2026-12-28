from unittest import TestCase

import numpy as np
from numpy.testing import assert_allclose
import pytest

from skfem.mesh import MeshTri, MeshTet
from skfem.element import (ElementTriArgyris, ElementTriP2, ElementTriP1B,
                           ElementTetMorley, ElementTetMWX3,
                           ElementComposite, ElementDG)
from skfem.assembly import CellBasis


class TestDofsKeepSkipOperations(TestCase):

    def runTest(self):

        m = MeshTri()
        e = ElementTriArgyris()
        basis = CellBasis(m, e)
        all_dofs = basis.get_dofs()

        assert_allclose(all_dofs.keep(['u', 'u_n']).keep('u'),
                        all_dofs.keep('u'))

        assert_allclose(all_dofs.drop(['u_x', 'u_y', 'u_xx',
                                       'u_xy', 'u_yy', 'u_n']),
                        all_dofs.keep('u'))

        assert_allclose(all_dofs,
                        all_dofs.drop('does_not_exist'))

        assert_allclose(np.empty((0,), dtype=np.int32),
                        all_dofs.keep('does_not_exist'))


class TestDofsFromBoundaries(TestCase):

    def runTest(self):

        m = MeshTri().with_boundaries({
            'left': lambda x: x[0] == 0,
            'right': lambda x: x[0] == 1,
            'top': lambda x: x[1] == 1,
            'bottom': lambda x: x[1] == 0,
        })
        basis = CellBasis(m, ElementTriArgyris())
        assert_allclose(
            basis.get_dofs({'left', 'right'}).all(),
            np.sort(
                np.hstack([basis.get_dofs('left').all(), basis.get_dofs('right').all()])
            ),
        )
        assert_allclose(
            basis.get_dofs(('left', 'right', 'top', 'bottom')).all(),
            basis.get_dofs().all(),
        )


def test_nonexisting_keys():

    m = MeshTri()
    basis = CellBasis(m, ElementTriP2())

    with pytest.raises(ValueError):
        basis.get_dofs("does not exist")

    with pytest.raises(ValueError):
        basis.get_dofs(elements="does not exist")


@pytest.mark.parametrize(
    "elem,expected",
    [
        # (component, entity type) of each DOF name
        (ElementTetMorley(), {'u': (0, 'edge'), 'u_n': (0, 'facet')}),
        (ElementTetMWX3(), {'u': (0, 'nodal'),
                            'u_n': (0, 'edge'),
                            'u_nn': (0, 'facet')}),
        (ElementComposite(ElementTetMWX3(), ElementTetMorley()),
         {'u^1': (0, 'nodal'),
          'u_n^1': (0, 'edge'),
          'u_nn^1': (0, 'facet'),
          'u^2': (1, 'edge'),
          'u_n^2': (1, 'facet')}),
        (ElementComposite(ElementTetMorley(), ElementTetMWX3()),
         {'u^1': (0, 'edge'),
          'u_n^1': (0, 'facet'),
          'u^2': (1, 'nodal'),
          'u_n^2': (1, 'edge'),
          'u_nn^2': (1, 'facet')}),
    ]
)
def test_dofnames_edge_facet_order(elem, expected):
    # names of edge and facet DOFs differ and are mixed by ElementComposite
    basis = CellBasis(MeshTet(), elem, intorder=2)
    comps = basis.split_indices()
    dofs = basis.get_dofs(elements=True)
    for name, (comp, entity) in expected.items():
        assert_allclose(
            np.sort(dofs.keep(name).flatten()),
            np.intersect1d(comps[comp],
                           getattr(basis.dofs, entity + '_dofs')),
        )
        assert name in getattr(dofs, entity)


def test_dofnames_dg():
    assert ElementDG(ElementTetMorley()).dofnames == 6 * ['u'] + 4 * ['u_n']
    assert (ElementDG(ElementTetMWX3()).dofnames
            == 4 * ['u'] + 12 * ['u_n'] + 4 * ['u_nn'])


def test_dofnames_condensed():
    ei, eo = ElementTriP1B().condensed()
    assert ei.dofnames == ['NA']
    assert_allclose(CellBasis(MeshTri(), ei).get_dofs(elements=True)
                    .keep('NA').flatten(),
                    np.arange(MeshTri().nelements))
