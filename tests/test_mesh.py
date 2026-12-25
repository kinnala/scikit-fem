import os
from unittest import TestCase
from pathlib import Path

import numpy as np
import pytest
from scipy.spatial import Delaunay
from numpy.testing import assert_almost_equal, assert_array_equal

from skfem.mesh import (Mesh, MeshHex, MeshLine, MeshQuad, MeshTet, MeshTri,
                        MeshTet1, MeshHex1, MeshLine1DG, MeshQuad1DG, 
                        MeshTri2, MeshQuad2, MeshTet2, MeshHex2)
from skfem.assembly import Basis, Functional, FacetBasis
from skfem.element import (ElementTetP1, ElementTriP0, ElementQuad0,
                           ElementHex0, ElementTriP1)
from skfem.io.meshio import to_meshio, from_meshio
from skfem.helpers import dot


MESH_PATH = Path(__file__).parents[1] / 'docs' / 'examples' / 'meshes'


class MeshTests(TestCase):
    """Test some of the methods in mesh classes
    that are not tested elsewhere."""

    def runTest(self):
        # Mesh.remove
        m = MeshTri().refined()
        M = m.remove_elements(np.array([0]))
        self.assertEqual(M.t.shape[1], 7)

        # boundaries
        M = m.with_boundaries({
            'foo': lambda x: x[0] == 0.,
        })
        self.assertEqual(M.boundaries['foo'].size, 2)

        m = MeshHex().scaled(0.5).translated((0.5, 0.5, 0.5))
        self.assertGreater(np.min(m.p), 0.4999)

        # Mesh3D.facets_satisfying
        self.assertEqual(len(m.facets_satisfying(lambda x: x[0] == 0.5)), 1)

        # test restrict
        m = MeshQuad().refined().with_subdomains({
            'left': lambda x: x[0] < 0.5,
            'right': lambda x: x[0] > 0.5,
        })
        assert_array_equal(
            m.remove_elements(m.normalize_elements('left')).p,
            m.restrict('right').p
        )
        assert_array_equal(
            m.remove_elements(m.normalize_elements('left')).t,
            m.restrict('right').t
        )


class FaultyInputs(TestCase):
    """Check that faulty meshes are detected by the constructors."""

    def _runTest(self):  # disabled
        with self.assertRaises(Exception):
            # point belonging to no element
            MeshTri(np.array([[0, 0], [0, 1], [1, 0], [1, 1]]).T,
                    np.array([[0, 1, 2]]).T)
        with self.assertRaises(Exception):
            # wrong size inputs (t not matching to Mesh type)
            MeshTet(np.array([[0, 0], [0, 1], [1, 0], [1, 1]]).T,
                    np.array([[0, 1, 2]]).T)
        with self.assertRaises(Exception):
            # inputting trasposes
            MeshTri(np.array([[0, 0], [0, 1], [1, 0], [1, 1]]),
                    np.array([[0, 1, 2], [1, 2, 3]]))
        with self.assertRaises(Exception):
            # floats in element connectivity
            MeshTri(np.array([[0, 0], [0, 1], [1, 0], [1, 1]]).T,
                    np.array([[0.0, 1.0, 2.0], [1.0, 2.0, 3.0]]).T)


class Loading(TestCase):
    """Check that Mesh.load works properly."""

    def runTest(self):
        # submeshes
        m = MeshTet.load_gmsh(MESH_PATH / 'box.msh')
        self.assertTrue((m.boundaries['top']
                         == m.facets_satisfying(lambda x: x[1] == 1)).all())
        self.assertTrue((m.boundaries['back']
                         == m.facets_satisfying(lambda x: x[2] == 0)).all())
        self.assertTrue((m.boundaries['front']
                         == m.facets_satisfying(lambda x: x[2] == 1)).all())
        m = MeshTri.load_gmsh(MESH_PATH / 'square.msh')
        self.assertTrue((m.boundaries['top']
                         == m.facets_satisfying(lambda x: x[1] == 1)).all())
        self.assertTrue((m.boundaries['left']
                         == m.facets_satisfying(lambda x: x[0] == 0)).all())
        self.assertTrue((m.boundaries['right']
                         == m.facets_satisfying(lambda x: x[0] == 1)).all())


class SerializeUnserializeCycle(TestCase):
    """Check to_dict/initialize cycles."""

    clss = [MeshTet,
            MeshTri,
            MeshHex,
            MeshQuad]

    def runTest(self):
        for cls in self.clss:
            m = (cls()
                 .refined(2)
                 .with_boundaries({'down': lambda x: x[0] == 0,})
                 .with_subdomains({'up': lambda x: x[0] > 0.5}))
            M = cls.from_dict(m.to_dict())
            self.assertTrue(np.sum(m.p - M.p) < 1e-13)
            self.assertTrue(np.sum(m.t - M.t) < 1e-13)
            for k in m.boundaries:
                self.assertTrue((m.boundaries[k] == M.boundaries[k]).all())
            for k in m.subdomains:
                self.assertTrue((m.subdomains[k] == M.subdomains[k]).all())


class TestBoundaryEdges(TestCase):

    def runTest(self):
        m = MeshTet()
        # default mesh has all edges on the boundary
        self.assertEqual(len(m.boundary_edges()), m.edges.shape[1])
        # check that there is a correct amount of boundary edges:
        # 12 (cube edges) * 2 (per cube edge)
        # + 6 (cube faces) * 8 (per cube face)
        # = 72 edges
        self.assertTrue(len(m.refined().boundary_edges()) == 72)


class TestBoundaryEdges2(TestCase):

    def runTest(self):
        m = MeshHex()
        # default mesh has all edges on the boundary
        self.assertTrue(len(m.boundary_edges()) == m.edges.shape[1])
        # check that there is a correct amount of boundary edges:
        # 12 (cube edges) * 2 (per cube edge)
        # + 6 (cube faces) * 4 (per cube face)
        # = 48 edges
        self.assertEqual(len(m.refined().boundary_edges()), 48)


class TestMeshAddition(TestCase):

    def runTest(self):
        m = MeshTri()
        M = MeshTri().translated((1.0, 0.0))
        mesh = (m + M).remove_duplicate_nodes()
        self.assertTrue(mesh.p.shape[1] == 6)
        self.assertTrue(mesh.t.shape[1] == 4)


class TestMeshQuadSplit(TestCase):

    def runTest(self):
        from docs.examples.ex17 import mesh
        for style in [None, 'x']:
            mesh_tri = mesh.to_meshtri(style=style)

            for s in mesh.subdomains:
                self.assertEqual(
                    np.setdiff1d(*[m.t.T[m.subdomains[s]]
                                   for m in [mesh, mesh_tri]]).size, 0)

            for b in mesh.boundaries:
                np.testing.assert_array_equal(*[m.facets.T[m.boundaries[b]]
                                                for m in [mesh, mesh_tri]])

        for style in [None, 'x']:
            mesh = MeshQuad().refined().with_boundaries({
                'left': lambda x: x[0] == 0,
            })
            mesh_tri = mesh.to_meshtri(style=style)

            for b in mesh.boundaries:
                np.testing.assert_array_equal(*[m.facets.T[m.boundaries[b]]
                                                for m in [mesh, mesh_tri]])


class TestAdaptiveSplitting1D(TestCase):

    def runTest(self):

        m = MeshLine()

        for itr in range(10):
            prev_t_size = m.t.shape[1]
            prev_p_size = m.p.shape[1]
            m = m.refined([prev_t_size - 1])

            # check that new size is current size + 1
            self.assertEqual(prev_t_size, m.t.shape[1] - 1)
            self.assertEqual(prev_p_size, m.p.shape[1] - 1)


class TestAdaptiveSplitting2D(TestCase):

    def runTest(self):

        m = MeshTri()
        prev_t_size = -1

        for itr in range(5):
            red_ix = prev_t_size - 1 if prev_t_size != -1\
                else m.t.shape[1] - 1
            prev_t_size = m.t.shape[1]
            prev_p_size = m.p.shape[1]
            m = m.refined([red_ix])

            # check that new size is current size + 4
            self.assertEqual(prev_t_size, m.t.shape[1] - 4)
            self.assertEqual(prev_p_size, m.p.shape[1] - 3)


def test_adaptive_splitting_3d():
    m = MeshTet()
    for itr in range(10):
        M = m.refined([itr, itr + 1, itr + 2])
        assert M.is_valid()
        m = M

def test_adaptive_splitting_3d_0():
    m = MeshTet()
    for itr in range(10):
        m = m.refined([itr, itr + 1])
        assert m.is_valid()

def test_adaptive_splitting_3d_1():
    m = MeshTet()
    for itr in range(50):
        m = m.refined([itr])
        assert m.is_valid()

def test_adaptive_splitting_3d_2():
    m = MeshTet()
    for itr in range(5):
        m = m.refined(np.arange(m.nelements, dtype=np.int32))
        assert m.is_valid()

def test_adaptive_splitting_3d_3():
    # adaptively refine one face of a cube, check that the mesh parameter h
    # is approximately linear w.r.t to distance from the face
    m = MeshTet.init_tensor(np.linspace(0, 1, 3),
                            np.linspace(0, 1, 3),
                            np.linspace(0, 1, 3))

    for itr in range(15):
        m = m.refined(m.f2t[0, m.facets_satisfying(lambda x: x[0] == 0)])


    basis = Basis(m, ElementTetP1())
    h = basis.project(basis.mesh_parameters())

    funh = basis.interpolator(h)

    xs = np.vstack((
        np.linspace(0, .5, 20),
        np.zeros(20) + .5,
        np.zeros(20) + .5,
    ))
    hs = funh(xs)

    assert np.max(np.abs(hs - xs[0])) < 0.063


def test_adaptive_splitting_3d_4():
    # check that the same mesh is reproduced by any future versions
    m = MeshTet.init_tensor(np.linspace(0, 1, 2),
                            np.linspace(0, 1, 2),
                            np.linspace(0, 1, 2))

    m = m.refined(m.f2t[0, m.facets_satisfying(lambda x: x[0] == 0)])

    assert_array_equal(
        m.p,
        np.array([[0. , 0. , 1. , 1. , 0. , 0. , 1. , 1. , 0.5],
                  [0. , 1. , 0. , 1. , 0. , 1. , 0. , 1. , 0.5],
                  [0. , 0. , 0. , 0. , 1. , 1. , 1. , 1. , 0.5]])
    )

    assert_array_equal(
        m.t,
        np.array([[5, 3, 3, 5, 6, 6, 1, 4, 1, 2, 2, 4],
                  [0, 0, 0, 0, 0, 0, 7, 7, 7, 7, 7, 7],
                  [1, 1, 2, 4, 2, 4, 5, 5, 3, 3, 6, 6],
                  [8, 8, 8, 8, 8, 8, 8, 8, 8, 8, 8, 8]])
    )


def test_adaptive_splitting_3d_5():
    # random refine
    m = MeshTet()

    np.random.seed(1337)
    for itr in range(10):
        m = m.refined(
            np.unique(
                np.random.randint(0,
                                  m.t.shape[1],
                                  size=int(0.3 * m.t.shape[1]))))
        assert m.is_valid()


@pytest.mark.parametrize(
    "m,seed",
    [
        (MeshTet(), 0),
        (MeshTet(), 1),  # problems
        (MeshTet(), 2),
        (MeshTet(), 3),
        (MeshTet().refined(), 10),
    ]
)
def test_adaptive_random_splitting(m, seed):

    np.random.seed(seed)
    points = np.hstack((m.p, np.random.rand(m.p.shape[0], 100)))
    tri = Delaunay(points.T)
    m = type(m)(points, tri.simplices.T)
    assert m.is_valid()

    for itr in range(3):
        M = m.refined(np.unique(
            np.random.randint(0,
                              m.t.shape[1],
                              size=int(0.3 * m.t.shape[1]))))
        assert M.is_valid()

        # test that all boundary facets are on the boundary
        bfacets = M.facets[:, M.boundary_facets()]
        bmidp = np.array([np.mean(M.p[itr, bfacets], axis=0)
                          for itr in range(3)])
        assert (np.isclose(bmidp, 0) + np.isclose(bmidp, 1)).any(axis=0).all()

        m = M


class TestMirrored(TestCase):

    def runTest(self):

        m1 = MeshTet()
        m2 = m1.mirrored((1, 0, 0))
        m3 = m1.mirrored((0, 1, 0))
        m4 = m1.mirrored((0, 0, 1))
        m = (m1 + m2 + m3 + m4).remove_duplicate_nodes()

        self.assertEqual(m.nvertices, 20)
        self.assertEqual(m.nelements, 20)

        m = MeshTri.init_tensor(
            np.linspace(1,2,2),
            np.linspace(1,2,2),
        )
        m = m + m.mirrored((0, 1), (2, 1))
        m = m.remove_duplicate_nodes()

        self.assertEqual(len(m.boundary_facets()), 6)
        self.assertEqual(m.nvertices, 6)


class TestFinder1DRefined(TestCase):

    def runTest(self):

        for itr in range(5):
            finder = MeshLine().refined(itr).element_finder()
            self.assertEqual(finder(np.array([0.001]))[0], 0)
            self.assertEqual(finder(np.array([0.999]))[0], 2 ** itr - 1)


class TestFinder1DLinspaced(TestCase):

    def runTest(self):

        for itr in range(5):
            finder = (
                MeshLine(np.linspace(0, 1, 2 ** itr + 1)).element_finder()
            )
            self.assertEqual(finder(np.array([0.999]))[0], 2 ** itr - 1)
            self.assertEqual(finder(np.array([0.001]))[0], 0)


@pytest.mark.parametrize(
    "m",
    [
        MeshTri.init_circle(),
        MeshQuad.init_tensor([0, 1, 3], [0, 1, 3]),
        MeshTet().refined(3),
        MeshHex.init_tensor([0, 1, 3], [0, 1, 3], [0, 1, 3]),
    ]
)   
def test_smoothed(m):
    M = m.smoothed()
    assert M.is_valid()
    # points have moved?
    assert np.linalg.norm((M.p - m.p) ** 2) > 0


@pytest.mark.parametrize(
    "m",
    [
        MeshTri(),
        MeshTet(),
    ]
)
def test_oriented(m):
    M = m.oriented()
    assert np.sum(m.orientation() < 0) > 0
    assert np.sum(m.orientation() > 0) > 0
    assert np.sum(M.orientation() > 0) > 0
    assert np.sum(M.orientation() < 0) == 0


@pytest.mark.parametrize(
    "m,seed",
    [
        (MeshTri(), 0),
        (MeshTri(), 1),
        (MeshTri().refined(), 2),
        (MeshTet(), 0),
        (MeshTet(), 1),
        (MeshTet(), 2),
        (MeshTet().refined(), 10),
    ]
)
def test_finder_simplex(m, seed):

    np.random.seed(seed)
    points = np.hstack((m.p, np.random.rand(m.p.shape[0], 100)))
    tri = Delaunay(points.T)
    M = type(m)(points, tri.simplices.T)
    finder = M.element_finder()
    
    query_pts = np.random.rand(m.p.shape[0], 500)
    assert_array_equal(
        tri.find_simplex(query_pts.T),
        finder(*query_pts),
    )


@pytest.mark.filterwarnings("ignore:skfem.io.meshio:DeprecationWarning")
@pytest.mark.parametrize(
    "m",
    [
        MeshTri(),
        MeshQuad(),
        MeshTet(),
        MeshHex(),
        MeshTri2(),
        MeshQuad2(),
        MeshTet2(),
        MeshHex2(),
        MeshLine(),
    ]
)
def test_meshio_cycle(m):

    M = from_meshio(to_meshio(m))
    assert_array_equal(M.p, m.p)
    assert_array_equal(M.t, m.t)
    if m.boundaries is not None:
        np.testing.assert_equal(m.boundaries, M.boundaries)
    if m.subdomains is not None:
        np.testing.assert_equal(m.subdomains, M.subdomains)


_test_lambda = {
    'left': lambda x: x[0] < 0.6,
    'right': lambda x: x[0] > 0.3,
}


@pytest.mark.filterwarnings("ignore:skfem.io.meshio:DeprecationWarning")
@pytest.mark.parametrize(
    "boundaries_only",
    [
        True,
        False,
    ]
)
@pytest.mark.parametrize(
    "m",
    [
        MeshTri(),
        MeshQuad(),
        MeshHex(),
        MeshTet(),
        MeshHex().refined(),
        MeshTet.load_gmsh(MESH_PATH / 'box.msh'),
        MeshTri.load_gmsh(MESH_PATH / 'square.msh'),
        MeshTet2.load_gmsh(MESH_PATH / 'quadraticsphere.msh'),
    ]
)
def test_meshio_cycle_boundaries(boundaries_only, m):

    m = m.with_boundaries(_test_lambda, boundaries_only)
    M = from_meshio(to_meshio(m))
    assert_array_equal(M.p, m.p)
    assert_array_equal(M.t, m.t)
    for key in m.boundaries:
        assert_array_equal(M.boundaries[key].sort(),
                           m.boundaries[key].sort())


@pytest.mark.filterwarnings("ignore:skfem.io.meshio:DeprecationWarning")
@pytest.mark.parametrize(
    "mtype, path, ignore_orientation",
    [
        (MeshTet, MESH_PATH / 'box.msh', False),
        (MeshTet, MESH_PATH / 'box.msh', True),
        (MeshTri, MESH_PATH / 'tagged_gmsh4.msh', False),
        (MeshTri, MESH_PATH / 'tagged_gmsh4.msh', True),
    ]
)
def test_load_file(mtype, path, ignore_orientation):

    m = mtype.load(path, ignore_orientation=ignore_orientation)
    assert len(m.boundaries) > 0


@pytest.mark.filterwarnings("ignore:skfem.io.meshio:DeprecationWarning")
@pytest.mark.parametrize(
    "m",
    [
        MeshTri(),
        MeshQuad(),
        MeshHex(),
        MeshTet(),
    ]
)
def test_meshio_cycle_subdomains(m):

    m = m.refined(2).with_subdomains(_test_lambda)
    M = from_meshio(to_meshio(m))
    assert_array_equal(M.p, m.p)
    assert_array_equal(M.t, m.t)
    for key in m.subdomains:
        assert_array_equal(M.subdomains[key], m.subdomains[key])


@pytest.mark.filterwarnings("ignore:skfem.io.meshio:DeprecationWarning")
@pytest.mark.parametrize(
    "m",
    [
        MeshTri(),
        MeshQuad(),
        MeshTet(),
        MeshHex(),
    ]
)
def test_saveload_cycle_vtk(m):

    from tempfile import NamedTemporaryFile
    m = m.refined(2)
    # delete=False and explicit unlink: on Windows the OS keeps an exclusive
    # lock on an open NamedTemporaryFile, so m.save() reopening the same path
    # raises PermissionError (issue #882).
    with NamedTemporaryFile(suffix='.vtk', delete=False) as f:
        tmpname = f.name
    try:
        m.save(tmpname)
        m2 = Mesh.load(tmpname)
    finally:
        os.unlink(tmpname)

    assert_array_equal(m.p, m2.p)
    assert_array_equal(m.t, m2.t)


@pytest.mark.filterwarnings("ignore:skfem.io.meshio:DeprecationWarning")
@pytest.mark.parametrize(
    "fmt, kwargs",
    [
        ('.msh', {'file_format': 'gmsh'}),
        ('.msh', {'file_format': 'gmsh22'}),
        ('.vtk', {}),
        #('.xdmf', {}),
        ('.vtu', {}),
        #('.med', {}),
    ]
)
@pytest.mark.parametrize(
    "m",
    [
        MeshTri(),
        MeshQuad(),
        MeshHex(),  # TODO facet order changes?
        MeshTet(),
    ]
)
@pytest.mark.parametrize(
    "ignore_orientation",
    [
        True,
        False,
    ]
)
def test_saveload_cycle_tags(fmt, kwargs, m, ignore_orientation):

    m = (m
         .refined(2)
         .with_subdomains(_test_lambda)
         .with_boundaries({'test': lambda x: (x[0] == 0) * (x[1] < 0.6),
                           'set': lambda x: (x[0] == 0) * (x[1] > 0.3)}))
    from tempfile import NamedTemporaryFile
    # delete=False and explicit unlink: on Windows the OS keeps an exclusive
    # lock on an open NamedTemporaryFile, so m.save() reopening the same path
    # raises PermissionError (issue #882).
    with NamedTemporaryFile(suffix=fmt, delete=False) as f:
        tmpname = f.name
    try:
        m.save(tmpname, point_data={'foo': m.p[0]}, **kwargs)
        out = ['point_data', 'cells_dict']
        m2 = Mesh.load(tmpname,
                       out=out,
                       ignore_orientation=ignore_orientation)


        assert_array_equal(m.p, m2.p)
        assert_array_equal(m.t, m2.t)
        assert_array_equal(out[0]['foo'], m.p[0])
        for key in m.subdomains:
            assert_array_equal(m2.subdomains[key].sort(),
                               m.subdomains[key].sort())
        for key in m.boundaries:
            assert_array_equal(m2.boundaries[key].sort(),
                               m.boundaries[key].sort())
    finally:
        os.unlink(tmpname)


def test_periodic_failure():

    # these meshes cannot be made periodic due to insufficient number of
    # elements
    with pytest.raises(ValueError):
        MeshLine1DG.periodic(MeshLine(), [0], [1])

    with pytest.raises(ValueError):
        MeshQuad1DG.periodic(MeshQuad(), [0], [1])

    with pytest.raises(ValueError):
        MeshQuad1DG.periodic(MeshQuad().refined(2), [0], [1, 2])


@pytest.mark.parametrize(
    "mtype",
    [
        MeshTri,
        MeshQuad,
        MeshHex,
        MeshTet,
        MeshLine,
    ]
)
def test_init_refdom(mtype):

    m = mtype.init_refdom()
    mapping = m.mapping()
    x = mapping.F(m.p)[:, 0, :]
    assert_array_equal(x, m.p)


@pytest.mark.parametrize(
    "mtype",
    [
        MeshTri,
        MeshQuad,
        MeshLine,
    ]
)
def test_refine_boundaries(mtype):

    morig = mtype().refined()

    m = morig.with_boundaries({'test1': lambda x: x[0] == 0,
                               'test2': lambda x: x[0] == 1})
    M1 = m.refined()
    M2 = morig.refined().with_boundaries({'test1': lambda x: x[0] == 0,
                                          'test2': lambda x: x[0] == 1})

    # check that same facets exist no matter the order of with_boundaries
    # and refined
    np.testing.assert_equal(M1.boundaries, M2.boundaries)


def test_point_outside_mesh():

    m = MeshTri.load_vtk(MESH_PATH / 'troublesome_mesh.vtk')
    elem_finder = m.element_finder()
    elem_finder(*m.p)


def test_refine_subdomains_adaptive():

    sdef = {'left': lambda x: x[0] < 0.5}

    for inds in [
            [1,2,3,4,5,10,25],
            [10,20,30,40,50],
            [10,20,30,31,32,33,34,40,50],
    ]:
        m1 = MeshTri().refined(3).with_subdomains(sdef).refined(inds)
        m2 = MeshTri().refined(3).refined(inds).with_subdomains(sdef)
        np.testing.assert_equal(m1.subdomains, m2.subdomains)


def test_refine_subdomains_uniform():

    sdef = {'left': lambda x: x[0] < 0.5,
            'top': lambda x: x[1] > 0.5}

    m1 = MeshTri().refined(3).with_subdomains(sdef).refined()
    m2 = MeshTri().refined(3).refined().with_subdomains(sdef)
    print(m1.subdomains)
    print(m2.subdomains)
    np.testing.assert_equal(m1.subdomains, m2.subdomains)


def test_refine_subdomains_uniform_tets():

    sdef = {'left': lambda x: x[0] < 0.5,
            'top': lambda x: x[1] > 0.5}

    m1 = MeshTet().refined().with_subdomains(sdef).refined()
    m2 = MeshTet().refined().refined().with_subdomains(sdef)
    np.testing.assert_equal(m1.subdomains, m2.subdomains)


def test_refine_subdomains_uniform_hexs():

    sdef = {'left': lambda x: x[0] < 0.5,
            'top': lambda x: x[1] > 0.5}

    m1 = MeshHex().refined().with_subdomains(sdef).refined()
    m2 = MeshHex().refined().refined().with_subdomains(sdef)
    np.testing.assert_equal(m1.subdomains, m2.subdomains)


@pytest.mark.parametrize(
    "fbasis,refval,dec",
    [
        (FacetBasis(MeshTri2.init_circle(), ElementTriP0()), 2 * np.pi, 5),
        (FacetBasis(MeshQuad2(), ElementQuad0()), 4, 5),
        (FacetBasis(MeshTet2.init_ball(), ElementTetP1()), 4 * np.pi, 3),
        (FacetBasis(MeshHex2(), ElementHex0()), 6, 3),
    ]
)
def test_integrate_quadratic_boundary(fbasis, refval, dec):

    @Functional
    def unit(w):
        return 1 + 0 * w.x[0]

    np.testing.assert_almost_equal(unit.assemble(fbasis),
                                   refval, decimal=dec)


def test_remove_unused():

    m = MeshTri()
    m1 = MeshTri(m.p, m.t[:, [0]])

    assert not m1.is_valid()
    assert m1.remove_unused_nodes().is_valid()


def test_remove_duplicates():

    m = MeshTri()
    t = m.t
    t[1, :] += 4
    m1 = MeshTri(np.hstack((m.p, m.p)), t)

    assert not m1.is_valid()
    assert m1.remove_duplicate_nodes().is_valid()


@pytest.mark.parametrize(
    "mesh",
    [
        MeshTri().refined(3),
        MeshTet().refined(3),
        MeshQuad().refined(3),
        MeshHex().refined(3),
    ]
)
def test_incidence(mesh):

    p2t = mesh.p2t
    for itr in range(0, 50, 3):
        assert np.sum((mesh.t == itr).any(axis=0)) == len(p2t[:, itr].data)

    p2f = mesh.p2f
    for itr in range(0, 50, 3):
        assert np.sum((mesh.facets == itr).any(axis=0)) == len(p2f[:, itr].data)

    if isinstance(mesh, (MeshTet1, MeshHex1)):
        p2e = mesh.p2e
        for itr in range(0, 50, 3):
            assert np.sum((mesh.edges == itr).any(axis=0)) == len(p2e[:, itr].data)

        e2t = mesh.e2t
        for itr in range(0, 50, 3):
            e = mesh.edges[:, itr]
            datalen = np.sum(
                (mesh.t == e[0]).any(axis=0) & (mesh.t == e[1]).any(axis=0)
            )
            assert datalen == len(e2t[:, itr].data)

def test_restrict_tags_boundary():

    m = MeshTri().refined(3).with_defaults()
    m = m.with_subdomains({
        'left': lambda x: x[0] <= 0.5,
        'bottom': lambda x: x[1] <= 0.5,
    })

    mr = m.restrict('left')

    # test boundary retag
    topleftp = m.p[0, np.unique(m.facets[:, m.boundaries['top']].flatten())]
    topleftp = np.sort(topleftp[topleftp <= 0.5])
    topleftpr = np.sort(mr.p[0, np.unique(mr.facets[:, mr.boundaries['top']].flatten())])

    assert_array_equal(topleftp, topleftpr)


def test_restrict_tags_subdomain():

    m = MeshTri().refined(3)
    m = m.with_subdomains({
        'left': lambda x: x[0] <= 0.5,
        'bottom': lambda x: x[1] <= 0.5,
    })

    mr = m.restrict('left')

    # test subdomain retag
    bottomleftp = m.p[:, np.unique(m.t[:, m.subdomains['bottom']].flatten())]
    bottomleftp = bottomleftp[:, bottomleftp[0] <= 0.5]
    ix = np.argsort(bottomleftp[0] + 0.1 * bottomleftp[1])
    bottomleftp = bottomleftp[:, ix]

    bottomleftpr = mr.p[:, np.unique(mr.t[:, mr.subdomains['bottom']].flatten())]
    ix = np.argsort(bottomleftpr[0] + 0.1 * bottomleftpr[1])
    bottomleftpr = bottomleftpr[:, ix]
    
    assert_array_equal(bottomleftp, bottomleftpr)


def test_restrict_reverse_map():

    m = MeshTri().refined(3)
    m = m.with_subdomains({
        'left': lambda x: x[0] <= 0.5,
        'bottom': lambda x: x[1] <= 0.5,
    })

    mr, ix = m.restrict('left', return_mapping=True)


    p1 = mr.p
    I = np.argsort(p1[0] + 0.1 * p1[1])
    p1 = p1[:, I]

    p2 = m.p[:, ix]
    I = np.argsort(p2[0] + 0.1 * p2[1])
    p2 = p2[:, I]

    assert_array_equal(p1, p2)


HELPER_TETMESH = MeshTet().refined(2).with_subdomains({'sub': lambda x: ((x[0] < 0.75)
                                                                         * (x[1] < 0.75)
                                                                         * (x[2] < 0.75)
                                                                         * (x[0] > 0.25)
                                                                         * (x[1] > 0.25)
                                                                         * (x[2] > 0.25))})


@pytest.mark.parametrize(
    "mesh, volume, etype",
    [
        (MeshTri.load_gmsh(MESH_PATH / 'oriented_squares.msh'), 0.2 ** 2,
         ElementTriP1),
        # the midpoints of the elements in 'sub' do not fill [.25, .75]^3
        (HELPER_TETMESH.with_boundaries({'subif': HELPER_TETMESH.facets_around('sub')}),
         0.09375, ElementTetP1),
        (MeshTet.load_gmsh(MESH_PATH / 'cube_oriented_sub.msh'),
         0.5 ** 3, ElementTetP1),
    ]
)
def test_load_orientation(mesh, volume, etype):

    for k, v in mesh.boundaries.items():
        fbasis = FacetBasis(mesh, etype(), facets=k)

        @Functional
        def form(w):
            # calculate volume using Gauss divergence theorem
            return dot(w.x / mesh.dim(), w.n)

        np.testing.assert_almost_equal(form.assemble(fbasis),
                                       volume,
                                       decimal=10)


@pytest.mark.filterwarnings("ignore:skfem.io.meshio:DeprecationWarning")
def test_hole_orientation():

    # check that a mesh with a tagged hole is oriented correctly

    m = MeshTri.load(MESH_PATH / 'annulus.msh')
    mig = MeshTri.load(MESH_PATH / 'annulus.msh',
                       ignore_orientation=True)

    fbasisint = FacetBasis(m, ElementTriP1(),
                           facets='inter')
    fbasisext = FacetBasis(m, ElementTriP1(),
                           facets='exter')

    fbasisintig = FacetBasis(mig, ElementTriP1(),
                             facets='inter')
    fbasisextig = FacetBasis(mig, ElementTriP1(),
                             facets='exter')

    assert (str(type(m.boundaries['inter']))
            == "<class 'skfem.generic_utils.OrientedBoundary'>")

    np.testing.assert_almost_equal(
        fbasisint.normals,
        fbasisintig.normals,
    )

    np.testing.assert_almost_equal(
        fbasisext.normals,
        fbasisextig.normals,
    )


@pytest.mark.parametrize(
    "m",
    [
        MeshTri(),
        MeshQuad(),
        MeshTet(),
        MeshHex(),
        MeshLine(),
    ]
)
def test_save_load_npy_cycle(m, tmp_path):
    m.save_npy(tmp_path / "mesh")
    M = type(m).load_npy(tmp_path / "mesh")
    assert_array_equal(M.p, m.p)
    assert_array_equal(M.t, m.t)


def test_save_load_npy_cycle_with_tags(tmp_path):
    m = (MeshTri()
         .refined(2)
         .with_boundaries({'test1': lambda x: x[0] == 0,
                           'test2': lambda x: x[0] == 1})
         .with_subdomains({'up': lambda x: x[1] > 0.5}))
    m.save_npy(tmp_path / "mesh")
    M = MeshTri.load_npy(tmp_path / "mesh")
    assert_array_equal(M.p, m.p)
    assert_array_equal(M.t, m.t)
    np.testing.assert_equal(M.boundaries, m.boundaries)
    np.testing.assert_equal(M.subdomains, m.subdomains)


def test_load_npy_missing(tmp_path):
    with pytest.raises(FileNotFoundError):
        MeshTri.load_npy(tmp_path / "does_not_exist")


def test_meshtri_adaptive_refine_boundaries():
    m = MeshTri().refined(2).with_defaults()
    tests = {
        'left': lambda x: x[0] == 0,
        'right': lambda x: x[0] == 1,
        'bottom': lambda x: x[1] == 0,
        'top': lambda x: x[1] == 1,
    }
    for _ in range(3):
        # refine elements touching the left boundary only
        m = m.refined(m.f2t[0, m.boundaries['left']])
        for name, test in tests.items():
            np.testing.assert_array_equal(m.boundaries[name],
                                          m.facets_satisfying(test))


def test_meshtet_adaptive_refine_boundaries():
    m = MeshTet().refined(2).with_defaults()
    tests = {
        'left': lambda x: x[0] == 0,
        'right': lambda x: x[0] == 1,
        'bottom': lambda x: x[1] == 0,
        'top': lambda x: x[1] == 1,
        'front': lambda x: x[2] == 0,
        'back': lambda x: x[2] == 1,
    }
    for _ in range(3):
        # refine elements touching the left boundary only
        m = m.refined(m.f2t[0, m.boundaries['left']])
        for name, test in tests.items():
            np.testing.assert_array_equal(m.boundaries[name],
                                          m.facets_satisfying(test))


def test_meshtet_adaptive_refine_interface():
    # interior facets on the plane x = 0.5 are also tracked
    m = MeshTet().refined(2).with_boundaries({
        'interface': lambda x: np.isclose(x[0], 0.5),
    }, boundaries_only=False)
    for _ in range(2):
        m = m.refined(m.f2t[0, m.boundaries['interface'][:4]])
        np.testing.assert_array_equal(
            m.boundaries['interface'],
            m.facets_satisfying(lambda x: np.isclose(x[0], 0.5)),
        )


def test_meshtri_adaptive_refine_partial_boundary():
    m = MeshTri.init_circle(3).with_boundaries({
        'upper': lambda x: x[1] > 0.3,
    })
    # refine elements next to the first three tagged facets
    M = m.refined(m.f2t[0, m.boundaries['upper'][:3]])
    assert np.isin(M.boundaries['upper'], M.boundary_facets()).all()
    # length of the tagged boundary is preserved
    length = lambda mesh, ix: np.sum(np.linalg.norm(
        mesh.p[:, mesh.facets[1, ix]] - mesh.p[:, mesh.facets[0, ix]],
        axis=0,
    ))
    assert abs(length(M, M.boundaries['upper'])
               - length(m, m.boundaries['upper'])) < 1e-12
    # at least the three facets are split, but not all of them
    assert (len(m.boundaries['upper']) + 3
            <= len(M.boundaries['upper'])
            < 2 * len(m.boundaries['upper']))

    
@pytest.mark.parametrize("nrefs", [1, 2])
def test_meshtet_uniform_refine_boundaries(nrefs):
    m = MeshTet().with_defaults().refined(nrefs)
    tests = {
        'left': lambda x: x[0] == 0,
        'right': lambda x: x[0] == 1,
        'bottom': lambda x: x[1] == 0,
        'top': lambda x: x[1] == 1,
        'front': lambda x: x[2] == 0,
        'back': lambda x: x[2] == 1,
    }
    for name, test in tests.items():
        np.testing.assert_array_equal(m.boundaries[name],
                                      m.facets_satisfying(test))


def test_meshtet_uniform_refine_partial_boundary():
    m = MeshTet.init_ball().with_boundaries({
        'upper': lambda x: x[2] > 0.3,
    })
    M = m.refined()
    # each tagged facet splits into four boundary facets
    assert len(M.boundaries['upper']) == 4 * len(m.boundaries['upper'])
    assert np.isin(M.boundaries['upper'], M.boundary_facets()).all()
    # area of the tagged boundary is preserved
    area = lambda mesh, ix: np.sum(np.linalg.norm(np.cross(
        mesh.p[:, mesh.facets[1, ix]] - mesh.p[:, mesh.facets[0, ix]],
        mesh.p[:, mesh.facets[2, ix]] - mesh.p[:, mesh.facets[0, ix]],
        axis=0,
    ), axis=0))

    assert abs(area(M, M.boundaries['upper'])
               - area(m, m.boundaries['upper'])) < 1e-12


@pytest.mark.parametrize(
    "method",
    ["remove_duplicate_nodes", "remove_unused_nodes"],
)
def test_remove_nodes_keeps_boundaries(method):
    m = MeshTri.init_tensor(np.linspace(0, 2, 5), np.linspace(0, 1, 3))
    # shuffle the nodes and prepend an unused duplicate of one of them
    perm = np.random.default_rng(0).permutation(m.nvertices)
    inv = np.argsort(perm)
    p = m.p[:, perm]
    m = MeshTri(np.hstack((p[:, [3]], p)), inv[m.t] + 1).with_boundaries(
        {'right': lambda x: x[0] == 2}
    )
    M = getattr(m, method)()
    assert len(M.boundaries['right']) == 2
    assert_array_equal(M.p[0, M.facets[:, M.boundaries['right']]], 2.)


def test_mesh_input_types():
    m = MeshTri()
    assert m.refined(np.int64(1)).nelements == 4 * m.nelements
    assert_array_equal(m.scaled(2).p, 2 * m.p)
    with pytest.raises(ValueError):
        m.translated((1.,))
    assert len(m.normalize_elements(False)) == 0
    assert_array_equal(m.normalize_elements(np.int64(1)), [1])
    assert_array_equal(m.normalize_nodes(np.int32(2)), [2])
    assert_array_equal(m.normalize_facets(np.int64(1)), [1])


def test_meshline_with_defaults():
    m = MeshLine().refined(2).with_defaults()
    assert set(m.boundaries) == {'left', 'right'}


@pytest.mark.parametrize(
    "m,ntrace,mtype",
    [
        (MeshTri().refined(2), 2, MeshLine),
        (MeshQuad().refined(2), 2, MeshLine),
        (MeshTet().refined(1), 3, MeshTri),
        (MeshHex().refined(1), 4, MeshQuad),
    ]
)
def test_boundary_tags(m, ntrace, mtype):
    m = m.with_defaults()
    names = list(m.boundaries)
    basis, y = m.boundary_tags()
    assert isinstance(basis.mesh, mtype)
    assert basis.mesh.t.shape[0] == ntrace
    assert len(y) == basis.N == len(m.boundary_facets())
    # each trace element has the value of its boundary
    mid = basis.mesh.p[:, basis.mesh.t].mean(axis=1)
    for i, k in enumerate(names):
        fmid = m.p[:, m.facets[:, m.boundaries[k]]].mean(axis=1)
        sel = np.nonzero(y == i + 1)[0]
        assert len(sel) == len(m.boundaries[k])
        assert_array_equal(np.sort(mid[:, sel].round(8), axis=1),
                           np.sort(fmid.round(8), axis=1))
    # only the given boundaries
    basis, y = m.boundary_tags(names[1:2])
    assert len(y) == len(m.boundaries[names[1]])
    assert (y == 1).all()


def test_boundary_tags_untagged_interior():
    m = MeshTri().refined(3).with_boundaries({'left': lambda x: x[0] == 0})
    inner = m.facets_satisfying(lambda x: x[0] == .5, boundaries_only=False)
    m = m.with_boundaries({'inner': inner}, boundaries_only=False)
    basis, y = m.boundary_tags()
    nb = len(m.boundary_facets())
    assert len(y) == nb + len(inner)
    assert (y == 0).sum() == nb - len(m.boundaries['left'])
    assert (y == 2).sum() == len(inner)


def test_subdomain_tags():
    m = MeshTet().refined(2).with_subdomains({
        'a': lambda x: x[0] < .5,
        'b': lambda x: x[1] < .5,
    })
    basis, y = m.subdomain_tags()
    assert basis.N == m.nelements
    # 'b' overrides 'a'
    assert_array_equal(np.nonzero(y == 2)[0], m.subdomains['b'])
    assert_array_equal(np.nonzero(y == 1)[0],
                       np.setdiff1d(m.subdomains['a'], m.subdomains['b']))
    assert (y[np.setdiff1d(np.arange(m.nelements),
                           np.union1d(m.subdomains['a'],
                                      m.subdomains['b']))] == 0).all()
    basis, y = m.subdomain_tags(['a'])
    assert_array_equal(np.nonzero(y)[0], m.subdomains['a'])


def test_tags_plot():
    from skfem.visuals.web import plot
    m = MeshTri().refined(2).with_defaults()
    assert plot(*m.boundary_tags()).payload['dim'] == 1
    assert plot(*m.with_subdomains(
        {'a': lambda x: x[0] < .5}).subdomain_tags()).html()


def _tag_mesh(m):
    """Tag a boundary, an oriented interior boundary and a subdomain."""
    return (m.with_boundaries({'left': lambda x: np.isclose(x[0], 0)})
             .with_boundaries({
                 'mid': m.facets_satisfying(lambda x: np.isclose(x[0], .5),
                                            normal=np.eye(m.dim())[0]),
             }, boundaries_only=False)
             .with_subdomains({'a': lambda x: x[1] < .5}))


def _check_tags(m):
    from skfem.generic_utils import OrientedBoundary
    assert_array_equal(np.sort(np.asarray(m.boundaries['left'])),
                       m.facets_satisfying(lambda x: np.isclose(x[0], 0),
                                           boundaries_only=True))
    assert_array_equal(np.sort(np.asarray(m.boundaries['mid'])),
                       m.facets_satisfying(lambda x: np.isclose(x[0], .5)))
    assert_array_equal(np.sort(m.subdomains['a']),
                       m.elements_satisfying(lambda x: x[1] < .5))
    assert isinstance(m.boundaries['mid'], OrientedBoundary)
    # the traces are taken from the left, i.e. the normals point to +x
    n = FacetBasis(m, type(m).elem(), facets='mid').normals
    np.testing.assert_allclose(np.asarray(n)[0], 1.)


TAGGED_MESHES = [
    MeshTri().refined(1),
    MeshQuad().refined(1),
    MeshTet().refined(1),
    MeshHex().refined(1),
    MeshTri2.from_mesh(MeshTri().refined(1)),
    MeshQuad2.from_mesh(MeshQuad().refined(1)),
    MeshTet2.from_mesh(MeshTet().refined(1)),
    MeshHex2.from_mesh(MeshHex().refined(1)),
]


@pytest.mark.parametrize("m", TAGGED_MESHES)
def test_refined_keeps_tags_and_orientation(m):
    m = _tag_mesh(m)
    _check_tags(m)
    _check_tags(m.refined())
    _check_tags(m.refined(2))
    if isinstance(m, (MeshTri, MeshTet, MeshTri2, MeshTet2)):
        _check_tags(m.refined(np.arange(0, m.nelements, 3)))
        _check_tags(m.refined(np.arange(0, m.nelements, 3))
                    .refined(np.arange(0, m.nelements, 2)))


@pytest.mark.parametrize("m", TAGGED_MESHES[:4])
def test_restrict_and_remove_nodes_keep_orientation(m):
    m = _tag_mesh(m)
    _check_tags(m.refined().restrict(lambda x: x[1] < .75))
    _check_tags(m.remove_unused_nodes())
    _check_tags(m.remove_duplicate_nodes())


@pytest.mark.parametrize("m", TAGGED_MESHES[:4])
def test_save_load_keeps_orientation(m, tmp_path):
    from skfem.io.json import to_file, from_file
    m = _tag_mesh(m)
    m.save_npz(tmp_path / "mesh.npz")
    _check_tags(type(m).load_npz(tmp_path / "mesh.npz"))
    m.save_npy(tmp_path / "npy")
    _check_tags(type(m).load_npy(tmp_path / "npy"))
    to_file(m, tmp_path / "mesh.json")
    _check_tags(from_file(tmp_path / "mesh.json"))
    _check_tags(type(m).from_dict(m.to_dict()))


def test_replace_keeps_topology_cache():
    m = MeshTet().refined(2)
    m.facets, m.edges, m.f2t
    m2 = (m.with_boundaries({'left': lambda x: x[0] == 0})
           .with_subdomains({'a': lambda x: x[0] < .5})
           .with_paths({'a': lambda x: (x[0] == 0) & (x[1] == 0)})
           .translated((1., 0., 0.)))
    for attr in ('_facets', '_t2f', '_f2t', '_edges', '_t2e'):
        assert getattr(m2, attr) is getattr(m, attr)


def test_restrict_without_tags_skips_facets():
    m = MeshTet().refined(2)
    m.restrict(lambda x: x[0] < .5)
    # the facets of the original mesh were not needed
    assert '_facets' not in m.__dict__


def test_adaptive_tet_keeps_subdomains():
    from skfem import ElementTetP0

    def moments(m, name):
        basis = Basis(m, ElementTetP0(), elements=name)
        return np.array([Functional(lambda w: 1. + 0. * w.x[0])
                         .assemble(basis)]
                        + [Functional(lambda w, i=i: w.x[i])
                           .assemble(basis) for i in range(3)])

    # note: the plane z = .5 is not conforming in this mesh
    m = MeshTet().refined(2).with_subdomains({
        'a': lambda x: x[0] < .5,
        'b': lambda x: x[2] > .5,
    })
    expected = {k: moments(m, k) for k in m.subdomains}
    for _ in range(3):
        m = m.refined(m.elements_satisfying(
            lambda x: np.linalg.norm(x, axis=0) < .6))
        # bisection keeps the volume and the centroid of each subdomain
        for k in m.subdomains:
            np.testing.assert_allclose(moments(m, k), expected[k])
        assert_array_equal(m.subdomains['a'],
                           m.elements_satisfying(lambda x: x[0] < .5))


@pytest.mark.parametrize(
    "m,marked",
    [
        (MeshTet().refined(1), None),
        (MeshTet().refined(1), np.arange(3)),
        (MeshTri().refined(1), np.arange(3)),
        (MeshHex().refined(1), None),
        (MeshQuad().refined(1), None),
        (MeshTet2.from_mesh(MeshTet().refined(1)), None),
        (MeshLine().refined(2), np.arange(2)),
    ]
)
def test_refined_skip_tags(m, marked, caplog):
    m = m.with_defaults().with_subdomains({'a': lambda x: x[0] < .5})
    if m.dim() == 3:
        m = m.with_paths({'p': lambda x: (x[0] == 0) & (x[1] == 0)})
    args = (1,) if marked is None else (marked,)
    full = m.refined(*args)
    assert full.boundaries and full.subdomains
    for kw in ('skip_boundaries', 'skip_subdomains', 'skip_paths'):
        caplog.clear()
        r = m.refined(*args, **{kw: True})
        # the requested tags are dropped without warning
        assert "invalidated" not in caplog.text
        assert bool(r.boundaries) == (kw != 'skip_boundaries')
        assert bool(r.subdomains) == (kw != 'skip_subdomains')
        if m.dim() == 3:
            assert bool(r.paths) == (kw != 'skip_paths')
        # the others are as without skipping
        for name in ('boundaries', 'subdomains', 'paths'):
            if getattr(r, name):
                for k in getattr(r, name):
                    assert_array_equal(getattr(r, name)[k],
                                       getattr(full, name)[k])
        # the original mesh is untouched
        assert m.boundaries and m.subdomains


def test_meshline_uniform_refine_keeps_subdomains():
    m = (MeshLine(np.linspace(0, 1, 5))
         .with_subdomains({'a': lambda x: x[0] < .5}))
    for r in (m.refined(), m.refined(3)):
        assert_array_equal(r.subdomains['a'],
                           r.elements_satisfying(lambda x: x[0] < .5))
        # element orientation is kept
        assert (r.p[0, r.t[1]] > r.p[0, r.t[0]]).all()


def test_meshline_adaptive_refine_keeps_subdomains():
    sdef = {
        'a': lambda x: x[0] < .5,
        'b': lambda x: x[0] > .5,
    }
    m = MeshLine(np.linspace(0, 1, 5)).with_subdomains(sdef)
    for marked in (
        [],
        [2, 0, 2],
        np.array([True, False, True, False, False, True]),
        lambda mesh: mesh.elements_satisfying(lambda x: x[0] < .6),
        lambda mesh: np.arange(mesh.nelements),
    ):
        ix = marked(m) if callable(marked) else marked
        m = m.refined(ix)
        for name, cond in sdef.items():
            assert_array_equal(m.subdomains[name],
                               m.elements_satisfying(cond))
        # element orientation is kept
        assert (m.p[0, m.t[1]] > m.p[0, m.t[0]]).all()


def test_untagged_mesh_has_no_tags():
    for m in (MeshTri(), MeshTri().refined(1), MeshTet()):
        assert m.boundaries is None
        assert m.subdomains is None
        assert m.paths is None
    m = MeshTri().with_defaults()
    assert set(m.boundaries) == {'left', 'right', 'bottom', 'top'}
    assert m.subdomains is None


QUADRATIC = [MeshTri2, MeshQuad2, MeshTet2, MeshHex2]


def _curved(mtype):
    """A quadratic mesh of the unit square/cube with curved interior."""
    m = mtype().refined(1)
    p = m.doflocs.copy()
    p[1] += .1 * np.sin(np.pi * p[0]) * np.sin(np.pi * p[1])
    m = mtype(p, m.t)
    return m.with_boundaries({'left': lambda x: x[0] == 0.,
                              'right': lambda x: x[0] == 1.})


def _volume(m):
    return Functional(lambda w: 1. + 0. * w.x[0]).assemble(Basis(m, m.elem()))


@pytest.mark.parametrize("mtype", QUADRATIC)
def test_quadratic_join(mtype):
    m = _curved(mtype)
    # mirror: the facets of a translated MeshTet2 would not match
    with pytest.warns(UserWarning, match='remove_dup'):
        M = m + m.mirrored(tuple(np.eye(m.dim())[0]))
    J = M.remove_duplicate_nodes()
    # the parts are connected and the geometry is unchanged
    assert_almost_equal(_volume(J), 2 * _volume(m))
    assert J.nfacets == 2 * m.nfacets - len(m.boundaries['left'])
    assert J.doflocs.shape[1] == J.dofs.N
    assert_array_equal(J.doflocs[:, J.dofs.element_dofs],
                       M.doflocs[:, M.dofs.element_dofs])
    # no duplicates among the vertices
    assert J.nvertices == len(np.unique(J.p[:, :J.nvertices], axis=1).T)


@pytest.mark.parametrize("mtype", QUADRATIC)
@pytest.mark.parametrize("method", ["remove_unused_nodes",
                                    "remove_duplicate_nodes"])
def test_quadratic_remove_nodes(mtype, method):
    m = _curved(mtype)
    M = getattr(m, method)()
    assert_almost_equal(_volume(M), _volume(m))
    for k in ('left', 'right'):
        b, B = m.boundaries[k], M.boundaries[k]
        assert_array_equal(
            np.unique(M.doflocs[:, M.dofs.get_facet_dofs(B).all()], axis=1),
            np.unique(m.doflocs[:, m.dofs.get_facet_dofs(b).all()], axis=1),
        )


@pytest.mark.parametrize("mtype", QUADRATIC)
def test_quadratic_restrict(mtype):
    m = _curved(mtype)
    ix = np.arange(1, m.nelements, 2)
    parts = m.restrict(ix), m.remove_elements(ix)
    assert_array_equal(parts[0].doflocs[:, parts[0].dofs.element_dofs],
                       m.doflocs[:, m.dofs.element_dofs[:, ix]])
    assert_almost_equal(sum(map(_volume, parts)), _volume(m))


def test_quadratic_join_mismatch():
    m = MeshTri2().refined(1)
    p = m.doflocs.copy()
    # move the midpoints of the facets on the left boundary
    p[0, m.dofs.facet_dofs[0, m.facets_satisfying(lambda x: x[0] == 0.)]] += .01
    M = MeshTri2(p, m.t).translated((1., 0.))
    with pytest.warns(UserWarning, match='remove_dup'):
        M = m + M
    with pytest.warns(UserWarning, match='do not match'):
        M.remove_duplicate_nodes()


@pytest.mark.filterwarnings("ignore:The joined meshes")
def test_remove_duplicate_nodes_tolerance():
    m = MeshTri().refined(1)
    M = m + MeshTri(m.p + np.array([[1. + 4e-16], [0.]]), m.t)
    assert M.remove_duplicate_nodes().nvertices == 15
    assert M.remove_duplicate_nodes(tol=0.).nvertices == 18
    # relative to the size: nothing is merged in a tiny mesh
    assert m.scaled(1e-12).remove_duplicate_nodes().nvertices == 9
    # close values are not separated by rounding
    x = 1. / 2 ** 9
    M = m + MeshTri(m.p + np.array([[1. + x], [0.]]), m.t)
    M = M + MeshTri(m.p + np.array([[2. + x - 4e-16], [0.]]), m.t)
    assert M.remove_duplicate_nodes().nvertices == 9 + 15


def test_join_different_types():
    for m1, m2 in [(MeshTri(), MeshTri2()), (MeshTri2(), MeshTri()),
                   (MeshTet(), MeshTet2()), (MeshTri(), MeshQuad())]:
        with pytest.raises(TypeError, match='same type'):
            m1 + m2


def test_dg_mesh_nodes():
    m = MeshQuad1DG.init_tensor(np.linspace(0, 1, 4), np.linspace(0, 1, 4),
                                periodic=[0])
    M = m.restrict(np.arange(3))
    assert_almost_equal(Basis(M, ElementQuad0()).dx.sum(), 1. / 3)
    with pytest.raises(NotImplementedError):
        m.remove_duplicate_nodes()
