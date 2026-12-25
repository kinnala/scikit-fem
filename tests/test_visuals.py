from unittest import TestCase
import pytest

import matplotlib.pyplot as plt

from skfem.assembly import CellBasis
from skfem.mesh import (MeshTri, MeshQuad, MeshTet, MeshLine1, MeshTri2,
                        MeshQuad2)
from skfem.visuals.matplotlib import draw, plot, plot3
from skfem.visuals.svg import draw as drawsvg
from skfem.visuals.svg import plot as plotsvg


class CallDraw(TestCase):
    mesh_type = MeshTri

    def runTest(self):
        m = self.mesh_type()
        draw(m,
             aspect=1.1,
             facet_numbering=True,
             node_numbering=True,
             element_numbering=True)


class CallDrawQuad(CallDraw):
    mesh_type = MeshQuad


class CallDrawTet(CallDraw):
    mesh_type = MeshTet


class CallPlot(TestCase):
    mesh_type = MeshTri

    def runTest(self):
        m = self.mesh_type()
        plot(m, m.p[0])


class CallPlotQuad(CallPlot):
    mesh_type = MeshQuad


class CallPlotLine(CallPlot):
    mesh_type = MeshLine1


class CallPlot3(TestCase):
    mesh_type = MeshTri

    def runTest(self):
        m = self.mesh_type()
        plot3(m, m.p[0])


class CallPlotBasis(TestCase):
    mesh_type = MeshTri

    def runTest(self):
        m = self.mesh_type()
        basis = CellBasis(m, self.mesh_type.elem())
        y = basis.project(lambda x: x[0])
        plot(basis,
             y,
             nrefs=1,
             figsize=(4, 4),
             aspect=1.1,
             cmap=plt.get_cmap('viridis'),
             shading='gouraud',
             vmin=0,
             vmax=1,
             levels=3,
             colorbar=True)


class CallPlotBasisQuad(CallPlotBasis):
    mesh_type = MeshQuad


@pytest.mark.parametrize(
    "mtype",
    [
        MeshTri,
        MeshQuad,
        MeshTri2,
        MeshQuad2,
    ]
)
def test_call_svg_plot(mtype):
    m = mtype()
    svg = drawsvg(m, nrefs=2)
    basis = CellBasis(m, mtype.elem())
    svg_plot = plotsvg(basis, m.p[0], nrefs=2)


# ---------------------------------------------------------------------------
# skfem.visuals.data
# ---------------------------------------------------------------------------

import json  # noqa: E402

import numpy as np  # noqa: E402
from numpy.testing import assert_array_equal  # noqa: E402

from skfem import (Basis, ElementTriP1, ElementTriP2, ElementTriP0,  # noqa
                   ElementQuad2, ElementTetP2, ElementHex2, ElementVector,
                   ElementLineP2, ElementTriRT1, ElementTriMorley,
                   ElementHex1, ElementTriP1DG, ElementTetP1)
from skfem.mesh import MeshHex, MeshTri1DG, MeshWedge1  # noqa: E402
from skfem.visuals.data import sample, VisData  # noqa: E402


@pytest.mark.parametrize(
    "mesh,elem",
    [
        (MeshLine1().refined(2), ElementLineP2()),
        (MeshTri().refined(2), ElementTriP2()),
        (MeshQuad().refined(2), ElementQuad2()),
        (MeshTet().refined(1), ElementTetP2()),
        (MeshHex().refined(1), ElementHex2()),
        (MeshTri2.init_circle(1), ElementTriP2()),
        (MeshQuad2().refined(1), ElementQuad2()),
    ]
)
def test_sample_exact(mesh, elem):
    basis = Basis(mesh, elem)
    u = basis.project(lambda x: x[0] ** 2)
    d = sample(basis, {'u': u, 'g': (u, lambda w: w.grad)})
    assert isinstance(d, VisData)
    assert d.meta['nrefs'] == 1
    assert d.npoints == d.nelements * d.nloc
    assert d.ncells == d.nelements * d.nsub
    assert d.point_data['g'].shape == (d.npoints, mesh.dim())
    if not isinstance(mesh, (MeshTri2, MeshQuad2)):  # curved: projection
        np.testing.assert_allclose(d.point_data['u'], d.points[:, 0] ** 2,
                                   atol=1e-12)
        np.testing.assert_allclose(d.point_data['g'][:, 0],
                                   2 * d.points[:, 0], atol=1e-10)
    # coincident points are welded
    assert d.weld.max() + 1 < d.npoints or mesh.nelements == 1
    payload = json.loads(d.to_json())
    assert payload['nel'] == d.nelements
    assert [f['name'] for f in payload['fields']] == ['u', 'g']


def test_sample_curved_geometry():
    m = MeshTri2.init_circle(1)
    d = sample(m, nrefs=2)
    # all points of curved elements are inside the unit disk
    assert np.max(np.linalg.norm(d.points, axis=1)) <= 1 + 1e-12
    # some subdivision points lie on the circle (not only the vertices)
    on_circle = np.abs(np.linalg.norm(d.points, axis=1) - 1) < 1e-12
    assert np.sum(on_circle) > 2 * np.sum(
        np.abs(np.linalg.norm(m.p[:, :m.nvertices], axis=0) - 1) < 1e-12)


def test_sample_discontinuous():
    m = MeshTri().refined(2)
    basis = Basis(m, ElementTriP0())
    y = np.arange(m.nelements, dtype=np.float64)
    d = sample(basis, y)
    assert d.meta['nrefs'] == 0
    np.testing.assert_array_equal(d.point_data['u'],
                                  np.repeat(y, d.nloc))
    # also for elementwise values given on the mesh
    d2 = sample(m, y)
    np.testing.assert_array_equal(d2.point_data['u'], d.point_data['u'])


def test_sample_mesh_nodal():
    m = MeshTri().refined(2)
    d = sample(m, m.p[1], nrefs=2)
    np.testing.assert_allclose(d.point_data['u'], d.points[:, 1],
                               atol=1e-12)
    assert sample(m).fields == []


def test_sample_vector_composite():
    m = MeshTri().refined(2)
    b = Basis(m, ElementVector(ElementTriP2()) * ElementTriP1())
    d = sample(b, b.zeros())
    assert d.fields == ['u0', 'u1']
    assert d.field_shapes == {'u0': (2,), 'u1': ()}
    b1 = Basis(m, ElementVector(ElementTriP1()))
    b2 = Basis(m, ElementTriP1())
    d = sample(b1 * b2, (b1 * b2).zeros())
    assert d.fields == ['u0', 'u1']
    d = sample(b1, {'v': b1.zeros(), 'p': (b2, b2.ones())})
    np.testing.assert_allclose(d.point_data['p'], 1.)
    d = sample(Basis(m, ElementTriRT1()), Basis(m, ElementTriRT1()).zeros())
    assert d.field_shapes['u'] == (2,)
    d = sample(Basis(m, ElementTriMorley()),
               Basis(m, ElementTriMorley()).zeros())
    assert d.meta['nrefs'] == 1


def test_sample_subset_and_wedge():
    m = MeshTri().refined(2)
    d = sample(Basis(m, ElementTriP1(), elements=[0, 1, 2]), m.p[0])
    assert d.nelements == 3
    np.testing.assert_array_equal(np.unique(d.element), [0, 1, 2])
    d = sample(m, elements=[4, 5])
    assert d.nelements == 2
    d = sample(MeshWedge1(), MeshWedge1().p[0])
    assert d.cell_type == 'wedge'


def test_sample_dg_mesh():
    m = MeshTri1DG.init_tensor(np.linspace(0, 1, 4), np.linspace(0, 1, 4),
                               periodic=[0])
    d = sample(Basis(m, ElementTriP1DG()), m.p[0])
    assert d.points.shape[0] == 3 * m.nelements


def test_visdata_conversions(tmp_path):
    m = MeshHex().refined(1)
    b = Basis(m, ElementVector(ElementHex1()))
    d = sample(b, b.zeros())
    tris = d.boundary_triangles()
    # 6 sides x 4 quads x 2 triangles
    assert tris.shape == (48, 3)
    mesh = d.to_mesh()
    assert mesh.nelements == d.ncells
    d.save(str(tmp_path / 'out.vtk'))
    d2 = sample(MeshQuad().refined(1), MeshQuad().refined(1).p[0])
    assert d2.triangles().shape == (2 * d2.ncells, 3)


def test_refinterp_backwards_compatible():
    m = MeshTri().refined(2)
    b = Basis(m, ElementVector(ElementTriP2()))
    y = b.project(lambda x: np.array([x[0], 2 * x[1]]))
    M, Y = b.refinterp(y, nrefs=2)
    assert isinstance(M, MeshTri)
    assert len(Y) == 2 * M.nvertices
    np.testing.assert_allclose(Y[:M.nvertices], M.p[0], atol=1e-12)
    np.testing.assert_allclose(Y[M.nvertices:], 2 * M.p[1], atol=1e-12)
    M, Y = Basis(MeshTri2.init_circle(), ElementTriP2()).refinterp(
        MeshTri2.init_circle().p[0], nrefs=1)
    assert isinstance(M, MeshTri)


def test_default_backend():
    from skfem.visuals import set_default_backend, get_default_backend
    assert get_default_backend() == 'matplotlib'
    try:
        set_default_backend('svg')
        assert MeshTri().draw().svg.startswith('<svg')
    finally:
        set_default_backend('matplotlib')
    with pytest.raises(ModuleNotFoundError):
        set_default_backend('nonexistent')


@pytest.mark.parametrize("boundary_only", [None, True])
def test_web_subset_of_elements(boundary_only, monkeypatch):
    from skfem.visuals import web
    m = MeshTet().refined(3)
    sub = m.normalize_elements(lambda x: np.max(np.abs(x - .5), axis=0) < .3)
    basis = Basis(m, ElementTetP1(), elements=sub)
    if boundary_only is None:
        # just enough for the subset
        monkeypatch.setattr(web, 'MAX_CELLS_3D', len(sub))
    data = web.plot(basis, m.p[0], boundary_only=boundary_only).data
    elements = np.unique(data.element)
    assert set(elements) <= set(sub)
    if boundary_only:
        # touches the boundary of the subset, not of the mesh
        assert 0 < len(elements) < len(sub)
        full = sample(basis, m.p[0])
        assert len(data.boundary_triangles()) >= len(full.boundary_triangles())
    else:
        assert len(elements) == len(sub)
    # the whole mesh
    data = web.plot(m, boundary_only=True).data
    assert_array_equal(np.unique(data.element),
                       np.unique(m.f2t[0, m.boundary_facets()]))
    # no elements
    basis = Basis(m, ElementTetP1(), elements=np.array([], dtype=np.int64))
    p = web.plot(basis, m.p[0], boundary_only=boundary_only)
    assert p.data.nelements == 0
    p.html()


def test_web_strict_json():
    from skfem.visuals.web import plot
    m = MeshTri()
    u = m.p[0].copy()
    u[0] = np.nan
    p = plot(m, u, vmin=np.nan, vmax=np.float64(np.inf),
             clip_position=np.float32(.5))

    def fail(x):
        raise ValueError(x)

    options = json.loads(p.to_json(), parse_constant=fail)['options']
    assert options == {'vmin': None, 'vmax': None, 'clip_position': .5}


def test_web_fragment_escapes_id():
    from skfem.visuals.web import plot
    out = plot(MeshTri()).fragment('a"b</script>', include_viewer=False)
    assert 'id="a&quot;b&lt;/script&gt;"' in out
    assert out.count('</script>') == 2
    assert 'getElementById("a\\"b\\u003c/script\\u003e")' in out
    assert 'id="plot"' in plot(MeshTri()).fragment('plot')


def test_web_show_uri(tmp_path, monkeypatch):
    import webbrowser
    from skfem.visuals.web import plot
    uris = []
    monkeypatch.setattr(webbrowser, 'open', uris.append)
    monkeypatch.chdir(tmp_path)
    assert plot(MeshTri()).show('a #1?%.html') == 'a #1?%.html'
    assert uris == [(tmp_path / 'a #1?%.html').resolve().as_uri()]
    assert uris[0].endswith('a%20%231%3F%25.html')


def test_vedo(tmp_path, monkeypatch):
    pytest.importorskip('vedo')
    import tempfile
    import warnings
    from skfem.visuals.vedo import draw as vdraw, plot as vplot
    monkeypatch.setattr(tempfile, 'tempdir', str(tmp_path))
    m = MeshTri().refined(1).with_defaults().with_subdomains({'s': [0]})
    basis = Basis(m, ElementTriP2())
    with warnings.catch_warnings():
        warnings.simplefilter('error', DeprecationWarning)
        grid = vdraw(m, point_data={'z': m.p[0]})
        assert grid.ncells == m.nelements
        np.testing.assert_allclose(grid.pointdata['z'], m.p[0])
        assert grid.pointdata['skfem:b:left'].sum() == 3
        assert grid.pointdata['skfem:s:s'].sum() == 3
        assert 'u' in vdraw(sample(basis, basis.zeros())).pointdata.keys()
        assert 'z' in vplot(basis, basis.zeros()).pointdata.keys()
        assert vdraw(MeshTri2().with_defaults()).npoints == 9
    assert list(tmp_path.iterdir()) == []
