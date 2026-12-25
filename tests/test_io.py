"""Tests for the native mesh readers and writers skfem.io.gmsh/vtk."""

import base64
import io
import re
import struct
import warnings
import zlib
from pathlib import Path

import numpy as np
import pytest
from numpy.testing import assert_allclose, assert_array_equal

from skfem.mesh import (Mesh, MeshTri, MeshTri1, MeshTri2, MeshQuad,
                        MeshQuad1, MeshQuad2, MeshTet, MeshTet2, MeshHex,
                        MeshHex2, MeshLine)
from skfem.generic_utils import OrientedBoundary
from skfem.io import gmsh, vtk


MESH_PATH = Path(__file__).parents[1] / 'docs' / 'examples' / 'meshes'


def _oriented(b):
    return isinstance(b, OrientedBoundary) and np.any(b.ori)


def _assert_same(m1, m2):
    assert type(m1) is type(m2)
    assert_allclose(m1.doflocs, m2.doflocs, atol=1e-14)
    assert_array_equal(m1.t, m2.t)
    for attr in ('subdomains', 'boundaries', 'paths'):
        a = getattr(m1, attr) or {}
        b = getattr(m2, attr) or {}
        assert a.keys() == b.keys(), attr
        for key in a:
            assert_array_equal(np.sort(a[key]), np.sort(b[key]))
            assert _oriented(a[key]) == _oriented(b[key]), key
            if _oriented(a[key]):
                assert_array_equal(a[key].ori[np.argsort(a[key])],
                                   b[key].ori[np.argsort(b[key])])


def _tagged(m):
    """Overlapping and empty subdomains, an interior boundary with mixed
    orientation, a boundary sharing its facets, and a path."""
    if m.dim() == 1:
        return (m.with_subdomains({'left': lambda x: x[0] < .5})
                .with_boundaries({'a': lambda x: x[0] == 0}))
    m = (m.with_subdomains({'left': lambda x: x[0] < .5,
                            'low': lambda x: x[1] < .5,
                            'empty': lambda x: x[0] > 9})
         .with_boundaries({'outer': lambda x: x[0] == 0}))
    mid = m.facets_satisfying(lambda x: np.isclose(x[0], .5))
    ori = (np.arange(len(mid)) % 2) * (m.f2t[1, mid] != -1)
    m = m.with_boundaries({'mid': OrientedBoundary(mid, ori), 'same': mid})
    if m.dim() == 3:
        m = m.with_paths({'axis': lambda x: (np.isclose(x[1], .5)
                                             & np.isclose(x[2], .5))})
    return m


MESHES = [
    MeshTri().refined(2),
    MeshTri2.init_circle(),
    MeshQuad().refined(2),
    MeshQuad2().refined(1),
    MeshTet().refined(1),
    MeshTet2().refined(1),
    MeshHex().refined(1),
    MeshHex2().refined(1),
    MeshLine().refined(3),
]

FORMATS = [
    (gmsh, '.msh', {}),
    (vtk, '.vtu', {}),
    (vtk, '.vtu', {'compression': None}),
    (vtk, '.vtu', {'binary': False}),
    (vtk, '.vtk', {}),
    (vtk, '.vtk', {'binary': False}),
]


@pytest.mark.parametrize('m', MESHES, ids=lambda m: type(m).__name__)
@pytest.mark.parametrize('module, ext, kwargs', FORMATS,
                         ids=lambda x: str(x) if not hasattr(x, '__name__')
                         else x.__name__.split('.')[-1])
def test_roundtrip(tmp_path, m, module, ext, kwargs):
    m = _tagged(m)
    point_data = {'x': m.doflocs[0], 'v': m.doflocs.T.copy()}
    cell_data = {'c': np.arange(m.nelements, dtype=np.float64),
                 'i': np.arange(m.nelements)}
    path = tmp_path / ('mesh' + ext)
    module.save(path, m, point_data, cell_data, **kwargs)
    m2, pdata, cdata = module.load(path)
    _assert_same(m, m2)
    assert set(pdata) == {'x', 'v'} and set(cdata) == {'c', 'i'}
    assert_allclose(pdata['x'], point_data['x'])
    assert_allclose(np.reshape(pdata['v'], point_data['v'].shape),
                    point_data['v'])
    assert_allclose(cdata['c'], cell_data['c'])
    assert_allclose(cdata['i'], cell_data['i'])
    # the methods of Mesh and file objects
    method = 'gmsh' if module is gmsh else 'vtk'
    buf = io.BytesIO()
    getattr(m, 'save_' + method)(buf)
    buf.seek(0)
    _assert_same(m, getattr(type(m), 'load_' + method)(buf))
    buf.seek(0)
    _assert_same(m, getattr(Mesh, 'load_' + method)(buf))


@pytest.mark.parametrize('m', MESHES[:-1], ids=lambda m: type(m).__name__)
def test_msh_contents(tmp_path, m):
    m = _tagged(m)
    path = tmp_path / 'mesh.msh'
    m.save_gmsh(path)
    text = path.read_text()
    assert text.startswith('$MeshFormat\n4.1 0 8\n$EndMeshFormat\n')
    assert 'ElementData' not in text  # the tags are physical groups
    names, physical, _, elements, _ = gmsh._parse(path.read_bytes())
    dim = m.dim()
    assert {v for (d, _), v in names.items() if d == dim} == set(
        m.subdomains)
    assert {v for (d, _), v in names.items() if d == dim - 1} == set(
        m.boundaries)
    if dim == 3:
        assert {v for (d, _), v in names.items() if d == 1} == set(m.paths)
    # one block per entity: elements are grouped by their set of subdomains
    member = np.zeros((m.nelements, len(m.subdomains)), dtype=bool)
    for i, ix in enumerate(m.subdomains.values()):
        member[ix, i] = True
    blocks = [b for b in elements[1] if b[0] == dim]
    assert len(blocks) == len(np.unique(member, axis=0))


def test_outward_normals(tmp_path):
    """Boundary facets are written with outward normals."""
    m = MeshTet().refined(1).with_boundaries({'all': lambda x: x[0] > -1})
    path = tmp_path / 'mesh.msh'
    m.save_gmsh(path)
    from skfem.io._common import facet_orientation, read_bytes
    names, physical, (points, tags), elements, _ = gmsh._parse(
        read_bytes(path))
    tri = [b for b in elements[1] if b[2] == 2][0]
    facets = tri[4] - 1
    ix = m.boundaries['all']
    from skfem.io._common import match
    found = match(m.facets, facets)
    assert_array_equal(np.sort(found), np.sort(ix))
    assert not np.any(facet_orientation(m, found, facets))
    normals = np.cross((points[facets[:, 1]] - points[facets[:, 0]]),
                       (points[facets[:, 2]] - points[facets[:, 0]]))
    mid = points[facets].mean(axis=1) - .5
    assert np.all(np.sum(normals * mid, axis=1) > 0)


FIXTURES = sorted(p for p in MESH_PATH.glob('*.msh')
                  if p.name != 'mixedtriquad.msh')


def _canonical(m, boundaries_only_v22=False):
    """Elements, subdomains, boundaries (with the element on the side
    ``ori``) and paths by the coordinates of their vertices."""
    def key(ix):
        return tuple(sorted(map(tuple, m.p[:, ix].T.round(12).tolist())))

    elements = [key(c) for c in m.t.T]
    out = {'elements': sorted(elements)}
    for k, v in (m.subdomains or {}).items():
        out['s:' + k] = sorted(elements[i] for i in v)
    for k, v in (m.boundaries or {}).items():
        ori = (v.ori if isinstance(v, OrientedBoundary)
               else np.zeros(len(v), dtype=int))
        out['b:' + k] = sorted((key(m.facets[:, f]),
                                elements[m.f2t[o, f]])
                               for f, o in zip(np.asarray(v), ori)
                               if not boundaries_only_v22
                               or m.f2t[1, f] == -1)
    return out


@pytest.mark.parametrize('path', FIXTURES, ids=lambda p: p.name)
def test_fixtures_vs_meshio(path):
    """Agrees with the deprecated meshio path up to the numbering, except
    that MSH 2.2 files keep interior facets and quadratic meshes have their
    boundaries."""
    pytest.importorskip('meshio')
    with pytest.warns(DeprecationWarning):
        m1 = Mesh.load(path)
    m2 = Mesh.load_gmsh(path)
    assert type(m1) is type(m2)
    v2 = path.read_bytes()[:40].split()[1].startswith(b'2')
    a, b = _canonical(m1), _canonical(m2, boundaries_only_v22=v2)
    for k in a:
        assert a[k] == b[k], k


def test_orientation_fixtures():
    """Divergence theorem over the oriented boundaries."""
    from skfem import FacetBasis, ElementTriP1, ElementTetP1, Functional
    from skfem.helpers import dot
    for name, volume, elem in [('oriented_squares.msh', .2 ** 2,
                                ElementTriP1()),
                               ('cube_oriented_sub.msh', .5 ** 3,
                                ElementTetP1())]:
        with warnings.catch_warnings():
            warnings.simplefilter('ignore', UserWarning)
            m = Mesh.load_gmsh(MESH_PATH / name)
        for k in m.boundaries:
            fbasis = FacetBasis(m, elem, facets=k)
            vol = Functional(
                lambda w: dot(w.x / m.dim(), w.n)).assemble(fbasis)
            assert_allclose(vol, volume, atol=1e-10)


def test_mixed_mesh():
    path = MESH_PATH / 'mixedtriquad.msh'
    with pytest.raises(ValueError, match='Mixed'):
        Mesh.load_gmsh(path)
    tri = MeshTri.load_gmsh(path)
    quad = MeshQuad.load_gmsh(path)
    assert type(tri) is MeshTri1 and type(quad) is MeshQuad1
    # the parts share the numbering of the nodes
    assert_array_equal(tri.p, quad.p)
    assert len(tri.boundaries['boundary']) > 0
    assert len(quad.boundaries['boundary']) > 0
    assert len(np.intersect1d(tri.t, quad.t)) > 0


def test_quadratic_fixtures():
    m2 = Mesh.load_gmsh(MESH_PATH / 'quadratic_tri.msh')
    assert type(m2) is MeshTri2
    m1 = MeshTri1.load_gmsh(MESH_PATH / 'quadratic_tri.msh')
    assert type(m1) is MeshTri1
    assert m1.p.shape[1] == m2.nvertices
    assert_array_equal(m1.p, m2.p[:, :m2.nvertices])
    with pytest.raises(ValueError, match='order'):
        MeshTri2.load_gmsh(MESH_PATH / 'square.msh')


def _msh22(elements, names='', nodes=None):
    nodes = nodes or ['1 0 0 0', '2 1 0 0', '3 0 1 0', '4 1 1 0']
    return ('$MeshFormat\n2.2 0 8\n$EndMeshFormat\n'
            + ('$PhysicalNames\n{}\n{}$EndPhysicalNames\n'.format(
                names.count('\n'), names) if names else '')
            + '$Nodes\n{}\n{}\n$EndNodes\n'.format(len(nodes),
                                                   '\n'.join(nodes))
            + '$Elements\n{}\n{}\n$EndElements\n'.format(len(elements),
                                                         '\n'.join(elements)))


def test_msh22_groups():
    """Unnamed groups, interior facets, elements repeated per group."""
    text = _msh22(['1 1 2 7 1 2 3',          # interior facet, unnamed
                   '2 1 2 5 1 1 2',          # facet in "bottom"
                   '3 2 2 6 1 1 2 3',
                   '4 2 2 6 1 2 4 3',
                   '5 2 2 8 1 2 4 3'],       # the same element in group 8
                  names='1 5 "bottom"\n2 6 "domain"\n')
    m = Mesh.load_gmsh(io.BytesIO(text.encode()))
    assert type(m) is MeshTri1 and m.nelements == 2
    assert_array_equal(m.subdomains['domain'], [0, 1])
    assert_array_equal(m.subdomains['8'], [1])
    assert_array_equal(np.sort(m.facets[:, m.boundaries['bottom'][0]]),
                       [0, 1])
    assert_array_equal(np.sort(m.facets[:, m.boundaries['7'][0]]), [1, 2])


def test_msh_errors():
    with pytest.raises(ValueError, match='version'):
        Mesh.load_gmsh(io.BytesIO(b'$MeshFormat\n3.0 0 8\n$EndMeshFormat\n'))
    with pytest.raises(NotImplementedError, match='Periodic'):
        Mesh.load_gmsh(io.BytesIO(_msh22(['1 2 2 0 1 1 2 3']).encode()
                                  + b'$Periodic\n0\n$EndPeriodic\n'))
    # a facet that is not a facet of the mesh
    with pytest.raises(ValueError, match='not facets'):
        Mesh.load_gmsh(io.BytesIO(_msh22(['1 1 2 5 1 1 4',
                                          '2 2 2 0 1 1 2 3',
                                          '3 2 2 0 1 2 4 3']).encode()))
    # unsupported elements
    with pytest.raises(ValueError, match='not supported'):
        Mesh.load_gmsh(io.BytesIO(_msh22(
            ['1 6 2 0 1 1 2 3 4 5 6'],
            nodes=['1 0 0 0', '2 1 0 0', '3 0 1 0', '4 0 0 1', '5 1 0 1',
                   '6 0 1 1']).encode()))
    with pytest.raises(TypeError):
        Mesh.load_gmsh(1.0)


def test_msh_ignored_groups():
    text = _msh22(['1 15 2 9 1 1', '2 2 2 0 1 1 2 3'],
                  names='0 9 "corner"\n')
    with pytest.warns(UserWarning, match='corner'):
        m = Mesh.load_gmsh(io.BytesIO(text.encode()))
    assert m.boundaries is None or 'corner' not in m.boundaries


def _msh41_binary(size_t, big):
    """Two triangles and a tagged edge, by hand."""
    e = '>' if big else '<'
    st = 'I' if size_t == 4 else 'Q'
    out = bytearray(b'$MeshFormat\n4.1 1 %d\n' % size_t)
    out += struct.pack(e + 'i', 1) + b'\n$EndMeshFormat\n'
    out += b'$PhysicalNames\n2\n1 5 "edge"\n2 6 "dom"\n$EndPhysicalNames\n'
    out += b'$Entities\n' + struct.pack(e + st * 4, 0, 1, 1, 0)
    out += struct.pack(e + 'i6d', 1, 0, 0, 0, 1, 0, 0)
    out += struct.pack(e + st + 'i' + st, 1, 5, 0)
    out += struct.pack(e + 'i6d', 1, 0, 0, 0, 1, 1, 0)
    out += struct.pack(e + st + 'i' + st, 1, 6, 0)
    out += b'\n$EndEntities\n$Nodes\n' + struct.pack(e + st * 4, 1, 4, 10, 40)
    out += struct.pack(e + 'iii' + st, 2, 1, 0, 4)
    out += struct.pack(e + st * 4, 40, 20, 30, 10)  # unordered tags
    out += struct.pack(e + '12d', 0, 1, 0, 1, 0, 0, 1, 1, 0, 0, 0, 0)
    out += b'\n$EndNodes\n$Elements\n' + struct.pack(e + st * 4, 2, 3, 1, 3)
    out += struct.pack(e + 'iii' + st, 1, 1, 1, 1)
    out += struct.pack(e + st * 3, 3, 10, 20)
    out += struct.pack(e + 'iii' + st, 2, 1, 2, 2)
    out += struct.pack(e + st * 8, 2, 10, 20, 30, 1, 10, 30, 40)
    out += b'\n$EndElements\n$Unknown\nwhatever\n$EndUnknown\n'
    return bytes(out)


@pytest.mark.parametrize('size_t', [4, 8])
@pytest.mark.parametrize('big', [False, True])
def test_msh41_binary(size_t, big):
    m = Mesh.load_gmsh(io.BytesIO(_msh41_binary(size_t, big)))
    assert type(m) is MeshTri1
    # nodes and elements in the order of their tags
    assert_allclose(m.p, [[0, 1, 1, 0], [0, 0, 1, 1]])
    assert_array_equal(m.t, [[0, 0], [2, 1], [3, 2]])
    assert_array_equal(m.subdomains['dom'], [0, 1])
    assert_array_equal(np.sort(m.facets[:, m.boundaries['edge'][0]]),
                       [0, 1])


def test_old_files():
    """Files written by the deprecated Mesh.save: tags are skfem:* data."""
    m = Mesh.load_gmsh(MESH_PATH / 'ex28.msh')
    assert set(m.subdomains) == {'fluid', 'solid'}
    assert 'heated' in m.boundaries
    m = Mesh.load_vtk(MESH_PATH / 'troublesome_mesh.vtk')
    assert type(m) is MeshTri1


@pytest.mark.parametrize('ext', ['.msh', '.vtk', '.vtu'])
def test_meshio_written(tmp_path, ext):
    pytest.importorskip('meshio')
    m = _tagged(MeshTet().refined(1))
    path = tmp_path / ('mesh' + ext)
    with pytest.warns(DeprecationWarning):
        m.save(path)
    m2 = (Mesh.load_gmsh if ext == '.msh' else Mesh.load_vtk)(path)
    _assert_same(m, m2)


def _vtu_appended(points, conn, offsets, types, header='UInt32',
                  compress=False):
    """Hand-written .vtu with raw appended data."""
    hdtype = {'UInt32': '<u4', 'UInt64': '<u8'}[header]
    arrays = [('Points', 'Float64', 3, points.astype('<f8')),
              ('connectivity', 'Int32', 1, conn.astype('<i4')),
              ('offsets', 'Int32', 1, offsets.astype('<i4')),
              ('types', 'UInt8', 1, types.astype('u1'))]
    blob = b''
    tags = {}
    for name, tpe, ncomp, arr in arrays:
        data = arr.tobytes()
        tags[name] = ('<DataArray type="{}" Name="{}" NumberOfComponents="{}"'
                      ' format="appended" offset="{}"/>'
                      .format(tpe, name, ncomp, len(blob)))
        if compress:
            c = zlib.compress(data)
            blob += np.array([1, len(data), len(data), len(c)],
                             dtype=hdtype).tobytes() + c
        else:
            blob += np.array([len(data)], dtype=hdtype).tobytes() + data
    return (
        '<?xml version="1.0"?>\n'
        '<VTKFile type="UnstructuredGrid" version="1.0" '
        'byte_order="LittleEndian" header_type="{}"{}>\n'
        '<UnstructuredGrid><Piece NumberOfPoints="{}" NumberOfCells="{}">\n'
        '<Points>{}</Points>\n<Cells>{}{}{}</Cells>\n'
        '</Piece></UnstructuredGrid>\n'
        '<AppendedData encoding="raw">\n_'
        .format(header,
                ' compressor="vtkZLibDataCompressor"' if compress else '',
                len(points), len(types), tags['Points'],
                tags['connectivity'], tags['offsets'], tags['types'])
    ).encode() + blob + b'\n</AppendedData>\n</VTKFile>\n'


@pytest.mark.parametrize('header', ['UInt32', 'UInt64'])
@pytest.mark.parametrize('compress', [False, True])
def test_vtu_appended_raw(header, compress):
    m = MeshTri().refined(2)
    points = np.hstack((m.p.T, np.zeros((m.p.shape[1], 1))))
    data = _vtu_appended(points, m.t.T.ravel(),
                         3 * np.arange(1, m.t.shape[1] + 1),
                         np.full(m.t.shape[1], 5),
                         header=header, compress=compress)
    _assert_same(m, Mesh.load_vtk(io.BytesIO(data)))


def test_vtu_separate_base64_header(tmp_path):
    """Inline binary data with the header encoded separately (VTK style)."""
    m = MeshTri().refined(1)
    path = tmp_path / 'mesh.vtu'
    m.save_vtk(path, compression=None)
    text = path.read_text()

    def reencode(match):
        raw = base64.b64decode(match.group(2))
        return match.group(1) + (base64.b64encode(raw[:8])
                                 + base64.b64encode(raw[8:])).decode() + '<'

    path.write_text(re.sub(r'(format="binary"[^>]*>)([^<]*)<', reencode,
                           text))
    _assert_same(m, Mesh.load_vtk(path))


def test_vtk51_and_lower_dimensional_cells(tmp_path):
    m = MeshQuad().refined(1)
    n = m.nelements
    lines = ['# vtk DataFile Version 5.1', 'title', 'ASCII',
             'DATASET UNSTRUCTURED_GRID',
             'POINTS {} float'.format(m.p.shape[1])]
    lines += ['{} {} 0'.format(*x) for x in m.p.T]
    # the quads and a line cell, which is ignored
    lines += ['CELLS {} {}'.format(n + 2, 4 * n + 2), 'OFFSETS vtktypeint64',
              ' '.join(map(str, list(4 * np.arange(n + 1)) + [4 * n + 2])),
              'CONNECTIVITY vtktypeint64']
    lines += [' '.join(map(str, row)) for row in m.t.T] + ['0 1']
    lines += ['CELL_TYPES {}'.format(n + 1)] + ['9'] * n + ['3']
    lines += ['CELL_DATA {}'.format(n + 1), 'SCALARS my%20data int 1',
              'LOOKUP_TABLE default'] + [str(i) for i in range(n + 1)]
    path = tmp_path / 'mesh.vtk'
    path.write_text('\n'.join(lines) + '\n')
    m2, _, cell_data = vtk.load(path)
    assert_array_equal(m2.t, m.t)
    assert_array_equal(cell_data['my data'], np.arange(n))


def test_vtk_errors(tmp_path):
    m = MeshTri()
    with pytest.raises(ValueError, match='rows'):
        m.save_vtk(tmp_path / 'a.vtu', point_data={'x': np.zeros(2)})
    with pytest.raises(ValueError, match='reserved'):
        m.save_vtk(tmp_path / 'a.vtu',
                   cell_data={'skfem:s:x': np.zeros(m.nelements)})
    with pytest.raises(ValueError, match='suffix'):
        m.save_vtk(tmp_path / 'a.xdmf')
    with pytest.raises(ValueError, match='UNSTRUCTURED_GRID'):
        Mesh.load_vtk(io.BytesIO(b'# vtk DataFile Version 4.2\nx\nASCII\n'
                                 b'DATASET STRUCTURED_POINTS\n'))


def test_wedges(tmp_path):
    from skfem.mesh import MeshWedge1
    with pytest.warns(DeprecationWarning):
        m = MeshWedge1()
    with pytest.raises(NotImplementedError):
        m.save_vtk(tmp_path / 'a.vtu')
    with pytest.raises(NotImplementedError):
        m.save_gmsh(tmp_path / 'a.msh')


def test_deprecations(tmp_path):
    pytest.importorskip('meshio')
    from skfem.io.meshio import from_meshio, to_meshio
    m = MeshTri()
    with pytest.warns(DeprecationWarning, match='14.0.0'):
        m.save(tmp_path / 'a.vtk')
    with pytest.warns(DeprecationWarning, match='14.0.0'):
        Mesh.load(tmp_path / 'a.vtk')
    with pytest.warns(DeprecationWarning):
        mio = to_meshio(m)
    with pytest.warns(DeprecationWarning):
        from_meshio(mio)
    # the new methods do not need meshio
    with warnings.catch_warnings():
        warnings.simplefilter('error')
        m.save_vtk(tmp_path / 'b.vtu')
        Mesh.load_vtk(tmp_path / 'b.vtu')


def test_without_meshio(tmp_path, monkeypatch):
    monkeypatch.setitem(__import__('sys').modules, 'meshio', None)
    m = _tagged(MeshHex().refined(1))
    m.save_gmsh(tmp_path / 'a.msh')
    _assert_same(m, MeshHex.load_gmsh(tmp_path / 'a.msh'))


def test_sampled_data_save(tmp_path):
    from skfem import Basis, ElementTriP2
    from skfem.visuals.data import sample
    m = MeshTri().refined(1)
    basis = Basis(m, ElementTriP2())
    d = sample(basis, basis.project(lambda x: x[0]))
    with warnings.catch_warnings():
        warnings.simplefilter('error')
        d.save(tmp_path / 'a.vtu')
    m2, point_data, _ = vtk.load(tmp_path / 'a.vtu')
    assert m2.nelements == d.ncells
    assert len(point_data) == len(d.point_data)


def test_isolated_nodes_dropped():
    """Nodes of point elements only, e.g. centers of circle arcs saved by
    Gmsh, are not vertices of the mesh."""
    text = ('$MeshFormat\n2.2 0 8\n$EndMeshFormat\n'
            '$Nodes\n5\n1 0 0 0\n2 1 0 0\n3 0 1 0\n4 9 9 0\n5 1 1 0\n'
            '$EndNodes\n$Elements\n4\n'
            '1 15 2 0 1 4\n'
            '2 15 2 0 2 1\n'
            '3 2 2 0 1 1 2 3\n'
            '4 2 2 0 1 2 5 3\n$EndElements\n'
            '$NodeData\n1\n"u"\n1\n0.0\n3\n0\n1\n5\n'
            '1 1.0\n2 2.0\n3 3.0\n4 4.0\n5 5.0\n$EndNodeData\n')
    m, point_data, _ = gmsh.load(io.BytesIO(text.encode()))
    assert m.nvertices == 4
    assert len(np.setdiff1d(np.arange(m.nvertices), m.t)) == 0
    assert_allclose(m.p, [[0, 1, 0, 1], [0, 0, 1, 1]])
    assert_allclose(point_data['u'], [1., 2., 3., 5.])


@pytest.mark.parametrize('nelems', [1, 2, 8])
@pytest.mark.parametrize('header', ['UInt32', 'UInt64'])
@pytest.mark.parametrize('separate', [False, True])
def test_vtu_base64_header(nelems, header, separate):
    """The base64 padding depends on the length of the data."""
    m = MeshTri().refined(1).restrict(np.arange(nelems))
    f = io.BytesIO()
    m.save_vtk(f, compression=None)
    hdtype = {'UInt32': '<u4', 'UInt64': '<u8'}[header]

    def reencode(match):
        raw = base64.b64decode(match.group(2))[8:]
        head = np.array([len(raw)], dtype=hdtype).tobytes()
        text = (base64.b64encode(head) + base64.b64encode(raw) if separate
                else base64.b64encode(head + raw))
        return match.group(1) + text + b'<'

    data = re.sub(rb'(format="binary"[^>]*>)([^<]*)<', reencode, f.getvalue())
    data = data.replace(b'header_type="UInt64"',
                        'header_type="{}"'.format(header).encode())
    _assert_same(m, Mesh.load_vtk(io.BytesIO(data)))


@pytest.mark.parametrize('attr,is_base64', [
    (b'', True),  # default of VTK
    (b' encoding="base64"', True),
    (b" encoding='base64'", True),
    (b" encoding = 'raw'", False),
])
def test_vtu_appended_encoding(attr, is_base64):
    m = MeshTri().refined(1)
    points = np.hstack((m.p.T, np.zeros((m.p.shape[1], 1))))
    data = _vtu_appended(points, m.t.T.ravel(),
                         3 * np.arange(1, m.nelements + 1),
                         np.full(m.nelements, 5))
    if is_base64:
        start = data.index(b'\n_') + 2
        end = data.index(b'\n</AppendedData>')
        head, blob, tail = data[:start], data[start:end], data[end:]
        # encode the arrays one by one and update the offsets
        offsets = [int(x) for x in re.findall(rb'offset="(\d+)"', head)]
        new = b''
        for a, b in zip(offsets, offsets[1:] + [len(blob)]):
            head = head.replace('offset="{}"'.format(a).encode(),
                                'offset="@{}"'.format(len(new)).encode())
            new += base64.b64encode(blob[a:b])
        data = head.replace(b'"@', b'"') + new + tail
    data = data.replace(b' encoding="raw"', attr)
    _assert_same(m, Mesh.load_vtk(io.BytesIO(data)))


@pytest.mark.parametrize('ext', ['.vtk', '.vtu', '.msh'])
def test_complex_data(tmp_path, ext):
    m = MeshTri()
    save = m.save_gmsh if ext == '.msh' else m.save_vtk
    with pytest.raises(ValueError, match='complex'):
        save(tmp_path / ('a' + ext), point_data={'u': 1j * m.p[0]})


@pytest.mark.parametrize('ext', ['.vtk', '.vtu'])
def test_tag_names_with_colons(tmp_path, ext):
    m = (MeshTet().refined(1)
         .with_subdomains({'a:b': lambda x: x[0] < .5, 'a:c:d': [0]})
         .with_boundaries({'a:b': lambda x: x[0] == 0., ':': [1]})
         .with_paths({'a:b': lambda x: (x[0] == 0.) & (x[1] == 0.)}))
    m.save_vtk(tmp_path / ('a' + ext))
    _assert_same(m, Mesh.load_vtk(tmp_path / ('a' + ext)))
