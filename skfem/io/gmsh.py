"""Gmsh MSH files.

Reads MSH 2.2 and 4.1, ASCII and binary, and writes MSH 4.1 ASCII.

Conventions
-----------
* Physical groups are the tags: groups of elements are subdomains, groups of
  facets are boundaries and, in 3D meshes, groups of lines are paths.  A
  group without a name is named by its tag, e.g. ``"11"``.  Groups of other
  dimensions (e.g. points of 2D and 3D meshes) are ignored with a warning.
* The nodes are ordered by their tags and the elements by their tags.  Nodes
  that are not nodes of the elements, e.g. geometry points saved as point
  elements, are dropped.
* The orientation of a boundary follows from the order of the vertices of
  its facets; see :mod:`skfem.io._common`.  The facets of quadratic meshes
  are matched by their corners, and are written as linear facets.
* Point data is written as ``$NodeData`` and cell data as ``$ElementData``;
  if a name has several time steps, the last one is read.
* The ``skfem:*`` element data written by the deprecated
  :meth:`~skfem.mesh.Mesh.save` is read as tags, as in :mod:`skfem.io.vtk`;
  it is not written.

"""

from typing import Dict, List, Optional, Tuple

import numpy as np
from numpy import ndarray

from skfem.io._common import (Cells, build, fields, mesh_cells,
                              oriented_facets, read_bytes, skfem_to_vtk,
                              vtk_to_skfem, write_bytes,
                              FACET_SHAPES, SHAPES)


# gmsh element type -> (shape, order, dim, number of nodes, supported)
GMSH_TYPES = {
    15: ('vertex', 1, 0, 1, True),
    1: ('line', 1, 1, 2, True),
    8: ('line', 2, 1, 3, True),
    2: ('tri', 1, 2, 3, True),
    9: ('tri', 2, 2, 6, True),
    3: ('quad', 1, 2, 4, True),
    10: ('quad', 2, 2, 9, True),
    4: ('tet', 1, 3, 4, True),
    11: ('tet', 2, 3, 10, True),
    5: ('hex', 1, 3, 8, True),
    12: ('hex', 2, 3, 27, True),
    6: ('prism', 1, 3, 6, False),
    7: ('pyramid', 1, 3, 5, False),
    13: ('prism18', 2, 3, 18, False),
    14: ('pyramid14', 2, 3, 14, False),
    16: ('quad8', 2, 2, 8, False),
    17: ('hex20', 2, 3, 20, False),
    18: ('prism15', 2, 3, 15, False),
    19: ('pyramid13', 2, 3, 13, False),
    20: ('tri9', 3, 2, 9, False),
    21: ('tri10', 3, 2, 10, False),
    22: ('tri12', 4, 2, 12, False),
    23: ('tri15', 4, 2, 15, False),
    26: ('line4', 3, 1, 4, False),
    27: ('line5', 4, 1, 5, False),
    28: ('line6', 5, 1, 6, False),
    29: ('tet20', 3, 3, 20, False),
    30: ('tet35', 4, 3, 35, False),
    36: ('quad16', 3, 2, 16, False),
    37: ('quad25', 4, 2, 25, False),
    92: ('hex64', 3, 3, 64, False),
}
TYPE_GMSH = {(v[0], v[1]): k for k, v in GMSH_TYPES.items() if v[4]}

# node order of gmsh -> node order of VTK: vtk = gmsh[:, perm]
GMSH_TO_VTK = {
    11: [0, 1, 2, 3, 4, 5, 6, 7, 9, 8],
    12: [0, 1, 2, 3, 4, 5, 6, 7, 8, 11, 13,
         9, 16, 18, 19, 17, 10, 12, 14, 15,
         22, 23, 21, 24, 20, 25, 26],
}
VTK_TO_GMSH = {k: list(np.argsort(v)) for k, v in GMSH_TO_VTK.items()}


class ReadError(ValueError):
    pass


def _celltype(gmsh_type: int) -> Tuple[int, int]:
    try:
        return int(gmsh_type), GMSH_TYPES[int(gmsh_type)][3]
    except KeyError:
        raise ReadError("Unknown gmsh element type {}.".format(gmsh_type))


class _Cursor:
    """Position in the file contents."""

    def __init__(self, buf: bytes):
        self.buf = buf
        self.pos = 0

    def eof(self) -> bool:
        return self.pos >= len(self.buf)

    def line(self) -> bytes:
        end = self.buf.find(b'\n', self.pos)
        if end < 0:
            end = len(self.buf)
        out = self.buf[self.pos:end]
        self.pos = end + 1
        return out.strip()

    def skip_section(self, name: str):
        end = self.buf.find(b'$End' + name.encode(), self.pos)
        if end < 0:
            raise ReadError("Section ${} is not terminated.".format(name))
        self.pos = end
        self.line()


class _Section:
    """Numeric contents of a section, ASCII or binary."""

    def __init__(self,
                 cursor: _Cursor,
                 name: str,
                 binary: bool,
                 endian: str = '<',
                 size_t: int = 8,
                 all_ints: bool = False):
        self.cursor = cursor
        self.name = name
        self.binary = binary
        self.int = np.dtype(endian + 'i4')
        self.size_t = np.dtype(endian + ('u8' if size_t == 8 else 'u4'))
        self.double = np.dtype(endian + 'f8')
        if not binary:
            end = cursor.buf.find(b'$End' + name.encode(), cursor.pos)
            if end < 0:
                raise ReadError("Section ${} is not terminated."
                                .format(name))
            self.tokens = np.array(cursor.buf[cursor.pos:end].split())
            self.ix = 0
            if all_ints:
                # convert once instead of block by block
                self.tokens = self._convert(self.tokens, np.int64)

    def _ascii(self, n: int, dtype) -> ndarray:
        if self.ix + n > len(self.tokens):
            raise ReadError("Unexpected end of section ${}."
                            .format(self.name))
        out = self.tokens[self.ix:self.ix + n]
        self.ix += n
        return self._convert(out, dtype)

    @staticmethod
    def _convert(tokens: ndarray, dtype) -> ndarray:
        if tokens.dtype.kind != 'S':
            return tokens.astype(dtype, copy=False)
        if np.issubdtype(dtype, np.integer):
            # tolerate integers written as floats, e.g. '1.0'
            try:
                return tokens.astype(np.int64)
            except ValueError:
                return tokens.astype(np.float64).astype(np.int64)
        return tokens.astype(np.float64)

    def _binary(self, n: int, dtype) -> ndarray:
        c = self.cursor
        nbytes = n * dtype.itemsize
        if c.pos + nbytes > len(c.buf):
            raise ReadError("Unexpected end of file in section ${}."
                            .format(self.name))
        out = np.frombuffer(c.buf, dtype=dtype, count=n, offset=c.pos)
        c.pos += nbytes
        return out.astype(np.float64 if dtype.kind == 'f' else np.int64)

    def ints(self, n: int) -> ndarray:
        if self.binary:
            return self._binary(n, self.int)
        return self._ascii(n, np.int64)

    def sizes(self, n: int) -> ndarray:
        if self.binary:
            return self._binary(n, self.size_t)
        return self._ascii(n, np.int64)

    def doubles(self, n: int) -> ndarray:
        if self.binary:
            return self._binary(n, self.double)
        return self._ascii(n, np.float64)

    def raw(self, n: int, dtype: np.dtype) -> ndarray:
        """Records of a structured dtype (binary only)."""
        c = self.cursor
        out = np.frombuffer(c.buf, dtype=dtype, count=n, offset=c.pos)
        c.pos += n * dtype.itemsize
        return out

    def finish(self):
        self.cursor.skip_section(self.name)


def _read_physical_names(cursor: _Cursor, names: Dict):
    n = int(cursor.line())
    for _ in range(n):
        line = cursor.line().decode()
        start = line.index('"')
        dim, tag = map(int, line[:start].split())
        names[(dim, tag)] = line[start + 1:line.rindex('"')]
    cursor.skip_section('PhysicalNames')


def _read_string_tags(cursor: _Cursor) -> Tuple[List[str], List[float],
                                                List[int]]:
    nstr = int(cursor.line())
    strings = [cursor.line().decode().strip('"') for _ in range(nstr)]
    nreal = int(cursor.line())
    reals = [float(cursor.line()) for _ in range(nreal)]
    nint = int(cursor.line())
    ints = [int(float(cursor.line())) for _ in range(nint)]
    return strings, reals, ints


def _read_data(cursor: _Cursor,
               name: str,
               binary: bool,
               endian: str) -> Tuple[str, ndarray, ndarray]:
    """Read $NodeData or $ElementData; return (name, tags, values)."""
    strings, _, ints = _read_string_tags(cursor)
    if len(ints) < 3:
        raise ReadError("Malformed ${} section.".format(name))
    ncomp, nent = ints[1], ints[2]
    sec = _Section(cursor, name, binary, endian)
    if binary:
        rec = np.dtype([('tag', endian + 'i4'),
                        ('values', endian + 'f8', (ncomp,))])
        data = sec.raw(nent, rec)
        tags = data['tag'].astype(np.int64)
        values = data['values'].astype(np.float64)
    else:
        data = sec.doubles(nent * (1 + ncomp)).reshape(nent, 1 + ncomp)
        tags = data[:, 0].astype(np.int64)
        values = data[:, 1:]
    sec.finish()
    return (strings[0] if strings else name), tags, values


def _read_entities(sec: _Section) -> List[Dict[int, ndarray]]:
    physical: List[Dict[int, ndarray]] = [{}, {}, {}, {}]
    counts = sec.sizes(4)
    for dim, n in enumerate(counts):
        for _ in range(int(n)):
            tag = int(sec.ints(1)[0])
            sec.doubles(3 if dim == 0 else 6)
            nphys = int(sec.sizes(1)[0])
            physical[dim][tag] = sec.ints(nphys)
            if dim > 0:
                nbnd = int(sec.sizes(1)[0])
                sec.ints(nbnd)
    return physical


def _read_nodes41(sec: _Section) -> Tuple[ndarray, ndarray, ndarray]:
    # the total in the header is not reliable, e.g. gmsh may count nodes
    # that it does not write; use the sizes of the blocks
    nblocks = int(sec.sizes(4)[0])
    points, tags, dim_tags = [], [], []
    for _ in range(nblocks):
        dim, etag, parametric = sec.ints(3)
        n = int(sec.sizes(1)[0])
        tags.append(sec.sizes(n))
        ncoords = 3 + (dim if parametric else 0)
        points.append(sec.doubles(n * ncoords).reshape(n, ncoords)[:, :3])
        dim_tags.append(np.tile([dim, etag], (n, 1)))
    if not nblocks:
        return (np.zeros((0, 3)), np.zeros(0, np.int64),
                np.zeros((0, 2), np.int64))
    return np.vstack(points), np.concatenate(tags), np.vstack(dim_tags)


def _read_elements41(sec: _Section):
    nblocks = int(sec.sizes(4)[0])
    blocks = []
    for _ in range(nblocks):
        dim, etag, etype = sec.ints(3)
        n = int(sec.sizes(1)[0])
        tpe, nn = _celltype(etype)
        data = sec.sizes(n * (1 + nn)).reshape(n, 1 + nn)
        blocks.append((int(dim), int(etag), tpe, data[:, 0], data[:, 1:]))
    return blocks


def _read_nodes22(sec: _Section, binary: bool) -> Tuple[ndarray, ndarray]:
    if binary:
        # the count is on its own ASCII line
        n = int(sec.cursor.line())
        rec = np.dtype([('tag', sec.int), ('x', sec.double, (3,))])
        data = sec.raw(n, rec)
        return data['x'].astype(np.float64), data['tag'].astype(np.int64)
    n = int(sec.ints(1)[0])
    data = sec.doubles(4 * n).reshape(n, 4)
    return data[:, 1:], data[:, 0].astype(np.int64)


def _read_elements22(sec: _Section, binary: bool):
    """Return list of (type, element tags, phys, geom, nodes) per type."""
    per_type: Dict[str, List[Tuple]] = {}
    if binary:
        n = int(sec.cursor.line())
        read = 0
        while read < n:
            etype, nfollow, ntags = sec.ints(3)
            tpe, nn = _celltype(etype)
            data = sec.ints(nfollow * (1 + ntags + nn)).reshape(nfollow, -1)
            per_type.setdefault(tpe, []).append(
                (data[:, 0],
                 data[:, 1] if ntags > 0 else np.zeros(nfollow, np.int64),
                 data[:, 2] if ntags > 1 else np.zeros(nfollow, np.int64),
                 data[:, 1 + ntags:])
            )
            read += nfollow
    else:
        toks = sec.tokens[sec.ix:].tolist()
        sec.ix = len(sec.tokens)
        n, i = toks[0], 1
        for _ in range(n):
            tag, etype, ntags = toks[i:i + 3]
            tpe, nn = _celltype(etype)
            tags = toks[i + 3:i + 3 + ntags]
            nodes = toks[i + 3 + ntags:i + 3 + ntags + nn]
            i += 3 + ntags + nn
            per_type.setdefault(tpe, []).append(
                (tag,
                 tags[0] if ntags > 0 else 0,
                 tags[1] if ntags > 1 else 0,
                 nodes)
            )
        return [(tpe,
                 np.array([e[0] for e in elems], dtype=np.int64),
                 np.array([e[1] for e in elems], dtype=np.int64),
                 np.array([e[2] for e in elems], dtype=np.int64),
                 np.array([e[3] for e in elems], dtype=np.int64))
                for tpe, elems in per_type.items()]
    out = []
    for tpe, parts in per_type.items():
        out.append((tpe,) + tuple(np.concatenate([p[i] for p in parts])
                                  for i in range(4)))
    return out


def _parse(buf: bytes):
    """Parse the sections of a MSH file."""
    cursor = _Cursor(buf)
    version: Optional[str] = None
    binary = False
    endian = '<'
    size_t = 8
    names: Dict[Tuple[int, int], str] = {}
    physical: Optional[List[Dict[int, ndarray]]] = None
    nodes = None
    elements = None
    data: Dict[str, Dict[str, Tuple[ndarray, ndarray]]] = {
        'NodeData': {}, 'ElementData': {}
    }

    while not cursor.eof():
        line = cursor.line()
        if not line:
            continue
        if not line.startswith(b'$'):
            raise ReadError("Unexpected line {!r}.".format(line[:40]))
        section = line[1:].decode()

        if section == 'MeshFormat':
            fields_ = cursor.line().split()
            version = fields_[0].decode()
            binary = int(fields_[1]) == 1
            size_t = int(fields_[2])
            if version not in ('2.2', '4.1'):
                raise ReadError("MSH version {} is not supported; supported "
                                "are 2.2 and 4.1.".format(version))
            if binary:
                one = cursor.buf[cursor.pos:cursor.pos + 4]
                if np.frombuffer(one, dtype='<i4')[0] != 1:
                    endian = '>'
                cursor.pos += 4
            cursor.skip_section('MeshFormat')
        elif version is None:
            raise ReadError("$MeshFormat must be the first section.")
        elif section == 'PhysicalNames':
            _read_physical_names(cursor, names)
        elif section == 'Entities':
            sec = _Section(cursor, section, binary, endian, size_t)
            physical = _read_entities(sec)
            sec.finish()
        elif section == 'Nodes':
            sec = _Section(cursor, section, binary, endian, size_t)
            if version == '4.1':
                points, tags, _ = _read_nodes41(sec)
            else:
                points, tags = _read_nodes22(sec, binary)
            nodes = (points, tags)
            sec.finish()
        elif section == 'Elements':
            sec = _Section(cursor, section, binary, endian, size_t,
                           all_ints=True)
            if version == '4.1':
                elements = ('4.1', _read_elements41(sec))
            else:
                elements = ('2.2', _read_elements22(sec, binary))
            sec.finish()
        elif section in ('NodeData', 'ElementData'):
            name, tags, values = _read_data(cursor, section, binary, endian)
            data[section][name] = (tags, values)
        elif section == 'Periodic':
            raise NotImplementedError("Periodic meshes ($Periodic) are not "
                                      "supported yet.")
        else:
            # unknown sections are ignored as per the format specification
            cursor.skip_section(section)

    if nodes is None or elements is None:
        raise ReadError("$Nodes or $Elements section not found.")
    return names, physical, nodes, elements, data


def _lookup(sorted_tags: ndarray, tags: ndarray, what: str) -> ndarray:
    pos = np.minimum(np.searchsorted(sorted_tags, tags),
                     max(len(sorted_tags) - 1, 0))
    if len(tags) and (len(sorted_tags) == 0
                      or not np.all(sorted_tags[pos] == tags)):
        raise ReadError("Undefined {} tags.".format(what))
    return pos


def _to_skfem(code: int, nodes: ndarray) -> ndarray:
    shape, order = GMSH_TYPES[code][:2]
    if code in GMSH_TO_VTK:
        nodes = nodes[:, GMSH_TO_VTK[code]]
    return vtk_to_skfem(shape, order, nodes)


def load(file, mesh_type=None):
    """Load a mesh and its data from a gmsh MSH file.

    Parameters
    ----------
    file
        A path or a binary file object.
    mesh_type
        The type of the mesh, e.g. :class:`~skfem.mesh.MeshTri1`, which
        selects the cells of a mixed mesh and linearizes quadratic cells for
        linear types.  By default (``None`` or ``Mesh``) the type is detected
        and mixed meshes raise an error.

    Returns
    -------
    (mesh, point_data, cell_data)
        The data are dictionaries of arrays with a row per node of
        ``mesh.doflocs`` and per element, respectively.

    """
    names, physical, (points, node_tags), elements, data = _parse(
        read_bytes(file)
    )

    # points in the order of their tags
    order = np.argsort(node_tags, kind='stable')
    node_tags = node_tags[order]
    points = points[order]
    # a node may be listed in several entities, e.g. by gmsh when the nodes
    # are not classified on the lowest dimensional entities
    node_tags, first, inverse = np.unique(node_tags, return_index=True,
                                          return_inverse=True)
    if len(first) < len(points):
        if not np.array_equal(points[first][inverse.ravel()], points):
            raise ReadError("Nodes with the same tag have different "
                            "coordinates.")
        points = points[first]

    def name_of(dim: int, tag: int) -> str:
        return names.get((dim, int(tag)), str(int(tag)))

    # gather the elements by type: ids, nodes and physical memberships
    by_type: Dict[int, Dict[str, list]] = {}
    if elements[0] == '4.1':
        for dim, etag, code, ids, enodes in elements[1]:
            d = by_type.setdefault(code, {'ids': [], 'nodes': [],
                                          'phys': []})
            offset = sum(len(a) for a in d['ids'])
            d['ids'].append(ids)
            d['nodes'].append(enodes)
            tags = (physical[dim].get(etag, []) if physical is not None
                    else [])
            for ptag in tags:
                d['phys'].append((dim, ptag,
                                  np.arange(offset, offset + len(ids))))
    else:
        for code, ids, phys, _, enodes in elements[1]:
            # an element in several physical groups is repeated, once for
            # each group, possibly with different ids
            _, first, inverse = np.unique(enodes, axis=0, return_index=True,
                                          return_inverse=True)
            inverse = inverse.ravel()
            d = by_type.setdefault(code, {'ids': [ids[first]],
                                          'nodes': [enodes[first]],
                                          'phys': [],
                                          'alias': (ids, inverse)})
            dim = GMSH_TYPES[code][2]
            for ptag in np.unique(phys[phys != 0]):
                d['phys'].append((dim, ptag,
                                  np.unique(inverse[phys == ptag])))

    cells: List[Cells] = []
    groups: Dict[int, List[Tuple[int, ndarray, str]]] = {}
    element_tags, element_rows = [], []
    offset = 0
    for code, d in by_type.items():
        shape, order_, dim, nn, supported = GMSH_TYPES[code]
        ids = np.concatenate(d['ids'])
        enodes = np.vstack(d['nodes']).reshape(len(ids), nn)
        if supported:
            enodes = _to_skfem(code, _lookup(node_tags, enodes.ravel(),
                                             'node').reshape(enodes.shape))
        cells.append(Cells(shape, order_, dim, enodes, ids, supported))
        # all the ids of an element, also those of its repetitions
        alias_ids, alias_rows = d.get('alias', (ids, np.arange(len(ids))))
        element_tags.append(alias_ids)
        element_rows.append(alias_rows + offset)
        offset += len(ids)
        merged: Dict[Tuple[int, int], List[ndarray]] = {}
        for gdim, ptag, rows in d['phys']:
            merged.setdefault((gdim, int(ptag)), []).append(rows)
        groups[len(cells) - 1] = [
            (gdim, np.unique(np.concatenate(rows)), name_of(gdim, ptag))
            for (gdim, ptag), rows in merged.items()
        ]

    # data
    point_data = {}
    for name, (tags, values) in data['NodeData'].items():
        out = np.full((len(points), values.shape[1]), np.nan)
        out[_lookup(node_tags, tags, 'node')] = values
        point_data[name] = out[:, 0] if out.shape[1] == 1 else out
    cell_data = {}
    if data['ElementData']:
        all_tags = np.concatenate(element_tags)
        all_rows = np.concatenate(element_rows)
        sort = np.argsort(all_tags, kind='stable')
        for name, (tags, values) in data['ElementData'].items():
            out = np.full((offset, values.shape[1]), np.nan)
            rows = all_rows[sort[_lookup(all_tags[sort], tags, 'element')]]
            out[rows] = values
            cell_data[name] = out[:, 0] if out.shape[1] == 1 else out

    return build(points, cells, mesh_type,
                 point_data=point_data,
                 cell_data=cell_data,
                 groups=groups,
                 names=names,
                 encoded=True)


def _fmt(arr: ndarray) -> str:
    """Format a 2D array as whitespace separated lines."""
    if arr.size == 0:
        return ''
    if np.issubdtype(arr.dtype, np.integer):
        fmt = ' '.join(['%d'] * arr.shape[1])
    else:
        fmt = ' '.join(['%.17g'] * arr.shape[1])
    return '\n'.join(fmt % tuple(row) for row in arr.tolist()) + '\n'


def _data_section(section: str, name: str, tags: ndarray,
                  values: ndarray) -> str:
    values = np.asarray(values, dtype=np.float64)
    values = values.reshape(values.shape[0], -1)
    rows = np.hstack((tags[:, None].astype(np.float64), values))
    fmt = ' '.join(['%d'] + ['%.17g'] * values.shape[1])
    return ('${}\n1\n"{}"\n1\n0.0\n3\n0\n{}\n{}\n'
            .format(section, name, values.shape[1], len(tags))
            + '\n'.join(fmt % tuple(row) for row in rows.tolist())
            + '\n$End{}\n'.format(section))


def _signatures(items: ndarray, tags: ndarray) -> Tuple[ndarray, list]:
    """Group the unique rows of ``items`` by the set of their ``tags``.

    Returns the unique items and, for each, the index of its signature, and
    the list of signatures (sorted tuples of tags).

    """
    if len(items) == 0:
        return items, np.zeros(0, dtype=np.int64), []
    uniq, inverse = np.unique(items, axis=0, return_inverse=True)
    inverse = inverse.ravel()
    sets: List[set] = [set() for _ in range(len(uniq))]
    for i, tag in zip(inverse.tolist(), tags.tolist()):
        sets[i].add(tag)
    keys = [tuple(sorted(s)) for s in sets]
    signatures = sorted(set(keys))
    index = {k: i for i, k in enumerate(signatures)}
    return uniq, np.array([index[k] for k in keys]), signatures


def save(file, mesh, point_data=None, cell_data=None):
    """Save a mesh and its data to a gmsh MSH 4.1 ASCII file.

    Parameters
    ----------
    file
        A path or a binary file object.
    mesh
        The mesh.
    point_data
        Arrays with a row per node of ``mesh.doflocs``.
    cell_data
        Arrays with a row per element.

    """
    shape, order, points, t = mesh_cells(mesh)
    dim = SHAPES[shape][0]
    nelems, npoints = t.shape[0], points.shape[0]
    point_data = fields(point_data, npoints, 'point')
    cell_data = fields(cell_data, nelems, 'cell')
    code = TYPE_GMSH[(shape, order)]
    t = skfem_to_vtk(shape, order, t)
    if code in VTK_TO_GMSH:
        t = t[:, VTK_TO_GMSH[code]]

    subdomains = mesh.subdomains or {}
    boundaries = mesh.boundaries or {}
    paths = (mesh.paths or {}) if dim == 3 else {}
    for name in list(subdomains) + list(boundaries) + list(paths):
        if '"' in name or '\n' in name:
            raise ValueError("Invalid name of a tag: {!r}.".format(name))

    # physical groups: (dim, tag, name)
    physical = ([(dim, i + 1, k) for i, k in enumerate(subdomains)]
                + [(dim - 1, i + 1, k) for i, k in enumerate(boundaries)]
                + [(1, i + 1, k) for i, k in enumerate(paths)])

    # entities and their elements: (dim, entity, gmsh type, nodes, tags)
    blocks = []
    entities: List[List[Tuple[int, list]]] = [[], [], [], []]

    member = np.zeros((nelems, len(subdomains)), dtype=bool)
    for i, ix in enumerate(subdomains.values()):
        member[np.asarray(ix, dtype=np.int64), i] = True
    sig, inverse = np.unique(member, axis=0, return_inverse=True)
    inverse = inverse.ravel()
    for e, row in enumerate(sig):
        entities[dim].append((e + 1, list(np.nonzero(row)[0] + 1)))
        ix = np.nonzero(inverse == e)[0]
        blocks.append((dim, e + 1, code, t[ix], ix + 1))
    next_tag = nelems + 1

    def lower(dim_: int, gmsh_code: int, items: ndarray, tags: ndarray,
              vertices):
        nonlocal next_tag
        uniq, index, signatures = _signatures(items, tags)
        for s, signature in enumerate(signatures):
            entities[dim_].append((s + 1, list(signature)))
            ix = np.nonzero(index == s)[0]
            nodes = vertices(uniq[ix])
            blocks.append((dim_, s + 1, gmsh_code, nodes,
                           np.arange(next_tag, next_tag + len(ix))))
            next_tag += len(ix)

    if boundaries:
        pairs, btags = [], []
        for i, b in enumerate(boundaries.values()):
            ix = np.asarray(b, dtype=np.int64)
            ori = (np.asarray(b.ori, dtype=np.int64) if hasattr(b, 'ori')
                   else np.zeros(len(ix), dtype=np.int64))
            pairs.append(np.column_stack((ix, ori)))
            btags.append(np.full(len(ix), i + 1))
        facet_shape = FACET_SHAPES[shape]
        lower(dim - 1, TYPE_GMSH[(facet_shape, 1)],
              np.vstack(pairs), np.concatenate(btags),
              lambda u: oriented_facets(mesh, u[:, 0], u[:, 1]))
    if paths:
        edges, ptags = [], []
        for i, ix in enumerate(paths.values()):
            edges.append(np.asarray(ix, dtype=np.int64)[:, None])
            ptags.append(np.full(len(ix), i + 1))
        lower(1, TYPE_GMSH[('line', 1)], np.vstack(edges),
              np.concatenate(ptags), lambda u: mesh.edges[:, u[:, 0]].T)

    lo = points.min(axis=0).tolist() if npoints else [0., 0., 0.]
    hi = points.max(axis=0).tolist() if npoints else [0., 0., 0.]
    out = ['$MeshFormat\n4.1 0 8\n$EndMeshFormat\n']
    if physical:
        out.append('$PhysicalNames\n{}\n'.format(len(physical)))
        out += ['{} {} "{}"\n'.format(*g) for g in physical]
        out.append('$EndPhysicalNames\n')
    out.append('$Entities\n{}\n'.format(' '.join(str(len(e))
                                                 for e in entities)))
    for d, ents in enumerate(entities):
        for tag, phys in ents:
            box = lo if d == 0 else lo + hi
            bnd = [] if d == 0 else [0]
            out.append(' '.join(map(str, [tag] + box + [len(phys)] + phys
                                    + bnd)) + '\n')
    out.append('$EndEntities\n')

    out.append('$Nodes\n1 {0} 1 {0}\n{1} 1 0 {0}\n'.format(npoints, dim))
    out.append(_fmt(np.arange(1, npoints + 1)[:, None]))
    out.append(_fmt(points))
    out.append('$EndNodes\n')

    nall = sum(len(b[4]) for b in blocks)
    out.append('$Elements\n{} {} 1 {}\n'.format(len(blocks), nall, nall))
    for d, etag, gcode, nodes, tags in blocks:
        out.append('{} {} {} {}\n'.format(d, etag, gcode, len(tags)))
        out.append(_fmt(np.hstack((tags[:, None],
                                   np.asarray(nodes, dtype=np.int64) + 1))))
    out.append('$EndElements\n')

    node_tags = np.arange(1, npoints + 1)
    for name, values in point_data.items():
        out.append(_data_section('NodeData', name, node_tags, values))
    elem_tags = np.arange(1, nelems + 1)
    for name, values in cell_data.items():
        out.append(_data_section('ElementData', name, elem_tags, values))

    write_bytes(file, ''.join(out).encode())
