"""VTK unstructured grids: legacy ``.vtk`` and XML ``.vtu`` files.

Reads the legacy format (ASCII and binary, versions up to 5.1) and the XML
format (ASCII, inline base64 and appended raw or base64 data; uncompressed,
zlib or lzma compressed).  Writes binary (by default) or ASCII data, and
zlib compressed ``.vtu`` by default.

Conventions
-----------
* Only the elements of the mesh are written; other cells of a file are
  ignored, unless they make the mesh mixed.  Points that are not nodes of
  the elements are dropped.
* The tags are stored as cell data: ``skfem:s:<name>`` is 1 for the elements
  of a subdomain, ``skfem:b:<name>`` and ``skfem:p:<name>`` have bit ``i``
  set if the local facet (edge) ``i`` of the element belongs to the boundary
  (path); the element with the bit set is the side ``ori`` of an oriented
  boundary.  The ``skfem:*`` fields are read as tags and are not returned as
  cell data.
* The points of quadratic meshes are the nodes of ``mesh.doflocs``.

"""

import base64
import re
import xml.etree.ElementTree as ET
import zlib
from io import BytesIO
from itertools import islice
from typing import Dict, List, Optional, Tuple

import numpy as np
from numpy import ndarray

from skfem.io._common import (Cells, build, fields, mesh_cells, read_bytes,
                              skfem_to_vtk, suffix, vtk_to_skfem,
                              write_bytes)


# VTK cell type -> (shape, order, dim, number of nodes, supported); the
# number of nodes is 0 for cells with a variable number of nodes
VTK_CELLS = {
    1: ('vertex', 1, 0, 1, True),
    3: ('line', 1, 1, 2, True),
    21: ('line', 2, 1, 3, True),
    5: ('tri', 1, 2, 3, True),
    22: ('tri', 2, 2, 6, True),
    9: ('quad', 1, 2, 4, True),
    28: ('quad', 2, 2, 9, True),
    10: ('tet', 1, 3, 4, True),
    24: ('tet', 2, 3, 10, True),
    12: ('hex', 1, 3, 8, True),
    29: ('hex', 2, 3, 27, True),
    2: ('polyvertex', 1, 0, 0, False),
    4: ('polyline', 1, 1, 0, False),
    6: ('triangle strip', 1, 2, 0, False),
    7: ('polygon', 1, 2, 0, False),
    8: ('pixel', 1, 2, 4, False),
    11: ('voxel', 1, 3, 8, False),
    13: ('wedge', 1, 3, 6, False),
    14: ('pyramid', 1, 3, 5, False),
    23: ('quad8', 2, 2, 8, False),
    25: ('hex20', 2, 3, 20, False),
    26: ('wedge15', 2, 3, 15, False),
    27: ('pyramid13', 2, 3, 13, False),
    30: ('quad6', 2, 2, 6, False),
    31: ('wedge12', 2, 3, 12, False),
    32: ('wedge18', 2, 3, 18, False),
    33: ('hex24', 2, 3, 24, False),
    34: ('tri7', 2, 2, 7, False),
    35: ('line4', 3, 1, 4, False),
    42: ('polyhedron', 1, 3, 0, False),
    68: ('Lagrange curve', 0, 1, 0, False),
    69: ('Lagrange triangle', 0, 2, 0, False),
    70: ('Lagrange quadrilateral', 0, 2, 0, False),
    71: ('Lagrange tetrahedron', 0, 3, 0, False),
    72: ('Lagrange hexahedron', 0, 3, 0, False),
    73: ('Lagrange wedge', 0, 3, 0, False),
    74: ('Lagrange pyramid', 0, 3, 0, False),
}
TYPE_VTK = {(v[0], v[1]): k for k, v in VTK_CELLS.items() if v[4]}


LEGACY_DTYPES = {
    'bit': None,
    'unsigned_char': 'u1',
    'char': 'i1',
    'unsigned_short': 'u2',
    'short': 'i2',
    'unsigned_int': 'u4',
    'int': 'i4',
    'unsigned_long': 'u8',
    'long': 'i8',
    'float': 'f4',
    'double': 'f8',
    # explicit widths, written by VTK and by meshio (e.g. vtktypeint32 for
    # numpy's default integers on 32-bit platforms such as Pyodide)
    'vtktypeint8': 'i1',
    'vtktypeuint8': 'u1',
    'vtktypeint16': 'i2',
    'vtktypeuint16': 'u2',
    'vtktypeint32': 'i4',
    'vtktypeuint32': 'u4',
    'vtktypefloat32': 'f4',
    'vtktypefloat64': 'f8',
    'vtktypeint64': 'i8',
    'vtktypeuint64': 'u8',
    'vtkidtype': 'i8',
}

XML_DTYPES = {
    'Int8': 'i1',
    'UInt8': 'u1',
    'Int16': 'i2',
    'UInt16': 'u2',
    'Int32': 'i4',
    'UInt32': 'u4',
    'Int64': 'i8',
    'UInt64': 'u8',
    'Float32': 'f4',
    'Float64': 'f8',
}
DTYPES_XML = {np.dtype(v).str[1:]: k for k, v in XML_DTYPES.items()}


class ReadError(ValueError):
    pass


def _raw(points, types, conn, offsets, point_data, cell_data):
    """The parsed contents of a file; ``offsets`` has ``ncells + 1``
    items."""
    return (np.asarray(points, dtype=np.float64),
            np.asarray(types, dtype=np.int64),
            np.asarray(conn, dtype=np.int64),
            np.asarray(offsets, dtype=np.int64),
            point_data, cell_data)


# Legacy format


def _encode_name(name: str) -> str:
    return ''.join(c if c.isprintable() and c not in ' %\t' else
                   ''.join('%{:02X}'.format(b) for b in c.encode())
                   for c in name)


def _decode_name(name: str) -> str:
    return re.sub(r'%([0-9A-Fa-f]{2})',
                  lambda m: chr(int(m.group(1), 16)), name)


class _LegacyReader:

    _token = re.compile(rb'\S+')

    def __init__(self, buf: bytes):
        self.buf = buf
        self.pos = 0
        self.binary = False

    def eof(self) -> bool:
        return self.pos >= len(self.buf)

    def line(self) -> bytes:
        end = self.buf.find(b'\n', self.pos)
        if end < 0:
            end = len(self.buf)
        out = self.buf[self.pos:end]
        self.pos = end + 1
        return out.strip()

    def next_line(self) -> Optional[bytes]:
        while not self.eof():
            line = self.line()
            if line:
                return line
        return None

    def values(self, n: int, dtype: str) -> ndarray:
        if LEGACY_DTYPES.get(dtype.lower()) is None:
            raise ReadError("Unsupported data type {}.".format(dtype))
        npdtype = np.dtype(LEGACY_DTYPES[dtype.lower()])
        if self.binary:
            dt = npdtype.newbyteorder('>')
            if self.pos + n * dt.itemsize > len(self.buf):
                raise ReadError("Unexpected end of file.")
            out = np.frombuffer(self.buf, dtype=dt, count=n, offset=self.pos)
            self.pos += n * dt.itemsize
            # binary data is followed by a newline
            if self.buf[self.pos:self.pos + 1] == b'\n':
                self.pos += 1
            return out.astype(npdtype)
        tokens = []
        for match in islice(self._token.finditer(self.buf, self.pos), n):
            tokens.append(match.group())
            self.pos = match.end()
        if len(tokens) < n:
            raise ReadError("Unexpected end of file.")
        return np.array(tokens).astype(np.float64).astype(npdtype)


def _read_legacy(buf: bytes):
    r = _LegacyReader(buf)
    header = r.line()
    if not header.startswith(b'# vtk DataFile'):
        raise ReadError("Not a legacy VTK file.")
    try:
        version = float(header.split()[-1])
    except ValueError:
        version = 3.0
    r.line()  # title
    fmt = r.line().upper()
    if fmt not in (b'ASCII', b'BINARY'):
        raise ReadError("Unknown file format {!r}.".format(fmt))
    r.binary = fmt == b'BINARY'

    points = None
    conn = offsets = types = None
    point_data: Dict[str, ndarray] = {}
    cell_data: Dict[str, ndarray] = {}
    active: Optional[Dict[str, ndarray]] = None
    nactive = 0

    while True:
        line = r.next_line()
        if line is None:
            break
        words = line.decode(errors='replace').split()
        key = words[0].upper()

        if key == 'DATASET':
            if words[1].upper() != 'UNSTRUCTURED_GRID':
                raise ReadError("Only UNSTRUCTURED_GRID is supported, got {}."
                                .format(words[1]))
        elif key == 'POINTS':
            n = int(words[1])
            points = r.values(3 * n, words[2]).astype(np.float64)
            points = points.reshape(n, 3)
        elif key == 'CELLS':
            if version >= 5.0:
                noff, nconn = int(words[1]), int(words[2])
                off_line = r.next_line().decode().split()
                offsets = r.values(noff, off_line[1])
                conn_line = r.next_line().decode().split()
                conn = r.values(nconn, conn_line[1])
            else:
                ncells, size = int(words[1]), int(words[2])
                raw = r.values(size, 'int').astype(np.int64)
                # each cell is stored as: nnodes, node_1, ..., node_nnodes
                heads = np.zeros(ncells, dtype=np.int64)
                rawlist = raw.tolist()
                pos = 0
                for i in range(ncells):
                    heads[i] = pos
                    pos += rawlist[pos] + 1
                counts = raw[heads]
                offsets = np.concatenate(([0], np.cumsum(counts)))
                keep = np.ones(size, dtype=bool)
                keep[heads] = False
                conn = raw[keep]
        elif key == 'CELL_TYPES':
            types = r.values(int(words[1]), 'int')
        elif key == 'POINT_DATA':
            active, nactive = point_data, int(words[1])
        elif key == 'CELL_DATA':
            active, nactive = cell_data, int(words[1])
        elif key in ('SCALARS', 'VECTORS', 'NORMALS', 'TENSORS',
                     'TEXTURE_COORDINATES', 'COLOR_SCALARS'):
            if active is None:
                raise ReadError("{} outside of a data section.".format(key))
            name = _decode_name(words[1])
            if key == 'SCALARS':
                ncomp = int(words[3]) if len(words) > 3 else 1
                pos = r.pos
                nxt = r.next_line()
                if nxt is None or not nxt.upper().startswith(b'LOOKUP_TABLE'):
                    r.pos = pos
                dtype = words[2]
            elif key == 'TEXTURE_COORDINATES':
                ncomp, dtype = int(words[2]), words[3]
            elif key == 'COLOR_SCALARS':
                ncomp, dtype = int(words[2]), ('unsigned_char' if r.binary
                                               else 'float')
            else:
                ncomp = 9 if key == 'TENSORS' else 3
                dtype = words[2]
            values = r.values(nactive * ncomp, dtype)
            active[name] = (values.reshape(nactive, ncomp) if ncomp > 1
                            else values)
        elif key == 'FIELD':
            if active is None:
                raise ReadError("FIELD outside of a data section.")
            for _ in range(int(words[2])):
                arr = r.next_line().decode().split()
                name = _decode_name(arr[0])
                ncomp, ntuples = int(arr[1]), int(arr[2])
                values = r.values(ncomp * ntuples, arr[3])
                active[name] = (values.reshape(ntuples, ncomp) if ncomp > 1
                                else values)
                _skip_metadata(r)
        elif key == 'LOOKUP_TABLE':
            n = int(words[2])
            r.values(4 * n, 'unsigned_char' if r.binary else 'float')
        elif key == 'METADATA':
            _skip_metadata(r, started=True)
        else:
            raise ReadError("Unsupported legacy VTK keyword {}."
                            .format(words[0]))

    if points is None or conn is None or types is None:
        raise ReadError("POINTS, CELLS or CELL_TYPES not found.")

    return _raw(points, types, conn, offsets, point_data, cell_data)


def _skip_metadata(r: _LegacyReader, started: bool = False):
    """Skip an optional METADATA block, terminated by an empty line."""
    if not started:
        pos = r.pos
        line = r.next_line()
        if line is None or line.upper() != b'METADATA':
            r.pos = pos
            return
    while not r.eof():
        if not r.line():
            return


def _legacy_dtype(arr: ndarray) -> Tuple[ndarray, str]:
    if arr.dtype.kind == 'f':
        return arr.astype('>f8'), 'double'
    if arr.dtype.kind == 'b':
        arr = arr.astype(np.uint8)
    if arr.dtype.kind in 'iu':
        if arr.size == 0 or (arr.min() >= np.iinfo(np.int32).min
                             and arr.max() <= np.iinfo(np.int32).max):
            return arr.astype('>i4'), 'int'
        return arr.astype('>i8'), 'vtktypeint64'
    raise ValueError("Unsupported data type {}.".format(arr.dtype))


def _write_legacy_values(f, arr: ndarray, binary: bool, ncols: int = 1):
    if binary:
        f.write(arr.tobytes())
        f.write(b'\n')
    else:
        arr = arr.reshape(-1, ncols)
        fmt = '%.17g' if arr.dtype.kind == 'f' else '%d'
        np.savetxt(f, arr, fmt=fmt)


def _write_legacy_fields(f, data: Dict[str, ndarray], binary: bool):
    f.write('FIELD FieldData {}\n'.format(len(data)).encode())
    for name, values in data.items():
        values = np.asarray(values)
        values = values.reshape(values.shape[0], -1)
        arr, dtype = _legacy_dtype(values)
        f.write('{} {} {} {}\n'.format(_encode_name(name),
                                       values.shape[1],
                                       values.shape[0],
                                       dtype).encode())
        _write_legacy_values(f, arr, binary, values.shape[1])


def _write_legacy(points: ndarray, code: int, conn: ndarray,
                  point_data: Dict[str, ndarray],
                  cell_data: Dict[str, ndarray],
                  binary: bool = True) -> bytes:
    f = BytesIO()
    ncells, nn = conn.shape
    f.write(b'# vtk DataFile Version 4.2\n')
    f.write(b'written by scikit-fem\n')
    f.write(b'BINARY\n' if binary else b'ASCII\n')
    f.write(b'DATASET UNSTRUCTURED_GRID\n')
    f.write('POINTS {} double\n'.format(len(points)).encode())
    _write_legacy_values(f, points.astype('>f8'), binary, 3)
    cells = np.hstack((np.full((ncells, 1), nn), conn)).astype(np.int64)
    f.write('CELLS {} {}\n'.format(ncells, cells.size).encode())
    _write_legacy_values(f, cells.astype('>i4') if binary else cells,
                         binary, nn + 1)
    f.write('CELL_TYPES {}\n'.format(ncells).encode())
    _write_legacy_values(f, np.full(ncells, code, dtype='>i4'), binary)
    if point_data:
        f.write('POINT_DATA {}\n'.format(len(points)).encode())
        _write_legacy_fields(f, point_data, binary)
    if cell_data:
        f.write('CELL_DATA {}\n'.format(ncells).encode())
        _write_legacy_fields(f, cell_data, binary)
    return f.getvalue()


# XML format


def _decompressor(name: Optional[str]):
    if name is None:
        return None
    if name == 'vtkZLibDataCompressor':
        return zlib.decompress
    if name == 'vtkLZMADataCompressor':
        import lzma
        return lzma.decompress
    raise ReadError("Unsupported compressor {}.".format(name))


def _decode_binary(data: bytes,
                   is_base64: bool,
                   header: np.dtype,
                   decompress) -> bytes:
    """Decode the bytes of a binary DataArray, header included.

    The header may be base64 encoded together with the data or separately.

    """
    hs = header.itemsize

    if not is_base64:
        if decompress is None:
            nbytes = int(np.frombuffer(data, header, 1)[0])
            return data[hs:hs + nbytes]
        nblocks = int(np.frombuffer(data, header, 1)[0])
        head = np.frombuffer(data, header, 3 + nblocks)
        body = data[(3 + nblocks) * hs:]
        return _inflate(body, head, decompress)

    text = re.sub(rb'\s+', b'', data)
    if decompress is None:
        hbytes = hs
    else:
        first = base64.b64decode(text[:4 * hs])
        hbytes = (3 + int(np.frombuffer(first, header, 1)[0])) * hs
    hchars = 4 * -(-hbytes // 3)
    head = np.frombuffer(base64.b64decode(text[:hchars])[:hbytes], header)
    if decompress is None:
        blen = int(head[0])
    else:
        blen = int(head[3:3 + int(head[0])].astype(np.int64).sum())
    pad = -hbytes % 3
    if text[hchars - pad:hchars] == pad * b'=':
        # header encoded separately from the data, or it makes no difference;
        # fewer padding characters belong to the end of very short data
        body = base64.b64decode(text[hchars:hchars + 4 * -(-blen // 3)])
    else:
        total = hbytes + blen
        body = base64.b64decode(text[:4 * -(-total // 3)])[hbytes:total]
    if decompress is None:
        return body[:blen]
    return _inflate(body, head, decompress)


def _inflate(body: bytes, head: ndarray, decompress) -> bytes:
    nblocks = int(head[0])
    sizes = head[3:3 + nblocks].astype(np.int64)
    ends = np.cumsum(sizes)
    starts = ends - sizes
    return b''.join(decompress(body[s:e]) for s, e in zip(starts, ends))


def _read_xml(buf: bytes):
    appended = None
    appended_encoding = 'base64'
    start = buf.find(b'<AppendedData')
    if start >= 0:
        tag_end = buf.find(b'>', start)
        tag = buf[start:tag_end].decode()
        enc = re.search(r"""\sencoding\s*=\s*(["'])(.*?)\1""", tag)
        appended_encoding = enc.group(2) if enc else 'base64'
        if appended_encoding not in ('raw', 'base64'):
            raise ReadError("Unknown AppendedData encoding {}."
                            .format(appended_encoding))
        data_start = buf.find(b'_', tag_end) + 1
        data_end = buf.rfind(b'</AppendedData>')
        appended = buf[data_start:data_end]
        buf = buf[:tag_end + 1] + buf[data_end:]

    root = ET.fromstring(buf)
    if root.tag != 'VTKFile':
        raise ReadError("Not a VTK XML file.")
    if root.get('type') != 'UnstructuredGrid':
        raise ReadError("Only UnstructuredGrid is supported, got {}."
                        .format(root.get('type')))
    endian = '<' if root.get('byte_order', 'LittleEndian') == \
        'LittleEndian' else '>'
    header = np.dtype(endian + XML_DTYPES[root.get('header_type', 'UInt32')])
    decompress = _decompressor(root.get('compressor'))

    def read_array(el) -> ndarray:
        dtype = np.dtype(endian + XML_DTYPES[el.get('type')])
        ncomp = int(el.get('NumberOfComponents', 1))
        fmt = el.get('format', 'ascii')
        if fmt == 'ascii':
            values = np.array((el.text or '').split()).astype(np.float64)
            values = values.astype(dtype.newbyteorder('='))
        else:
            if fmt == 'binary':
                raw = _decode_binary((el.text or '').encode(), True,
                                     header, decompress)
            elif fmt == 'appended':
                if appended is None:
                    raise ReadError("AppendedData not found.")
                offset = int(el.get('offset', 0))
                if appended_encoding == 'base64':
                    raw = _decode_binary(appended[offset:], True,
                                         header, decompress)
                else:
                    raw = _decode_binary(appended[offset:], False,
                                         header, decompress)
            else:
                raise ReadError("Unknown DataArray format {}.".format(fmt))
            values = np.frombuffer(raw, dtype=dtype)
            values = values.astype(dtype.newbyteorder('='))
        return values.reshape(-1, ncomp) if ncomp > 1 else values

    def read_data(parent) -> Dict[str, ndarray]:
        if parent is None:
            return {}
        return {el.get('Name'): read_array(el)
                for el in parent.findall('DataArray')}

    pieces = root.findall('UnstructuredGrid/Piece')
    if len(pieces) != 1:
        raise ReadError("Exactly one Piece is supported, got {}."
                        .format(len(pieces)))
    piece = pieces[0]
    points = read_array(piece.find('Points/DataArray')).astype(np.float64)
    if points.ndim == 1:
        points = points[:, None]
    cells = {el.get('Name'): read_array(el)
             for el in piece.findall('Cells/DataArray')}
    offsets = np.concatenate(([0], cells['offsets']))
    return _raw(points,
                cells['types'],
                cells['connectivity'],
                offsets,
                read_data(piece.find('PointData')),
                read_data(piece.find('CellData')))


def _points3(points: ndarray) -> ndarray:
    out = np.zeros((len(points), 3))
    out[:, :points.shape[1]] = points
    return out


def _xml_array(parent, name: Optional[str], arr: ndarray,
               binary: bool, compression: Optional[str]):
    arr = np.asarray(arr)
    if arr.dtype.kind == 'b':
        arr = arr.astype(np.uint8)
    if arr.dtype.str[1:] not in DTYPES_XML:
        arr = arr.astype(np.float64 if arr.dtype.kind == 'f' else np.int64)
    ncomp = 1 if arr.ndim == 1 else int(np.prod(arr.shape[1:]))
    el = ET.SubElement(parent, 'DataArray',
                       type=DTYPES_XML[arr.dtype.str[1:]])
    if name is not None:
        el.set('Name', name)
    if ncomp > 1:
        el.set('NumberOfComponents', str(ncomp))
    if not binary:
        el.set('format', 'ascii')
        fmt = '{:.17g}' if arr.dtype.kind == 'f' else '{:d}'
        el.text = ' '.join(fmt.format(x) for x in arr.ravel().tolist())
        return
    el.set('format', 'binary')
    data = arr.astype(arr.dtype.newbyteorder('<')).tobytes()
    if compression is None:
        head = np.array([len(data)], dtype='<u8').tobytes()
        el.text = base64.b64encode(head + data).decode()
    else:
        bs = 32768
        chunks = [data[i:i + bs] for i in range(0, len(data), bs)] or [b'']
        comp = [zlib.compress(c) for c in chunks]
        head = np.array([len(chunks), bs, len(chunks[-1])]
                        + [len(c) for c in comp], dtype='<u8').tobytes()
        el.text = (base64.b64encode(head).decode()
                   + base64.b64encode(b''.join(comp)).decode())


def _write_xml(points: ndarray, code: int, conn: ndarray,
               point_data: Dict[str, ndarray],
               cell_data: Dict[str, ndarray],
               binary: bool = True,
               compression: Optional[str] = 'zlib') -> bytes:
    if compression not in (None, 'zlib'):
        raise ValueError("Unsupported compression {!r}; use 'zlib' or None."
                         .format(compression))
    if not binary:
        compression = None
    ncells, nn = conn.shape

    root = ET.Element('VTKFile', type='UnstructuredGrid', version='1.0',
                      byte_order='LittleEndian', header_type='UInt64')
    if compression is not None:
        root.set('compressor', 'vtkZLibDataCompressor')
    grid = ET.SubElement(root, 'UnstructuredGrid')
    piece = ET.SubElement(grid, 'Piece', NumberOfPoints=str(len(points)),
                          NumberOfCells=str(ncells))

    def add(parent, name, arr):
        _xml_array(parent, name, arr, binary, compression)

    if point_data:
        pd = ET.SubElement(piece, 'PointData')
        for name, values in point_data.items():
            add(pd, name, values)
    if cell_data:
        cd = ET.SubElement(piece, 'CellData')
        for name, values in cell_data.items():
            add(cd, name, values)
    add(ET.SubElement(piece, 'Points'), 'Points', points)
    cells = ET.SubElement(piece, 'Cells')
    add(cells, 'connectivity', conn.ravel().astype(np.int64))
    add(cells, 'offsets', nn * np.arange(1, ncells + 1, dtype=np.int64))
    add(cells, 'types', np.full(ncells, code, dtype=np.uint8))
    f = BytesIO()
    ET.ElementTree(root).write(f, xml_declaration=True, encoding='utf-8')
    return f.getvalue()


def _cells(types: ndarray, conn: ndarray, offsets: ndarray
           ) -> Tuple[List[Cells], ndarray]:
    """Cells by type, and the order of the file's cells in them."""
    cells, order = [], []
    for code in np.unique(types):
        if int(code) not in VTK_CELLS:
            raise ReadError("Unknown VTK cell type {}.".format(code))
        shape, order_, dim, nn, supported = VTK_CELLS[int(code)]
        ix = np.nonzero(types == code)[0]
        nodes = np.zeros((len(ix), 0), dtype=np.int64)
        if supported:
            if np.any(offsets[ix + 1] - offsets[ix] != nn):
                raise ReadError("Inconsistent connectivity of {} cells."
                                .format(shape))
            nodes = vtk_to_skfem(shape, order_,
                                 conn[offsets[ix][:, None] + np.arange(nn)])
        cells.append(Cells(shape, order_, dim, nodes, ix, supported))
        order.append(ix)
    return cells, np.concatenate(order) if order else np.zeros(0, np.int64)


def load(file, mesh_type=None):
    """Load a mesh and its data from a ``.vtk`` or ``.vtu`` file.

    Parameters
    ----------
    file
        A path or a binary file object; the format is detected from the
        contents.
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
    buf = read_bytes(file)
    if buf.lstrip().startswith(b'# vtk'):
        raw = _read_legacy(buf)
    else:
        raw = _read_xml(buf)
    points, types, conn, offsets, point_data, cell_data = raw
    cells, order = _cells(types, conn, offsets)
    if len(points) and points.shape[1] < 3:
        points = np.hstack((points, np.zeros((len(points),
                                              3 - points.shape[1]))))
    return build(points, cells, mesh_type,
                 point_data=point_data,
                 cell_data={k: np.asarray(v)[order]
                            for k, v in cell_data.items()},
                 encoded=True)


def save(file, mesh, point_data=None, cell_data=None, binary: bool = True,
         compression: Optional[str] = 'zlib'):
    """Save a mesh and its data to a ``.vtk`` or ``.vtu`` file.

    Parameters
    ----------
    file
        A path or a binary file object; the suffix ``.vtk`` selects the
        legacy format and ``.vtu`` (or a file object without a name) the
        XML format.
    mesh
        The mesh.
    point_data
        Arrays with a row per node of ``mesh.doflocs``.
    cell_data
        Arrays with a row per element.
    binary
        Write binary (default) or ASCII data.
    compression
        ``'zlib'`` (default) or ``None``; only for binary ``.vtu``.

    """
    shape, order, points, t = mesh_cells(mesh)
    point_data = fields(point_data, len(points), 'point')
    cell_data = fields(cell_data, len(t), 'cell')
    for name in list(point_data) + list(cell_data):
        if name.split(':')[0] == 'skfem':
            raise ValueError("The prefix 'skfem:' of '{}' is reserved for "
                             "the tags.".format(name))
    cell_data.update({k: v[0] for k, v in mesh._encode_cell_data().items()})
    conn = skfem_to_vtk(shape, order, t)
    code = TYPE_VTK[(shape, order)]
    ext = suffix(file)
    if ext == '.vtk':
        out = _write_legacy(points, code, conn, point_data, cell_data,
                            binary)
    elif ext in ('.vtu', None, ''):
        out = _write_xml(points, code, conn, point_data, cell_data, binary,
                         compression)
    else:
        raise ValueError("Unknown suffix '{}'; use .vtk or .vtu."
                         .format(ext))
    write_bytes(file, out)
