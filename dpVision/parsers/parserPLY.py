from .. import ThreadedParser, Mesh, PointCloud

import os
import struct
import numpy as np
from PyQt5.QtCore import *


PLY_TO_NUMPY = {
    'char': np.int8,
    'uchar': np.uint8,
    'short': np.int16,
    'ushort': np.uint16,
    'int': np.int32,
    'uint': np.uint32,
    'float': np.float32,
    'double': np.float64,
}

PLY_TO_STRUCT = {
    'char': 'b',
    'uchar': 'B',
    'short': 'h',
    'ushort': 'H',
    'int': 'i',
    'uint': 'I',
    'float': 'f',
    'double': 'd',
}


class _PLYLoadCancelled(Exception):
    pass


def _ensure_running(is_running):
    if is_running is not None and not is_running():
        raise _PLYLoadCancelled()


def _parse_ply_header(path, is_running=None):
    elements = []
    current_element = None
    fmt = None
    header_size = 0

    with open(path, 'rb') as f:
        _ensure_running(is_running)
        first = f.readline()
        if first.strip() != b'ply':
            raise ValueError("To nie jest plik PLY")
        header_size += len(first)

        while True:
            _ensure_running(is_running)
            line = f.readline()
            if not line:
                raise ValueError("Niekompletny nagłówek PLY")
            header_size += len(line)
            txt = line.decode('ascii', errors='replace').strip()
            if not txt or txt.startswith('comment'):
                continue
            if txt == 'end_header':
                break

            parts = txt.split()
            key = parts[0]
            if key == 'format':
                if len(parts) != 3 or parts[2] != '1.0':
                    raise ValueError("Unsupported PLY format version")
                fmt = parts[1]
            elif key == 'element':
                if len(parts) != 3:
                    raise ValueError("Malformed PLY element declaration")
                current_element = {
                    'name': parts[1],
                    'count': int(parts[2]),
                    'properties': [],
                }
                if current_element['count'] < 0:
                    raise ValueError("Negative PLY element count")
                elements.append(current_element)
            elif key == 'property':
                if current_element is None:
                    raise ValueError("Property poza sekcją element")
                if parts[1] == 'list':
                    current_element['properties'].append({
                        'kind': 'list',
                        'count_type': parts[2],
                        'item_type': parts[3],
                        'name': parts[4],
                    })
                else:
                    current_element['properties'].append({
                        'kind': 'scalar',
                        'type': parts[1],
                        'name': parts[2],
                    })

    if fmt not in ('ascii', 'binary_little_endian', 'binary_big_endian'):
        raise ValueError("Brak formatu w nagłówku PLY")
    integer_types = {'char', 'uchar', 'short', 'ushort', 'int', 'uint'}
    for element in elements:
        property_names = set()
        for prop in element['properties']:
            if prop['name'] in property_names:
                raise ValueError("Duplicate PLY property name")
            property_names.add(prop['name'])
            if prop['kind'] == 'list':
                if prop['count_type'] not in integer_types or prop['item_type'] not in PLY_TO_NUMPY:
                    raise ValueError("Unsupported PLY list type")
            elif prop['type'] not in PLY_TO_NUMPY:
                raise ValueError("Unsupported PLY scalar type")
    return fmt, elements, header_size


def _make_element_progress_cb(progress_cb, start_pct, end_pct, total_rows):
    if progress_cb is None or total_rows <= 0:
        return None

    span = max(end_pct - start_pct, 0)
    last_pct = {'value': start_pct - 1}

    def _cb(done_rows):
        pct = start_pct + int(min(done_rows, total_rows) / total_rows * span)
        if pct > last_pct['value']:
            last_pct['value'] = pct
            progress_cb(pct)

    return _cb


def _read_ascii_element(lines, start_idx, element, row_progress_cb=None, is_running=None):
    rows = []
    idx = start_idx
    report_step = max(element['count'] // 100, 1024)
    for row_idx in range(element['count']):
        _ensure_running(is_running)
        if idx >= len(lines):
            raise ValueError(f"Truncated ASCII element '{element['name']}'")
        parts = lines[idx].strip().split()
        idx += 1
        cursor = 0
        row = {}
        for prop in element['properties']:
            if prop['kind'] == 'scalar':
                dtype = PLY_TO_NUMPY[prop['type']]
                row[prop['name']] = dtype(parts[cursor]).item()
                cursor += 1
            else:
                count_dtype = PLY_TO_NUMPY[prop['count_type']]
                item_dtype = PLY_TO_NUMPY[prop['item_type']]
                n_items = int(count_dtype(parts[cursor]))
                if n_items < 0 or n_items > len(parts) - cursor - 1:
                    raise ValueError(f"Invalid list length in '{element['name']}' row {row_idx}")
                cursor += 1
                values = [item_dtype(parts[cursor + i]).item() for i in range(n_items)]
                cursor += n_items
                row[prop['name']] = values
        if cursor != len(parts):
            raise ValueError(f"Unexpected values in '{element['name']}' row {row_idx}")
        rows.append(row)
        if row_progress_cb and ((row_idx + 1) % report_step == 0 or row_idx + 1 == element['count']):
            row_progress_cb(row_idx + 1)
    return rows, idx


def _read_binary_scalar_array(f, element, endian, row_progress_cb=None, is_running=None):
    dtype_fields = []
    for prop in element['properties']:
        if prop['kind'] != 'scalar':
            return None
        dtype_fields.append((prop['name'], endian + np.dtype(PLY_TO_NUMPY[prop['type']]).str[1:]))
    dtype = np.dtype(dtype_fields)
    if element['count'] <= 0:
        return np.empty((0,), dtype=dtype)

    chunks = []
    remaining = element['count']
    done = 0
    chunk_size = min(65536, element['count'])
    while remaining > 0:
        _ensure_running(is_running)
        current = min(chunk_size, remaining)
        chunk = np.fromfile(f, dtype=dtype, count=current)
        if len(chunk) != current:
            raise ValueError(f"Niekompletny binarny element '{element['name']}'")
        chunks.append(chunk)
        done += current
        remaining -= current
        if row_progress_cb is not None:
            row_progress_cb(done)
    return np.concatenate(chunks) if len(chunks) > 1 else chunks[0]


def _read_binary_element(f, element, endian, row_progress_cb=None, is_running=None):
    scalar_data = _read_binary_scalar_array(
        f,
        element,
        endian,
        row_progress_cb=row_progress_cb,
        is_running=is_running,
    )
    if scalar_data is not None:
        return scalar_data

    rows = []
    report_step = max(element['count'] // 100, 1024)
    for row_idx in range(element['count']):
        _ensure_running(is_running)
        row = {}
        for prop in element['properties']:
            if prop['kind'] == 'scalar':
                fmt = endian + PLY_TO_STRUCT[prop['type']]
                raw = f.read(struct.calcsize(fmt))
                if len(raw) != struct.calcsize(fmt):
                    raise ValueError(f"Truncated binary element '{element['name']}'")
                row[prop['name']] = struct.unpack(fmt, raw)[0]
            else:
                count_fmt = endian + PLY_TO_STRUCT[prop['count_type']]
                item_fmt = endian + PLY_TO_STRUCT[prop['item_type']]
                count_size = struct.calcsize(count_fmt)
                count_raw = f.read(count_size)
                if len(count_raw) != count_size:
                    raise ValueError(f"Truncated list count in '{element['name']}'")
                n_items = struct.unpack(count_fmt, count_raw)[0]
                values = []
                item_size = struct.calcsize(item_fmt)
                for _ in range(n_items):
                    raw = f.read(item_size)
                    if len(raw) != item_size:
                        raise ValueError(f"Truncated list in '{element['name']}'")
                    values.append(struct.unpack(item_fmt, raw)[0])
                row[prop['name']] = values
        rows.append(row)
        if row_progress_cb and ((row_idx + 1) % report_step == 0 or row_idx + 1 == element['count']):
            row_progress_cb(row_idx + 1)
    return rows


def _rows_to_vertex_dict(vertex_rows, element):
    data = {}
    if isinstance(vertex_rows, np.ndarray) and vertex_rows.dtype.names:
        for name in vertex_rows.dtype.names:
            data[name] = np.asarray(vertex_rows[name])
    else:
        for prop in element['properties']:
            if prop['kind'] == 'scalar':
                data[prop['name']] = np.array([row[prop['name']] for row in vertex_rows], dtype=PLY_TO_NUMPY[prop['type']])
    return data


def _extract_vertices(vertex_data):
    aliases = {
        'x': ['x'],
        'y': ['y'],
        'z': ['z'],
    }
    cols = []
    for key in ('x', 'y', 'z'):
        names = aliases[key]
        src = next((name for name in names if name in vertex_data), None)
        if src is None:
            raise ValueError("PLY nie zawiera pełnych współrzędnych x/y/z")
        cols.append(np.asarray(vertex_data[src], dtype=np.float32))
    vertices = np.column_stack(cols).astype(np.float32)
    if not np.isfinite(vertices).all():
        raise ValueError("PLY vertex coordinates must be finite")
    return vertices


def _extract_normals(vertex_data):
    candidates = [('nx', 'ny', 'nz'), ('normal_x', 'normal_y', 'normal_z')]
    for names in candidates:
        if all(name in vertex_data for name in names):
            cols = [np.asarray(vertex_data[name], dtype=np.float32) for name in names]
            normals = np.column_stack(cols).astype(np.float32)
            if not np.isfinite(normals).all():
                raise ValueError("PLY normals must be finite")
            return normals
    return np.empty((0, 3), dtype=np.float32)


def _normalize_color_channels(channels):
    arr = np.column_stack(channels).astype(np.float32)
    if arr.size == 0:
        return np.empty((0, 4), dtype=np.ubyte)
    if arr.shape[1] >= 3 and arr[:, :3].max(initial=0.0) <= 1.0:
        arr[:, :3] *= 255.0
    if arr.shape[1] >= 4 and arr[:, 3].max(initial=0.0) <= 1.0:
        arr[:, 3] *= 255.0
    if arr.shape[1] == 3:
        arr = np.column_stack((arr, np.full(len(arr), 255.0, dtype=np.float32)))
    arr = np.clip(np.round(arr), 0, 255).astype(np.ubyte)
    return arr


def _extract_colors(vertex_data):
    color_sets = [('red', 'green', 'blue', 'alpha'), ('r', 'g', 'b', 'a')]
    rgb_sets = [('red', 'green', 'blue'), ('r', 'g', 'b')]
    for names in color_sets:
        if all(name in vertex_data for name in names):
            cols = [np.asarray(vertex_data[name]) for name in names]
            return _normalize_color_channels(cols)
    for names in rgb_sets:
        if all(name in vertex_data for name in names):
            cols = [np.asarray(vertex_data[name]) for name in names]
            alpha = np.full_like(np.asarray(cols[0], dtype=np.float32), 255.0)
            return _normalize_color_channels(cols + [alpha])
    return np.empty((0, 4), dtype=np.ubyte)


def _extract_texcoords(vertex_data):
    candidates = [('u', 'v'), ('s', 't'), ('texture_u', 'texture_v')]
    for names in candidates:
        if all(name in vertex_data for name in names):
            cols = [np.asarray(vertex_data[name], dtype=np.float32) for name in names]
            texcoords = np.column_stack(cols).astype(np.float32)
            if not np.isfinite(texcoords).all():
                raise ValueError("PLY texture coordinates must be finite")
            return texcoords
    return np.empty((0, 2), dtype=np.float32)


def _triangulate_faces(face_rows, vertex_count=None):
    if not face_rows:
        return []

    for row in face_rows:
        indices = row.get('vertex_indices')
        if indices is None:
            indices = row.get('vertex_index')
        if indices is None or len(indices) < 3:
            raise ValueError("PLY face must contain at least three indices")
        if vertex_count is not None and (min(indices) < 0 or max(indices) >= vertex_count):
            raise ValueError("PLY face index is out of range")
    return [[int(index) for index in row.get('vertex_indices', row.get('vertex_index'))]
            for row in face_rows]


def _expand_unsupported_polygons(polygons):
    """Keep triangles/quads intact and fan only polygons above four corners."""
    expanded = []
    source_faces = []
    source_corner_rows = []
    triangle_sources = []
    for face_index, polygon in enumerate(polygons):
        if len(polygon) <= 4:
            expanded.append(list(polygon))
            source_faces.append(face_index)
            source_corner_rows.append(list(range(len(polygon))))
            triangle_sources.extend([face_index] * (len(polygon) - 2))
        else:
            for corner_indices in Mesh().triangulate(list(range(len(polygon)))):
                expanded.append([polygon[index] for index in corner_indices])
                source_faces.append(face_index)
                source_corner_rows.append(list(corner_indices))
                triangle_sources.append(face_index)
    return expanded, source_faces, source_corner_rows, triangle_sources


def _load_ply_data(path, progress_cb=None, status_cb=None, is_running=None):
    fmt, elements, header_size = _parse_ply_header(path, is_running=is_running)
    if status_cb:
        status_cb("Czytam nagłówek PLY...")
    if progress_cb:
        progress_cb(5)

    element_data = {}
    if fmt == 'ascii':
        with open(path, 'r', encoding='utf-8', errors='replace') as f:
            _ensure_running(is_running)
            lines = f.readlines()
        header_lines = 0
        for line in lines:
            _ensure_running(is_running)
            header_lines += 1
            if line.strip() == 'end_header':
                break
        idx = header_lines
        for i, element in enumerate(elements):
            if status_cb:
                status_cb(f"Czytam element '{element['name']}'...")
            start_pct = 10 + int(i / max(len(elements), 1) * 70)
            end_pct = 10 + int((i + 1) / max(len(elements), 1) * 70)
            rows, idx = _read_ascii_element(
                lines,
                idx,
                element,
                row_progress_cb=_make_element_progress_cb(progress_cb, start_pct, end_pct, element['count']),
                is_running=is_running,
            )
            element_data[element['name']] = rows
            if progress_cb:
                progress_cb(end_pct)
    else:
        endian = '<' if fmt == 'binary_little_endian' else '>'
        with open(path, 'rb') as f:
            f.seek(header_size)
            for i, element in enumerate(elements):
                _ensure_running(is_running)
                if status_cb:
                    status_cb(f"Czytam element '{element['name']}'...")
                start_pct = 10 + int(i / max(len(elements), 1) * 70)
                end_pct = 10 + int((i + 1) / max(len(elements), 1) * 70)
                element_data[element['name']] = _read_binary_element(
                    f,
                    element,
                    endian,
                    row_progress_cb=_make_element_progress_cb(progress_cb, start_pct, end_pct, element['count']),
                    is_running=is_running,
                )
                if progress_cb:
                    progress_cb(end_pct)

    vertex_element = next((e for e in elements if e['name'] == 'vertex'), None)
    if vertex_element is None or 'vertex' not in element_data:
        raise ValueError("PLY nie zawiera elementu 'vertex'")

    vertex_data = _rows_to_vertex_dict(element_data['vertex'], vertex_element)
    _ensure_running(is_running)
    vertices = _extract_vertices(vertex_data)
    normals = _extract_normals(vertex_data)
    colors = _extract_colors(vertex_data)
    texcoords = _extract_texcoords(vertex_data)

    face_rows = element_data.get('face', [])
    polygons = _triangulate_faces(face_rows if isinstance(face_rows, list) else [], len(vertices))
    face_color_rows = []
    face_normal_rows = []
    face_uv_rows = []
    if face_rows:
        has_face_color = [all(channel in row for channel in ('red', 'green', 'blue')) for row in face_rows]
        if any(has_face_color) and not all(has_face_color):
            raise ValueError("PLY face colors are only supported when specified for every face")
        if all(has_face_color):
            face_color_rows = [_normalize_color_channels([
                np.asarray([row[channel]]) for channel in
                (('red', 'green', 'blue', 'alpha') if 'alpha' in row else ('red', 'green', 'blue'))
            ])[0] for row in face_rows]
        has_face_normal = [all(channel in row for channel in ('nx', 'ny', 'nz')) for row in face_rows]
        if any(has_face_normal) and not all(has_face_normal):
            raise ValueError("PLY face normals are only supported when specified for every face")
        if all(has_face_normal):
            face_normal_rows = [[row['nx'], row['ny'], row['nz']] for row in face_rows]
        has_face_uv = ['texcoord' in row for row in face_rows]
        if any(has_face_uv) and not all(has_face_uv):
            raise ValueError("PLY corner texture coordinates are only supported on every face")
        if all(has_face_uv):
            for row, polygon in zip(face_rows, polygons):
                values = row['texcoord']
                if len(values) != 2 * len(polygon) or not np.isfinite(values).all():
                    raise ValueError("PLY face texcoord list must contain one finite (u,v) pair per corner")
                face_uv_rows.append(np.asarray(values, dtype=np.float32).reshape(-1, 2))

    if progress_cb:
        progress_cb(90)
    if polygons:
        source_polygons = polygons
        polygons, source_faces, source_corner_rows, triangle_sources = _expand_unsupported_polygons(source_polygons)
        mesh = Mesh()
        mesh.m_vertices = np.ascontiguousarray(vertices, dtype=np.float32)
        if all(len(poly) == 3 for poly in polygons):
            mesh.m_faces = np.asarray(polygons, dtype=np.uint32).reshape(-1, 3)
        elif all(len(poly) in (3, 4) for poly in polygons):
            mesh.setPolygons(polygons)
        if normals.shape[0] == vertices.shape[0]:
            mesh.m_vnormals = np.ascontiguousarray(normals, dtype=np.float32)
        else:
            mesh.calcVN()
        if colors.shape[0] == vertices.shape[0]:
            mesh.m_vcolors = np.ascontiguousarray(colors, dtype=np.ubyte)
        if texcoords.shape[0] == vertices.shape[0]:
            mesh.m_tcoords = np.ascontiguousarray(texcoords, dtype=np.float32)
            mesh.m_tindices = np.ascontiguousarray(mesh.m_faces, dtype=np.uint32)
        if face_color_rows:
            mesh.m_fcolors = np.asarray([face_color_rows[index] for index in triangle_sources], dtype=np.ubyte)
        if face_normal_rows:
            mesh.m_fnormals = np.asarray([face_normal_rows[index] for index in triangle_sources], dtype=np.float32)
        if face_uv_rows:
            expanded_uv_rows = [face_uv_rows[face_index][corner_indices]
                                for face_index, corner_indices in zip(source_faces, source_corner_rows)]
            mesh.m_tcoords = np.ascontiguousarray(np.vstack(expanded_uv_rows), dtype=np.float32)
            corner_indices = []
            cursor = 0
            for uv_row in expanded_uv_rows:
                corner_indices.extend(mesh.triangulate(list(range(cursor, cursor + len(uv_row)))))
                cursor += len(uv_row)
            mesh.m_tindices = np.asarray(corner_indices, dtype=np.uint32)
        _ = mesh.getBB()
        if progress_cb:
            progress_cb(100)
        return mesh

    _ensure_running(is_running)
    cloud = PointCloud()
    cloud.m_vertices = np.ascontiguousarray(vertices, dtype=np.float32)
    if normals.shape[0] == vertices.shape[0]:
        cloud.m_vnormals = np.ascontiguousarray(normals, dtype=np.float32)
    if colors.shape[0] == vertices.shape[0]:
        cloud.m_vcolors = np.ascontiguousarray(colors, dtype=np.ubyte)
    _ = cloud.getBB()
    if progress_cb:
        progress_cb(100)
    return cloud


def _derive_vertex_texcoords(mesh):
    if getattr(mesh, 'm_tcoords', np.empty((0, 2))).shape[0] == 0:
        return np.empty((0, 2), dtype=np.float32)
    if mesh.m_tcoords.shape[0] == mesh.m_vertices.shape[0] and (
        getattr(mesh, 'm_tindices', np.empty((0, 3))).shape[0] == 0 or np.array_equal(mesh.m_tindices, mesh.m_faces)
    ):
        return np.asarray(mesh.m_tcoords, dtype=np.float32)

    if getattr(mesh, 'm_tindices', np.empty((0, 3))).shape != getattr(mesh, 'm_faces', np.empty((0, 3))).shape:
        return np.empty((0, 2), dtype=np.float32)

    texcoords = np.full((mesh.m_vertices.shape[0], 2), np.nan, dtype=np.float32)
    for face, tface in zip(mesh.m_faces, mesh.m_tindices):
        for vidx, tidx in zip(face, tface):
            uv = mesh.m_tcoords[tidx]
            if np.isnan(texcoords[vidx]).any():
                texcoords[vidx] = uv
            elif not np.allclose(texcoords[vidx], uv, atol=1e-6):
                return np.empty((0, 2), dtype=np.float32)
    if np.isnan(texcoords).any():
        return np.empty((0, 2), dtype=np.float32)
    return texcoords


def _iter_exportable_nodes(node):
    if node is None:
        return
    if isinstance(node, (Mesh, PointCloud)):
        yield node
    for child in node.children():
        yield from _iter_exportable_nodes(child)


def _transform_vertices(vertices, matrix):
    if len(vertices) == 0:
        return np.empty((0, 3), dtype=np.float32)
    verts = np.asarray(vertices, dtype=np.float64)
    verts_h = np.hstack([verts, np.ones((len(verts), 1), dtype=np.float64)])
    transformed = (verts_h @ np.asarray(matrix, dtype=np.float64).T)[:, :3]
    if not np.isfinite(transformed).all():
        raise ValueError("PLY world transformation produced non-finite vertices")
    return transformed.astype(np.float32)


def _transform_normals(normals, matrix):
    if len(normals) == 0:
        return np.empty((0, 3), dtype=np.float32)
    linear = np.asarray(matrix, dtype=np.float64)[:3, :3]
    try:
        transformed = np.asarray(normals, dtype=np.float64) @ np.linalg.inv(linear)
    except np.linalg.LinAlgError:
        transformed = np.asarray(normals, dtype=np.float64)
    norms = np.linalg.norm(transformed, axis=1, keepdims=True)
    norms[norms == 0] = 1.0
    return (transformed / norms).astype(np.float32)


class PLYLoaderWorker(QObject):
    progressChanged = pyqtSignal(int)
    statusChanged = pyqtSignal(str)
    loadingFinished = pyqtSignal(object)
    errorOccurred = pyqtSignal(str)

    def __init__(self, path):
        super().__init__()
        self.path = path
        self._is_running = True

    def stop(self):
        self._is_running = False

    def load_ply(self):
        try:
            obj = _load_ply_data(
                self.path,
                progress_cb=self.progressChanged.emit,
                status_cb=self.statusChanged.emit,
                is_running=lambda: self._is_running,
            )
            if not self._is_running:
                self.errorOccurred.emit("Przerwano")
                return
            obj.label = os.path.basename(self.path)
            if self._is_running:
                self.loadingFinished.emit(obj)
        except _PLYLoadCancelled:
            self.errorOccurred.emit("Przerwano")
        except Exception as e:
            import traceback
            traceback.print_exc()
            self.errorOccurred.emit(str(e))


class ParserPLY(ThreadedParser):
    descr = 'PLY files'
    load_exts = ['.ply']
    save_exts = ['.ply']

    def __init__(self, path):
        super().__init__(path, PLYLoaderWorker(path), 'load_ply', "Wczytywanie pliku PLY")

    @classmethod
    def is_not_static(cls):
        return True

    @classmethod
    def canSaveObject(cls, obj):
        return any(True for _ in _iter_exportable_nodes(obj))

    @classmethod
    def supports_save_progress(cls):
        return True

    def _error_prefix(self):
        return "Blad wczytywania PLY"

    @staticmethod
    def load(path):
        try:
            obj = _load_ply_data(path)
            obj.label = os.path.basename(path)
            return obj
        except Exception as e:
            print(f"Blad wczytywania PLY: {e}")
            return None

    @staticmethod
    def save(obj, path, progress_cb=None, status_cb=None):
        nodes = list(_iter_exportable_nodes(obj))
        if not nodes:
            print("ParserPLY.save: brak obiektow do zapisu")
            return False

        if status_cb:
            status_cb("Przygotowuje dane do zapisu PLY...")
        if progress_cb:
            progress_cb(5)

        vertices_parts = []
        normals_parts = []
        colors_parts = []
        texcoord_parts = []
        faces_parts = []
        face_colors = []
        face_normals = []
        face_texcoords = []
        has_face_colors = False
        has_face_normals = False
        has_face_texcoords = False

        has_normals = False
        has_colors = False
        has_texcoords = False
        vertex_offset = 0

        total_nodes = max(len(nodes), 1)
        for node_idx, node in enumerate(nodes, start=1):
            source_vertices = np.asarray(node.m_vertices)
            if source_vertices.ndim != 2 or source_vertices.shape[1] != 3 or not np.isfinite(source_vertices).all():
                raise ValueError("PLY export requires finite (N,3) vertices")
            if isinstance(node, Mesh):
                source_faces = node.getPolygons() if node.hasPolygonTopology() else tuple(node.m_faces)
                if any(len(face) < 3 or int(np.min(face)) < 0 or int(np.max(face)) >= len(source_vertices) for face in source_faces):
                    raise ValueError("PLY mesh index is out of range")
                if node.m_tindices.size and (node.m_tindices.shape != node.m_faces.shape or int(node.m_tindices.min()) < 0 or int(node.m_tindices.max()) >= len(node.m_tcoords)):
                    raise ValueError("PLY texture index array is invalid")
                if node.m_vcolors.size and (node.m_vcolors.ndim != 2 or node.m_vcolors.shape[1] not in (3, 4) or len(node.m_vcolors) != len(source_vertices)):
                    raise ValueError("PLY vertex color array is invalid")
                if node.m_vnormals.size and (node.m_vnormals.shape != source_vertices.shape or not np.isfinite(node.m_vnormals).all()):
                    raise ValueError("PLY vertex normal array is invalid")
            if len(source_vertices) == 0:
                continue
            matrix = np.asarray(node.getGlobalTransformation(), dtype=np.float64)
            vertices = _transform_vertices(node.m_vertices, matrix)
            normals = np.empty((0, 3), dtype=np.float32)
            colors = np.empty((0, 4), dtype=np.ubyte)
            texcoords = np.empty((0, 2), dtype=np.float32)

            if getattr(node, 'm_vnormals', np.empty((0, 3))).shape[0] == len(vertices):
                normals = _transform_normals(node.m_vnormals, matrix)
                has_normals = True
            if getattr(node, 'm_vcolors', np.empty((0, 4))).shape[0] == len(vertices):
                colors = np.asarray(node.m_vcolors, dtype=np.ubyte)
                if colors.shape[1] == 3:
                    colors = np.column_stack((colors, np.full(len(colors), 255, dtype=np.ubyte)))
                has_colors = True
            if isinstance(node, Mesh):
                texcoords = _derive_vertex_texcoords(node)
                if texcoords.shape[0] == len(vertices):
                    has_texcoords = True

            vertices_parts.append(vertices)
            normals_parts.append(normals)
            colors_parts.append(colors)
            texcoord_parts.append(texcoords)

            if isinstance(node, Mesh) and len(getattr(node, 'm_faces', [])):
                source_faces = node.getPolygons() if node.hasPolygonTopology() else node.m_faces
                faces_parts.extend(np.asarray(face, dtype=np.int64) + vertex_offset for face in source_faces)
                derived_cursor = 0
                for polygon in source_faces:
                    tri_count = len(polygon) - 2
                    if len(node.m_fcolors):
                        values = node.m_fcolors[derived_cursor:derived_cursor + tri_count]
                        if not np.all(values == values[0]):
                            raise ValueError("PLY face color differs across derived triangles of one polygon")
                        face_colors.append(values[0].copy())
                        has_face_colors = True
                    else:
                        face_colors.append(None)
                    if len(node.m_fnormals):
                        values = node.m_fnormals[derived_cursor:derived_cursor + tri_count]
                        if not np.allclose(values, values[0], atol=1e-6):
                            raise ValueError("PLY face normal differs across derived triangles of one polygon")
                        face_normals.append(values[0].copy())
                        has_face_normals = True
                    else:
                        face_normals.append(None)
                    if len(node.m_tcoords):
                        if node.m_tindices.shape != node.m_faces.shape or int(node.m_tindices.max(initial=0)) >= len(node.m_tcoords):
                            raise ValueError("PLY texture index array is incomplete or out of range")
                        corner_indices = node.m_tindices[derived_cursor:derived_cursor + tri_count]
                        if tri_count == 2 and (corner_indices[0, 0] != corner_indices[1, 0] or corner_indices[0, 2] != corner_indices[1, 1]):
                            raise ValueError("PLY polygon UV corners conflict with the fixed fan")
                        uv = [node.m_tcoords[int(corner_indices[0, i])] for i in range(3)]
                        if tri_count == 2:
                            uv.append(node.m_tcoords[int(corner_indices[1, 2])])
                        face_texcoords.append(np.asarray(uv, dtype=np.float32))
                        has_face_texcoords = True
                    else:
                        face_texcoords.append(None)
                    derived_cursor += tri_count
            vertex_offset += len(vertices)
            if progress_cb:
                progress_cb(5 + int(node_idx / total_nodes * 35))

        if not vertices_parts:
            print("ParserPLY.save: brak wierzcholkow do zapisu")
            return False

        if status_cb:
            status_cb("Scalam dane PLY...")
        vertices = np.vstack(vertices_parts).astype(np.float32)
        total_vertices = vertices.shape[0]

        if has_normals:
            if any(normals.shape[0] != len(verts) for verts, normals in zip(vertices_parts, normals_parts)):
                raise ValueError("PLY cannot represent mixed presence of per-vertex normals")
            merged_normals = np.zeros((total_vertices, 3), dtype=np.float32)
            offset = 0
            for verts, normals in zip(vertices_parts, normals_parts):
                n = len(verts)
                if normals.shape[0] == n:
                    merged_normals[offset:offset+n] = normals
                offset += n
        else:
            merged_normals = np.empty((0, 3), dtype=np.float32)

        if has_colors:
            if any(colors.shape[0] != len(verts) for verts, colors in zip(vertices_parts, colors_parts)):
                raise ValueError("PLY cannot represent mixed presence of per-vertex colors")
            merged_colors = np.full((total_vertices, 4), 255, dtype=np.ubyte)
            merged_colors[:, :3] = 200
            offset = 0
            for verts, colors in zip(vertices_parts, colors_parts):
                n = len(verts)
                if colors.shape[0] == n:
                    merged_colors[offset:offset+n] = colors
                offset += n
        else:
            merged_colors = np.empty((0, 4), dtype=np.ubyte)

        if has_texcoords:
            if any(texcoords.shape[0] != len(verts) for verts, texcoords in zip(vertices_parts, texcoord_parts)):
                raise ValueError("PLY cannot represent mixed presence of per-vertex texture coordinates")
            merged_texcoords = np.zeros((total_vertices, 2), dtype=np.float32)
            offset = 0
            for verts, texcoords in zip(vertices_parts, texcoord_parts):
                n = len(verts)
                if texcoords.shape[0] == n:
                    merged_texcoords[offset:offset+n] = texcoords
                offset += n
        else:
            merged_texcoords = np.empty((0, 2), dtype=np.float32)

        faces = faces_parts
        if has_face_colors and any(value is None for value in face_colors):
            raise ValueError("PLY cannot represent mixed presence of per-face colors")
        if has_face_normals and any(value is None for value in face_normals):
            raise ValueError("PLY cannot represent mixed presence of per-face normals")
        if has_face_texcoords and any(value is None for value in face_texcoords):
            raise ValueError("PLY cannot represent mixed presence of face corner texture coordinates")

        try:
            if status_cb:
                status_cb("ZapisujÄ™ nagĹ‚Ăłwek PLY...")
            with open(path, 'w', encoding='utf-8', newline='\n') as f:
                f.write("ply\n")
                f.write("format ascii 1.0\n")
                f.write(f"comment Created by pyDpVision for {getattr(obj, 'label', 'object')}\n")
                f.write(f"element vertex {len(vertices)}\n")
                f.write("property float x\n")
                f.write("property float y\n")
                f.write("property float z\n")
                if has_normals:
                    f.write("property float nx\n")
                    f.write("property float ny\n")
                    f.write("property float nz\n")
                if has_colors:
                    f.write("property uchar red\n")
                    f.write("property uchar green\n")
                    f.write("property uchar blue\n")
                    f.write("property uchar alpha\n")
                if has_texcoords:
                    f.write("property float u\n")
                    f.write("property float v\n")
                if len(faces):
                    f.write(f"element face {len(faces)}\n")
                    f.write("property list uchar int vertex_indices\n")
                    if has_face_colors:
                        f.write("property uchar red\nproperty uchar green\nproperty uchar blue\nproperty uchar alpha\n")
                    if has_face_normals:
                        f.write("property float nx\nproperty float ny\nproperty float nz\n")
                    if has_face_texcoords:
                        f.write("property list uchar float texcoord\n")
                f.write("end_header\n")
                if progress_cb:
                    progress_cb(55)

                total_vertices_safe = max(len(vertices), 1)
                for i, vert in enumerate(vertices):
                    parts = [f"{vert[0]:.6f}", f"{vert[1]:.6f}", f"{vert[2]:.6f}"]
                    if has_normals:
                        parts.extend([
                            f"{merged_normals[i, 0]:.6f}",
                            f"{merged_normals[i, 1]:.6f}",
                            f"{merged_normals[i, 2]:.6f}",
                        ])
                    if has_colors:
                        parts.extend([str(int(v)) for v in merged_colors[i]])
                    if has_texcoords:
                        parts.extend([f"{merged_texcoords[i, 0]:.6f}", f"{merged_texcoords[i, 1]:.6f}"])
                    f.write(" ".join(parts) + "\n")
                    if progress_cb and ((i + 1) % max(total_vertices_safe // 100, 1024) == 0 or i + 1 == total_vertices_safe):
                        progress_cb(55 + int((i + 1) / total_vertices_safe * 35))

                if status_cb and len(faces):
                    status_cb("ZapisujÄ™ face'y PLY...")
                total_faces_safe = max(len(faces), 1)
                for face_idx, face in enumerate(faces, start=1):
                    fields = [str(len(face))] + [str(int(index)) for index in face]
                    if has_face_colors:
                        fields.extend(str(int(v)) for v in face_colors[face_idx - 1])
                    if has_face_normals:
                        fields.extend(f"{float(v):.6f}" for v in face_normals[face_idx - 1])
                    if has_face_texcoords:
                        uv = face_texcoords[face_idx - 1]
                        fields.append(str(uv.size))
                        fields.extend(f"{float(v):.6f}" for v in uv.reshape(-1))
                    f.write(" ".join(fields) + "\n")
                    if progress_cb and len(faces):
                        if face_idx % max(total_faces_safe // 10, 1024) == 0 or face_idx == total_faces_safe:
                            progress_cb(90 + int(face_idx / total_faces_safe * 10))
            if progress_cb:
                progress_cb(100)
            return True
        except Exception as e:
            print(f"ParserPLY.save: blad zapisu PLY: {e}")
            return False

    @staticmethod
    def inPlugin():
        return False


ParserPLY.regParser()
