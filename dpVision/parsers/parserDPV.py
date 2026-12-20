# -*- coding: utf-8 -*-

import os
import math
import shutil
import stat
import struct
import tempfile
import zipfile
import xml.etree.ElementTree as ET
from pathlib import Path, PurePosixPath

import numpy as np
from PyQt5.QtGui import QColor

from .. import (
    Annotation,
    AnnotationElipsoide,
    AnnotationPath,
    AnnotationPlane,
    AnnotationPoint,
    AnnotationSphere,
    AnnotationTriangle,
    BinaryVolume,
    Mesh,
    Parser,
    PointCloud,
    Transform,
)
from .parserOBJ import ParserOBJ


_DPVB_HEADER = struct.Struct("<8sH3Q15dQ")
_DPVB_MAGIC = b"DPV BIN1"


class ParserDPV(Parser):
    descr = "dpVision archive"
    load_exts = [".dpvision"]
    save_exts = [".dpvision"]

    @staticmethod
    def check_by_content(path):
        try:
            with zipfile.ZipFile(path, "r") as archive:
                return "structure.xml" in archive.namelist()
        except Exception:
            return False

    @classmethod
    def canSaveObject(cls, obj):
        return cls._is_supported_tree(obj)

    @classmethod
    def supports_save_progress(cls):
        return True

    @classmethod
    def _is_supported_tree(cls, obj):
        if not cls._is_supported_node(obj):
            return False
        for child in obj.children():
            if not cls._is_supported_tree(child):
                return False
        return True

    @classmethod
    def _count_supported_nodes(cls, obj):
        if obj is None:
            return 0
        count = 1 if cls._is_supported_node(obj) else 0
        for child in obj.children():
            count += cls._count_supported_nodes(child)
        return count

    @staticmethod
    def _is_supported_node(obj):
        return isinstance(
            obj,
            (
                Transform,
                Mesh,
                PointCloud,
                AnnotationPoint,
                AnnotationPath,
                AnnotationPlane,
                AnnotationElipsoide,
                AnnotationSphere,
                AnnotationTriangle,
                BinaryVolume,
            ),
        )

    @staticmethod
    def _color_to_text(color):
        return f"{color.red()} {color.green()} {color.blue()} {color.alpha()}"

    @staticmethod
    def _text_to_color(text, fallback):
        if not text:
            return fallback
        try:
            parts = [int(v) for v in text.split()]
            if len(parts) == 3:
                parts.append(255)
            if len(parts) != 4:
                return fallback
            return QColor(*parts)
        except Exception:
            return fallback

    @staticmethod
    def _vec_to_text(vec):
        arr = np.asarray(vec, dtype=np.float64).reshape(-1)
        return " ".join(f"{value:.16g}" for value in arr.tolist())

    @staticmethod
    def _text_to_vec(text, size):
        values = [float(v) for v in text.split()]
        if len(values) != size:
            raise ValueError(f"Expected {size} values, got {len(values)}")
        return values

    @staticmethod
    def _write_mesh_sidecar(mesh, path):
        """Write a language-neutral little-endian DPVM v1 array container."""
        polygons = mesh.getPolygons() if mesh.hasPolygonTopology() else tuple(mesh.m_faces)
        if mesh.m_vertices.ndim != 2 or mesh.m_vertices.shape[1] != 3 or not np.isfinite(mesh.m_vertices).all():
            raise ValueError('DPVM requires finite (N,3) vertex coordinates')
        if any(len(face) < 3 or int(np.min(face)) < 0 or int(np.max(face)) >= len(mesh.m_vertices)
               for face in polygons):
            raise ValueError('DPVM polygon connectivity is invalid')
        if not mesh.hasPolygonTopology() and any(len(face) != 3 for face in polygons):
            raise ValueError('DPVM legacy mesh mode requires triangles')
        triangle_count = len(mesh.m_faces)
        for name, array, rows, width in (
            ('vertex colors', mesh.m_vcolors, len(mesh.m_vertices), 4),
            ('vertex normals', mesh.m_vnormals, len(mesh.m_vertices), 3),
            ('face colors', mesh.m_fcolors, triangle_count, 4),
            ('face normals', mesh.m_fnormals, triangle_count, 3),
            ('texture coordinates', mesh.m_tcoords, len(mesh.m_tcoords), 2),
            ('texture indices', mesh.m_tindices, triangle_count, 3),
        ):
            if array.ndim != 2 or array.shape[1] != width or len(array) not in (0, rows):
                raise ValueError(f'DPVM {name} has an invalid shape')
        if mesh.m_tindices.size and (int(mesh.m_tindices.min()) < 0 or int(mesh.m_tindices.max()) >= len(mesh.m_tcoords)):
            raise ValueError('DPVM texture index is out of range')
        for name, array in (('vertex normals', mesh.m_vnormals), ('face normals', mesh.m_fnormals), ('texture coordinates', mesh.m_tcoords)):
            if not np.isfinite(array).all():
                raise ValueError(f'DPVM {name} contain non-finite values')
        indices = np.asarray([int(v) for face in polygons for v in face], dtype='<u4')
        offsets = np.zeros(len(polygons) + 1, dtype='<u8')
        if polygons:
            np.cumsum([len(face) for face in polygons], out=offsets[1:])
        arrays = [
            (1, np.asarray(mesh.m_vertices, dtype='<f4')),
            (2, indices), (3, offsets),
            (4, np.asarray(mesh.m_vcolors, dtype='u1')),
            (5, np.asarray(mesh.m_vnormals, dtype='<f4')),
            (6, np.asarray(mesh.m_fcolors, dtype='u1')),
            (7, np.asarray(mesh.m_fnormals, dtype='<f4')),
            (8, np.asarray(mesh.m_tcoords, dtype='<f4')),
            (9, np.asarray(mesh.m_tindices, dtype='<u4')),
        ]
        dtype_codes = {np.dtype('float32'): 1, np.dtype('uint8'): 2,
                       np.dtype('uint32'): 3, np.dtype('uint64'): 4}
        with open(path, 'wb') as stream:
            stream.write(struct.pack('<8sHHI', b'DPV MESH', 1,
                                     int(mesh.hasPolygonTopology()), len(arrays)))
            for array_id, array in arrays:
                array = np.ascontiguousarray(array)
                if array.ndim > 4:
                    raise ValueError('DPVM arrays support at most four dimensions')
                code = dtype_codes[array.dtype]
                payload = array.tobytes(order='C')
                stream.write(struct.pack('<HBB', array_id, code, array.ndim))
                if array.ndim:
                    stream.write(struct.pack('<' + 'Q' * array.ndim, *array.shape))
                stream.write(struct.pack('<Q', len(payload)))
                stream.write(payload)

    @staticmethod
    def _read_mesh_sidecar(path, mesh):
        """Restore and validate DPVM v1 arrays without object deserialization."""
        dtypes = {1: np.dtype('<f4'), 2: np.dtype('u1'),
                  3: np.dtype('<u4'), 4: np.dtype('<u8')}
        required_codes = {1: 1, 2: 3, 3: 4, 4: 2, 5: 1,
                          6: 2, 7: 1, 8: 1, 9: 3}
        with open(path, 'rb') as stream:
            file_size = os.path.getsize(path)
            header = stream.read(16)
            if len(header) != 16:
                raise ValueError('Truncated DPVM header')
            magic, version, polygon_mode, count = struct.unpack('<8sHHI', header)
            if magic != b'DPV MESH' or version != 1 or polygon_mode not in (0, 1) or count != 9:
                raise ValueError('Unsupported DPVM geometry sidecar')
            arrays = {}
            for array_index in range(count):
                raw = stream.read(4)
                if len(raw) != 4:
                    raise ValueError('Truncated DPVM array descriptor')
                array_id, dtype_code, ndim = struct.unpack('<HBB', raw)
                if (array_id != array_index + 1 or array_id not in required_codes
                        or dtype_code != required_codes[array_id] or ndim > 4):
                    raise ValueError('Invalid DPVM array type or rank')
                shape_raw = stream.read(8 * ndim)
                length_raw = stream.read(8)
                if len(shape_raw) != 8 * ndim or len(length_raw) != 8:
                    raise ValueError('Truncated DPVM array shape')
                shape = struct.unpack('<' + 'Q' * ndim, shape_raw) if ndim else ()
                length, = struct.unpack('<Q', length_raw)
                dtype = dtypes[dtype_code]
                expected_length = math.prod(shape) * dtype.itemsize
                if length != expected_length or length > file_size - stream.tell():
                    raise ValueError('DPVM array byte length does not match shape')
                data = stream.read(length)
                if len(data) != length:
                    raise ValueError('Truncated DPVM array payload')
                if array_id in arrays:
                    raise ValueError('Duplicate DPVM array identifier')
                arrays[array_id] = np.frombuffer(data, dtype=dtype).reshape(shape).copy()
            if stream.read(1) or set(arrays) != set(range(1, 10)):
                raise ValueError('Unexpected or missing DPVM array data')
        vertices, indices, offsets = arrays[1], arrays[2], arrays[3]
        if vertices.ndim != 2 or vertices.shape[1:] != (3,) or not np.isfinite(vertices).all():
            raise ValueError('Invalid DPVM vertices')
        if (indices.ndim != 1 or offsets.ndim != 1 or not len(offsets) or offsets[0] != 0
                or offsets[-1] != len(indices)
                or any(int(b) < int(a) for a, b in zip(offsets[:-1], offsets[1:]))
                or any(int(b) - int(a) < 3 for a, b in zip(offsets[:-1], offsets[1:]))):
            raise ValueError('Invalid DPVM polygon offsets')
        if len(indices) and int(indices.max()) >= len(vertices):
            raise ValueError('DPVM vertex index out of range')
        polygons = [indices[int(a):int(b)] for a, b in zip(offsets[:-1], offsets[1:])]
        if polygon_mode and any(len(face) not in (3, 4) for face in polygons):
            raise ValueError('Unsupported polygon arity in DPVM polygon mode')
        if not polygon_mode and any(len(face) != 3 for face in polygons):
            raise ValueError('Non-triangle face in DPVM legacy mode')
        triangle_count = sum(len(face) - 2 for face in polygons)
        for name, array_id, width, expected_rows in (
            ('vertex colors', 4, 4, len(vertices)),
            ('vertex normals', 5, 3, len(vertices)),
            ('face colors', 6, 4, triangle_count),
            ('face normals', 7, 3, triangle_count),
            ('texture coordinates', 8, 2, None),
            ('texture indices', 9, 3, triangle_count),
        ):
            array = arrays[array_id]
            if array.ndim != 2 or array.shape[1:] != (width,):
                raise ValueError(f'Invalid DPVM {name} shape')
            if expected_rows is not None and len(array) not in (0, expected_rows):
                raise ValueError(f'Invalid DPVM {name} row count')
        if (not np.isfinite(arrays[5]).all() or not np.isfinite(arrays[7]).all()
                or not np.isfinite(arrays[8]).all()):
            raise ValueError('DPVM attributes contain non-finite values')
        if arrays[9].size and int(arrays[9].max()) >= len(arrays[8]):
            raise ValueError('DPVM texture index out of range')
        mesh.m_vertices = np.asarray(vertices, dtype=np.float32)
        if polygon_mode:
            mesh.setPolygons(polygons)
        else:
            mesh.m_faces = np.asarray(polygons, dtype=np.uint32).reshape(-1, 3)
        (mesh.m_vcolors, mesh.m_vnormals, mesh.m_fcolors,
         mesh.m_fnormals, mesh.m_tcoords, mesh.m_tindices) = (
            arrays[i] for i in range(4, 10))
        return polygon_mode

    @staticmethod
    def _set_common_fields(elem, obj, obj_id, parent_id):
        elem.set("id", obj_id)
        elem.set("parent", parent_id or "")
        elem.set("label", getattr(obj, "label", obj.__class__.__name__))
        descr = getattr(obj, "description", "")
        if descr:
            descr_elem = ET.SubElement(elem, "descr")
            descr_elem.text = descr
        for name, value in (("checked", obj.checked), ("show_self", obj.m_showSelf),
                            ("show_kids", obj.m_showKids), ("show_bounds", obj.m_showBB),
                            ("locked", obj.locked)):
            elem.set(name, "1" if value else "0")

    @staticmethod
    def _write_binary_volume_sidecar(volume, path):
        """Write versioned grid metadata followed by the unchanged packed bytes."""
        shape = volume.shape_zyx
        geometry = (*volume.origin_xyz, *volume.spacing_xyz,
                    *(value for row in volume.basis_xyz for value in row))
        packed = volume._packed
        with open(path, "wb") as stream:
            stream.write(_DPVB_HEADER.pack(
                _DPVB_MAGIC, 1, *shape, *geometry, packed.nbytes))
            packed.tofile(stream)

    @staticmethod
    def _read_binary_volume_sidecar(path):
        """Read and validate a packed BinaryVolume sidecar without unpacking it."""
        file_size = os.path.getsize(path)
        with open(path, "rb") as stream:
            raw = stream.read(_DPVB_HEADER.size)
            if len(raw) != _DPVB_HEADER.size:
                raise ValueError("Truncated DPVB header")
            values = _DPVB_HEADER.unpack(raw)
            magic, version = values[:2]
            shape = tuple(values[2:5])
            geometry = values[5:20]
            payload_length = values[20]
            if magic != _DPVB_MAGIC or version != 1:
                raise ValueError("Unsupported DPVB format or version")
            if any(dimension > np.iinfo(np.intp).max for dimension in shape):
                raise ValueError("DPVB shape exceeds this platform's array limits")
            row_bytes = (shape[2] + 7) // 8
            expected = math.prod((shape[0], shape[1], row_bytes))
            if payload_length != expected or file_size != _DPVB_HEADER.size + expected:
                raise ValueError("DPVB payload length does not match its shape")
            payload = np.fromfile(stream, dtype=np.uint8, count=expected)
            if payload.size != expected:
                raise ValueError("Truncated DPVB payload")
        payload.shape = (shape[0], shape[1], row_bytes)
        packed = payload
        origin, spacing = geometry[:3], geometry[3:6]
        basis = np.asarray(geometry[6:], dtype=np.float64).reshape(3, 3)
        return BinaryVolume._from_packed_payload(
            shape, packed, origin_xyz=origin, spacing_xyz=spacing, basis_xyz=basis)

    @staticmethod
    def _copy_material(material):
        new_material = Mesh.Material()
        new_material.ambient = list(material.ambient)
        new_material.diffuse = list(material.diffuse)
        new_material.specular = list(material.specular)
        new_material.alpha = float(material.alpha)
        new_material.shinines = float(material.shinines)
        new_material.dTexFileName = str(material.dTexFileName)
        new_material.dTexImage = material.dTexImage.copy() if getattr(material, "dTexImage", None) is not None else None
        new_material.dTexture = None
        return new_material

    @staticmethod
    def _clone_geometry_node(node):
        if isinstance(node, Mesh):
            clone = Mesh()
            clone.m_faces = np.array(node.m_faces, dtype=np.uint, copy=True)
            clone.m_fcolors = np.array(node.m_fcolors, dtype=np.ubyte, copy=True)
            clone.m_fnormals = np.array(node.m_fnormals, dtype=np.float32, copy=True)
            clone.m_tcoords = np.array(node.m_tcoords, dtype=np.float32, copy=True)
            clone.m_tindices = np.array(node.m_tindices, dtype=np.uint, copy=True)
            clone.b_renderTexture = bool(node.b_renderTexture)
            clone.b_renderSmooth = bool(node.b_renderSmooth)
            clone.gl_renderAs = int(node.gl_renderAs)
            clone.edge_display_mode = node.edge_display_mode
            clone.edge_color = tuple(node.edge_color)
            clone.edge_width = float(node.edge_width)
            clone.currentMaterial = str(node.currentMaterial)
            clone.materials = {
                name: ParserDPV._copy_material(material)
                for name, material in node.materials.items()
            }
        else:
            clone = PointCloud()

        clone.label = getattr(node, "label", clone.__class__.__name__)
        clone.description = getattr(node, "description", "")
        clone.m_vertices = np.array(node.m_vertices, dtype=np.float32, copy=True)
        clone.m_vcolors = np.array(node.m_vcolors, dtype=np.ubyte, copy=True)
        clone.m_vnormals = np.array(node.m_vnormals, dtype=np.float32, copy=True)
        return clone

    @staticmethod
    def _write_mesh_state(elem, mesh, node_dir, obj_id):
        state = ET.SubElement(elem, "mesh_state")
        state.set("version", "1")
        state.set("polygon_mode", "1" if mesh.hasPolygonTopology() else "0")
        state.set("current_material", str(mesh.currentMaterial))
        state.set("render_texture", "1" if mesh.b_renderTexture else "0")
        state.set("render_smooth", "1" if mesh.b_renderSmooth else "0")
        state.set("render_as", str(int(mesh.gl_renderAs)))
        state.set("edge_display_mode", mesh.edge_display_mode or "")
        state.set("edge_color", ParserDPV._vec_to_text(mesh.edge_color))
        state.set("edge_width", f"{float(mesh.edge_width):.8g}")
        materials = ET.SubElement(state, "materials")
        for index, (name, material) in enumerate(mesh.materials.items()):
            values = np.asarray(material.ambient + material.diffuse + material.specular +
                                [material.alpha, material.shinines], dtype=np.float64)
            if not np.isfinite(values).all():
                raise ValueError(f"DPV material {name!r} contains non-finite values")
            item = ET.SubElement(materials, "material")
            item.set("name", str(name))
            item.set("ambient", ParserDPV._vec_to_text(material.ambient))
            item.set("diffuse", ParserDPV._vec_to_text(material.diffuse))
            item.set("specular", ParserDPV._vec_to_text(material.specular))
            item.set("alpha", f"{float(material.alpha):.16g}")
            item.set("shininess", f"{float(material.shinines):.16g}")
            item.set("texture_file", os.path.basename(str(material.dTexFileName or "")))
            image = getattr(material, "dTexImage", None)
            if (image is None or image.isNull()) and material.dTexFileName:
                from PyQt5.QtGui import QImage
                candidate = QImage(str(material.dTexFileName))
                if not candidate.isNull():
                    image = candidate
            if image is not None and not image.isNull():
                texture_path = f"{obj_id}-material-{index}.png"
                if not image.save(str(node_dir / texture_path)):
                    raise ValueError(f"Could not store DPV material texture {name!r}")
                item.set("texture_image", texture_path)

    @staticmethod
    def _read_mesh_state(elem, mesh, node_dir):
        state = elem.find("mesh_state")
        if state is None:
            return
        if state.get("version") != "1":
            raise ValueError("Unsupported DPV mesh state version")
        render_texture = state.get("render_texture", "1")
        render_smooth = state.get("render_smooth", "1")
        if render_texture not in ("0", "1") or render_smooth not in ("0", "1"):
            raise ValueError("Invalid DPV mesh render flags")
        mesh.b_renderTexture = render_texture == "1"
        mesh.b_renderSmooth = render_smooth == "1"
        mesh.gl_renderAs = int(state.get("render_as", str(mesh.gl_renderAs)))
        if mesh.gl_renderAs not in (0, 1, 4):
            raise ValueError("Unsupported DPV mesh render mode")
        edge_mode = state.get("edge_display_mode", "")
        if edge_mode not in ("", "faces", "edges", "faces_edges", "triangles", "vertices"):
            raise ValueError("Unsupported DPV mesh edge display mode")
        mesh.edge_display_mode = edge_mode or None
        mesh.edge_color = tuple(ParserDPV._text_to_vec(state.get("edge_color", "0.05 0.05 0.05"), 3))
        mesh.edge_width = float(state.get("edge_width", "1"))
        if not np.isfinite(mesh.edge_width) or mesh.edge_width < 1:
            raise ValueError("Invalid DPV mesh edge width")
        mesh.currentMaterial = state.get("current_material", "")
        restored = {}
        material_group = state.find("materials")
        if material_group is None:
            raise ValueError("DPV mesh material state is missing")
        for item in material_group.findall("material") if material_group is not None else ():
            material = Mesh.Material()
            material.ambient = ParserDPV._text_to_vec(item.get("ambient", "0.2 0.2 0.2"), 3)
            material.diffuse = ParserDPV._text_to_vec(item.get("diffuse", "0.6 0.6 0.6"), 3)
            material.specular = ParserDPV._text_to_vec(item.get("specular", "0 0 0"), 3)
            material.alpha = float(item.get("alpha", "1"))
            material.shinines = float(item.get("shininess", "0"))
            if not np.isfinite(np.asarray(material.ambient + material.diffuse + material.specular +
                                          [material.alpha, material.shinines], dtype=np.float64)).all():
                raise ValueError("DPV material contains non-finite values")
            material.dTexFileName = item.get("texture_file", "")
            image_name = item.get("texture_image", "")
            if image_name:
                image_path = (node_dir / image_name).resolve()
                if node_dir.resolve() not in image_path.parents:
                    raise ValueError("Unsafe DPV material image path")
                from PyQt5.QtGui import QImage
                image = QImage(str(image_path))
                if image.isNull():
                    raise ValueError("Invalid embedded DPV material image")
                material.dTexImage = image
            material.dTexture = None
            material_name = item.get("name", "")
            if material_name in restored:
                raise ValueError("Duplicate DPV material name")
            restored[material_name] = material
        if not restored:
            raise ValueError("DPV mesh material list is empty")
        mesh.materials = restored
        if mesh.currentMaterial not in mesh.materials:
            raise ValueError("DPV active material is missing")

    @staticmethod
    def _safe_member_path(root, relative):
        value = str(relative or "")
        if "\\" in value or "\x00" in value:
            raise ValueError("Unsafe DPV archive path")
        raw_parts = value.rstrip("/").split("/")
        if not value or any(part in ("", ".", "..") for part in raw_parts):
            raise ValueError("Unsafe DPV archive path")
        pure = PurePosixPath(value)
        if pure.is_absolute() or any(part in ("", ".", "..") for part in pure.parts) or ":" in value:
            raise ValueError("Unsafe DPV archive path")
        base = Path(root).resolve()
        resolved = base.joinpath(*pure.parts).resolve()
        if resolved != base and base not in resolved.parents:
            raise ValueError("DPV archive path escapes extraction directory")
        return resolved

    @staticmethod
    def _write_annotation(elem, obj):
        properties = ET.SubElement(elem, "properties")
        properties.set("color", ParserDPV._color_to_text(obj.m_color))
        properties.set("selcolor", ParserDPV._color_to_text(obj.m_selcolor))

        if isinstance(obj, AnnotationPoint):
            elem.set("type", "point")
            ET.SubElement(elem, "point").text = ParserDPV._vec_to_text(obj.getPoint())
            vector = obj.getVector()
            if vector is not None:
                vector_elem = ET.SubElement(elem, "vector")
                vector_elem.set("show", "1" if obj.m_showVector else "0")
                vector_elem.text = ParserDPV._vec_to_text(vector)
        elif isinstance(obj, AnnotationPath):
            elem.set("type", "path")
            points_elem = ET.SubElement(elem, "points")
            points_elem.set("width", f"{float(obj.m_width):.16g}")
            points_elem.text = ";".join(ParserDPV._vec_to_text(pt) for pt in obj.m_points)
        elif isinstance(obj, AnnotationPlane):
            elem.set("type", "plane")
            ET.SubElement(elem, "center").text = ParserDPV._vec_to_text(obj.m_center)
            ET.SubElement(elem, "normal").text = ParserDPV._vec_to_text(obj.normal_vector)
            ET.SubElement(elem, "size").text = ParserDPV._vec_to_text(obj.m_size)
        elif isinstance(obj, AnnotationElipsoide):
            elem.set("type", "elipsoide")
            ET.SubElement(elem, "center").text = ParserDPV._vec_to_text(obj.position)
            ET.SubElement(elem, "radii").text = ParserDPV._vec_to_text(obj.getRadii())
            ET.SubElement(elem, "axis_x").text = ParserDPV._vec_to_text(obj.axis_x)
            ET.SubElement(elem, "axis_y").text = ParserDPV._vec_to_text(obj.axis_y)
            ET.SubElement(elem, "axis_z").text = ParserDPV._vec_to_text(obj.axis_z)
        elif isinstance(obj, AnnotationSphere):
            elem.set("type", "sphere")
            ET.SubElement(elem, "center").text = ParserDPV._vec_to_text(obj.position)
            ET.SubElement(elem, "radius").text = f"{float(obj.radius):.16g}"
        elif isinstance(obj, AnnotationTriangle):
            elem.set("type", "triangle")
            ET.SubElement(elem, "A").text = ParserDPV._vec_to_text(obj.m_pA)
            ET.SubElement(elem, "B").text = ParserDPV._vec_to_text(obj.m_pB)
            ET.SubElement(elem, "C").text = ParserDPV._vec_to_text(obj.m_pC)
        else:
            raise TypeError(f"Unsupported annotation type: {type(obj).__name__}")

    @staticmethod
    def _read_annotation(elem):
        ann_type = elem.get("type", "")
        if ann_type == "point":
            point = ParserDPV._text_to_vec(elem.findtext("point", "0 0 0"), 3)
            vector_elem = elem.find("vector")
            vector = None
            show = True
            if vector_elem is not None and (vector_elem.text or "").strip():
                vector = ParserDPV._text_to_vec(vector_elem.text, 3)
                show = vector_elem.get("show", "1") != "0"
            obj = AnnotationPoint(point=point, vector=vector)
            obj.m_showVector = show and vector is not None
        elif ann_type == "path":
            obj = AnnotationPath()
            points_elem = elem.find("points")
            if points_elem is not None:
                obj.m_width = float(points_elem.get("width", "1.0"))
                text = (points_elem.text or "").strip()
                if text:
                    obj.m_points = [ParserDPV._text_to_vec(chunk.strip(), 3) for chunk in text.split(";") if chunk.strip()]
        elif ann_type == "plane":
            center = ParserDPV._text_to_vec(elem.findtext("center", "0 0 0"), 3)
            normal = ParserDPV._text_to_vec(elem.findtext("normal", "0 0 1"), 3)
            size = ParserDPV._text_to_vec(elem.findtext("size", "10 10"), 2)
            obj = AnnotationPlane(pC=center, pN=normal, size=size)
        elif ann_type == "elipsoide":
            center = ParserDPV._text_to_vec(elem.findtext("center", "0 0 0"), 3)
            radii = ParserDPV._text_to_vec(elem.findtext("radii", "1 1 1"), 3)
            axis_x = ParserDPV._text_to_vec(elem.findtext("axis_x", "1 0 0"), 3)
            axis_y = ParserDPV._text_to_vec(elem.findtext("axis_y", "0 1 0"), 3)
            axis_z = ParserDPV._text_to_vec(elem.findtext("axis_z", "0 0 1"), 3)
            obj = AnnotationElipsoide(position=center, radii=radii, axis_x=axis_x, axis_y=axis_y, axis_z=axis_z)
        elif ann_type == "sphere":
            obj = AnnotationSphere()
            obj.position = ParserDPV._text_to_vec(elem.findtext("center", "0 0 0"), 3)
            obj.radius = float(elem.findtext("radius", "1.0"))
        elif ann_type == "triangle":
            p_a = ParserDPV._text_to_vec(elem.findtext("A", "0 0 0"), 3)
            p_b = ParserDPV._text_to_vec(elem.findtext("B", "0 0 0"), 3)
            p_c = ParserDPV._text_to_vec(elem.findtext("C", "0 0 0"), 3)
            obj = AnnotationTriangle(pA=p_a, pB=p_b, pC=p_c)
        else:
            raise ValueError(f"Unsupported annotation type in archive: {ann_type}")

        props = elem.find("properties")
        if props is not None:
            obj.m_color = ParserDPV._text_to_color(props.get("color", ""), obj.m_color)
            obj.m_selcolor = ParserDPV._text_to_color(props.get("selcolor", ""), obj.m_selcolor)
        return obj

    @classmethod
    def load(cls, path):
        try:
            with tempfile.TemporaryDirectory() as temp_dir:
                with zipfile.ZipFile(path, "r") as archive:
                    names = set()
                    for info in archive.infolist():
                        cls._safe_member_path(temp_dir, info.filename)
                        if info.filename in names:
                            raise ValueError("Duplicate DPV archive member")
                        names.add(info.filename)
                        if stat.S_ISLNK(info.external_attr >> 16):
                            raise ValueError("DPV archive may not contain symbolic links")
                        target = cls._safe_member_path(temp_dir, info.filename)
                        if info.is_dir():
                            target.mkdir(parents=True, exist_ok=True)
                        else:
                            target.parent.mkdir(parents=True, exist_ok=True)
                            with archive.open(info, "r") as source, open(target, "wb") as destination:
                                shutil.copyfileobj(source, destination)
                    if "structure.xml" not in names:
                        raise ValueError("DPV archive does not contain structure.xml")
                    with archive.open("structure.xml", "r") as xml_file:
                        root = ET.parse(xml_file).getroot()

                records = {}
                for elem in root.findall("object"):
                    obj_id = elem.get("id", "")
                    parent_id = elem.get("parent", "")
                    obj_class = elem.get("class", "")
                    obj_type = elem.get("type", "")
                    obj = None

                    if obj_class == "object":
                        if obj_type == "binary_volume":
                            file_elem = elem.find("file")
                            if file_elem is None or file_elem.get("format") != "dpvb":
                                raise ValueError("DPV BinaryVolume reference is missing or malformed")
                            if file_elem.get("version") != "1":
                                raise ValueError("Unsupported DPV BinaryVolume version")
                            rel_dir = elem.get("path", "")
                            obj_dir = cls._safe_member_path(temp_dir, rel_dir.rstrip("/")) if rel_dir else Path(temp_dir)
                            sidecar_path = cls._safe_member_path(obj_dir, file_elem.get("data", ""))
                            obj = cls._read_binary_volume_sidecar(sidecar_path)
                        elif obj_type == "transformation":
                            obj = Transform()
                            matrix_text = elem.findtext("matrix", "")
                            if matrix_text.strip():
                                obj.fromNumPy(cls._text_to_vec(matrix_text, 16))
                        elif obj_type == "mesh":
                            file_elem = elem.find("file")
                            if file_elem is None:
                                continue
                            rel_dir = elem.get("path", "")
                            rel_obj = file_elem.get("data", obj_id + ".obj")
                            obj_dir = cls._safe_member_path(temp_dir, rel_dir.rstrip("/")) if rel_dir else Path(temp_dir)
                            obj_path = cls._safe_member_path(obj_dir, rel_obj)
                            native_name = file_elem.get("native", "")
                            if native_name:
                                if file_elem.get("native_version") != "1":
                                    raise ValueError("Unsupported DPV native geometry version")
                                obj = Mesh()
                                sidecar_mode = cls._read_mesh_sidecar(
                                    cls._safe_member_path(obj_dir, native_name), obj)
                                cls._read_mesh_state(elem, obj, obj_dir)
                                state = elem.find("mesh_state")
                                if state is None or state.get("polygon_mode") not in ("0", "1"):
                                    raise ValueError("DPV native mesh state is missing or malformed")
                                if int(state.get("polygon_mode")) != sidecar_mode:
                                    raise ValueError("DPV polygon mode disagrees with native geometry")
                            else:
                                obj = ParserOBJ.load(obj_path)
                        else:
                            continue
                    elif obj_class == "annotation":
                        obj = cls._read_annotation(elem)

                    if obj is None:
                        continue

                    obj.label = elem.get("label", obj.label)
                    obj.description = elem.findtext("descr", "")
                    if isinstance(obj, BinaryVolume):
                        keywords_elem = elem.find("keywords")
                        if keywords_elem is not None:
                            obj.keywords = {
                                item.text for item in keywords_elem.findall("keyword")
                                if item.text
                            }
                    for field, attr in (("checked", "checked"), ("show_self", "m_showSelf"),
                                        ("show_kids", "m_showKids"), ("show_bounds", "m_showBB"),
                                        ("locked", "locked")):
                        value = elem.get(field)
                        if value is not None:
                            if value not in ("0", "1"):
                                raise ValueError(f"Invalid DPV scene flag: {field}")
                            setattr(obj, attr, value == "1")
                    if isinstance(obj, BinaryVolume):
                        enabled = elem.get("surface_display_enabled")
                        if enabled is not None:
                            if enabled not in ("0", "1"):
                                raise ValueError("Invalid BinaryVolume surface display flag")
                            obj.surface_display_enabled = enabled == "1"
                        lighting = elem.get("surface_lighting_enabled")
                        if lighting is not None:
                            if lighting not in ("0", "1"):
                                raise ValueError("Invalid BinaryVolume surface lighting flag")
                            obj.surface_lighting_enabled = lighting == "1"
                        color = elem.get("surface_color")
                        if color is not None:
                            values = tuple(float(item) for item in color.split())
                            if (len(values) != 3 or not all(np.isfinite(values))
                                    or any(value < 0 or value > 1 for value in values)):
                                raise ValueError("Invalid BinaryVolume surface color")
                            obj.surface_color = values
                        scale = elem.get("surface_scale")
                        budget = elem.get("surface_budget_mib")
                        if scale is not None:
                            value = float(scale)
                            if not np.isfinite(value) or value <= 0:
                                raise ValueError("Invalid BinaryVolume surface scale")
                            obj.surface_scale = value
                        if budget is not None:
                            value = int(budget)
                            if value < 4 or value > 1024:
                                raise ValueError("Invalid BinaryVolume surface GPU budget")
                            obj.surface_budget_mib = value
                    records[obj_id] = {"obj": obj, "parent_id": parent_id}

                roots = []
                for obj_id, record in records.items():
                    obj = record["obj"]
                    parent_id = record["parent_id"]
                    parent_record = records.get(parent_id)
                    if parent_record is None:
                        roots.append(obj)
                        continue
                    parent = parent_record["obj"]
                    if hasattr(parent, "addChild"):
                        parent.addChild(obj)
                    else:
                        roots.append(obj)

                if not roots:
                    return None
                if len(roots) == 1:
                    return roots[0]

                scene = Transform()
                scene.label = os.path.basename(path)
                for root_obj in roots:
                    scene.addChild(root_obj)
                return scene
        except Exception as exc:
            print(f"ParserDPV.load failed: {exc}")
            return None

    @classmethod
    def save(cls, obj, path, progress_cb=None, status_cb=None):
        if not cls.canSaveObject(obj):
            print("ParserDPV.save: unsupported object tree")
            return False

        counter = 0
        total_nodes = max(cls._count_supported_nodes(obj), 1)
        processed_nodes = 0

        def next_id():
            nonlocal counter
            counter += 1
            return format(counter, "x")

        def save_node(node, workspace_elem, parent_id="", rel_dir=""):
            nonlocal processed_nodes
            obj_id = next_id()
            if isinstance(node, Annotation):
                elem = ET.SubElement(workspace_elem, "object")
                elem.set("class", "annotation")
                cls._set_common_fields(elem, node, obj_id, parent_id)
                cls._write_annotation(elem, node)
                processed_nodes += 1
                if progress_cb:
                    progress_cb(5 + int(processed_nodes / total_nodes * 55))
                return obj_id

            elem = ET.SubElement(workspace_elem, "object")
            elem.set("class", "object")
            elem.set("path", rel_dir.replace("\\", "/"))
            cls._set_common_fields(elem, node, obj_id, parent_id)

            if isinstance(node, Transform):
                elem.set("type", "transformation")
                matrix_elem = ET.SubElement(elem, "matrix")
                matrix_elem.text = cls._vec_to_text(node.toNumPy().reshape(-1))
            elif isinstance(node, BinaryVolume):
                elem.set("type", "binary_volume")
                elem.set("surface_display_enabled", "1" if node.surface_display_enabled else "0")
                elem.set("surface_lighting_enabled", "1" if node.surface_lighting_enabled else "0")
                elem.set("surface_color", " ".join(format(value, ".17g") for value in node.surface_color))
                elem.set("surface_scale", format(node.surface_scale, ".17g"))
                elem.set("surface_budget_mib", str(node.surface_budget_mib))
                keywords = getattr(node, "keywords", None)
                if keywords:
                    keyword_elem = ET.SubElement(elem, "keywords")
                    for value in sorted(str(item) for item in keywords):
                        item_elem = ET.SubElement(keyword_elem, "keyword")
                        item_elem.text = value
                file_elem = ET.SubElement(elem, "file")
                file_elem.set("format", "dpvb")
                file_elem.set("version", "1")
                file_elem.set("data", f"{obj_id}.dpvb")
                node_dir = Path(temp_dir, rel_dir)
                node_dir.mkdir(parents=True, exist_ok=True)
                cls._write_binary_volume_sidecar(node, node_dir / f"{obj_id}.dpvb")
            elif isinstance(node, (Mesh, PointCloud)):
                elem.set("type", "mesh")
                file_elem = ET.SubElement(elem, "file")
                file_elem.set("format", "obj")
                file_elem.set("data", f"{obj_id}.obj")
                file_elem.set("material", f"{obj_id}.mtl")

                node_dir = Path(temp_dir, rel_dir)
                node_dir.mkdir(parents=True, exist_ok=True)
                export_node = cls._clone_geometry_node(node)
                if isinstance(export_node, Mesh):
                    # The OBJ fallback is intentionally conventional and lossy;
                    # the DPVM sidecar above preserves these triangle attributes.
                    export_node.m_fcolors = np.empty((0, 4), dtype=np.ubyte)
                if status_cb:
                    status_cb(f"EksportujÄ™ geometriÄ™ {getattr(node, 'label', obj_id)} do OBJ...")
                if not ParserOBJ.save(export_node, str(node_dir / f"{obj_id}.obj")):
                    raise ValueError(f"Embedded OBJ export failed for {getattr(node, 'label', obj_id)}")

                if isinstance(node, Mesh):
                    native_name = f"{obj_id}.dpvm"
                    file_elem.set("native", native_name)
                    file_elem.set("native_version", "1")
                    cls._write_mesh_sidecar(node, node_dir / native_name)
                    cls._write_mesh_state(elem, node, node_dir, obj_id)

                texture_name = None
                if isinstance(export_node, Mesh):
                    current_material = export_node.materials.get(export_node.currentMaterial)
                    if current_material and current_material.dTexFileName:
                        texture_name = os.path.basename(current_material.dTexFileName)
                if texture_name:
                    file_elem.set("texture", texture_name)
            else:
                raise TypeError(f"Unsupported object type: {type(node).__name__}")

            processed_nodes += 1
            if progress_cb:
                progress_cb(5 + int(processed_nodes / total_nodes * 55))

            child_rel_dir = f"{rel_dir}{obj_id}/"
            for child in node.children():
                save_node(child, workspace_elem, obj_id, child_rel_dir)
            return obj_id

        try:
            with tempfile.TemporaryDirectory() as temp_dir:
                if status_cb:
                    status_cb("BudujÄ™ strukturÄ™ archiwum dpVision...")
                if progress_cb:
                    progress_cb(5)
                workspace = ET.Element("workspace", {"mode": "current"})
                save_node(obj, workspace)
                workspace.set("count", str(len(workspace.findall("object"))))

                xml_bytes = ET.tostring(workspace, encoding="utf-8", xml_declaration=True)
                if progress_cb:
                    progress_cb(65)

                with zipfile.ZipFile(path, "w", compression=zipfile.ZIP_DEFLATED) as archive:
                    if status_cb:
                        status_cb("PakujÄ™ structure.xml...")
                    archive.writestr("structure.xml", xml_bytes)
                    files_to_pack = [file_path for file_path in Path(temp_dir).rglob("*") if file_path.is_file()]
                    total_files = max(len(files_to_pack), 1)
                    for file_idx, file_path in enumerate(files_to_pack, start=1):
                        if not file_path.is_file():
                            continue
                        rel_path = file_path.relative_to(temp_dir).as_posix()
                        if status_cb:
                            status_cb(f"PakujÄ™ {rel_path}...")
                        archive.write(file_path, rel_path)
                        if progress_cb:
                            progress_cb(65 + int(file_idx / total_files * 35))
                if progress_cb:
                    progress_cb(100)
            return True
        except Exception as exc:
            print(f"ParserDPV.save failed: {exc}")
            return False


ParserDPV.regParser()
