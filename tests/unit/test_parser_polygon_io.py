import struct
import zipfile
import xml.etree.ElementTree as ET

import numpy as np
import pytest
from PyQt5.QtGui import QImage, QColor

from dpVision import Mesh, Parser, Transform
from dpVision.parsers.parserDPV import ParserDPV
from dpVision.parsers.parserOBJ import ParserOBJ, _load_obj_data
from dpVision.parsers.parserPLY import ParserPLY, _load_ply_data
from dpVision.parsers.parserSTL import ParserSTL, _read_binary_stl_verts, _read_text_stl_verts
from dpVision.gui.mainWindow import MainWindow


def test_obj_negative_indices_and_separate_corner_indices(tmp_path):
    path = tmp_path / "separate.obj"
    path.write_text("""v 0 0 0 1 0 0 0.5
v 1 0 0 0 1 0 1
v 1 1 0 0 0 1 1
v 0 1 0 1 1 1 1
vt 0 0
vt 1 0
vt 1 1
vt 0 1
vn 1 0 0
vn 0 1 0
vn 0 0 1
vn -1 0 0
f -4/1/4 -3/2/3 -2/3/2 -1/4/1 # quad
""", encoding="utf-8")
    mesh = _load_obj_data(str(path))
    assert mesh.hasPolygonTopology()
    assert mesh.getPolygons()[0].tolist() == [0, 1, 2, 3]
    assert mesh.m_faces.tolist() == [[0, 1, 2], [0, 2, 3]]
    assert mesh.m_tindices.tolist() == [[0, 1, 2], [0, 2, 3]]
    assert mesh.m_vcolors[:, 3].tolist() == [128, 255, 255, 255]
    assert mesh.m_vnormals.shape == (4, 3)
    assert np.isfinite(mesh.m_vnormals).all()


def test_obj_preserves_tri_quad_and_fans_only_pentagon_with_attributes(tmp_path):
    path = tmp_path / "mixed_obj.obj"
    vertices = "\n".join(
        f"v {i} {i % 3} 0 {((i % 3) + 1) / 3} 0.25 0.75" for i in range(12))
    texcoords = "\n".join(f"vt {i / 12} {i / 12}" for i in range(12))
    normals = "\n".join(("vn 0 0 1", "vn 0 1 0", "vn 1 0 0"))
    path.write_text(
        vertices + "\n" + texcoords + "\n" + normals + "\n"
        "f 1/1/1 2/2/1 3/3/1\n"
        "f 4/4/2 5/5/2 6/6/2 7/7/2\n"
        "f 8/8/3 9/9/3 10/10/3 11/11/3 12/12/3\n",
        encoding="utf-8")
    mesh = _load_obj_data(str(path))
    polygons = [face.tolist() for face in mesh.getPolygons()]
    assert [len(face) for face in polygons] == [3, 4, 3, 3, 3]
    assert mesh.hasPolygonTopology()
    assert mesh.m_tindices.shape == (6, 3)
    assert mesh.m_vnormals.shape == mesh.m_vertices.shape
    assert mesh.m_vcolors.shape == (len(mesh.m_vertices), 4)
    exported = tmp_path / "mixed_obj_resaved.obj"
    assert ParserOBJ.save(mesh, str(exported))
    restored = _load_obj_data(str(exported))
    assert [len(face) for face in restored.getPolygons()] == [3, 4, 3, 3, 3]
    assert restored.m_tindices.shape == (6, 3)


def test_obj_export_import_partitions_objects_and_materials(tmp_path):
    root = Transform()
    nodes = []
    for label, material_name, color, offset in (
        ("object_a", "red", [1, 0, 0], 0),
        ("object_b", "blue", [0, 0, 1], 5),
    ):
        mesh = Mesh()
        mesh.label = label
        mesh.m_vertices = np.asarray([[offset, 0, 0], [offset + 1, 0, 0], [offset, 1, 0]], dtype=np.float32)
        mesh.m_faces = np.asarray([[0, 1, 2]], dtype=np.uint32)
        mesh.materials[material_name] = Mesh.Material()
        mesh.materials[material_name].diffuse = color
        mesh.currentMaterial = material_name
        root.addChild(mesh)
        nodes.append(mesh)

    path = tmp_path / "multi.obj"
    assert ParserOBJ.save(root, str(path))
    loaded = _load_obj_data(str(path))
    assert isinstance(loaded, Transform)
    children = loaded.children()
    assert len(children) == 2
    assert {child.currentMaterial for child in children} == {"object_a_red", "object_b_blue"}
    assert [child.m_faces.tolist() for child in children] == [[[0, 1, 2]], [[0, 1, 2]]]
    assert sorted(round(float(child.m_vertices[:, 0].min())) for child in children) == [0, 5]

    second = tmp_path / "multi_resaved.obj"
    assert ParserOBJ.save(loaded, str(second))
    loaded_again = _load_obj_data(str(second))
    assert len(loaded_again.children()) == 2
    assert {child.currentMaterial for child in loaded_again.children()} == {"object_a_object_a_red", "object_b_object_b_blue"}


def test_obj_export_preserves_quad_and_offsets_multiple_objects(tmp_path):
    mesh = Mesh.createFromPolygons(np.asarray([[0, 0, 0], [1, 0, 0], [1, 1, 0], [0, 1, 0]], dtype=np.float32), [[0, 1, 2, 3]])
    mesh.m_tcoords = np.asarray([[0, 0], [1, 0], [1, 1], [0, 1]], dtype=np.float32)
    mesh.m_tindices = np.asarray([[0, 1, 2], [0, 2, 3]], dtype=np.uint32)
    root = Transform()
    root.addChild(mesh)
    root.addChild(mesh.deep_copy())
    path = tmp_path / "two.obj"
    assert ParserOBJ.save(root, str(path))
    faces = [line for line in path.read_text().splitlines() if line.startswith("f ")]
    assert faces == ["f 1/1 2/2 3/3 4/4", "f 5/5 6/6 7/7 8/8"]


def test_obj_rejects_invalid_indices(tmp_path):
    path = tmp_path / "bad.obj"
    path.write_text("v 0 0 0\nv 1 0 0\nv 0 1 0\nf 1 2 0\n", encoding="utf-8")
    with pytest.raises(ValueError, match="index 0"):
        _load_obj_data(str(path))


def test_ply_mixed_faces_colors_normals_and_corner_uvs(tmp_path):
    path = tmp_path / "mixed.ply"
    path.write_text("""ply
format ascii 1.0
element vertex 5
property float x
property float y
property float z
element face 2
property list uchar int vertex_indices
property uchar red
property uchar green
property uchar blue
property uchar alpha
property float nx
property float ny
property float nz
property list uchar float texcoord
end_header
0 0 0
1 0 0
1 1 0
0 1 0
2 0 0
3 0 1 2 255 0 0 128 0 0 1 6 0 0 1 0 1 1
4 0 1 2 3 0 255 0 255 0 0 1 8 0 0 1 0 1 1 0 1
""", encoding="ascii")
    mesh = _load_ply_data(str(path))
    assert [row.tolist() for row in mesh.getPolygons()] == [[0, 1, 2], [0, 1, 2, 3]]
    assert mesh.m_fcolors.shape == (3, 4)
    assert mesh.m_fnormals.tolist() == [[0, 0, 1], [0, 0, 1], [0, 0, 1]]
    assert mesh.m_tcoords.shape == (7, 2)
    output = tmp_path / "roundtrip.ply"
    assert ParserPLY.save(mesh, str(output))
    restored = _load_ply_data(str(output))
    assert [row.tolist() for row in restored.getPolygons()] == [row.tolist() for row in mesh.getPolygons()]
    assert np.array_equal(restored.m_fcolors, mesh.m_fcolors)
    assert np.array_equal(restored.m_tcoords, mesh.m_tcoords)


@pytest.mark.parametrize("endian,fmt", [("<", "binary_little_endian"), (">", "binary_big_endian")])
def test_ply_binary_endian_and_truncated_face(tmp_path, endian, fmt):
    path = tmp_path / "binary.ply"
    header = (f"ply\nformat {fmt} 1.0\nelement vertex 3\nproperty float x\nproperty float y\nproperty float z\nelement face 1\nproperty list uchar int vertex_indices\nend_header\n").encode("ascii")
    payload = struct.pack(endian + "9fB3i", 0, 0, 0, 1, 0, 0, 0, 1, 0, 3, 0, 1, 2)
    path.write_bytes(header + payload)
    assert _load_ply_data(str(path)).m_faces.tolist() == [[0, 1, 2]]
    path.write_bytes(header + payload[:-1])
    with pytest.raises((ValueError, struct.error)):
        _load_ply_data(str(path))


def test_stl_explicit_non_destructive_polygon_export(tmp_path):
    mesh = Mesh.createFromPolygons(np.asarray([[0, 0, 0], [1, 0, 0], [1, 1, 1], [0, 1, 0]], dtype=np.float32), [[0, 1, 2, 3]])
    original = mesh.getPolygons()[0].copy()
    path = tmp_path / "mesh.stl"
    with pytest.raises(ValueError, match="derived triangles"):
        ParserSTL.save(mesh, str(path))
    assert Parser.save(mesh, str(path), allow_polygon_meshes=True)
    raw = path.read_bytes()
    assert struct.unpack_from("<I", raw, 80)[0] == 2
    assert len(raw) == 184
    assert np.array_equal(mesh.getPolygons()[0], original)
    path.write_bytes(raw[:-1])
    with pytest.raises(ValueError, match="size mismatch"):
        _read_binary_stl_verts(str(path))
    malformed = tmp_path / "bad.stl"
    malformed.write_text("solid s\nfacet normal 0 0 1\nouter loop\nvertex 0 0 0\nendsolid s\n", encoding="ascii")
    with pytest.raises(ValueError):
        _read_text_stl_verts(str(malformed))


def test_stl_gui_confirmation_controls_derived_triangle_save(monkeypatch):
    from types import SimpleNamespace
    import dpVision.gui.mainWindow as main_window_module

    mesh = Mesh.createFromPolygons(
        np.asarray([[0, 0, 0], [1, 0, 0], [1, 1, 0], [0, 1, 0]], dtype=np.float32), [[0, 1, 2, 3]])
    started = []

    class FakeRunner:
        def __init__(self, obj, path, parent=None):
            self.parser_cls = ParserSTL
            self.save_kwargs = {}

    class FakeTaskManager:
        def start_runner(self, runner, **kwargs):
            started.append((runner, kwargs))

    fake = SimpleNamespace(
        dock={"workspace": SimpleNamespace(getSelectedObjects=lambda: [mesh])},
        workspace=SimpleNamespace(m_currentObject=None),
        taskManager=FakeTaskManager(),
        statusBar=SimpleNamespace(showMessage=lambda *_args: None),
    )
    monkeypatch.setattr(main_window_module, "ParserSaveTaskRunner", FakeRunner)
    monkeypatch.setattr(main_window_module.QFileDialog, "getSaveFileName",
                        lambda *_args: ("mesh.stl", "STL (*.stl)"))
    choices = iter((main_window_module.QMessageBox.Cancel, main_window_module.QMessageBox.Yes))
    monkeypatch.setattr(main_window_module.QMessageBox, "question",
                        lambda *_args: next(choices))

    MainWindow.fileSave(fake)
    assert not started
    MainWindow.fileSave(fake)
    assert started[0][0].save_kwargs == {"allow_polygon_meshes": True}


def test_dpv_exact_sidecar_legacy_fallback_and_archive_path_validation(tmp_path):
    mesh = Mesh.createFromPolygons(np.asarray([[0, 0, 0], [1, 0, 0], [1, 1, 1], [0, 1, 0]], dtype=np.float32), [[0, 1, 2, 3]])
    mesh.m_vcolors = np.asarray([[1, 2, 3, 4]] * 4, dtype=np.uint8)
    mesh.m_fcolors = np.asarray([[10, 20, 30, 40], [50, 60, 70, 80]], dtype=np.uint8)
    mesh.m_fnormals = np.asarray([[0, 0, 1], [0, 1, 0]], dtype=np.float32)
    mesh.m_tcoords = np.asarray([[0, 0], [1, 0], [1, 1], [0, 1]], dtype=np.float32)
    mesh.m_tindices = np.asarray([[0, 1, 2], [0, 2, 3]], dtype=np.uint32)
    mesh.b_renderTexture = False
    mesh.b_renderSmooth = False
    mesh.gl_renderAs = 1
    mesh.edge_display_mode = "faces_edges"
    mesh.edge_color = (0.25, 0.5, 0.75)
    mesh.edge_width = 2.5
    mesh.materials[""].ambient = [0.1, 0.2, 0.3]
    mesh.materials[""].alpha = 0.6
    image = QImage(2, 2, QImage.Format_RGBA8888)
    image.fill(QColor(10, 20, 30, 40))
    mesh.materials[""].dTexImage = image
    mesh.materials[""].dTexFileName = "checker.png"
    external_texture = tmp_path / "external.png"
    assert image.save(str(external_texture))
    mesh.materials["secondary"] = Mesh.Material()
    mesh.materials["secondary"].dTexFileName = str(external_texture)
    path = tmp_path / "scene.dpv"
    assert ParserDPV.save(mesh, str(path))
    with zipfile.ZipFile(path) as archive:
        members = archive.namelist()
        assert any(name.endswith(".dpvm") for name in members)
        assert any(name.endswith(".obj") for name in members)
        assert any(name.endswith("material-0.png") for name in members)
    loaded = ParserDPV.load(str(path))
    assert loaded.hasPolygonTopology()
    assert [row.tolist() for row in loaded.getPolygons()] == [row.tolist() for row in mesh.getPolygons()]
    for name in ("m_vcolors", "m_fcolors", "m_fnormals", "m_tcoords", "m_tindices"):
        assert np.array_equal(getattr(loaded, name), getattr(mesh, name))
    assert loaded.b_renderTexture is False
    assert loaded.b_renderSmooth is False
    assert loaded.gl_renderAs == 1
    assert loaded.edge_display_mode == "faces_edges"
    assert loaded.edge_color == pytest.approx((0.25, 0.5, 0.75))
    assert loaded.edge_width == pytest.approx(2.5)
    assert loaded.materials[""].ambient == [0.1, 0.2, 0.3]
    assert loaded.materials[""].alpha == pytest.approx(0.6)
    assert loaded.materials[""].dTexture is None and not loaded.materials[""].dTexImage.isNull()
    assert loaded.materials["secondary"].dTexFileName == "external.png"
    assert not loaded.materials["secondary"].dTexImage.isNull()

    old = tmp_path / "old.dpv"
    xml = b'<?xml version="1.0"?><workspace><object id="1" parent="" class="object" type="mesh"><file format="obj" data="1.obj" material="1.mtl"/></object></workspace>'
    with zipfile.ZipFile(old, "w") as archive:
        archive.writestr("structure.xml", xml)
        archive.writestr("1.obj", b"v 0 0 0\nv 1 0 0\nv 0 1 0\nf 1 2 3\n")
    old_mesh = ParserDPV.load(str(old))
    assert old_mesh is not None and not old_mesh.hasPolygonTopology()

    unsafe = tmp_path / "unsafe.dpv"
    with zipfile.ZipFile(unsafe, "w") as archive:
        archive.writestr("structure.xml", ET.tostring(ET.Element("workspace")))
        archive.writestr("../outside.txt", "no")
    assert ParserDPV.load(str(unsafe)) is None


def test_triangle_imports_remain_writable_legacy_and_ngons_use_fan(tmp_path):
    obj = tmp_path / "triangle.obj"
    obj.write_text("v 0 0 0\nv 1 0 0\nv 0 1 0\nf 1 2 3\n", encoding="utf-8")
    obj_mesh = _load_obj_data(str(obj))
    assert not obj_mesh.hasPolygonTopology()
    assert obj_mesh.m_faces.flags.writeable

    ply = tmp_path / "triangle.ply"
    ply.write_text("ply\nformat ascii 1.0\nelement vertex 3\nproperty float x\nproperty float y\nproperty float z\nelement face 1\nproperty list uchar int vertex_indices\nend_header\n0 0 0\n1 0 0\n0 1 0\n3 0 1 2\n", encoding="ascii")
    ply_mesh = _load_ply_data(str(ply))
    assert not ply_mesh.hasPolygonTopology()
    assert ply_mesh.m_faces.flags.writeable

    ngon = tmp_path / "ngon.obj"
    ngon.write_text("v 0 0 0\nv 1 0 0\nv 2 1 0\nv 1 2 0\nv 0 1 0\nf 1 2 3 4 5\n", encoding="utf-8")
    fan_mesh = _load_obj_data(str(ngon))
    assert not fan_mesh.hasPolygonTopology()
    assert fan_mesh.m_faces.tolist() == [[0, 1, 2], [0, 2, 3], [0, 3, 4]]


def test_obj_material_texture_paths_with_spaces_are_cpu_loaded(tmp_path):
    texture_dir = tmp_path / "textures"
    texture_dir.mkdir()
    image = QImage(2, 2, QImage.Format_RGBA8888)
    image.fill(QColor(20, 80, 120, 255))
    assert image.save(str(texture_dir / "checker tile.png"))
    (tmp_path / "material lib.mtl").write_text("newmtl patterned\nKd 1 1 1\nmap_Kd textures/checker tile.png\n", encoding="utf-8")
    obj = tmp_path / "textured.obj"
    obj.write_text("mtllib \"material lib.mtl\"\nv 0 0 0\nv 1 0 0\nv 1 1 0\nv 0 1 0\nvt 0 0\nvt 1 0\nvt 1 1\nvt 0 1\nusemtl patterned\nf 1/1 2/2 3/3 4/4\n", encoding="utf-8")
    mesh = _load_obj_data(str(obj))
    material = mesh.materials["patterned"]
    assert material.dTexture is None
    assert not material.dTexImage.isNull()
    assert material.dTexFileName.endswith("checker tile.png")
    assert mesh.currentMaterial == "patterned"
    material.ambient = [0.1, 0.2, 0.3]
    material.alpha = 0.65
    material.shinines = 24.5
    exported = tmp_path / "resaved.obj"
    assert ParserOBJ.save(mesh, str(exported))
    restored = _load_obj_data(str(exported))
    restored_material = restored.materials[restored.currentMaterial]
    assert restored_material.ambient == pytest.approx([0.1, 0.2, 0.3])
    assert restored_material.alpha == pytest.approx(0.65)
    assert restored_material.shinines == pytest.approx(24.5)
    assert not restored_material.dTexImage.isNull()


def test_dpv_round_trip_preserves_triangle_polygon_mode_and_nested_transforms(tmp_path):
    polygon_triangles = Mesh.createFromPolygons(np.asarray([[0, 0, 0], [1, 0, 0], [0, 1, 0]], dtype=np.float32), [[0, 1, 2]])
    outer = Transform()
    outer_matrix = np.eye(4)
    outer_matrix[0, 3] = 5
    outer.fromNumPy(outer_matrix.reshape(-1).tolist())
    inner = Transform()
    inner_matrix = np.eye(4)
    inner_matrix[1, 3] = -3
    inner.fromNumPy(inner_matrix.reshape(-1).tolist())
    outer.addChild(inner)
    inner.addChild(polygon_triangles)
    path = tmp_path / "nested.dpv"
    assert ParserDPV.save(outer, str(path))
    loaded = ParserDPV.load(str(path))
    restored = loaded.m_data[0].m_data[0]
    assert restored.hasPolygonTopology()
    assert restored.getPolygons()[0].tolist() == [0, 1, 2]
    assert np.allclose(restored.getGlobalTransformation(), polygon_triangles.getGlobalTransformation())


def test_dpv_native_load_skips_obj_and_preserves_empty_modes(tmp_path, monkeypatch):
    polygon_triangle = Mesh.createFromPolygons(
        np.asarray([[0, 0, 0], [1, 0, 0], [0, 1, 0]], dtype=np.float32), [[0, 1, 2]])
    triangle_path = tmp_path / "triangle-native.dpvision"
    assert ParserDPV.save(polygon_triangle, str(triangle_path))

    def fail_if_called(_path):
        raise AssertionError("DPV native load parsed fallback OBJ")

    monkeypatch.setattr(ParserOBJ, "load", staticmethod(fail_if_called))
    loaded_triangle = ParserDPV.load(str(triangle_path))
    assert isinstance(loaded_triangle, Mesh)
    assert loaded_triangle.hasPolygonTopology()
    assert loaded_triangle.getPolygons()[0].tolist() == [0, 1, 2]

    empty = Mesh()
    empty_path = tmp_path / "empty.dpvision"
    assert ParserDPV.save(empty, str(empty_path))
    loaded_empty = ParserDPV.load(str(empty_path))
    assert isinstance(loaded_empty, Mesh)
    assert loaded_empty.m_vertices.shape == (0, 3)
    assert loaded_empty.m_faces.shape == (0, 3)
    assert not loaded_empty.hasPolygonTopology()

    empty_polygon = Mesh.createFromPolygons(np.empty((0, 3), dtype=np.float32), [])
    empty_polygon_path = tmp_path / "empty-polygon.dpvision"
    assert ParserDPV.save(empty_polygon, str(empty_polygon_path))
    loaded_empty_polygon = ParserDPV.load(str(empty_polygon_path))
    assert isinstance(loaded_empty_polygon, Mesh)
    assert loaded_empty_polygon.hasPolygonTopology()
    assert loaded_empty_polygon.getPolygons() == ()


def _dpvm_payload_locations(data):
    locations = {}
    cursor = 16
    count = struct.unpack_from("<I", data, 12)[0]
    for _ in range(count):
        descriptor = cursor
        array_id, _dtype_code, rank = struct.unpack_from("<HBB", data, cursor)
        cursor += 4 + 8 * rank
        length = struct.unpack_from("<Q", data, cursor)[0]
        cursor += 8
        locations[array_id] = {"descriptor": descriptor, "payload": cursor,
                                "length": length, "rank": rank}
        cursor += length
    return locations


@pytest.mark.parametrize("array_id,wrong_code", [(1, 3), (2, 1), (3, 2), (4, 1),
                                                   (5, 2), (6, 1), (7, 3), (8, 4), (9, 2)])
def test_dpvm_rejects_wrong_dtype_code_for_each_array(tmp_path, array_id, wrong_code):
    mesh = Mesh.createFromPolygons(
        np.asarray([[0, 0, 0], [1, 0, 0], [1, 1, 0], [0, 1, 0]], dtype=np.float32), [[0, 1, 2, 3]])
    sidecar = tmp_path / "valid.dpvm"
    ParserDPV._write_mesh_sidecar(mesh, sidecar)
    data = bytearray(sidecar.read_bytes())
    location = _dpvm_payload_locations(data)[array_id]
    struct.pack_into("<B", data, location["descriptor"] + 2, wrong_code)
    sidecar.write_bytes(data)
    with pytest.raises(ValueError, match="type or rank"):
        ParserDPV._read_mesh_sidecar(sidecar, Mesh())


@pytest.mark.parametrize("corruption,match", [
    ("invalid_index", "vertex index out of range"),
    ("invalid_offsets", "polygon offsets"),
    ("truncated", "(?i)truncated|byte length"),
])
def test_dpvm_rejects_invalid_connectivity_offsets_and_truncation(tmp_path, corruption, match):
    mesh = Mesh.createFromPolygons(
        np.asarray([[0, 0, 0], [1, 0, 0], [1, 1, 0], [0, 1, 0]], dtype=np.float32), [[0, 1, 2, 3]])
    sidecar = tmp_path / "valid.dpvm"
    ParserDPV._write_mesh_sidecar(mesh, sidecar)
    data = bytearray(sidecar.read_bytes())
    locations = _dpvm_payload_locations(data)
    if corruption == "invalid_index":
        struct.pack_into("<I", data, locations[2]["payload"], 0xFFFFFFFF)
    elif corruption == "invalid_offsets":
        struct.pack_into("<Q", data, locations[3]["payload"] + 8, 3)
    else:
        data = data[:-1]
    sidecar.write_bytes(data)
    with pytest.raises(ValueError, match=match):
        ParserDPV._read_mesh_sidecar(sidecar, Mesh())


def test_dpvm_rejects_invalid_texture_corner_index(tmp_path):
    mesh = Mesh.createFromPolygons(
        np.asarray([[0, 0, 0], [1, 0, 0], [1, 1, 0], [0, 1, 0]], dtype=np.float32), [[0, 1, 2, 3]])
    mesh.m_tcoords = np.asarray([[0, 0], [1, 0], [1, 1], [0, 1]], dtype=np.float32)
    mesh.m_tindices = np.asarray([[0, 1, 2], [0, 2, 3]], dtype=np.uint32)
    sidecar = tmp_path / "textured.dpvm"
    ParserDPV._write_mesh_sidecar(mesh, sidecar)
    data = bytearray(sidecar.read_bytes())
    locations = _dpvm_payload_locations(data)
    struct.pack_into("<I", data, locations[9]["payload"], 4)
    sidecar.write_bytes(data)
    with pytest.raises(ValueError, match="texture index out of range"):
        ParserDPV._read_mesh_sidecar(sidecar, Mesh())


def test_dpv_rejects_conflicting_sidecar_and_xml_polygon_modes(tmp_path):
    mesh = Mesh.createFromPolygons(
        np.asarray([[0, 0, 0], [1, 0, 0], [1, 1, 0], [0, 1, 0]], dtype=np.float32), [[0, 1, 2, 3]])
    path = tmp_path / "conflict.dpvision"
    assert ParserDPV.save(mesh, str(path))
    altered = tmp_path / "conflict-altered.dpvision"
    with zipfile.ZipFile(path) as source, zipfile.ZipFile(altered, "w", zipfile.ZIP_DEFLATED) as target:
        for info in source.infolist():
            payload = source.read(info.filename)
            if info.filename == "structure.xml":
                root = ET.fromstring(payload)
                root.find("object/mesh_state").set("polygon_mode", "0")
                payload = ET.tostring(root)
            target.writestr(info.filename, payload)
    assert ParserDPV.load(str(altered)) is None


def test_ply_rejects_out_of_range_and_truncated_ascii_faces(tmp_path):
    path = tmp_path / "malformed.ply"
    header = "ply\nformat ascii 1.0\nelement vertex 3\nproperty float x\nproperty float y\nproperty float z\nelement face 1\nproperty list uchar int vertex_indices\nend_header\n0 0 0\n1 0 0\n0 1 0\n"
    path.write_text(header + "3 0 1 3\n", encoding="ascii")
    with pytest.raises(ValueError, match="out of range"):
        _load_ply_data(str(path))
    path.write_text(header, encoding="ascii")
    with pytest.raises(ValueError, match="Truncated ASCII element"):
        _load_ply_data(str(path))


def test_obj_rejects_partial_corner_attributes(tmp_path):
    (tmp_path / "two.mtl").write_text("newmtl first\nKd 1 0 0\nnewmtl second\nKd 0 1 0\n", encoding="utf-8")
    uv_path = tmp_path / "partial_uv.obj"
    uv_path.write_text("v 0 0 0\nv 1 0 0\nv 0 1 0\nv 1 1 0\nvt 0 0\nvt 1 0\nvt 0 1\nf 1/1 2/2 3/3\nf 2 4 3\n", encoding="utf-8")
    with pytest.raises(ValueError, match="partial texture indices"):
        _load_obj_data(str(uv_path))

    normal_path = tmp_path / "partial_normals.obj"
    normal_path.write_text("v 0 0 0\nv 1 0 0\nv 0 1 0\nvn 0 0 1\nf 1//1 2 3\n", encoding="utf-8")
    with pytest.raises(ValueError, match="partial normal indices"):
        _load_obj_data(str(normal_path))

    color_path = tmp_path / "partial_colors.obj"
    color_path.write_text("v 0 0 0 1 0 0\nv 1 0 0\nv 0 1 0 0 0 1\nf 1 2 3\n", encoding="utf-8")
    with pytest.raises(ValueError, match="every vertex"):
        _load_obj_data(str(color_path))


def test_ply_preserves_triangle_quad_and_fans_only_pentagon_with_attributes(tmp_path):
    path = tmp_path / "triangle_quad_pentagon.ply"
    header = ("ply\nformat ascii 1.0\nelement vertex 12\n"
              "property float x\nproperty float y\nproperty float z\n"
              "element face 3\nproperty list uchar int vertex_indices\n"
              "property uchar red\nproperty uchar green\nproperty uchar blue\nproperty uchar alpha\n"
              "property float nx\nproperty float ny\nproperty float nz\n"
              "property list uchar float texcoord\nend_header\n")
    vertices = "".join(f"{i} {i % 3} 0\n" for i in range(12))
    faces = "\n".join((
        "3 0 1 2 255 0 0 255 0 0 1 6 0 0 1 0 1 1",
        "4 3 4 5 6 0 255 0 128 0 1 0 8 0 0 1 0 1 1 0 1",
        "5 7 8 9 10 11 0 0 255 64 1 0 0 10 0 0 1 0 1 1 0 1 0.5 0.5")) + "\n"
    path.write_text(header + vertices + faces, encoding="ascii")
    mesh = _load_ply_data(str(path))
    assert [len(face) for face in mesh.getPolygons()] == [3, 4, 3, 3, 3]
    assert mesh.hasPolygonTopology()
    assert mesh.m_faces.shape == (6, 3)
    assert mesh.m_fcolors[:, 2].tolist() == [0, 0, 0, 255, 255, 255]
    assert mesh.m_fnormals.tolist() == [[0, 0, 1], [0, 1, 0], [0, 1, 0],
                                        [1, 0, 0], [1, 0, 0], [1, 0, 0]]
    assert mesh.m_tindices.shape == (6, 3)

    exported = tmp_path / "triangle_quad_pentagon_resaved.ply"
    assert ParserPLY.save(mesh, str(exported))
    restored = _load_ply_data(str(exported))
    assert [len(face) for face in restored.getPolygons()] == [3, 4, 3, 3, 3]
    assert np.array_equal(restored.m_fcolors, mesh.m_fcolors)
    assert np.array_equal(restored.m_fnormals, mesh.m_fnormals)
    assert np.array_equal(restored.m_tcoords, mesh.m_tcoords)
