"""Core refinement, scene lifecycle, properties and DPV persistence checks."""
import struct
import zipfile

import numpy as np
import pytest
from PyQt5.QtWidgets import QApplication, QMainWindow, QSizePolicy

from dpVision import BinaryVolume, Mesh, Parser, Transform
from dpVision.fingerprint import SavedContentState, content_fingerprint
from dpVision.gui.propBinaryVolume import PropBinaryVolume
from dpVision.gui.dockWidgetProperties import DockWidgetProperties
from dpVision.parsers.parserDPV import ParserDPV, _DPVB_HEADER
from dpVision.parsers.parserATMDL import ParserATMDL, WriterATMDL


@pytest.mark.parametrize("shape,expected", [
	((0, 3, 9), 0), ((2, 3, 9), 0), ((2, 3, 9), 54), ((3, 5, 17), 96),
])
def test_native_popcount_is_exact_for_empty_full_fragmented_and_padded(shape, expected):
	volume = BinaryVolume(shape, fill=(expected == 54))
	if expected == 96:
		volume._packed[:] = np.arange(volume.packed_payload_size, dtype=np.uint8).reshape(volume._packed.shape)
		volume._clear_padding()
		assert volume.occupied_count() == int(volume.to_numpy().sum(dtype=np.uint64))
	else:
		assert volume.occupied_count() == expected


def test_scalar_access_mutates_only_requested_bit_and_revision():
	volume = BinaryVolume((2, 3, 17))
	volume.set_voxel(np.int64(16), 1, 0, np.bool_(True))
	assert volume.get_voxel(16, 1, 0) is True
	assert volume.get_voxels(np.array([[16, 1, 0]])).tolist() == [True]
	assert volume.data_revision == 1 and volume._padding_is_zero()
	volume.set_voxel(16, 1, 0, False)
	assert not volume.get_voxel(16, 1, 0)
	assert volume.data_revision == 2
	for index in (True, 1.0, "1"):
		with pytest.raises(ValueError):
			volume.get_voxel(index, 0, 0)
	with pytest.raises(ValueError):
		volume.set_voxel(0, 0, 0, 1)
	with pytest.raises(IndexError):
		volume.set_voxel(-1, 0, 0, True)


@pytest.mark.parametrize("basis", [
	np.array([[1.0, 4e-7, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]]),
	np.array([[1.0, 4e-7, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, -1.0]]),
])
def test_coordinate_conversion_uses_inverse_for_accepted_near_tolerance_basis(basis):
	volume = BinaryVolume((4, 5, 6), origin_xyz=(10, -2, 3),
		spacing_xyz=(0.5, 2.0, 3.0), basis_xyz=basis)
	points = np.array([[0.25, 2.5, 3.5], [1e8 + 0.125, -2e7 + 0.25, 3e6 + 0.5]])
	coordinates = volume.voxel_to_coordinate(points)
	assert np.allclose(volume.coordinate_to_voxel(coordinates), points, rtol=2e-15, atol=2e-8)


def test_content_fingerprint_tracks_content_not_mutation_history():
	volume = BinaryVolume.from_array(np.array([[[1, 0, 1, 0, 1, 1, 0, 0, 1]]], dtype=bool))
	original = content_fingerprint(volume)
	volume.complement_inplace().complement_inplace()
	assert content_fingerprint(volume) == original
	clone = volume.copy()
	assert content_fingerprint(clone) == original
	clone.set_voxel(1, 0, 0, True)
	assert content_fingerprint(clone) != original
	lighting_changed = volume.copy()
	lighting_changed.set_surface_display(lighting=True)
	assert content_fingerprint(lighting_changed) != original
	geometry_changed = volume.copy()
	geometry_changed.set_geometry(origin_xyz=(1, 0, 0))
	assert content_fingerprint(geometry_changed) != original
	volume._surface_context_watchers.add(1234)
	volume._surface_render_cache = {1234: {"upload_count": 99}}
	assert content_fingerprint(volume) == original


def test_fingerprinting_never_calls_dense_unpack(monkeypatch):
	volume = BinaryVolume((4, 5, 17), fill=True)
	def fail_unpack(_self):
		raise AssertionError("fingerprint attempted to unpack the mask")
	monkeypatch.setattr(BinaryVolume, "to_numpy", fail_unpack)
	assert content_fingerprint(volume).supported


def test_detached_copy_does_not_keep_populated_hierarchy_bounds():
	# Ensure the actual Qt QObject-backed object path is exercised.
	app = QApplication.instance() or QApplication([])
	parent = Transform()
	volume = BinaryVolume((2, 3, 9))
	parent.addChild(volume)
	assert parent.getHierarchyBB()[0]
	clone = volume.deep_copy()
	assert clone.parent is None and clone.children() == []
	assert clone._dirty and clone._cached_bb is None and clone._cached_midpoint is None
	assert clone.getHierarchyBB()[0]
	assert clone.getHierarchyBB() == volume.getLocalBB()
	del app


def test_deep_copy_skips_renderer_arrays_before_deepcopy_and_keeps_data_independent():
	volume = BinaryVolume.from_array(np.ones((4, 5, 17), dtype=bool))
	class CopyMustNotRun:
		def __deepcopy__(self, _memo):
			raise AssertionError("runtime render cache was deep-copied")
	volume._surface_render_cache = {1: CopyMustNotRun()}
	volume._surface_context_watchers = {1}
	volume._surface_shared_indices = CopyMustNotRun()
	volume._surface_preparation_state = CopyMustNotRun()
	clone = volume.copy()
	assert clone._surface_render_cache is None
	assert clone._surface_context_watchers == set()
	assert clone._surface_shared_indices is None
	assert clone._surface_preparation_state is None
	assert not np.shares_memory(clone._packed, volume._packed)
	clone.set_voxel(0, 0, 0, False)
	assert volume.get_voxel(0, 0, 0)


def _find_binary(root):
	if isinstance(root, BinaryVolume):
		return root
	for child in root.children():
		found = _find_binary(child)
		if found is not None:
			return found
	return None


@pytest.mark.parametrize("mask", [
	np.zeros((0, 0, 0), dtype=bool), np.zeros((0, 2, 9), dtype=bool),
	np.zeros((2, 0, 9), dtype=bool), np.zeros((2, 3, 0), dtype=bool),
	np.zeros((2, 3, 9), dtype=bool),
	np.ones((2, 3, 9), dtype=bool),
	(np.arange(2 * 3 * 17).reshape(2, 3, 17) % 4 == 0),
])
def test_dpv_roundtrip_restores_packed_data_geometry_hierarchy_and_scene_state(tmp_path, mask):
	app = QApplication.instance() or QApplication([])
	angle = 0.31
	basis = np.array([[np.cos(angle), -np.sin(angle), 0],
		[np.sin(angle), np.cos(angle), 0], [0, 0, -1]], dtype=np.float64)
	root = Transform()
	root.label = "root"
	root.description = "nested scene"
	root.checked = True
	root.setKidsVisibility(False)
	child = Transform()
	child.label = "grid parent"
	transform = np.eye(4)
	transform[:3, 3] = (12.5, -8.0, 3.25)
	child.fromNumPy(transform)
	volume = BinaryVolume.from_array(mask, origin_xyz=(3, -4, 5),
		spacing_xyz=(0.4, 1.5, 2.25), basis_xyz=basis)
	volume.label = "binary mask"
	volume.description = "packed scene payload"
	volume.setSelfVisibility(False)
	child.addChild(volume)
	root.addChild(child)
	path = tmp_path / "scene.dpvision"
	assert ParserDPV.save(root, path)
	loaded = ParserDPV.load(path)
	restored = _find_binary(loaded)
	assert restored is not None
	assert restored.shape_zyx == mask.shape
	assert restored._packed.tobytes() == volume._packed.tobytes()
	assert restored.origin_xyz == volume.origin_xyz
	assert restored.spacing_xyz == volume.spacing_xyz
	assert restored.basis_xyz == volume.basis_xyz
	assert np.array_equal(loaded.children()[0].toNumPy(), transform)
	assert restored.label == volume.label and restored.description == volume.description
	assert not restored.getSelfVisibility()
	assert loaded.checked and not loaded.getKidsVisibility()
	assert np.array_equal(restored.to_numpy(), mask)
	copy = restored.copy()
	copy.fill(False)
	assert np.array_equal(restored.to_numpy(), mask)
	del app


def test_binary_volume_surface_settings_roundtrip_dpv_and_atmdl(tmp_path):
	volume = BinaryVolume.from_array(np.eye(4, dtype=bool)[None, ...])
	volume.set_surface_display(enabled=True, lighting=True, color=(0.2, 0.4, 0.8), scale=1.5, budget_mib=12)
	dpv_path = tmp_path / "surface-settings.dpvision"
	assert ParserDPV.save(volume, dpv_path)
	restored = ParserDPV.load(dpv_path)
	assert restored.surface_display_enabled
	assert restored.surface_lighting_enabled
	assert restored.surface_color == (0.2, 0.4, 0.8)
	assert restored.surface_scale == 1.5
	assert restored.surface_budget_mib == 12
	atmdl_path = tmp_path / "surface-settings.atmdl"
	assert WriterATMDL.save(volume, atmdl_path)
	restored_atmdl = _find_binary(ParserATMDL().loadATMDL(str(atmdl_path)))
	assert restored_atmdl is not None
	assert restored_atmdl.surface_display_enabled
	assert restored_atmdl.surface_lighting_enabled
	assert restored_atmdl.surface_color == (0.2, 0.4, 0.8)
	assert restored_atmdl.surface_scale == 1.5
	assert restored_atmdl.surface_budget_mib == 12


def test_surface_float_settings_are_roundtrip_safe_and_fingerprints_stable(tmp_path):
	from PyQt5.QtGui import QColor
	color = QColor(37, 149, 223)
	color_floats = (color.redF(), color.greenF(), color.blueF())
	scale = 1.2345678901234567
	volume = BinaryVolume.from_array(np.eye(5, dtype=bool)[None, ...])
	volume.set_surface_display(enabled=True, lighting=True, color=color_floats, scale=scale, budget_mib=16)
	initial_fingerprint = content_fingerprint(volume)
	dpv_path = tmp_path / "float-surface-settings.dpvision"
	assert ParserDPV.save(volume, dpv_path)
	dpv_loaded = ParserDPV.load(dpv_path)
	assert dpv_loaded.surface_color == color_floats
	assert dpv_loaded.surface_scale == scale
	assert dpv_loaded.surface_lighting_enabled
	assert content_fingerprint(dpv_loaded) == initial_fingerprint
	atmdl_path = tmp_path / "float-surface-settings.atmdl"
	assert WriterATMDL.save(volume, atmdl_path)
	atmdl_loaded = _find_binary(ParserATMDL().loadATMDL(str(atmdl_path)))
	assert atmdl_loaded is not None
	assert atmdl_loaded.surface_color == color_floats
	assert atmdl_loaded.surface_scale == scale
	assert atmdl_loaded.surface_lighting_enabled
	assert content_fingerprint(atmdl_loaded) == initial_fingerprint
	asset_dir = tmp_path / "float-surface-settings.assets"
	first_assets = sorted(path.name for path in asset_dir.glob("binary-volume-*.dpvision"))
	assert WriterATMDL.save(atmdl_loaded, atmdl_path)
	assert sorted(path.name for path in asset_dir.glob("binary-volume-*.dpvision")) == first_assets
	loaded_again = _find_binary(ParserATMDL().loadATMDL(str(atmdl_path)))
	assert loaded_again is not None
	assert content_fingerprint(loaded_again) == initial_fingerprint


def test_atmdl_surface_settings_affect_companion_identity_without_false_conflict(tmp_path):
	volume = BinaryVolume.from_array(np.ones((2, 3, 9), dtype=bool))
	volume.set_surface_display(enabled=True, color=(0.1, 0.3, 0.7), budget_mib=16)
	path = tmp_path / "surface-identity.atmdl"
	assert WriterATMDL.save(volume, path)
	first = sorted(item.name for item in (tmp_path / "surface-identity.assets").glob("binary-volume-*.dpvision"))
	assert WriterATMDL.save(volume, path)
	assert sorted(item.name for item in (tmp_path / "surface-identity.assets").glob("binary-volume-*.dpvision")) == first
	loaded = _find_binary(ParserATMDL().loadATMDL(str(path)))
	assert loaded is not None and loaded.surface_color == (0.1, 0.3, 0.7)
	loaded.set_surface_display(color=(0.9, 0.3, 0.1))
	assert WriterATMDL.save(loaded, path)
	updated = sorted(item.name for item in (tmp_path / "surface-identity.assets").glob("binary-volume-*.dpvision"))
	assert len(updated) == 2 and updated != first
	assert _find_binary(ParserATMDL().loadATMDL(str(path))).surface_color == (0.9, 0.3, 0.1)


def test_atmdl_lighting_setting_is_persisted_and_part_of_companion_identity(tmp_path):
	volume = BinaryVolume.from_array(np.ones((2, 3, 9), dtype=bool))
	path = tmp_path / "surface-lighting.atmdl"
	assert WriterATMDL.save(volume, path)
	assets = tmp_path / "surface-lighting.assets"
	first_assets = sorted(item.name for item in assets.glob("binary-volume-*.dpvision"))
	volume.set_surface_display(lighting=True)
	assert WriterATMDL.save(volume, path)
	second_assets = sorted(item.name for item in assets.glob("binary-volume-*.dpvision"))
	assert len(first_assets) == 1 and len(second_assets) == 2
	loaded = _find_binary(ParserATMDL().loadATMDL(str(path)))
	assert loaded is not None and loaded.surface_lighting_enabled
	assert content_fingerprint(loaded) == content_fingerprint(volume)


def test_dpv_binary_sidecar_rejects_truncation_bad_version_and_nonzero_padding(tmp_path):
	valid = BinaryVolume((1, 1, 9), fill=True)
	path = tmp_path / "valid.dpvb"
	ParserDPV._write_binary_volume_sidecar(valid, path)
	assert ParserDPV._read_binary_volume_sidecar(path)._packed.tobytes() == valid._packed.tobytes()
	raw = bytearray(path.read_bytes())
	path.write_bytes(raw[:-1])
	with pytest.raises(ValueError, match="length"):
		ParserDPV._read_binary_volume_sidecar(path)
	path.write_bytes(raw)
	raw[8:10] = struct.pack("<H", 2)
	path.write_bytes(raw)
	with pytest.raises(ValueError, match="version"):
		ParserDPV._read_binary_volume_sidecar(path)
	raw[8:10] = struct.pack("<H", 1)
	path.write_bytes(raw[:_DPVB_HEADER.size] + bytes([0xFF, 0xFF]))
	with pytest.raises(ValueError, match="padding"):
		ParserDPV._read_binary_volume_sidecar(path)
	raw = bytearray(path.read_bytes())
	raw[struct.calcsize("<8sH3Q"):struct.calcsize("<8sH3Q") + 8] = struct.pack("<d", float("nan"))
	path.write_bytes(raw)
	with pytest.raises(ValueError, match="origin"):
		ParserDPV._read_binary_volume_sidecar(path)
	with pytest.raises(ValueError, match="Unsafe"):
		ParserDPV._safe_member_path(tmp_path, "../outside.dpvb")


def test_binary_volume_properties_cache_count_until_data_revision_changes():
	app = QApplication.instance() or QApplication([])
	window = QMainWindow()
	volume = BinaryVolume((1, 2, 9), fill=True)
	calls = 0
	original = volume.occupied_count
	def counted():
		nonlocal calls
		calls += 1
		return original()
	volume.occupied_count = counted
	dock = DockWidgetProperties(window)
	dock.selectionChanged(volume)
	panel = dock.m_widget.findChild(PropBinaryVolume)
	assert panel is not None
	assert calls == 1
	dock.updateProperties()
	dock.updateProperties()
	assert calls == 1
	assert panel._values["dimensions"].text() == "9 x 2 x 1"
	assert panel._values["occupied"].text() == "18"
	assert "mm^3, object-local" in panel.layout().labelForField(panel._values["voxel_volume"]).text()
	volume.set_voxel(0, 0, 0, False)
	dock.updateProperties()
	assert calls == 2 and panel._values["occupied"].text() == "17"
	assert panel._values["payload"].text() == f"{volume.packed_payload_size:,} bytes"
	assert panel.quality.wordWrap()
	assert panel.quality.sizePolicy().horizontalPolicy() == QSizePolicy.Expanding
	assert all(value.wordWrap() for value in panel._values.values())
	assert panel.minimumSizeHint().width() < 500
	del app


def test_old_dpv_scene_without_binaryvolume_flags_remains_readable(tmp_path):
	path = tmp_path / "old.dpvision"
	with zipfile.ZipFile(path, "w") as archive:
		archive.writestr("structure.xml", b'<workspace><object class="object" type="transformation" id="1" parent=""><matrix>1 0 0 0 0 1 0 0 0 0 1 0 0 0 0 1</matrix></object></workspace>')
	loaded = ParserDPV.load(path)
	assert isinstance(loaded, Transform)
	assert loaded.checked is False and loaded.getSelfVisibility() is True


def test_atmdl_uses_existing_shell_asset_convention_with_packed_dpv_payload(tmp_path):
	volume = BinaryVolume.from_array(
		(np.arange(2 * 3 * 17).reshape(2, 3, 17) % 5 == 0),
		origin_xyz=(2, 3, 4), spacing_xyz=(0.5, 1.25, 2.0),
		basis_xyz=((1, 0, 0), (0, 0, -1), (0, 1, 0)))
	volume.label = "ATMDL mask"
	volume.addChild(Transform())
	target = tmp_path / "scene.atmdl"
	assert WriterATMDL.save(volume, target)
	assets = list(tmp_path.glob("scene.assets/binary-volume-*.dpvision"))
	assert len(assets) == 1
	loaded = ParserATMDL().loadATMDL(str(target))
	restored = _find_binary(loaded)
	assert restored is not None
	assert restored._packed.tobytes() == volume._packed.tobytes()
	assert restored.origin_xyz == volume.origin_xyz
	assert restored.spacing_xyz == volume.spacing_xyz
	assert restored.basis_xyz == volume.basis_xyz
	assert restored.label == volume.label
	assert len(restored.children()) == 1


def _make_mesh_asset(tmp_path, name, offset=0.0):
	mesh = Mesh()
	mesh.label = name
	mesh.m_vertices = np.array([[offset, 0, 0], [offset + 1, 0, 0], [offset, 1, 0]], dtype=np.float32)
	mesh.m_faces = np.array([[0, 1, 2]], dtype=np.uint32)
	path = tmp_path / f"{name}.dpvision"
	assert ParserDPV.save(mesh, path)
	Parser.mark_loaded_from_path(mesh, path)
	return mesh


def _assert_volume_equal(actual, expected):
	assert isinstance(actual, BinaryVolume)
	assert actual.shape_zyx == expected.shape_zyx
	assert np.array_equal(actual._packed, expected._packed)
	assert actual.origin_xyz == expected.origin_xyz
	assert actual.spacing_xyz == expected.spacing_xyz
	assert actual.basis_xyz == expected.basis_xyz


def test_atmdl_binary_volume_roundtrip_preserves_mesh_descendant(tmp_path):
	volume = BinaryVolume.from_array(np.array([[[1, 0, 1], [0, 1, 0]]], dtype=bool))
	mesh = _make_mesh_asset(tmp_path, "direct-mesh", 2.0)
	volume.addChild(mesh)
	scene = tmp_path / "mesh-child.atmdl"
	assert WriterATMDL.save(volume, scene)
	loaded = _find_binary(ParserATMDL().loadATMDL(str(scene)))
	_assert_volume_equal(loaded, volume)
	children = loaded.children()
	assert len(children) == 1 and isinstance(children[0], Mesh)
	assert children[0].label == mesh.label
	assert np.array_equal(children[0].m_vertices, mesh.m_vertices)
	assert np.array_equal(children[0].m_faces, mesh.m_faces)


def test_atmdl_binary_volume_roundtrip_external_descendant_below_transform(tmp_path):
	volume = BinaryVolume.from_array(np.array([[[0, 1, 1, 0]]], dtype=bool))
	transform = Transform()
	transform.label = "intervening transform"
	mesh = _make_mesh_asset(tmp_path, "nested-external-mesh", 5.0)
	transform.addChild(mesh)
	volume.addChild(transform)
	scene = tmp_path / "nested-external.atmdl"
	assert WriterATMDL.save(volume, scene)
	loaded = _find_binary(ParserATMDL().loadATMDL(str(scene)))
	_assert_volume_equal(loaded, volume)
	assert len(loaded.children()) == 1 and isinstance(loaded.children()[0], Transform)
	loaded_transform = loaded.children()[0]
	assert loaded_transform.label == transform.label
	assert len(loaded_transform.children()) == 1
	loaded_mesh = loaded_transform.children()[0]
	assert isinstance(loaded_mesh, Mesh)
	assert np.array_equal(loaded_mesh.m_vertices, mesh.m_vertices)
	assert np.array_equal(loaded_mesh.m_faces, mesh.m_faces)


def test_atmdl_nested_binary_volumes_and_mixed_siblings_roundtrip(tmp_path):
	outer = BinaryVolume.from_array(np.array([[[1, 0, 0, 1]]], dtype=bool))
	inner = BinaryVolume.from_array(np.array([[[0, 1, 1, 0]]], dtype=bool))
	inner.label = "inner volume"
	outer.addChild(inner)
	mesh = _make_mesh_asset(tmp_path, "mixed-sibling", 11.0)
	transform = Transform()
	transform.label = "mixed transform"
	outer.addChild(transform)
	outer.addChild(mesh)
	scene = tmp_path / "nested-volumes.atmdl"
	assert WriterATMDL.save(outer, scene)
	loaded = _find_binary(ParserATMDL().loadATMDL(str(scene)))
	_assert_volume_equal(loaded, outer)
	children = loaded.children()
	assert [type(child) for child in children] == [BinaryVolume, Transform, Mesh]
	_assert_volume_equal(children[0], inner)
	assert children[0].label == inner.label
	assert np.array_equal(children[2].m_vertices, mesh.m_vertices)
	assert np.array_equal(children[2].m_faces, mesh.m_faces)


def test_atmdl_binary_companion_preserves_custom_resolver_and_repeated_saves(tmp_path):
	volume = BinaryVolume.from_array(np.array([[[1, 1, 0, 0]]], dtype=bool))
	volume.label = "before label"
	volume.description = "before description"
	volume.keywords = {"mask", "review"}
	mesh = _make_mesh_asset(tmp_path, "resolver-mesh", 20.0)
	volume.addChild(mesh)
	custom_asset = _make_mesh_asset(tmp_path, "custom-resolved-mesh", 40.0)
	custom_path = Parser.get_source_reference(custom_asset)["path"]
	resolver_calls = []
	def resolver(obj, context):
		resolver_calls.append(obj)
		return custom_path
	scene = tmp_path / "repeated.atmdl"
	assert WriterATMDL.save(volume, scene, shell_path_resolver=resolver)
	first_scene = scene.read_bytes()
	first_assets = sorted(path.name for path in (tmp_path / "repeated.assets").glob("binary-volume-*.dpvision"))
	assert len(first_assets) == 1 and resolver_calls == [mesh]
	assert WriterATMDL.save(volume, scene, shell_path_resolver=resolver)
	assert scene.read_bytes() == first_scene
	assert sorted(path.name for path in (tmp_path / "repeated.assets").glob("binary-volume-*.dpvision")) == first_assets
	loaded = _find_binary(ParserATMDL().loadATMDL(str(scene)))
	_assert_volume_equal(loaded, volume)
	assert loaded.keywords == volume.keywords
	assert np.array_equal(loaded.children()[0].m_vertices, custom_asset.m_vertices)
	volume.label = "after label"
	volume.description = "after description"
	volume.setSelfVisibility(False)
	volume.checked = True
	assert WriterATMDL.save(volume, scene, shell_path_resolver=resolver)
	assert len(list((tmp_path / "repeated.assets").glob("binary-volume-*.dpvision"))) == 2
	loaded = _find_binary(ParserATMDL().loadATMDL(str(scene)))
	assert loaded.label == volume.label and loaded.description == volume.description
	assert not loaded.getSelfVisibility() and loaded.checked
	assert loaded.keywords == volume.keywords


def test_atmdl_identical_masks_with_different_checked_state_have_distinct_companions(tmp_path):
	mask = np.array([[[True, False, True]]], dtype=bool)
	left = BinaryVolume.from_array(mask)
	right = BinaryVolume.from_array(mask)
	right.checked = True
	first = tmp_path / "unchecked.atmdl"
	second = tmp_path / "checked.atmdl"
	assert WriterATMDL.save(left, first)
	assert WriterATMDL.save(right, second)
	assert np.array_equal(left._packed, right._packed)
	first_name = next((tmp_path / "unchecked.assets").glob("binary-volume-*.dpvision")).name
	second_name = next((tmp_path / "checked.assets").glob("binary-volume-*.dpvision")).name
	assert first_name != second_name


def test_dpv_binary_volume_keywords_roundtrip_with_existing_scene_metadata(tmp_path):
	volume = BinaryVolume((1, 1, 3), fill=True)
	volume.keywords = {"clinical mask", "review"}
	path = tmp_path / "keywords.dpvision"
	assert ParserDPV.save(volume, path)
	loaded = ParserDPV.load(path)
	assert isinstance(loaded, BinaryVolume)
	assert loaded.keywords == volume.keywords
	assert content_fingerprint(loaded) == content_fingerprint(volume)


def test_dpv_save_updates_external_saved_state_and_tracks_subsequent_edits(tmp_path):
	volume = BinaryVolume.from_array(np.array([[[True, False, True, False, True]]], dtype=bool))
	path = tmp_path / "saved.dpvision"
	succeeded, accepted = Parser.save_with_result(volume, str(path))
	assert succeeded and accepted is True
	assert volume.saved_content_state(kind="external") is SavedContentState.CLEAN
	volume.set_voxel(1, 0, 0, True)
	assert volume.saved_content_state(kind="external") is SavedContentState.MODIFIED
