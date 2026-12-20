import numpy as np
import pytest
from dataclasses import replace

from dpVision import SliceMetadata, Volumetric
from dpVision.fingerprint import (FINGERPRINT_ENCODING_VERSION, SavedContentKind,
	SavedContentState, content_fingerprint, record_saved_content, saved_content_state)
from dpVision.volumeGeometry import (GeometryError, GeometryKind, RegularGridGeometry,
	SliceStackGeometry)


def make_volume(shape=(3, 4, 5)):
	volume = Volumetric()
	volume.m_volume = np.arange(np.prod(shape), dtype=np.int16).reshape(shape)
	volume.shape = shape
	return volume


def test_default_slice_metadata_does_not_claim_measured_geometry():
	volume = make_volume((1, 2, 3))
	volume.metadata = [SliceMetadata()]
	assert volume.geometry_status is GeometryKind.UNKNOWN
	assert volume.volume_geometry is None
	with pytest.raises(GeometryError):
		volume.get_volume_geometry()


def test_explicit_single_slice_affine_and_nested_metadata_are_read_only():
	volume = make_volume((1, 2, 3))
	volume.metadata = volume._build_metadata_for_grid(
		[11.0, -4.0, 27.0], np.diag([-1.0, 1.0, 1.0]), [0.7, 1.2, 2.5], volume.shape)
	assert volume.geometry_status is GeometryKind.G1
	np.testing.assert_allclose(volume.get_volume_affine()[:3, :3],
		np.diag([-0.7, 1.2, 2.5]))
	with pytest.raises(TypeError):
		volume.metadata[0].image_position_patient[0] = 0.0
	with pytest.raises(TypeError):
		volume.metadata[0].slice_distance = 1.0
	with pytest.raises(TypeError):
		volume.metadata[0].slice_normal[0] = 0.0


def test_regular_stack_classification_does_not_promote_authoritative_representation():
	from dpVision.volumeInterop import _geometry
	volume = make_volume((3, 4, 5))
	regular = RegularGridGeometry(volume.shape, [0, 0, 0], np.diag([1., 1., 2.]))
	stack = SliceStackGeometry(volume.shape,
		regular.origin_xyz[None, :] + np.arange(3)[:, None] * regular.matrix_xyz[:, 2],
		regular.matrix_xyz[:, 0], regular.matrix_xyz[:, 1])
	volume.replace_geometry(stack)
	assert volume.geometry_status is GeometryKind.G1
	assert volume.volume_geometry is stack
	assert volume.geometry_classification.kind is GeometryKind.G1
	source_classification = volume.source_geometry_classification
	with pytest.raises(GeometryError, match="authoritative regular G1"):
		_geometry(volume)
	volume.replace_geometry(regular)
	assert volume.volume_geometry is regular
	assert volume.source_geometry_stack is stack
	assert volume.source_geometry_classification is source_classification


def test_legacy_physical_mappers_validate_storage_consistency():
	volume = make_volume((2, 2, 2))
	volume.replace_geometry(RegularGridGeometry(volume.shape, [0, 0, 0], np.eye(3)))
	volume._m_volume = np.zeros((1, 2, 2), dtype=np.int16)
	with pytest.raises(GeometryError, match="storage dimensions"):
		volume.voxel_to_world([0, 0, 0])
	with pytest.raises(GeometryError, match="storage dimensions"):
		volume.world_to_voxel([0, 0, 0])


@pytest.mark.parametrize("matrix", [
	[[0., -1., 0.], [1., 0., 0.], [0., 0., 1.]],
	[[-1., 0., 0.], [0., 1., 0.], [0., 0., 1.]],
])
def test_legacy_renderer_rejects_rotated_or_reflected_xy_orientation(matrix):
	volume = make_volume((2, 2, 2))
	volume.replace_geometry(RegularGridGeometry(volume.shape, [0, 0, 0], matrix))
	assert volume.geometry_status is GeometryKind.G1
	assert volume._has_supported_legacy_render_geometry() is False


def test_legacy_renderer_keeps_axis_aligned_positive_xy_and_reflected_z():
	volume = make_volume((2, 2, 2))
	volume.replace_geometry(RegularGridGeometry(volume.shape, [0, 0, 0], np.diag([1., 1., -1.])))
	assert volume._has_supported_legacy_render_geometry() is True


def test_legacy_render_uses_selected_slice_index_with_subsampling(monkeypatch):
	import dpVision.volumetric as volumetric_module
	from dpVision.globals import AP

	volume = make_volume((6, 2, 2))
	volume.metadata = volume._build_metadata_for_grid(
		[0, 0, 0], np.eye(3), [1, 1, 1], volume.shape)
	volume.m_minSlice = 1
	volume.m_maxSlice = 5
	volume.m_fastDraw = True
	thickness_indices = []
	volume._visual_slice_thickness = lambda index: thickness_indices.append(index) or 1.0
	monkeypatch.setattr(volume, "_track_current_gl_context", lambda: True)
	monkeypatch.setattr(volume, "_apply_pending_shader_invalidation", lambda: None)
	monkeypatch.setattr(volume, "create_program", lambda: setattr(volume, "shader_program", 1))
	monkeypatch.setattr(AP, "wboit_pass", None)
	monkeypatch.setattr(AP, "mouse_key_pressed", False)
	monkeypatch.setattr(volumetric_module, "metrics_enabled", lambda: False)
	for name in ("glEnable", "glUseProgram", "glBindBuffer", "glEnableVertexAttribArray",
				 "glVertexAttribPointer", "glUniformMatrix4fv", "glUniform1f", "glUniform3fv",
				 "glUniform1i", "glBufferData", "glDrawArrays", "glDisable"):
		monkeypatch.setattr(volumetric_module, name, lambda *args: None)
	monkeypatch.setattr(volumetric_module, "glGetFloatv", lambda *_args: np.eye(4))
	monkeypatch.setattr(volumetric_module, "glGetUniformLocation", lambda *_args: 0)
	monkeypatch.setattr(volumetric_module, "glGenBuffers", lambda *_args: 7)

	volume.renderSelf()

	assert thickness_indices == [1, 5]


@pytest.mark.parametrize("matrix", [
	[[0., -1., 0.], [1., 0., 0.], [0., 0., 1.]],
	[[-1., 0., 0.], [0., 1., 0.], [0., 0., 1.]],
])
def test_surface_renderer_keeps_full_orientation_mapping(matrix):
	volume = make_volume((2, 2, 2))
	volume.replace_geometry(RegularGridGeometry(volume.shape, [0, 0, 0], matrix))
	assert volume._has_supported_legacy_render_geometry() is False
	assert volume._has_supported_surface_render_geometry() is True


def test_surface_renderer_guard_skips_unsupported_slice_stack_without_open_gl(monkeypatch):
	volume = make_volume((3, 2, 2))
	volume.replace_geometry(SliceStackGeometry(volume.shape,
		[[0, 0, 0], [0, 0, 1], [1, 0, 2]], [1, 0, 0], [0, 1, 0]))
	volume.m_renderSurfaceSplats = True
	assert volume._has_supported_surface_render_geometry() is False
	monkeypatch.setattr(volume, "_track_current_gl_context",
		lambda: (_ for _ in ()).throw(AssertionError("unsupported stack reached OpenGL")))
	volume.renderSelf()


@pytest.mark.parametrize("wboit_pass", [None, 0, 1, -1])
@pytest.mark.parametrize("matrix", [
	[[0., -1., 0.], [1., 0., 0.], [0., 0., 1.]],
	[[-1., 0., 0.], [0., 1., 0.], [0., 0., 1.]],
])
def test_legacy_render_and_wboit_guards_skip_unsupported_physical_orientation(
		monkeypatch, wboit_pass, matrix):
	from dpVision.globals import AP
	volume = make_volume((2, 2, 2))
	volume.replace_geometry(RegularGridGeometry(volume.shape, [0, 0, 0], matrix))
	monkeypatch.setattr(AP, "wboit_pass", wboit_pass)
	monkeypatch.setattr(volume, "_track_current_gl_context",
		lambda: (_ for _ in ()).throw(AssertionError("unsupported geometry reached OpenGL")))
	volume.renderSelf()


@pytest.mark.parametrize("matrix", [
	[[0.0, -1.2, 0.0], [0.7, 0.0, 0.0], [0.0, 0.0, 2.5]],
	[[-0.7, 0.0, 0.0], [0.0, 1.2, 0.0], [0.0, 0.0, 2.5]],
	[[0.7, 0.0, 0.1], [0.0, 1.2, 0.0], [0.0, 0.0, 2.5]],
])
def test_float64_grid_builder_preserves_affine_and_independent_landmarks(matrix):
	shape = (4, 5, 6)
	origin = np.array([123457.1234, -76543.25, 0.125], dtype=np.float64)
	steps = np.asarray(matrix, dtype=np.float64)
	volume = make_volume(shape)
	volume.metadata = volume._build_metadata_for_grid(origin, steps,
		np.linalg.norm(steps, axis=0), shape)
	assert volume.geometry_status is volume.volume_geometry.kind
	assert volume.geometry_status in (GeometryKind.G1, GeometryKind.G2)
	np.testing.assert_allclose(volume.volume_geometry.matrix_xyz, steps, atol=1e-14, rtol=0.0)
	index = np.array([3.0, 2.0, 1.0])
	expected = origin + steps @ index
	np.testing.assert_allclose(volume.voxel_to_local_affine(index), expected, atol=1e-10, rtol=0.0)


def test_512_layer_large_origin_and_submillimeter_step_are_directly_declared():
	shape = (512, 2, 2)
	origin = np.array([123457.1234, -23.5, 700.0], dtype=np.float64)
	matrix = np.diag([0.6, 1.4, 0.28845])
	volume = make_volume(shape)
	volume.metadata = volume._build_metadata_for_grid(origin, np.eye(3), [0.6, 1.4, 0.28845], shape)
	assert volume.geometry_status is GeometryKind.G1
	np.testing.assert_allclose(volume.volume_geometry.matrix_xyz, matrix, atol=1e-14, rtol=0.0)
	expected = origin + matrix @ np.array([1.0, 1.0, 511.0])
	np.testing.assert_allclose(volume.voxel_to_local_affine([1, 1, 511]), expected,
		atol=1e-10, rtol=0.0)


def test_incremental_legacy_metadata_freezes_on_explicit_finalization_and_detaches_aliases():
	volume = make_volume((2, 2, 2))
	metadata = volume._build_metadata_for_grid([0, 0, 0], np.eye(3), [1, 1, 2], volume.shape)
	volume.metadata = []
	volume.metadata.extend(metadata)
	assert volume.volume_geometry is None
	assert volume.finalize_geometry() is GeometryKind.G1
	metadata[0].image_position_patient[0] = 100.0
	assert volume.metadata[0].image_position_patient[0] == 0.0
	with pytest.raises(TypeError):
		volume.metadata[0].pixel_spacing = [4.0, 4.0]


def test_g2_has_explicit_coordinate_map_while_legacy_consumers_are_guarded():
	volume = make_volume()
	matrix = np.array([[1.0, 0.25, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 2.0]])
	volume.replace_geometry(RegularGridGeometry(volume.shape, [5, -2, 9], matrix))
	assert volume.geometry_status is GeometryKind.G2
	indices = np.array([[0.0, 1.0, 4.0], [0.0, 2.0, 3.0], [0.0, 1.0, 2.0]])
	world = volume.voxel_to_local_affine(indices)
	np.testing.assert_allclose(volume.local_to_voxel_affine(world), indices)
	with pytest.raises(GeometryError, match="G1 only"):
		volume.world_to_voxel(world)
	with pytest.raises(GeometryError, match="G1 grids only"):
		volume.get_volume_geometry()


def test_replacement_is_atomic_and_geometry_edits_preserve_voxel_storage():
	volume = make_volume()
	volume.metadata = volume._build_metadata_for_grid(
		[11.0, -4.0, 27.0], np.eye(3), [0.7, 1.2, 2.5], volume.shape)
	storage = volume.m_volume
	data_ptr = storage.__array_interface__["data"][0]
	before = storage.copy()
	geometry = volume.volume_geometry
	bad = RegularGridGeometry((2, 4, 5), geometry.origin_xyz,
		geometry.matrix_xyz)
	with pytest.raises(GeometryError):
		volume.replace_geometry(bad)
	with pytest.raises(GeometryError):
		volume.m_shape = (2, 4, 5)
	with pytest.raises(GeometryError):
		volume.m_volume = np.zeros((2, 4, 5), dtype=np.int16)
	with pytest.raises(GeometryError):
		volume.m_shape = (1.5, 4, 5)
	assert volume.volume_geometry is geometry
	assert volume.geometry_revision == 1
	replacement = storage.copy()
	volume.m_volume = replacement
	assert volume.m_volume is replacement
	assert volume.geometry_revision == 1
	storage = replacement
	data_ptr = storage.__array_interface__["data"][0]
	volume.set_position(20.0, 30.0, 40.0)
	volume.set_pixel_size(1.4, 2.4, 5.0)
	assert volume.geometry_revision == 3
	assert volume.m_volume is storage
	assert storage.__array_interface__["data"][0] == data_ptr
	np.testing.assert_array_equal(storage, before)
	assert volume.volume_geometry.acquisition_slice_thickness_mm is None


def test_fingerprint_uses_geometry_but_not_revision():
	first = make_volume()
	first.metadata = first._build_metadata_for_grid([0, 0, 0], np.eye(3), [1, 1, 1], first.shape)
	second = make_volume()
	second.metadata = second._build_metadata_for_grid([0, 0, 0], np.eye(3), [1, 1, 1], second.shape)
	assert content_fingerprint(first).digest == content_fingerprint(second).digest
	first.geometry_revision += 10
	assert content_fingerprint(first).digest == content_fingerprint(second).digest
	first.set_position(1, 0, 0)
	assert content_fingerprint(first).digest != content_fingerprint(second).digest


def test_fingerprint_includes_geometry_status_and_provenance():
	volume = make_volume((2, 2, 2))
	volume.metadata = volume._build_metadata_for_grid([0, 0, 0], np.eye(3), [1, 1, 1], volume.shape)
	declared = content_fingerprint(volume).digest
	volume.replace_geometry(RegularGridGeometry(volume.shape, [0, 0, 0], np.eye(3), provenance="inferred"))
	assert content_fingerprint(volume).digest != declared
	volume._commit_geometry(None, GeometryKind.UNKNOWN, None, [], None)
	assert content_fingerprint(volume).digest != declared


def test_v4_fingerprint_baseline_becomes_unknown_under_v5_encoding():
	volume = make_volume()
	result = content_fingerprint(volume)
	assert FINGERPRINT_ENCODING_VERSION == "object-content-v5"
	assert record_saved_content(volume, result, kind=SavedContentKind.SCENE)
	key = SavedContentKind.SCENE.value
	volume._saved_content_baselines[key] = replace(
		volume._saved_content_baselines[key], encoding_version="object-content-v4")
	assert saved_content_state(volume, kind=SavedContentKind.SCENE) is SavedContentState.UNKNOWN


def test_descriptive_metadata_does_not_change_geometry_revision_or_voxels():
	volume = make_volume()
	volume.metadata = volume._build_metadata_for_grid([0, 0, 0], np.eye(3), [1, 1, 1], volume.shape)
	storage = volume.m_volume
	revision = volume.geometry_revision
	geometry = volume.volume_geometry
	volume.set_dicom_metadata_overrides({"PatientName": "Test^Subject"})
	assert volume.geometry_revision == revision
	assert volume.volume_geometry is geometry
	assert volume.m_volume is storage


def test_finalized_reads_reuse_classification(monkeypatch):
	import dpVision.volumetric as volumetric_module

	original = volumetric_module.classify_slice_stack
	calls = []
	def counted(*args, **kwargs):
		calls.append(1)
		return original(*args, **kwargs)
	monkeypatch.setattr(volumetric_module, "classify_slice_stack", counted)
	volume = make_volume((512, 2, 2))
	volume.metadata = volume._build_metadata_for_grid([0, 0, 0], np.eye(3), [1, 1, 1], volume.shape)
	assert len(calls) == 0
	for _ in range(10):
		assert volume.geometry_status is GeometryKind.G1
		volume.get_volume_affine()
		volume.local_to_voxel_affine([1.0, 1.0, 1.0])
	assert len(calls) == 0
