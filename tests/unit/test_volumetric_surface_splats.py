"""Focused numerical and invalidation checks for experimental surface splats."""

import numpy as np
import pytest
import gc
import weakref

from dpVision.volumetric import SliceMetadata, Volumetric
from dpVision.volumetric_surface import (
	Qualification as RuntimeQualification,
	boundary_indices_by_slice,
)
from dataclasses import dataclass
from scipy import ndimage


@dataclass(frozen=True)
class Qualification:
    window: tuple[float, float]
    filters: tuple[tuple[float, float, float], ...] = ()


def classify(values, qualification):
    """Independent dense reference for the display and filter contract."""
    values = np.asarray(values, dtype=np.float32)
    low, high = map(float, qualification.window)
    low, high = float(np.float32(low)), float(np.float32(high))
    mask = (values >= low) & (values <= high)
    filters = qualification.filters
    if not filters or len(filters) < 7 or float(filters[6][0]) == 0.0:
        return mask
    accepted = np.zeros(values.shape, dtype=bool)
    for enabled, lower, upper in filters:
        if float(enabled) != 0.0:
            accepted |= (values >= np.float32(lower)) & (values <= np.float32(upper))
    return mask & accepted


def boundary_a(mask):
    """Dense Boolean six-connected boundary reference."""
    structure = ndimage.generate_binary_structure(3, 1)
    return np.asarray(mask, dtype=bool) & ~ndimage.binary_erosion(
        mask, structure=structure, border_value=0
    )


def _volume(data):
	volume = Volumetric()
	volume.m_volume = data
	volume.shape = data.shape
	volume.metadata = []
	for z in range(data.shape[0]):
		meta = SliceMetadata()
		meta.image_position_patient = [0.0, 0.0, float(z * 2)]
		meta.axis_x = [1.0, 0.0, 0.0]
		meta.axis_y = [0.0, 1.0, 0.0]
		meta.axis_z = [0.0, 0.0, 1.0]
		meta.pixel_spacing = [1.0, 1.0]
		meta.voxel_spacing = [1.0, 1.0, 2.0]
		meta.geometry_declared = True
		volume.metadata.append(meta)
	volume.finalize_geometry()
	volume.m_minSlice, volume.m_maxSlice = 0, data.shape[0] - 1
	volume.m_minRow, volume.m_maxRow = 0, data.shape[1] - 1
	volume.m_minColumn, volume.m_maxColumn = 0, data.shape[2] - 1
	volume.m_minDisplWin, volume.m_maxDisplWin = 1, 1
	volume.m_filters = [[0, -100, 100] for _ in range(7)]
	return volume


def test_prepared_surface_preserves_geometry_and_qualification():
	data = np.zeros((3, 5, 7), dtype=np.int16)
	data[:, 1:4, 2:5] = 1
	volume = _volume(data[:, :, ::-1])
	points = volume._prepare_surface_splats()
	mask = boundary_a(classify(data[:, :, ::-1], Qualification((1, 1))))
	assert len(points) == int(mask.sum())
	assert np.all(points["value"] == 1)
	assert len(volume.surface_splat_slice_ranges) == 3
	xyz = []
	for source_z, start, count in volume.surface_splat_slice_ranges:
		indices = points["index"][start:start + count]
		y, x = np.divmod(indices, data.shape[2])
		meta = volume.metadata[source_z]
		xyz.append(np.asarray(meta.image_position_patient)
			+ np.asarray(meta.axis_x) * meta.pixel_spacing[0] * x[:, None]
			+ np.asarray(meta.axis_y) * meta.pixel_spacing[1] * y[:, None])
	assert len(np.unique(np.concatenate(xyz)[:, 2])) == 3
	assert volume._prepare_surface_splats() is points


def test_refresh_rebuilds_after_untracked_numpy_write():
	data = np.zeros((3, 5, 7), dtype=np.int16)
	data[1, 2, 3] = 1
	volume = _volume(data)
	first = volume._prepare_surface_splats()
	data[0, 2, 3] = 1
	assert volume._prepare_surface_splats() is first
	volume.refresh_surface_splats()
	second = volume._prepare_surface_splats()
	assert second is not first
	assert len(second) > len(first)


def test_cropped_voi_keeps_source_offset_in_irregular_geometry():
	data = np.zeros((4, 7, 9), dtype=np.int16)
	data[1:3, 2:5, 3:7] = 1
	volume = _volume(data)
	volume.set_voi_bounds(((3, 6), (2, 4), (1, 2)))
	points = volume._prepare_surface_splats()
	values = data[1:3, 2:5, 3:7]
	boundary = boundary_a(classify(values, Qualification((1, 1))))
	z, y, x = np.nonzero(boundary)
	metadata_z = z + 1
	source_y = y + 2
	source_x = x + 3
	metadata = volume.metadata
	expected_xyz = (np.asarray([m.image_position_patient for m in metadata])[metadata_z]
		+ np.asarray([m.axis_x for m in metadata])[metadata_z] * 0.5 * source_x[:, None]
		+ np.asarray([m.axis_y for m in metadata])[metadata_z] * 2.0 * source_y[:, None])
	assert len(points) == int(boundary.sum())
	np.testing.assert_array_equal(points["index"], source_y * data.shape[2] + source_x)
	actual_xyz = np.empty((len(points), 3), dtype=np.float32)
	for source_z, start, count in volume.surface_splat_slice_ranges:
		indices = points["index"][start:start + count]
		row, column = np.divmod(indices, data.shape[2])
		meta = volume.metadata[source_z]
		actual_xyz[start:start + count] = (np.asarray(meta.image_position_patient)
			+ np.asarray(meta.axis_x) * 0.5 * column[:, None]
			+ np.asarray(meta.axis_y) * 2.0 * row[:, None])
	np.testing.assert_allclose(actual_xyz, expected_xyz.astype(np.float32))


def test_surface_output_limit_rejects_before_retained_output_allocation(monkeypatch):
	import dpVision.volumetric as volumetric_module
	data = np.zeros((3, 5, 7), dtype=np.int16)
	data[:, 1:4, 2:5] = 1
	volume = _volume(data)
	monkeypatch.setattr(volumetric_module, "_SURFACE_SPLAT_MAX_BYTES", 1)
	with pytest.raises(MemoryError):
		volume._prepare_surface_splats()
	assert volume.surface_splat_records is None


def test_checkerboard_pathology_keeps_every_qualified_voxel_on_surface():
	data = np.indices((8, 9, 10)).sum(axis=0).astype(np.int16) & 1
	volume = _volume(data)
	volume.m_minDisplWin, volume.m_maxDisplWin = 1, 1
	points = volume._prepare_surface_splats()
	assert len(points) == int(np.count_nonzero(data))


def test_surface_mode_is_always_classified_as_opaque():
	volume = _volume(np.zeros((2, 3, 4), dtype=np.int16))
	volume.m_renderSplats = True
	volume.m_splat_transparent = True
	assert volume.is_transparent
	volume.m_renderSurfaceSplats = True
	assert not volume.is_transparent


@pytest.mark.parametrize("profile, initial, expected_calls", [
	("compatibility", True, [("enable",)]),
	("compatibility", False, [("disable",)]),
	("core", False, []),
])
def test_point_sprite_state_is_compatibility_only_and_restored(
		monkeypatch, profile, initial, expected_calls):
	from PyQt5.QtGui import QOpenGLContext, QSurfaceFormat
	import dpVision.volumetric as volumetric_module

	profile_value = (QSurfaceFormat.CompatibilityProfile if profile == "compatibility"
		else QSurfaceFormat.CoreProfile)
	context = type("Context", (), {"format": lambda self: type(
		"Format", (), {"profile": lambda self: profile_value})()})()
	monkeypatch.setattr(QOpenGLContext, "currentContext", lambda: context)
	queries = []
	calls = []
	monkeypatch.setattr(volumetric_module, "glIsEnabled",
		lambda capability: queries.append(capability) or initial)
	monkeypatch.setattr(volumetric_module, "glEnable", lambda _capability: calls.append(("enable",)))
	monkeypatch.setattr(volumetric_module, "glDisable", lambda _capability: calls.append(("disable",)))

	supported, enabled = volumetric_module._surface_point_sprite_state()
	assert supported is (profile == "compatibility")
	assert enabled is (initial if supported else False)
	volumetric_module._restore_surface_point_sprite_state(supported, enabled)
	assert calls == expected_calls
	assert bool(queries) is supported


def test_surface_lighting_toggle_keeps_prepared_and_uploaded_data(monkeypatch):
	volume = _volume(np.ones((3, 5, 7), dtype=np.int16))
	records = volume._prepare_surface_splats()
	volume._surface_uploaded_generation = volume._surface_generation
	generation = volume._surface_generation
	uploaded_generation = volume._surface_uploaded_generation
	volume.surface_splat_lighting = True

	assert volume._prepare_surface_splats() is records
	assert volume._surface_generation == generation
	assert volume._surface_uploaded_generation == uploaded_generation


def test_surface_memory_budget_aggregates_multiple_volumes(monkeypatch):
	import weakref
	import dpVision.volumetric as volumetric_module

	monkeypatch.setattr(volumetric_module, "_SURFACE_SPLAT_CACHES", weakref.WeakSet())
	first = _volume(np.ones((3, 5, 7), dtype=np.int16))
	first_records = first._prepare_surface_splats()
	first._surface_gpu_bytes = first_records.nbytes
	second = _volume(np.ones((3, 5, 7), dtype=np.int16))
	output_bytes = first_records.nbytes
	monkeypatch.setattr(volumetric_module, "_SURFACE_SPLAT_MAX_TOTAL_BYTES",
		2 * output_bytes - 1)
	with pytest.raises(MemoryError):
		second._prepare_surface_splats()
	assert second.surface_splat_records is None


def test_runtime_classifier_and_rolling_indices_match_independent_reference():
	rng = np.random.default_rng(802)
	data = rng.integers(-20, 21, size=(5, 8, 9), dtype=np.int16)[:, :, ::-1]
	filters = ((1, -3, 5), (0, 0, 0), (1, 12, 12), (0, 0, 0),
		(0, 0, 0), (0, 0, 0), (1, -20, 20))
	qualification = RuntimeQualification((-10, 15), filters)
	runtime_mask = __import__("dpVision.volumetric_surface", fromlist=["classify"]).classify(
		data, qualification)
	reference_mask = classify(data, Qualification((-10, 15), filters))
	np.testing.assert_array_equal(runtime_mask, reference_mask)
	indices = np.zeros(data.shape, dtype=bool)
	for z, part in boundary_indices_by_slice(data, qualification, chunk_voxels=3):
		rows, columns = np.divmod(part, data.shape[2])
		indices[z, rows, columns] = True
	np.testing.assert_array_equal(indices, boundary_a(reference_mask))


def test_surface_failure_is_cached_and_does_not_fall_back_to_hq(monkeypatch):
	import dpVision.volumetric as volumetric_module
	volume = _volume(np.zeros((2, 3, 4), dtype=np.int16))
	volume.m_renderSurfaceSplats = True
	calls = []
	monkeypatch.setattr(volume, "_track_current_gl_context", lambda: None)
	monkeypatch.setattr(volumetric_module, "metrics_enabled", lambda: False)
	monkeypatch.setattr(volume, "_render_surface_splats", lambda: calls.append("surface") or False)
	monkeypatch.setattr(volume, "_render_splat", lambda: calls.append("fallback"))
	volume.renderSelf()
	assert calls == ["surface"]


def test_cached_surface_failure_skips_preparation_until_refresh(monkeypatch):
	import dpVision.volumetric as volumetric_module
	volume = _volume(np.zeros((2, 3, 4), dtype=np.int16))
	volume._surface_splat_key = lambda: ("stable",)
	volume.surface_splat_failures[(("stable",), None)] = (volumetric_module._SURFACE_RESOURCE_EPOCH, "budget")
	calls = []
	monkeypatch.setattr(volume, "_prepare_surface_splats", lambda: calls.append(1))
	assert not volume._render_surface_splats()
	assert calls == []
	volume.refresh_surface_splats()
	assert volume.surface_splat_failure is None
	assert volume.surface_splat_failures == {}


def test_preparation_failure_is_shared_across_view_contexts(monkeypatch):
	import dpVision.volumetric as volumetric_module
	from PyQt5.QtGui import QOpenGLContext
	volume = _volume(np.zeros((2, 3, 4), dtype=np.int16))
	volume._surface_splat_key = lambda: ("stable",)
	calls = []
	contexts = [type("Context", (), {"isValid": lambda self: True})(),
		type("Context", (), {"isValid": lambda self: True})()]
	current = [contexts[0]]
	monkeypatch.setattr(QOpenGLContext, "currentContext", lambda: current[0])
	monkeypatch.setattr(volume, "_native_context_id", lambda context: contexts.index(context) + 1)
	monkeypatch.setattr(volume, "_prepare_surface_splats",
		lambda: (calls.append(1), (_ for _ in ()).throw(MemoryError("budget")))[1])
	monkeypatch.setattr(volume, "_report_surface_splat_failure", lambda _reason: None)
	assert not volume._render_surface_splats()
	current[0] = contexts[1]
	assert not volume._render_surface_splats()
	assert calls == [1]


def test_invalidation_releases_obsolete_cpu_representation():
	volume = _volume(np.ones((3, 5, 7), dtype=np.int16))
	records = volume._prepare_surface_splats()
	old_records = weakref.ref(records)
	del records
	volume.refresh_surface_splats()
	gc.collect()
	assert old_records() is None
	assert not hasattr(volume, "_surface_uploaded_records")
