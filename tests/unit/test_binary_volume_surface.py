import numpy as np
import pytest
from scipy import ndimage
from PyQt5.QtWidgets import QApplication

from dpVision.binaryVolume import BinaryVolume
from dpVision.binaryVolumeSurface import (
	bounded_render_indices,
	count_boundary_voxels,
	iter_boundary_indices,
)


def _rolling_slice_reference(mask):
	"""Independent bool-slice implementation retaining only three planes."""
	indices = []
	depth, height, width = mask.shape
	for z in range(depth):
		current = mask[z]
		previous = mask[z - 1] if z else np.zeros_like(current)
		following = mask[z + 1] if z + 1 < depth else np.zeros_like(current)
		interior = np.zeros_like(current)
		interior[1:-1, 1:-1] = (
			current[1:-1, :-2] & current[1:-1, 2:]
			& current[:-2, 1:-1] & current[2:, 1:-1]
			& previous[1:-1, 1:-1] & following[1:-1, 1:-1]
		)
		indices.extend((np.flatnonzero(current & ~interior) + z * height * width).tolist())
	return np.asarray(indices, dtype=np.uint64)


def _coverage_in_grid(indices, shape, grid):
	z_size, y_size, x_size = shape
	gz, gy, gx = grid
	values = indices.astype(np.uint64)
	z = values // (y_size * x_size)
	y = (values // x_size) % y_size
	x = values % x_size
	cells = ((z * gz // z_size) * gy + y * gy // y_size) * gx + x * gx // x_size
	return np.unique(cells).size


@pytest.mark.parametrize("width", [1, 7, 8, 9, 15, 16, 17, 511, 512, 513])
def test_packed_boundary_matches_independent_dense_reference(width):
	rng = np.random.default_rng(width)
	mask = rng.random((3, 4, width)) < 0.23
	volume = BinaryVolume.from_array(mask)
	interior = ndimage.binary_erosion(mask, structure=ndimage.generate_binary_structure(3, 1),
		border_value=0)
	expected = np.flatnonzero(mask & ~interior)
	for chunk_size in (1, 7, 8, 31, 65536):
		chunks = list(iter_boundary_indices(volume, chunk_voxels=chunk_size))
		actual = np.concatenate(chunks) if chunks else np.empty(0, dtype=np.uint64)
		assert np.array_equal(actual, expected)
		assert np.array_equal(actual, _rolling_slice_reference(mask))
		assert all(len(chunk) <= chunk_size for chunk in chunks)
	assert count_boundary_voxels(volume, 17) == len(expected)


def test_randomized_vectorized_slabs_match_scipy_differential_batch():
	rng = np.random.default_rng(1840)
	structure = ndimage.generate_binary_structure(3, 1)
	for _ in range(720):
		shape = tuple(int(value) for value in rng.integers(1, 10, size=3))
		mask = rng.random(shape) < float(rng.uniform(0.01, 0.99))
		volume = BinaryVolume.from_array(mask)
		actual_parts = list(iter_boundary_indices(volume, chunk_voxels=31))
		actual = np.concatenate(actual_parts) if actual_parts else np.empty(0, dtype=np.uint64)
		expected = np.flatnonzero(mask & ~ndimage.binary_erosion(mask, structure=structure, border_value=0))
		assert np.array_equal(actual, expected)
		assert count_boundary_voxels(volume, chunk_voxels=31) == expected.size


def test_count_uses_packed_popcount_without_constructing_voxel_indices(monkeypatch):
	import dpVision.binaryVolumeSurface as surface
	volume = BinaryVolume.from_array(np.ones((8, 9, 17), dtype=bool))
	monkeypatch.setattr(surface, "iter_boundary_indices",
		lambda *_args, **_kwargs: (_ for _ in ()).throw(AssertionError("count created indices")))
	assert surface.count_boundary_voxels(volume) == len(_rolling_slice_reference(volume.to_numpy()))


def test_extremely_wide_row_uses_ordered_bounded_x_tiles():
	width = 8_193
	volume = BinaryVolume((1, 1, width), fill=True)
	chunks = list(iter_boundary_indices(volume, chunk_voxels=31, scratch_bytes=1024))
	actual = np.concatenate(chunks)
	assert np.array_equal(actual, np.arange(width, dtype=np.uint64))
	assert all(part.size <= 31 for part in chunks)
	assert count_boundary_voxels(volume, scratch_bytes=1024) == width


@pytest.mark.parametrize("mask", [
	np.zeros((2, 3, 9), dtype=bool),
	np.ones((2, 3, 9), dtype=bool),
	(np.indices((5, 6, 9)).sum(axis=0) % 2 == 0),
])
def test_empty_full_and_checkerboard_masks(mask):
	volume = BinaryVolume.from_array(mask)
	actual = np.concatenate(list(iter_boundary_indices(volume, 7))) if mask.any() else np.empty(0, dtype=np.uint64)
	expected = np.flatnonzero(mask & ~ndimage.binary_erosion(mask,
		structure=ndimage.generate_binary_structure(3, 1), border_value=0))
	assert np.array_equal(actual, expected)
	assert np.array_equal(actual, _rolling_slice_reference(mask))


@pytest.mark.parametrize("shape", [(0, 3, 9), (3, 0, 9), (3, 3, 0)])
def test_zero_shapes_are_empty(shape):
	volume = BinaryVolume(shape)
	assert list(iter_boundary_indices(volume)) == []
	assert count_boundary_voxels(volume) == 0


def test_render_indices_obey_gpu_budget_and_are_deterministic():
	mask = np.ones((8, 9, 17), dtype=bool)
	volume = BinaryVolume.from_array(mask)
	indices_a, total, stride = bounded_render_indices(volume, 128, 19)
	indices_b, total_b, stride_b = bounded_render_indices(volume, 128, 23)
	assert indices_a.dtype == np.uint32
	assert indices_a.nbytes <= 128
	assert total == total_b == count_boundary_voxels(volume)
	assert stride == stride_b and stride > 1
	assert np.array_equal(indices_a, indices_b)
	assert np.all(indices_a < volume.voxel_count)


def test_render_indices_full_fidelity_and_zero_budget():
	volume = BinaryVolume.from_array(np.eye(3, dtype=bool)[None, ...])
	indices, total, stride = bounded_render_indices(volume, 4096)
	assert total == len(indices) and stride == 1
	assert np.array_equal(indices, np.flatnonzero(volume.to_numpy()))
	indices, total, stride = bounded_render_indices(volume, 0)
	assert not len(indices) and total > 0 and stride == 0


def test_render_indices_enforce_uint32_grid_limit():
	class OversizedGrid:
		voxel_count = np.iinfo(np.uint32).max + 1
		shape_zyx = (0, 0, 0)
	assert np.prod(OversizedGrid.shape_zyx) == 0
	with pytest.raises(OverflowError, match="uint32"):
		bounded_render_indices(OversizedGrid(), 1024)


def test_render_preparation_is_shared_and_invalidates_only_for_data_or_budget():
	from dpVision.binaryVolumeRenderer import _prepare_shared_indices, surface_quality_state
	volume = BinaryVolume.from_array(np.ones((12, 13, 17), dtype=bool))
	state_a, indices_a = _prepare_shared_indices(volume)
	state_b, indices_b = _prepare_shared_indices(volume)
	assert state_a is state_b and indices_a is indices_b
	assert state_a["prepare_count"] == 1
	assert surface_quality_state(volume)["uploaded_context_count"] == 0
	volume.set_geometry(origin_xyz=(1, 2, 3))
	assert _prepare_shared_indices(volume)[0] is state_a
	volume.set_surface_display(color=(0.2, 0.3, 0.4), scale=1.5)
	assert _prepare_shared_indices(volume)[0] is state_a
	volume.set_voxel(0, 0, 0, False)
	state_c, indices_c = _prepare_shared_indices(volume)
	assert state_c["prepare_count"] == 2 and state_c is not state_a
	assert indices_c is volume._surface_shared_indices
	volume.set_surface_display(budget_mib=8)
	state_d, _ = _prepare_shared_indices(volume)
	assert state_d["prepare_count"] == 3 and state_d["budget_mib"] == 8


def test_spatial_sampling_improves_plane_coverage_and_disconnected_visibility():
	mask = np.zeros((64, 64, 64), dtype=bool)
	mask[32, :, :] = True
	volume = BinaryVolume.from_array(mask)
	ordinal, _, _ = bounded_render_indices(volume, 256, strategy="ordinal")
	spatial, total, effective_stride = bounded_render_indices(volume, 256, strategy="spatial")
	assert spatial.size <= 64 and total == count_boundary_voxels(volume)
	assert effective_stride > 1
	grid = (4, 4, 4)
	assert _coverage_in_grid(ordinal, mask.shape, grid) == 4
	assert _coverage_in_grid(spatial, mask.shape, grid) == 16

	components = np.zeros((64, 64, 64), dtype=bool)
	for z, y, x in ((2, 2, 2), (2, 2, 28), (2, 28, 2), (28, 2, 2),
			(28, 28, 28), (4, 52, 28), (52, 4, 28)):
		components[z:z+2, y:y+2, x:x+2] = True
	components[38:54, 38:54, 38:54] = True
	components[58, 4:60, 58] = True
	component_volume = BinaryVolume.from_array(components)
	ordinal, _, _ = bounded_render_indices(component_volume, 256, strategy="ordinal")
	spatial, _, _ = bounded_render_indices(component_volume, 256, strategy="spatial")
	labels, count = ndimage.label(components, structure=ndimage.generate_binary_structure(3, 1))
	def visible(indices):
		ids = labels.reshape(-1)[indices]
		return np.unique(ids[ids != 0]).size
	assert count == 9
	assert visible(ordinal) == 6
	assert visible(spatial) == 9
	fragmented = BinaryVolume.from_array(np.broadcast_to(
		(np.arange(64) % 2 == 0)[None, None, :], (64, 64, 64)).copy())
	auto, _, _ = bounded_render_indices(fragmented, 256, strategy="auto")
	ordinal, _, _ = bounded_render_indices(fragmented, 256, strategy="ordinal")
	assert np.array_equal(auto, ordinal)


def test_surface_settings_validation_is_atomic():
	volume = BinaryVolume((2, 3, 9))
	before = (volume.surface_display_enabled, volume.surface_color,
		volume.surface_lighting_enabled, volume.surface_scale, volume.surface_budget_mib, volume.modified)
	with pytest.raises(ValueError, match="color"):
		volume.set_surface_display(enabled=True, color=(0.2, 0.3, float("nan")))
	assert (volume.surface_display_enabled, volume.surface_color,
		volume.surface_lighting_enabled, volume.surface_scale, volume.surface_budget_mib, volume.modified) == before
	with pytest.raises(ValueError, match="lighting"):
		volume.set_surface_display(lighting=1)
	assert (volume.surface_display_enabled, volume.surface_color,
		volume.surface_lighting_enabled, volume.surface_scale, volume.surface_budget_mib, volume.modified) == before


def test_budget_reduction_reports_hidden_context_until_safe_release(monkeypatch):
	import dpVision.binaryVolumeRenderer as renderer
	volume = BinaryVolume.from_array(np.ones((8, 8, 17), dtype=bool))
	class FakeContext:
		pass
	context = FakeContext()
	key = 101
	volume._surface_shared_indices = np.zeros(300_000, dtype=np.uint32)
	volume._surface_preparation_state = {
		"generation": 1, "data_revision": volume.data_revision, "budget_mib": 256,
		"total": 300_000, "stride": 1, "index_count": 300_000,
		"index_bytes": volume._surface_shared_indices.nbytes, "prepare_seconds": 1.0,
		"prepare_count": 1, "uploaded_contexts": {key}, "skipped_contexts": {},
		"pending_budget_releases": set(),
	}
	volume._surface_render_cache = {key: {
		"context_ref": lambda: context, "upload_bytes": 2 * 1024 * 1024,
		"budget_pending": False,
	}}
	monkeypatch.setattr(renderer, "_delete_gl_entry", lambda *_args: False)
	volume.set_surface_display(budget_mib=4)
	state = renderer.surface_quality_state(volume)
	assert volume._surface_shared_indices is None
	assert volume._surface_render_cache[key]["budget_pending"]
	assert state["budget_stale"] and state["pending_budget_releases"] == {key}
	from dpVision.gui.propBinaryVolume import PropBinaryVolume
	assert "preparation pending" in PropBinaryVolume._quality_text(volume)
	volume.set_surface_display(budget_mib=256)
	assert not volume._surface_render_cache[key]["budget_pending"]
	assert key not in volume._surface_preparation_state["pending_budget_releases"]
	assert renderer.surface_quality_state(volume) is None
	assert renderer._prepare_shared_indices(volume)[0]["prepare_count"] == 2


def test_gl_resource_deletion_requires_and_restores_the_owning_context(monkeypatch):
	import dpVision.binaryVolumeRenderer as renderer
	class FakeContext:
		def __init__(self, can_make=True):
			self.can_make = can_make
			self.current = False
		def isValid(self):
			return True
		def surface(self):
			return object()
		def makeCurrent(self, _surface):
			if self.can_make:
				self.current = True
				current[0] = self
			return self.can_make
		def doneCurrent(self):
			self.current = False
			current[0] = None
	previous, target = FakeContext(), FakeContext(can_make=False)
	current = [previous]
	monkeypatch.setattr(renderer.QOpenGLContext, "currentContext", staticmethod(lambda: current[0]))
	deleted = []
	monkeypatch.setattr(renderer, "glDeleteBuffers", lambda *_args: deleted.append("buffer"))
	monkeypatch.setattr(renderer, "glDeleteVertexArrays", lambda *_args: deleted.append("vao"))
	monkeypatch.setattr(renderer, "glDeleteProgram", lambda *_args: deleted.append("program"))
	entry = {"buffer": 1, "vao": 2, "program": 3}
	assert not renderer._delete_gl_entry(target, entry)
	assert not deleted and current[0] is previous
	target.can_make = True
	assert renderer._delete_gl_entry(target, entry)
	assert deleted == ["buffer", "vao", "program"]
	assert current[0] is previous


def test_properties_and_slice_preview_use_bounded_accessors(monkeypatch):
	from dpVision.gui.dialogBinaryVolumePreview import DialogBinaryVolumePreview
	from dpVision.gui.propBinaryVolume import PropBinaryVolume
	app = QApplication.instance() or QApplication([])
	mask = np.zeros((3, 4, 5), dtype=bool)
	mask[1, 2, 3] = True
	volume = BinaryVolume.from_array(mask, spacing_xyz=(0.5, 1.0, 2.0))
	monkeypatch.setattr(volume, "to_numpy", lambda: (_ for _ in ()).throw(AssertionError("full unpack")))
	panel = PropBinaryVolume(volume)
	panel.updateProperties()
	assert panel.surface_budget.value() == 256
	assert not panel.surface_lighting.isChecked()
	volume.set_surface_display(lighting=True)
	panel.updateProperties()
	assert panel.surface_lighting.isChecked()
	state = {"generation": 3, "data_revision": volume.data_revision, "budget_mib": 256}
	volume._surface_preparation_state = state
	volume._surface_shared_indices = np.array([0, 1], dtype=np.uint32)
	volume.set_surface_display(lighting=False)
	assert volume._surface_preparation_state is state
	assert np.array_equal(volume._surface_shared_indices, [0, 1])
	assert panel._values["voxel_volume"].text() == "1"
	dialog = DialogBinaryVolumePreview(volume)
	dialog.sliders["XY"].setValue(1)
	dialog.sliders["XZ"].setValue(2)
	dialog.sliders["YZ"].setValue(3)
	assert "Z index 1" in dialog.views["XY"][1].text()
	assert "Y index 2" in dialog.views["XZ"][1].text()
	assert "X index 3" in dialog.views["YZ"][1].text()
	assert not dialog.views["XY"][0].pixmap().isNull()
	xy_pixmap = dialog.views["XY"][0].pixmap()
	assert abs(xy_pixmap.width() / xy_pixmap.height() - (5 * 0.5) / (4 * 1.0)) < 0.02
	volume.set_voxel(0, 0, 0, True)
	dialog._refresh_if_modified()
	assert dialog._data_revision == volume.data_revision
	dialog.close()
	panel.deleteLater()
	app.processEvents()
