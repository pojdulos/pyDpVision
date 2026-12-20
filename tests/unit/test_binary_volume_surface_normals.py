import copy

import numpy as np

from dpVision import BinaryVolume
import dpVision.binaryVolumeRenderer as binary_volume_renderer
from dpVision.binaryVolumeSurface import (
	_oct_encode_snorm16, iter_boundary_indices, sampled_surface_normals,
)
from dpVision.binaryVolumeRenderer import (
	_MAX_VIEW_CONTEXTS, _normal_matrix_from_modelview, _prepare_shared_indices,
)


def _decode_oct(encoded):
	value = encoded.astype(np.float32) / 32767.0
	x, y = value.T.copy()
	z = 1.0 - np.abs(x) - np.abs(y)
	fold = z < 0
	sign_x = np.where(x[fold] < 0.0, -1.0, 1.0)
	sign_y = np.where(y[fold] < 0.0, -1.0, 1.0)
	x[fold], y[fold] = ((1 - np.abs(y[fold])) * sign_x,
		(1 - np.abs(x[fold])) * sign_y)
	result = np.column_stack((x, y, z))
	length = np.linalg.norm(result, axis=1)
	return result / np.maximum(length[:, None], 1e-12)


def test_octahedral_encoding_round_trips_cardinal_and_lower_hemisphere_vectors():
	vectors = np.array([
		[1, 0, 0], [-1, 0, 0], [0, 1, 0], [0, -1, 0], [0, 0, 1], [0, 0, -1],
		[0, 0.6, -0.8], [0, -0.6, -0.8], [0.6, 0, -0.8], [-0.6, 0, -0.8],
	], dtype=np.float32)
	decoded = _decode_oct(_oct_encode_snorm16(vectors))
	assert np.all(np.sum(decoded * vectors, axis=1) > 0.999)


def test_weighted_normals_on_axis_aligned_solid_faces_point_outward():
	mask = np.zeros((9, 9, 9), dtype=bool)
	mask[2:7, 2:7, 2:7] = True
	volume = BinaryVolume.from_array(mask)
	coords = np.array([[4, 4, 2], [4, 4, 6], [4, 2, 4],
		[4, 6, 4], [2, 4, 4], [6, 4, 4]], dtype=np.uint32)
	indices = coords[:, 2] * 81 + coords[:, 1] * 9 + coords[:, 0]
	expected = np.array([[0, 0, -1], [0, 0, 1], [0, -1, 0],
		[0, 1, 0], [-1, 0, 0], [1, 0, 0]], dtype=np.float32)
	decoded = _decode_oct(sampled_surface_normals(volume, indices, method="weighted"))
	assert np.all(np.sum(decoded * expected, axis=1) > 0.999)


def _sphere_volume(size=40):
	coords = np.indices((size, size, size), dtype=np.float32)
	center = (size - 1) / 2
	mask = np.sum((coords - center) ** 2, axis=0) <= (size * 0.3) ** 2
	return BinaryVolume.from_array(mask)


def test_six_and_weighted_normals_point_outward_on_sphere():
	volume = _sphere_volume()
	indices = np.concatenate(list(iter_boundary_indices(volume))).astype(np.uint32)
	x = indices % volume.shape_zyx[2]
	y = (indices // volume.shape_zyx[2]) % volume.shape_zyx[1]
	z = indices // (volume.shape_zyx[1] * volume.shape_zyx[2])
	positions = np.column_stack((x, y, z)).astype(np.float32)
	radial = positions - (np.array(volume.shape_zyx[::-1], dtype=np.float32) - 1) / 2
	radial /= np.linalg.norm(radial, axis=1, keepdims=True)
	six = _decode_oct(sampled_surface_normals(volume, indices, method="six"))
	weighted = _decode_oct(sampled_surface_normals(volume, indices, method="weighted"))
	six_agreement = np.mean(np.sum(six * radial, axis=1))
	weighted_agreement = np.mean(np.sum(weighted * radial, axis=1))
	assert six_agreement > 0.7
	assert weighted_agreement > six_agreement + 0.05
	assert weighted.shape == (indices.size, 3)


def test_weighted_normals_fall_back_for_thin_structure():
	mask = np.zeros((15, 15, 15), dtype=bool)
	mask[7, 3:12, 7] = True
	volume = BinaryVolume.from_array(mask)
	indices = np.concatenate(list(iter_boundary_indices(volume))).astype(np.uint32)
	normals = sampled_surface_normals(volume, indices, method="weighted")
	assert normals.shape == (indices.size, 2)
	assert np.isfinite(normals).all()
	assert normals.nbytes == indices.size * 4


def test_derived_normals_do_not_change_fingerprint_or_copy_payload():
	volume = _sphere_volume(24)
	before = volume.content_fingerprint()
	volume._surface_shared_normals = np.zeros((12, 2), dtype=np.int16)
	after = volume.content_fingerprint()
	assert before.digest == after.digest
	clone = copy.deepcopy(volume)
	assert clone._surface_shared_normals is None
	assert clone.content_fingerprint().digest == before.digest


def test_normal_matrix_uses_inverse_transpose_for_anisotropic_left_handed_grid():
	angle = 0.37
	basis = np.array([
		[np.cos(angle), -np.sin(angle), 0.0],
		[np.sin(angle), np.cos(angle), 0.0],
		[0.0, 0.0, -1.0],
	], dtype=np.float32)
	view = np.array([
		[0.8, -0.3, 0.5],
		[0.0, 0.9, 0.4],
		[-0.6, -0.4, 0.7],
	], dtype=np.float32)
	spacing = np.array([0.4, 1.2, 2.3], dtype=np.float32)
	modelview_memory_order = view.T
	actual = _normal_matrix_from_modelview(modelview_memory_order, basis, spacing)
	linear = view @ basis @ np.diag(spacing)
	expected = np.linalg.inv(linear).T
	assert np.allclose(actual, expected, rtol=1e-6, atol=1e-6)


def test_lit_indices_and_normals_share_each_view_budget():
	coords = np.indices((96, 96, 96), dtype=np.uint8)
	mask = (coords.sum(axis=0) & 1) == 0
	volume = BinaryVolume.from_array(mask)
	volume.set_surface_display(enabled=True, budget_mib=4)
	volume.surface_lighting_enabled = True
	state, indices = _prepare_shared_indices(volume)
	per_context_budget = volume.surface_budget_mib * 1024 * 1024 // _MAX_VIEW_CONTEXTS
	assert state["index_bytes"] == indices.nbytes
	assert state["normal_bytes"] == volume._surface_shared_normals.nbytes
	assert state["index_bytes"] + state["normal_bytes"] <= per_context_budget
	assert state["index_bytes"] == state["normal_bytes"]
	assert state["lighting_reduced_indices"]


def test_lighting_toggle_restores_unlit_sampling_when_budget_reduced():
	coords = np.indices((96, 96, 96), dtype=np.uint8)
	volume = BinaryVolume.from_array((coords.sum(axis=0) & 1) == 0)
	volume.set_surface_display(enabled=True, budget_mib=4)
	state, unlit = _prepare_shared_indices(volume)
	original_count = unlit.size
	volume.surface_lighting_enabled = True
	lit_state, lit = _prepare_shared_indices(volume)
	assert lit.size < original_count
	assert lit.nbytes + volume._surface_shared_normals.nbytes <= 4 * 1024 * 1024 // _MAX_VIEW_CONTEXTS
	assert lit_state["lighting_reduced_indices"]
	volume.surface_lighting_enabled = False
	unlit_state, restored = _prepare_shared_indices(volume)
	assert restored.size == original_count
	assert restored.nbytes == unlit.nbytes
	assert restored is not lit
	assert unlit_state["sampling_strategy"] == state["sampling_strategy"]
	assert not unlit_state["lighting_reduced_indices"]


def test_lighting_toggle_reuses_samples_when_they_fit_both_modes():
	volume = _sphere_volume(24)
	volume.set_surface_display(enabled=True, budget_mib=4)
	state, unlit = _prepare_shared_indices(volume)
	volume.surface_lighting_enabled = True
	lit_state, lit = _prepare_shared_indices(volume)
	assert lit is unlit
	assert lit_state["generation"] == state["generation"]
	volume.surface_lighting_enabled = False
	final_state, restored = _prepare_shared_indices(volume)
	assert restored is unlit
	assert final_state["generation"] == state["generation"]


def test_lit_sampling_strategy_uses_index_budget_after_normal_storage(monkeypatch):
	volume = _sphere_volume(24)
	volume.set_surface_display(enabled=True, budget_mib=4)
	volume.surface_lighting_enabled = True
	per_context_budget = 4 * 1024 * 1024 // _MAX_VIEW_CONTEXTS
	index_capacity = per_context_budget // 2 // np.dtype(np.uint32).itemsize
	total = index_capacity * 9
	monkeypatch.setattr(binary_volume_renderer, "bounded_render_indices",
		lambda *_args, **_kwargs: (np.arange(100, dtype=np.uint32), total, 9))
	state, _ = _prepare_shared_indices(volume)
	assert state["sampling_strategy"] == "ordinal-high-reduction"
