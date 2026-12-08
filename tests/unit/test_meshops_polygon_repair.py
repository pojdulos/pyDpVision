import numpy as np
import pytest

from dpVision.mesh import Mesh
from dpVision.meshops import orient_polygons_consistently, remove_duplicate_polygons


def _mesh(polygons, vertices=None):
	if vertices is None:
		vertices = [[0, 0, 0], [1, 0, 0], [1, 1, 0], [0, 1, 0], [4, 4, 4]]
	return Mesh.createFromPolygons(np.asarray(vertices, dtype=np.float32), polygons)


def _rows(mesh):
	return tuple(tuple(int(v) for v in row) for row in mesh.getPolygons())


def test_duplicate_removal_retains_lowest_same_winding_and_unused_vertices():
	mesh = _mesh([[0, 1, 2], [1, 2, 0], [0, 2, 1]])
	result = remove_duplicate_polygons(mesh)
	assert _rows(result.mesh) == ((0, 1, 2), (0, 2, 1))
	assert result.report.removed_polygon_ids == (1,)
	assert result.report.duplicate_to_representative == ((1, 0),)
	assert result.polygon_new_to_old == (0, 2)
	assert result.vertex_new_to_old == tuple(range(5))
	assert result.report.remaining_opposite_winding_groups
	assert _rows(mesh) == ((0, 1, 2), (1, 2, 0), (0, 2, 1))
	assert _rows(remove_duplicate_polygons(result.mesh).mesh) == _rows(result.mesh)


def test_duplicate_removal_can_collapse_opposite_winding_classes():
	mesh = _mesh([[0, 1, 2], [2, 1, 0]])
	result = remove_duplicate_polygons(mesh, opposite_winding="collapse")
	assert _rows(result.mesh) == ((0, 1, 2),)
	assert result.report.removed_polygon_ids == (1,)
	assert not result.report.remaining_opposite_winding_groups


def test_duplicate_quads_use_cycles_not_arbitrary_permutations_and_keep_mode():
	mesh = _mesh([[0, 1, 2, 3], [2, 3, 0, 1], [0, 2, 1, 3]])
	result = remove_duplicate_polygons(mesh)
	assert _rows(result.mesh) == ((0, 1, 2, 3), (0, 2, 1, 3))
	assert result.mesh.hasPolygonTopology()
	assert result.report.input_triangle_count == 6
	assert result.report.output_triangle_count == 4


def test_duplicate_attribute_conflicts_reject_or_keep_lowest_representative():
	mesh = _mesh([[0, 1, 2], [1, 2, 0]])
	mesh.m_fcolors = np.asarray([[1, 0, 0, 1], [0, 1, 0, 1]], dtype=np.float32)
	with pytest.raises(ValueError, match="conflicting"):
		remove_duplicate_polygons(mesh)
	result = remove_duplicate_polygons(mesh, attribute_conflicts="representative")
	assert np.array_equal(result.mesh.m_fcolors, mesh.m_fcolors[[0]])
	assert result.report.attribute_conflicts == (((1, 0), "m_fcolors"),)
	assert result.report.retained_representative_ids == (0,)
	assert result.report.removed_polygon_ids == (1,)


def test_orientation_uses_minimum_reversals_preserves_quad_diagonal_and_normals():
	mesh = _mesh([[0, 1, 2, 3], [1, 2, 4]])
	mesh.m_fnormals = np.asarray([[0, 0, 1], [0, 0, 1], [0, 0, -1]], dtype=np.float32)
	mesh.m_fcolors = np.arange(12, dtype=np.uint8).reshape((3, 4))
	coordinates = mesh.m_vertices.copy()
	result = orient_polygons_consistently(mesh)
	assert result.report.reversed_polygon_ids == (1,)
	assert _rows(result.mesh) == ((0, 1, 2, 3), (1, 4, 2))
	assert set(map(tuple, np.sort(result.mesh.m_faces[:2], axis=1))) == set(
		map(tuple, np.sort(mesh.m_faces[:2], axis=1)))
	assert np.array_equal(result.mesh.m_vertices, coordinates)
	assert result.report.inconsistent_edges_after == ()
	assert result.report.inconsistent_edges_before == ((1, 2),)
	assert result.report.eligible_inconsistent_edges_after == ()
	assert np.array_equal(result.mesh.m_fcolors, mesh.m_fcolors[[0, 1, 2]])
	assert np.array_equal(result.mesh.m_fnormals[-1], -mesh.m_fnormals[-1])
	assert _rows(orient_polygons_consistently(result.mesh).mesh) == _rows(result.mesh)


def test_orientation_barriers_are_reported_and_texture_is_rejected():
	mesh = _mesh([[0, 1, 2], [1, 0, 3], [0, 1, 4]])
	result = orient_polygons_consistently(mesh)
	assert result.report.orientation_barrier_edges == ((0, 1),)
	assert result.report.remaining_barrier_edges == ((0, 1),)
	assert len(result.report.orientation_groups) == 3
	assert result.report.orientation_group_barriers == (((0, 1),), ((0, 1),), ((0, 1),))
	assert result.report.inconsistent_edges_after == ()
	assert result.report.eligible_inconsistent_edges_after == ()
	mesh.m_tcoords = np.zeros((3, 2), dtype=np.float32)
	mesh.m_tindices = np.asarray([[0, 1, 2]], dtype=np.uint32)
	with pytest.raises(ValueError, match="texture"):
		orient_polygons_consistently(mesh)


def test_orientation_treats_diagnostic_malformed_edges_as_barriers(monkeypatch):
	from dataclasses import replace
	import dpVision.meshops.operations as operations

	mesh = _mesh([[0, 1, 2], [0, 1, 3]])
	original = operations.analyze_topology
	def with_malformed_edge(value):
		return replace(original(value), malformed_polygon_edges=(((0, 1), 0),))
	monkeypatch.setattr(operations, "analyze_topology", with_malformed_edge)
	result = orient_polygons_consistently(mesh)
	assert result.report.orientation_barrier_edges == ((0, 1),)
	assert len(result.report.orientation_groups) == 2
	assert result.report.inconsistent_edges_after == ((0, 1),)
	assert result.report.eligible_inconsistent_edges_after == ()


def test_already_oriented_closed_tetrahedron_is_unchanged():
	mesh = Mesh.createFromPolygons(
		[[0, 0, 0], [1, 0, 0], [0, 1, 0], [0, 0, 1]],
		[[0, 2, 1], [0, 1, 3], [1, 2, 3], [2, 0, 3]])
	before = _rows(mesh)
	result = orient_polygons_consistently(mesh)
	assert _rows(result.mesh) == before
	assert result.report.reversed_polygon_ids == ()
	assert result.report.orientation_barrier_edges == ()


def test_orientation_rejects_contradiction_without_mutating_source():
	mesh = _mesh([[0, 1, 2], [0, 1, 3], [0, 2, 4], [0, 3, 5], [0, 4, 5],
		[1, 2, 5], [1, 3, 4], [1, 4, 5], [2, 3, 4], [2, 3, 5]],
		vertices=[[i, i % 2, i % 3] for i in range(6)])
	before = _rows(mesh)
	with pytest.raises(ValueError, match="contradictory"):
		orient_polygons_consistently(mesh)
	assert _rows(mesh) == before


def test_planar_convex_quad_alternate_diagonal_is_surface_equivalent():
	mesh = _mesh([[0, 1, 2, 3], [1, 2, 3, 0]])
	result = remove_duplicate_polygons(mesh)
	assert result.mesh.polygonCount() == 1
	assert result.report.removed_polygon_ids == (1,)
	assert result.report.retained_ambiguous_duplicates == ()


def test_alternate_quad_diagonal_with_populated_uv_requires_attribute_choice():
	mesh = _mesh([[0, 1, 2, 3], [1, 2, 3, 0]])
	mesh.m_tcoords = np.asarray([[0, 0], [1, 0], [0.15, 0.3], [0, 1]], dtype=np.float32)
	mesh.m_tindices = np.asarray([[0, 1, 2], [0, 2, 3],
		[1, 2, 3], [1, 3, 0]], dtype=np.uint32)
	with pytest.raises(ValueError, match="alternate_diagonal_interpolation"):
		remove_duplicate_polygons(mesh)
	selected = remove_duplicate_polygons(mesh, attribute_conflicts="representative")
	assert selected.report.duplicate_to_representative == ((1, 0),)
	assert selected.report.attribute_conflicts == (
		((1, 0), "m_tindices:alternate_diagonal_interpolation"),)


def test_nonplanar_alternate_diagonal_is_retained_unless_explicitly_selected():
	vertices = [[0, 0, 0], [1, 0, 0], [1, 1, 0], [0, 1, 1], [4, 4, 4]]
	mesh = _mesh([[0, 1, 2, 3], [1, 2, 3, 0]], vertices)
	preserved = remove_duplicate_polygons(mesh)
	assert preserved.mesh.polygonCount() == 2
	assert preserved.report.removed_polygon_ids == ()
	assert preserved.report.retained_ambiguous_duplicates == (
		((0, 1, 2, 3), 1, 0, "alternate_quad_diagonal"),)
	selected = remove_duplicate_polygons(mesh, triangulation_conflicts="representative")
	assert selected.mesh.polygonCount() == 1
	assert selected.report.duplicate_to_representative == ((1, 0),)
	assert selected.report.geometry_changing_removals == (
		(1, 0, "alternate_quad_diagonal"),)


def test_nonplanar_cyclic_quad_group_keeps_each_diagonal_representative_idempotently():
	vertices = [[0, 0, 0], [1, 0, 0], [1, 1, 0], [0, 1, 1]]
	mesh = _mesh([[0, 1, 2, 3], [1, 2, 3, 0], [3, 0, 1, 2]], vertices)
	result = remove_duplicate_polygons(mesh)
	assert _rows(result.mesh) == ((0, 1, 2, 3), (1, 2, 3, 0))
	assert result.report.retained_representative_ids == (0, 1)
	assert result.report.removed_polygon_ids == (2,)
	assert result.report.duplicate_to_representative == ((2, 1),)
	assert result.report.retained_ambiguous_duplicates == (
		((0, 1, 2, 3), 1, 0, "alternate_quad_diagonal"),)
	second = remove_duplicate_polygons(result.mesh)
	assert _rows(second.mesh) == _rows(result.mesh)
	assert second.report.removed_polygon_ids == ()


def test_opposite_winding_collapse_keeps_representatives_per_nonplanar_diagonal():
	vertices = [[0, 0, 0], [1, 0, 0], [1, 1, 0], [0, 1, 1]]
	mesh = _mesh([[0, 1, 2, 3], [1, 2, 3, 0], [3, 0, 1, 2],
		[0, 3, 2, 1]], vertices)
	result = remove_duplicate_polygons(mesh, opposite_winding="collapse")
	assert _rows(result.mesh) == ((0, 1, 2, 3), (1, 2, 3, 0))
	assert result.report.retained_representative_ids == (0, 1)
	assert result.report.duplicate_to_representative == ((2, 1), (3, 0))


def test_ambiguous_planar_concave_quad_alternate_diagonal_is_retained():
	vertices = [[0, 0, 0], [2, 0, 0], [0.7, 0.5, 0], [0, 2, 0]]
	mesh = _mesh([[0, 1, 2, 3], [1, 2, 3, 0]], vertices)
	result = remove_duplicate_polygons(mesh)
	assert result.mesh.polygonCount() == 2
	assert result.report.retained_ambiguous_duplicates


def test_quad_shift_by_two_has_same_diagonal_and_is_removed():
	mesh = _mesh([[0, 1, 2, 3], [2, 3, 0, 1]])
	result = remove_duplicate_polygons(mesh)
	assert result.mesh.polygonCount() == 1
	assert result.report.removed_polygon_ids == (1,)


def test_duplicate_quad_attributes_match_corresponding_triangles_after_shift():
	mesh = _mesh([[0, 1, 2, 3], [2, 3, 0, 1]])
	mesh.m_fcolors = np.asarray([[1, 0, 0, 1], [0, 1, 0, 1],
		[0, 1, 0, 1], [1, 0, 0, 1]], dtype=np.uint8)
	mesh.m_fnormals = np.asarray([[0, 0, 1], [0, 0, 1],
		[0, 0, 1], [0, 0, 1]], dtype=np.float32)
	result = remove_duplicate_polygons(mesh)
	assert result.mesh.polygonCount() == 1
	assert np.array_equal(result.mesh.m_fcolors, mesh.m_fcolors[:2])


def test_opposite_winding_retains_distinct_face_attributes_by_default():
	mesh = _mesh([[0, 1, 2], [0, 2, 1]])
	mesh.m_fcolors = np.asarray([[1, 0, 0, 1], [0, 1, 0, 1]], dtype=np.uint8)
	mesh.m_fnormals = np.asarray([[0, 0, 1], [0, 0, -1]], dtype=np.float32)
	result = remove_duplicate_polygons(mesh)
	assert result.mesh.polygonCount() == 2
	assert result.report.attribute_conflicts == ()
	assert result.report.remaining_opposite_winding_groups == (
		((0, 1, 2), (0,), (1,)),)


def test_duplicate_removal_supports_legacy_and_mixed_meshes():
	legacy = Mesh.create([[0, 0, 0], [1, 0, 0], [0, 1, 0]], [[0, 1, 2], [1, 2, 0]])
	legacy_result = remove_duplicate_polygons(legacy)
	assert not legacy_result.mesh.hasPolygonTopology()
	assert legacy_result.mesh.triangleCount() == 1
	mixed = _mesh([[0, 1, 2], [1, 2, 0], [0, 1, 2, 3], [2, 3, 0, 1]])
	mixed_result = remove_duplicate_polygons(mixed)
	assert _rows(mixed_result.mesh) == ((0, 1, 2), (0, 1, 2, 3))
	assert mixed_result.mesh.hasPolygonTopology()


def test_geometrically_coincident_polygons_with_distinct_ids_are_not_duplicates():
	vertices = [[0, 0, 0], [1, 0, 0], [0, 1, 0],
		[0, 0, 0], [1, 0, 0], [0, 1, 0]]
	mesh = _mesh([[0, 1, 2], [3, 4, 5]], vertices)
	result = remove_duplicate_polygons(mesh)
	assert result.mesh.polygonCount() == 2
	assert result.report.duplicate_groups == ()


def test_texture_associations_are_compared_and_conflicts_are_explicit():
	mesh = _mesh([[0, 1, 2], [1, 2, 0]])
	mesh.m_tcoords = np.asarray([[0, 0], [1, 0], [0, 1]], dtype=np.float32)
	mesh.m_tindices = np.asarray([[0, 1, 2], [1, 2, 0]], dtype=np.uint32)
	assert remove_duplicate_polygons(mesh).mesh.polygonCount() == 1
	mesh.m_tindices[1] = [0, 2, 1]
	with pytest.raises(ValueError, match="m_tindices"):
		remove_duplicate_polygons(mesh)
	result = remove_duplicate_polygons(mesh, attribute_conflicts="representative")
	assert result.report.attribute_conflicts == (((1, 0), "m_tindices"),)


def test_duplicate_report_measures_actual_topology_changes():
	mesh = _mesh([[0, 1, 2], [0, 1, 2], [0, 2, 3]])
	result = remove_duplicate_polygons(mesh)
	assert result.report.edge_incidence_changes
	assert result.report.component_count_before == 1
	assert result.report.component_count_after == 1
	assert result.report.boundary_edges_before != result.report.boundary_edges_after
	assert len(result.report.boundary_edges_before) == 2
	assert len(result.report.boundary_edges_after) == 4
	assert result.report.nonmanifold_edges_before != result.report.nonmanifold_edges_after
	assert result.report.edge_incidence_changes == (((0, 1), 2, 1),
		((0, 2), 3, 2), ((1, 2), 2, 1))


def test_both_operations_preserve_source_arrays_attributes_and_runtime_state():
	mesh = _mesh([[0, 1, 2], [1, 2, 0], [1, 2, 4]])
	mesh.m_vcolors = np.arange(20, dtype=np.uint8).reshape((5, 4))
	mesh.m_vnormals = np.tile([0, 0, 1], (5, 1)).astype(np.float32)
	mesh.m_fcolors = np.asarray([[1, 2, 3, 4], [1, 2, 3, 4], [5, 6, 7, 8]], dtype=np.uint8)
	mesh.m_fnormals = np.tile([0, 0, 1], (3, 1)).astype(np.float32)
	mesh.vBuf = object()
	mesh._gpu_uploaded = True
	arrays = {name: np.array(getattr(mesh, name), copy=True) for name in
		("m_vertices", "m_faces", "m_vcolors", "m_vnormals", "m_fcolors", "m_fnormals")}
	polygons = _rows(mesh)
	buffer = mesh.vBuf
	remove_duplicate_polygons(mesh)
	orient_polygons_consistently(mesh)
	assert _rows(mesh) == polygons
	assert mesh.vBuf is buffer and mesh._gpu_uploaded is True
	for name, value in arrays.items():
		assert np.array_equal(getattr(mesh, name), value)


def test_duplicate_attribute_comparison_uses_a_single_triangle_grouping(monkeypatch):
	import dpVision.meshops.operations as operations

	mesh = _mesh([[0, 1, 2], [1, 2, 0], [0, 1, 2]])
	original = operations._triangle_groups
	calls = []
	def counted(value, polygon_count):
		calls.append(1)
		return original(value, polygon_count)
	monkeypatch.setattr(operations, "_triangle_groups", counted)
	remove_duplicate_polygons(mesh)
	assert calls == [1]


def test_textured_duplicate_heavy_path_does_not_reextract_all_polygons(monkeypatch):
	mesh = _mesh([[0, 1, 2]] * 256)
	mesh.m_tcoords = np.asarray([[0, 0], [1, 0], [0, 1]], dtype=np.float32)
	mesh.m_tindices = np.tile(np.asarray([[0, 1, 2]], dtype=np.uint32), (256, 1))
	original = Mesh.getPolygons
	calls = []
	def counted(value):
		calls.append(1)
		return original(value)
	monkeypatch.setattr(Mesh, "getPolygons", counted)
	result = remove_duplicate_polygons(mesh)
	assert result.mesh.polygonCount() == 1
	assert len(calls) <= 2


def test_duplicate_topology_summary_matches_analyzer_for_repeated_edge_traversals():
	from dpVision.meshops import analyze_topology
	from dpVision.meshops.operations import _polygon_topology_summary
	for polygons in (((0, 1, 2), (2, 1, 3)), ((0, 1, 2, 3), (1, 2, 3, 0))):
		mesh = _mesh(polygons, [[i, i % 2, 0] for i in range(4)])
		if len(polygons[0]) == 4:
			mesh.getPolygons = lambda: ([0, 1, 0, 1], [1, 2, 3])
		topology = analyze_topology(mesh)
		incidence, components, boundary, nonmanifold = _polygon_topology_summary(
			mesh.getPolygons())
		assert tuple(sorted((edge, tuple(sorted(ids))) for edge, ids in incidence.items())) == tuple(
			zip(topology.edges, topology.edge_to_polygons))
		assert components == len(topology.components)
		assert boundary == topology.boundary_edges
		assert nonmanifold == topology.non_manifold_edges


def test_orientation_reverses_nonplanar_quad_and_maps_each_subtriangle_attribute():
	vertices = [[0, 0, 0], [1, 0, 0], [1, 1, 0], [0, 1, 0.7], [2, 0, 1]]
	mesh = _mesh([[1, 2, 4], [0, 1, 2, 3]], vertices)
	mesh.m_fcolors = np.asarray([[9, 9, 9, 9], [1, 0, 0, 1],
		[0, 1, 0, 1]], dtype=np.uint8)
	mesh.calcFN()
	mesh.m_fcolors[1] = [1, 0, 0, 1]
	mesh.m_fcolors[2] = [0, 1, 0, 1]
	old_faces = np.asarray(mesh.m_faces).copy()
	old_normals = mesh.m_fnormals.copy()
	result = orient_polygons_consistently(mesh)
	assert result.report.reversed_polygon_ids == (1,)
	assert _rows(result.mesh)[1] == (0, 3, 2, 1)
	assert {tuple(sorted(row)) for row in result.mesh.m_faces[1:]} == {
		tuple(sorted(row)) for row in old_faces[1:]}
	assert np.array_equal(result.mesh.m_fcolors[1:], mesh.m_fcolors[[2, 1]])
	assert np.allclose(result.mesh.m_fnormals[1:], -old_normals[[2, 1]])
	assert (0, 2) in {tuple(sorted((row[0], row[2]))) for row in result.mesh.m_faces[1:]}


def test_orientation_reports_minimum_reversal_per_disconnected_group():
	vertices = [[0, 0, 0], [1, 0, 0], [0, 1, 0], [1, 1, 0],
		[2, 0, 0], [2, 1, 0], [8, 0, 0], [9, 0, 0], [8, 1, 0], [9, 1, 0]]
	polygons = [[0, 1, 2], [1, 2, 3], [2, 4, 3],
		[6, 7, 8], [7, 8, 9]]
	mesh = _mesh(polygons, vertices)
	result = orient_polygons_consistently(mesh)
	assert result.report.orientation_groups == ((0, 1, 2), (3, 4))
	assert result.report.reversed_polygon_ids == (0, 4)
	assert result.report.eligible_inconsistent_edges_after == ()
	assert result.report.parity_contradictions_after == ()


def test_orientation_vertex_normal_policy_is_explicit():
	mesh = _mesh([[0, 1, 2], [1, 2, 4]])
	mesh.m_vnormals = np.tile([0, 0, 1], (5, 1)).astype(np.float32)
	preserved = orient_polygons_consistently(mesh)
	assert np.array_equal(preserved.mesh.m_vnormals, mesh.m_vnormals)
	recomputed = orient_polygons_consistently(mesh, vertex_normals="recompute")
	expected = Mesh.createFromPolygons(recomputed.mesh.m_vertices,
		[tuple(int(v) for v in row) for row in recomputed.mesh.getPolygons()])
	expected.calcVN()
	assert np.allclose(recomputed.mesh.m_vnormals, expected.m_vnormals)
	assert "vertex_normals=recompute" in recomputed.report.normal_handling
	assert orient_polygons_consistently(mesh, face_normals="recompute").mesh.m_fnormals.shape == (2, 3)


def test_orientation_validator_rejects_residual_edge_conflict_without_parity_conflict(monkeypatch):
	import dpVision.meshops.extended_diagnostics as diagnostics

	mesh = _mesh([[0, 1, 2], [1, 2, 4]])
	original = diagnostics._orientation_groups
	calls = []
	def no_reported_parity_conflicts(value, topology):
		calls.append(1)
		groups, barriers = original(value, topology)
		from dataclasses import replace as dc_replace
		return tuple(dc_replace(group, reversed_polygon_ids=(), contradictory_edges=())
			for group in groups), barriers
	monkeypatch.setattr(diagnostics, "_orientation_groups", no_reported_parity_conflicts)
	with pytest.raises(RuntimeError, match="eligible inconsistent edges"):
		orient_polygons_consistently(mesh)
