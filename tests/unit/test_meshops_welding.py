import numpy as np
import pytest

from dpVision.mesh import Mesh
from dpVision.meshops.extended_diagnostics import analyze_extended_mesh
from dpVision.meshops.welding import _vertex_link_signature
from dpVision.meshops import (
	WeldValidationError, find_weld_candidates, weld_vertices,
)


def _mesh(vertices, polygons=()):
	return Mesh.createFromPolygons(vertices, polygons)


def test_candidates_exact_subset_deterministic_and_chain_is_bounded():
	mesh = _mesh([[0, 0, 0], [0, 0, 0], [.8, 0, 0], [1.6, 0, 0], [8, 0, 0]])
	assert find_weld_candidates(mesh, tolerance=0).groups == ((0, 1),)
	assert find_weld_candidates(mesh, tolerance=1, vertex_ids=[3, 2, 1, 0]).groups == ((0, 1, 2),)
	assert find_weld_candidates(mesh, tolerance=1, vertex_ids=[0, 3]).groups == ()
	result = find_weld_candidates(mesh, tolerance=1)
	assert result.groups == ((0, 1, 2),)
	assert result.groups == find_weld_candidates(mesh, tolerance=1).groups


def test_candidates_validation_and_nonfinite_coordinates():
	mesh = _mesh([[0, 0, 0]])
	assert find_weld_candidates(_mesh([[0, 0, 0], [2, 0, 0]]), tolerance=1).groups == ()
	for value in (-1, np.inf, np.nan):
		with pytest.raises((TypeError, ValueError)):
			find_weld_candidates(mesh, tolerance=value)
	with pytest.raises(ValueError, match="out of range"):
		find_weld_candidates(mesh, tolerance=1, vertex_ids=[1])
	mesh.m_vertices[0, 0] = np.inf
	with pytest.raises(ValueError, match="nonfinite"):
		find_weld_candidates(mesh, tolerance=1)


def test_candidate_radius_thresholds_dense_exact_and_long_chain():
	mesh = _mesh([[0, 0, 0], [.999999, 0, 0], [2, 0, 0], [3, 0, 0],
		[4.000001, 0, 0], [10, 0, 0], [10, 0, 0], [10, 0, 0], [10, 0, 0]])
	assert find_weld_candidates(mesh, tolerance=1).groups == ((0, 1), (2, 3), (5, 6, 7, 8))
	chain = _mesh([[i * .8, 0, 0] for i in range(30)])
	groups = find_weld_candidates(chain, tolerance=1).groups
	assert all(np.linalg.norm(chain.m_vertices[list(g)] - chain.m_vertices[g[0]], axis=1).max() <= 1
		for g in groups)
	assert max(map(len, groups)) < len(chain.m_vertices)
	short_chain = _mesh([[0, 0, 0], [.8, 0, 0], [1.6, 0, 0]])
	assert find_weld_candidates(short_chain, tolerance=1).groups == ((0, 1),)


def test_successful_weld_preserves_polygon_order_unused_vertices_and_many_to_one_map():
	mesh = _mesh([[0, 0, 0], [0, 0, 0], [1, 0, 0], [0, 1, 0], [9, 9, 9]],
		[[0, 2, 3]])
	mesh.m_fcolors = np.asarray([[.1, .2, .3, 1]], dtype=np.float32)
	result = weld_vertices(mesh, groups=((1, 0),), tolerance=0)
	assert result.source_to_output == (0, 0, 1, 2, 3)
	assert result.output_to_representative == (0, 2, 3, 4)
	assert result.output_to_sources == ((0, 1), (2,), (3,), (4,))
	assert result.mesh.getPolygons()[0].tolist() == [0, 1, 2]
	assert result.mesh.m_fcolors.tolist() == mesh.m_fcolors.tolist()
	assert result.mesh.m_vertices[-1].tolist() == [9, 9, 9]
	assert len(mesh.m_vertices) == 5


def test_positive_weld_validates_actual_displacement_and_rejects_polygon_collapse():
	mesh = _mesh([[0, 0, 0], [.01, 0, 0], [0, 1, 0]], [[0, 2, 1]])
	vertices_before, polygons_before = mesh.m_vertices.copy(), [row.copy() for row in mesh.getPolygons()]
	with pytest.raises(WeldValidationError, match="displacement"):
		weld_vertices(mesh, groups=((0, 1),), tolerance=.005)
	assert np.array_equal(mesh.m_vertices, vertices_before)
	assert all(np.array_equal(a, b) for a, b in zip(mesh.getPolygons(), polygons_before))
	with pytest.raises(WeldValidationError, match="corners"):
		weld_vertices(mesh, groups=((0, 1),), tolerance=.02)


def test_centroid_policy_and_storage_precision_are_validated():
	mesh = _mesh([[0, 0, 0], [.02, 0, 0]])
	result = weld_vertices(mesh, groups=((0, 1),), tolerance=.02,
		representative="centroid")
	assert result.mesh.m_vertices[0, 0] == pytest.approx(.01)
	with pytest.raises(WeldValidationError, match="storage conversion"):
		weld_vertices(mesh, groups=((0, 1),), tolerance=.009,
			representative="centroid")
	adjacent = np.nextafter(np.float32(1), np.float32(2), dtype=np.float32)
	precision_mesh = _mesh([[1, 0, 0], [adjacent, 0, 0]])
	with pytest.raises(WeldValidationError, match="storage conversion"):
		weld_vertices(precision_mesh, groups=((0, 1),),
			tolerance=float(adjacent - np.float32(1))/2, representative="centroid")


def test_group_validation_and_attribute_conflict_policies():
	mesh = _mesh([[0, 0, 0], [0, 0, 0]])
	for groups in (((0, 0),), ((0, 1), (1, 2)), ((0, 9),), ((0,),)):
		with pytest.raises((ValueError, TypeError)):
			weld_vertices(mesh, groups=groups, tolerance=1)
	three = _mesh([[0, 0, 0], [0, 0, 0], [0, 0, 0]])
	with pytest.raises(ValueError, match="overlap"):
		weld_vertices(three, groups=((0, 1), (1, 2)), tolerance=0)
	mesh.m_vcolors = np.asarray([[1, 0, 0, 1], [0, 1, 0, 1]], dtype=np.float32)
	with pytest.raises(WeldValidationError, match="attributes"):
		weld_vertices(mesh, groups=((0, 1),), tolerance=0)
	result = weld_vertices(mesh, groups=((0, 1),), tolerance=0,
		attribute_conflicts="representative")
	assert np.array_equal(result.mesh.m_vcolors[0], mesh.m_vcolors[0])
	assert result.report.attribute_conflicts == (((0, 1), "m_vcolors", 0, (1,)),)


def test_preserved_normals_require_compatibility_and_recompute_uses_host_method():
	mesh = _mesh([[0, 0, 0], [0, 0, 0], [1, 0, 0], [0, 1, 0]], [[0, 2, 3]])
	mesh.m_vnormals = np.asarray([[0, 0, 1], [0, 0, -1], [0, 0, 1], [0, 0, 1]], dtype=np.float32)
	with pytest.raises(WeldValidationError, match="attributes"):
		weld_vertices(mesh, groups=((0, 1),), tolerance=0)
	result = weld_vertices(mesh, groups=((0, 1),), tolerance=0,
		attribute_conflicts="representative", vertex_normals="recompute")
	assert np.allclose(result.mesh.m_vnormals[0], [0, 0, 1])


def test_new_duplicate_and_orientation_conflict_reject():
	mesh = _mesh([[0, 0, 0], [1, 0, 0], [0, 1, 0],
		[0, 0, 0], [1, 0, 0], [0, 1, 0]], [[0, 1, 2], [3, 4, 5]])
	with pytest.raises(WeldValidationError, match="duplicate polygon"):
		weld_vertices(mesh, groups=((0, 3), (1, 4), (2, 5)), tolerance=0,
			allow_component_joining=True)
	reverse = _mesh([[0, 0, 0], [1, 0, 0], [0, 1, 0], [1, -2, 0]],
		[[0, 1, 2]])
	with pytest.raises(WeldValidationError, match="geometry validation"):
		weld_vertices(reverse, groups=((2, 3),), tolerance=1.6,
			representative="centroid")


def test_new_nonmanifold_edge_and_nonadjacent_quad_corner_identification_reject():
	mesh = _mesh([[0, 0, 0], [1, 0, 0], [0, 1, 0], [0, -1, 0],
		[.5, 1, 0], [.5, -1, 0]],
		[[0, 1, 2], [1, 0, 3], [4, 5, 0]])
	with pytest.raises(WeldValidationError, match="nonmanifold edge"):
		weld_vertices(mesh, groups=((4, 1), (5, 3)), tolerance=2,
			allow_component_joining=True)
	quad = _mesh([[0, 0, 0], [1, 0, 0], [1, 1, .2], [0, 1, 0],
		[1, 1, .2]], [[0, 1, 2, 3]])
	with pytest.raises(WeldValidationError, match="corners"):
		weld_vertices(quad, groups=((0, 2),), tolerance=2)


def test_legacy_triangles_and_mixed_polygon_topology_are_preserved():
	legacy = Mesh()
	legacy.m_vertices = np.asarray([[0, 0, 0], [0, 0, 0], [1, 0, 0], [0, 1, 0]], dtype=np.float32)
	legacy.m_faces = np.asarray([[0, 2, 3]], dtype=np.uint32)
	legacy_result = weld_vertices(legacy, groups=((0, 1),), tolerance=0)
	assert not legacy_result.mesh.hasPolygonTopology()
	assert legacy_result.mesh.m_faces.tolist() == [[0, 1, 2]]
	mixed = _mesh([[0, 0, 0], [0, 0, 0], [2, 0, 0], [2, 1, .2],
		[0, 1, 0], [4, 0, 0], [5, 0, 0], [4, 1, 0]],
		[[0, 2, 3, 4], [5, 6, 7]])
	result = weld_vertices(mixed, groups=((0, 1),), tolerance=0)
	assert [len(row) for row in result.mesh.getPolygons()] == [4, 3]
	assert result.mesh.getPolygons()[0].tolist() == [0, 1, 2, 3]
	assert result.mesh.m_faces.tolist() == [[0, 1, 2], [0, 2, 3], [4, 5, 6]]


def test_remote_preexisting_degenerate_and_nonmanifold_regions_do_not_block_valid_weld():
	mesh = _mesh([[0, 0, 0], [0, 0, 0], [1, 0, 0], [0, 1, 0],
		[4, 0, 0], [5, 0, 0], [4, 1, 0], [4, -1, 0], [4.5, 0, 0]],
		[[0, 2, 3], [4, 5, 6], [5, 4, 7], [4, 5, 8]])
	before = mesh.m_vertices.copy(), [row.copy() for row in mesh.getPolygons()]
	result = weld_vertices(mesh, groups=((0, 1),), tolerance=0)
	assert result.report.removed_source_vertex_ids == (1,)
	assert np.array_equal(mesh.m_vertices, before[0])
	assert all(np.array_equal(a, b) for a, b in zip(mesh.getPolygons(), before[1]))


def test_ambiguous_uv_layout_rejects_and_explicit_uv_seams_are_preserved():
	mesh = _mesh([[0, 0, 0], [0, 0, 0]])
	mesh.m_tcoords = np.asarray([[0, 0], [1, 1]], dtype=np.float32)
	with pytest.raises(WeldValidationError, match="ambiguous"):
		weld_vertices(mesh, groups=((0, 1),), tolerance=0)


def test_separate_triangular_fragments_can_be_joined_as_one_valid_seam():
	# Two squares split into triangles, sharing a boundary edge after two welds.
	vertices = [[0, 0, 0], [1, 0, 0], [0, 1, 0],
		[1, 0, 0], [1, 1, 0], [0, 1, 0]]
	mesh = _mesh(vertices, [[0, 1, 2], [3, 4, 5]])
	with pytest.raises(WeldValidationError, match="joins distinct"):
		weld_vertices(mesh, groups=((1, 3), (2, 5)), tolerance=0)
	result = weld_vertices(mesh, groups=((1, 3), (2, 5)), tolerance=0,
		allow_component_joining=True)
	assert result.mesh.polygonCount() == 2
	assert result.report.component_count_before == 2
	assert result.report.component_count_after == 1


def test_combined_weld_can_close_manifold_seam_that_single_group_would_not():
	# Two triangles share only one endpoint after either single weld; both together
	# create the two shared edge endpoints and one valid two-face fan.
	mesh = _mesh([[0, 0, 0], [1, 0, 0], [0, 1, 0],
		[1, 0, 0], [0, 1, 0], [1, 1, 0]], [[0, 1, 2], [3, 5, 4]])
	with pytest.raises(WeldValidationError):
		weld_vertices(mesh, groups=((1, 3),), tolerance=0, allow_component_joining=True)
	result = weld_vertices(mesh, groups=((1, 3), (2, 4)), tolerance=0,
		allow_component_joining=True)
	assert result.report.component_count_after == 1


def test_combined_group_geometry_is_validated_transactionally():
	mesh = _mesh([[0, 0, 0], [1, 0, 0], [0, 1, 0],
		[1, 0, 0], [0, 0, 0]], [[0, 1, 2]])
	for group in (((0, 3),), ((1, 4),)):
		assert weld_vertices(mesh, groups=group, tolerance=.5,
			representative="centroid").mesh.polygonCount() == 1
	with pytest.raises(WeldValidationError, match="derived triangle"):
		weld_vertices(mesh, groups=((0, 3), (1, 4)), tolerance=.5,
			representative="centroid")


def test_uv_corner_indices_remain_independent_after_shared_index_weld():
	mesh = _mesh([[0, 0, 0], [1, 0, 0], [0, 1, 0], [0, 0, 0], [1, 1, 0]],
		[[0, 1, 2], [3, 4, 1]])
	mesh.m_tcoords = np.asarray([[0, 0], [1, 0], [0, 1], [0.25, 0.25],
		[0.5, 0.5], [0.75, 0.75]], dtype=np.float32)
	mesh.m_tindices = np.asarray([[0, 1, 2], [3, 4, 5]], dtype=np.uint32)
	result = weld_vertices(mesh, groups=((0, 3),), tolerance=0,
		allow_component_joining=True)
	assert np.array_equal(result.mesh.m_tcoords, mesh.m_tcoords)
	assert np.array_equal(result.mesh.m_tindices, mesh.m_tindices)


def test_uv_layout_that_shared_geometric_indices_is_not_compacted():
	mesh = _mesh([[0, 0, 0], [1, 0, 0], [0, 1, 0], [0, 0, 0], [1, 1, 0]],
		[[0, 1, 2], [3, 4, 1]])
	mesh.m_tcoords = np.asarray([[0, 0], [1, 0], [0, 1], [.25, .25], [1, 1]], dtype=np.float32)
	mesh.m_tindices = mesh.m_faces.copy()
	coordinates, indices = mesh.m_tcoords.copy(), mesh.m_tindices.copy()
	result = weld_vertices(mesh, groups=((0, 3),), tolerance=0,
		allow_component_joining=True)
	assert np.array_equal(result.mesh.m_tcoords, coordinates)
	assert np.array_equal(result.mesh.m_tindices, indices)
	assert result.mesh.m_tindices[1, 0] == 3


def test_empty_groups_is_stable_detached_identity():
	mesh = _mesh([[0, 0, 0], [1, 0, 0], [0, 1, 0]], [[0, 1, 2]])
	result = weld_vertices(mesh, groups=(), tolerance=0)
	assert result.mesh is not mesh
	assert np.array_equal(result.mesh.m_vertices, mesh.m_vertices)
	assert result.source_to_output == (0, 1, 2)
	assert result.report.boundary_edges_before == result.report.boundary_edges_after
	assert set(result.report.boundary_edges_before) == {(0, 1), (0, 2), (1, 2)}
	assert result.report.operation_seconds >= result.report.validation_seconds
	assert result.report.validation_seconds >= 0.0


def test_empty_groups_reports_existing_nonmanifold_edges_and_keeps_normals():
	mesh = _mesh([[0, 0, 0], [1, 0, 0], [0, 1, 0], [0, -1, 0], [.5, 1, 0]],
		[[0, 1, 2], [1, 0, 3], [0, 1, 4]])
	mesh.m_vnormals = np.tile([0, 0, 1], (5, 1)).astype(np.float32)
	mesh.m_fnormals = np.tile([0, 0, 1], (3, 1)).astype(np.float32)
	result = weld_vertices(mesh, groups=(), tolerance=0,
		vertex_normals="recompute", face_normals="recompute")
	assert result.report.nonmanifold_edges_before == ((0, 1),)
	assert result.report.nonmanifold_edges_after == ((0, 1),)
	assert np.array_equal(result.mesh.m_vnormals, mesh.m_vnormals)
	assert np.array_equal(result.mesh.m_fnormals, mesh.m_fnormals)
	assert "empty" in result.report.attribute_policy


def test_defective_vertex_link_cannot_absorb_another_source_fan():
	# All three source fans have distinct neighboring source IDs.
	mesh = _mesh([[0, 0, 0], [1, 0, 0], [0, 1, 0], [-1, 0, 0],
		[0, -1, 0], [0, 0, 0], [2, 0, 0], [1, 1, 0]],
		[[0, 1, 2], [0, 3, 4], [5, 6, 7]])
	source_links = analyze_extended_mesh(mesh).vertex_links
	assert len(source_links[0].fans) == 2
	assert len(source_links[5].fans) == 1
	proposal = _mesh(mesh.m_vertices, [[0, 1, 2], [0, 3, 4], [0, 6, 7]])
	assert len(analyze_extended_mesh(proposal).vertex_links[0].fans) == 3
	with pytest.raises(WeldValidationError, match="vertex link") as caught:
		weld_vertices(mesh, groups=((0, 5),), tolerance=0,
			allow_component_joining=True)
	assert len(dict(caught.value.diagnostics)["result_fans"]) == 3


def test_weld_that_repairs_a_defective_link_to_a_valid_boundary_fan_succeeds():
	mesh = _mesh([[0, 0, 0], [1, 0, 0], [0, 1, 0], [-1, 0, 0],
		[0, -1, 0], [0, 0, 0]], [[0, 1, 2], [0, 3, 4], [5, 2, 3]])
	source_vertices = mesh.m_vertices.copy()
	source_polygons = [row.copy() for row in mesh.getPolygons()]
	source_links = analyze_extended_mesh(mesh).vertex_links
	assert len(source_links[0].fans) == 2
	assert len(source_links[5].fans) == 1
	# Independently construct the expected final topology and inspect its link.
	expected = _mesh(mesh.m_vertices[:5], [[0, 1, 2], [0, 3, 4], [0, 2, 3]])
	expected_link = analyze_extended_mesh(expected).vertex_links[0]
	assert expected_link.classifications == ("boundary_manifold",)
	assert len(expected_link.fans) == 1
	result = weld_vertices(mesh, groups=((0, 5),), tolerance=0,
		allow_component_joining=True)
	assert [row.tolist() for row in result.mesh.getPolygons()] == [
		row.tolist() for row in expected.getPolygons()]
	result_link = analyze_extended_mesh(result.mesh).vertex_links[0]
	assert result_link.classifications == ("boundary_manifold",)
	assert len(result_link.fans) == 1
	assert result.report.component_count_before == 3
	assert result.report.component_count_after == 1
	assert np.array_equal(mesh.m_vertices, source_vertices)
	assert all(np.array_equal(a, b) for a, b in zip(mesh.getPolygons(), source_polygons))


def test_combined_transaction_rejects_new_link_defect_when_another_is_repaired():
	mesh = _mesh([[0, 0, 0], [1, 0, 0], [0, 1, 0], [1, 0, 0], [0, -1, 0],
		[5, 0, 0], [6, 0, 0], [5, 1, 0], [5, 0, 0], [6, 0, 0], [5, -1, 0]],
		[[0, 1, 2], [0, 4, 3], [5, 6, 7], [8, 9, 10]])
	# First weld closes the existing point contact and is valid by itself.
	repair_only = weld_vertices(mesh, groups=((1, 3),), tolerance=0,
		allow_component_joining=True)
	assert len(analyze_extended_mesh(repair_only.mesh).vertex_links[0].fans) == 1
	# The second weld creates a distinct point contact and must reject the batch.
	with pytest.raises(WeldValidationError, match="vertex link"):
		weld_vertices(mesh, groups=((1, 3), (5, 8)), tolerance=0,
			allow_component_joining=True)


def test_existing_defective_link_cannot_change_when_classification_stays_the_same():
	# Three quads form a boundary cycle only after the endpoint neighbors merge.
	# A second disconnected fan keeps the central defect class unchanged.
	vertices = [[0, 0, 0], [1, 0, 0], [1, .5, 1], [1, 1, 0],
		[.5, 1, 1], [0, 1, 0], [-1, .5, 1], [1, 0, 0],
		[3, 0, 0], [3.5, .5, 1], [4, 0, 0]]
	mesh = _mesh(vertices, [[0, 1, 2, 3], [0, 3, 4, 5],
		[0, 5, 6, 7], [0, 8, 9, 10]])
	before = analyze_extended_mesh(mesh).vertex_links[0]
	assert before.classifications == ("multiple_disconnected_face_fans",)
	assert len(before.fans) == 2
	# The mapped corner rows alone are equal, but distinct neighbors 1 and 7
	# have been identified. The injectivity condition must detect this change.
	map_ids = np.asarray([0, 1, 2, 3, 4, 5, 6, 1, 7, 8, 9])
	polygons = tuple(mesh.getPolygons())
	mapped_polygons = tuple(map_ids[row] for row in polygons)
	source_signature, source_neighbors = _vertex_link_signature(
		polygons, 0, (0, 1, 2, 3), map_ids)
	result_signature, _ = _vertex_link_signature(mapped_polygons, 0, (0, 1, 2, 3))
	assert source_signature == result_signature
	mapped_neighbors = tuple(map_ids[i] for i in source_neighbors)
	assert len(set(mapped_neighbors)) < len(source_neighbors)
	with pytest.raises(WeldValidationError, match="vertex link") as caught:
		weld_vertices(mesh, groups=((1, 7),), tolerance=0)
	diagnostics = dict(caught.value.diagnostics)
	assert diagnostics["result_defects"] == ("multiple_disconnected_face_fans",)
	assert diagnostics["changed_preexisting_defect_sources"] == (0,)


def test_index_compaction_preserves_unchanged_defective_neighbor_link():
	mesh = _mesh([[0, 0, 0], [1, 0, 0], [0, 1, 0], [0, -1, 0],
		[0, 0, 1], [1, 0, 0]], [[0, 1, 2], [0, 3, 4]])
	before = analyze_extended_mesh(mesh).vertex_links[0]
	assert before.classifications == ("multiple_disconnected_face_fans",)
	result = weld_vertices(mesh, groups=((1, 5),), tolerance=0)
	after = analyze_extended_mesh(result.mesh).vertex_links[0]
	assert after.classifications == before.classifications
	assert len(after.fans) == len(before.fans) == 2


def test_link_signatures_visit_only_incident_source_polygons():
	class CountingRows:
		def __init__(self, rows):
			self.rows = rows
			self.indices = []
		def __getitem__(self, index):
			self.indices.append(index)
			return self.rows[index]
	rows = CountingRows([[10, 11, 12] for _ in range(2000)])
	signature, neighbors = _vertex_link_signature(rows, 10, (1999,))
	assert rows.indices == [1999]
	assert signature == ((1999, 3, ((0, 12, 11),),
		((0, 10, 11), (2, 12, 10))),)
	assert neighbors == (11, 12)


def test_orientation_conflict_and_area_loss_without_inversion_are_rejected():
	mesh = _mesh([[0, 0, 0], [1, 0, 0], [0, 1, 0],
		[0, 0, 0], [1, 0, 0], [0, -1, 0]],
		[[0, 1, 2], [3, 4, 5]])
	with pytest.raises(WeldValidationError, match="orientation"):
		weld_vertices(mesh, groups=((0, 3), (1, 4)), tolerance=0,
			allow_component_joining=True)
	area = _mesh([[0, 0, 0], [1, 0, 0], [0, 1, 0], [.8, .1, 0]],
		[[0, 1, 2]])
	with pytest.raises(WeldValidationError) as caught:
		weld_vertices(area, groups=((2, 3),), tolerance=.7,
			representative="centroid", min_area_ratio=.8)
	diagnostics = dict(caught.value.diagnostics)
	assert diagnostics["area_vector_dot"] > 0
	assert diagnostics["result_area"] < diagnostics["original_area"]


def test_new_nonmanifold_incidence_worsening_a_preexisting_edge_rejects():
	mesh = _mesh([[0, 0, 0], [1, 0, 0], [0, 0, 0], [1, 0, 0],
		[0, 1, 0], [0, -1, 0], [0, 0, 1], [1, 1, 0]],
		[[0, 1, 4], [1, 0, 5], [0, 1, 6], [2, 3, 7]])
	with pytest.raises(WeldValidationError, match="nonmanifold edge"):
		weld_vertices(mesh, groups=((0, 2), (1, 3)), tolerance=0)


def test_duplicate_heavy_source_class_is_preserved_with_remote_weld():
	polygons = [[0, 1, 2] for _ in range(768)]
	mesh = _mesh([[0, 0, 0], [1, 0, 0], [0, 1, 0], [3, 0, 0], [3, 0, 0]], polygons)
	result = weld_vertices(mesh, groups=((3, 4),), tolerance=0)
	assert result.mesh.polygonCount() == 768
	assert result.report.input_polygon_count == result.report.output_polygon_count
	assert result.report.phase_seconds


def test_source_mesh_runtime_state_survives_successful_and_rejected_transactions():
	mesh = _mesh([[0, 0, 0], [0, 0, 0], [1, 0, 0], [0, 1, 0]], [[0, 2, 3]])
	mesh.m_vcolors = np.tile([.2, .3, .4, 1], (4, 1)).astype(np.float32)
	mesh.vBuf = np.asarray([17, 23], dtype=np.int32)
	before_vertices = mesh.m_vertices.copy()
	before_colors = mesh.m_vcolors.copy()
	before_runtime = mesh.vBuf.copy()
	result = weld_vertices(mesh, groups=((0, 1),), tolerance=0)
	assert np.array_equal(mesh.m_vertices, before_vertices)
	assert np.array_equal(mesh.m_vcolors, before_colors)
	assert np.array_equal(mesh.vBuf, before_runtime)
	assert np.array_equal(result.mesh.m_vertices[0], before_vertices[0])
	bad = _mesh([[0, 0, 0], [.01, 0, 0], [0, 1, 0]], [[0, 2, 1]])
	bad.vBuf = np.asarray([31], dtype=np.int32)
	bad_before = bad.m_vertices.copy(), bad.vBuf.copy()
	with pytest.raises(WeldValidationError):
		weld_vertices(bad, groups=((0, 1),), tolerance=.02)
	assert np.array_equal(bad.m_vertices, bad_before[0])
	assert np.array_equal(bad.vBuf, bad_before[1])
