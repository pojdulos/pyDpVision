from dataclasses import replace
from types import SimpleNamespace
import numpy as np
import pytest

from dpVision.mesh import Mesh
from dpVision.meshops import analyze_extended_mesh, analyze_topology, separate_nonmanifold_vertices
from dpVision.meshops import vertex_separation as separation_module


def _mesh(vertices, polygons):
	return Mesh.createFromPolygons(vertices, polygons)


def test_two_and_three_disconnected_fans_are_separated_deterministically():
	mesh = _mesh([[0, 0, 0], [1, 0, 0], [0, 1, 0], [-1, 0, 0],
		[0, -1, 0], [-1, -1, 0], [1, -1, 0]],
		[[0, 1, 2], [0, 3, 4], [0, 5, 6]])
	before = analyze_extended_mesh(mesh).vertex_links[0]
	assert "multiple_disconnected_face_fans" in before.classifications
	result = separate_nonmanifold_vertices(mesh)
	assert result.source_to_outputs[0] == (0, 7, 8)
	assert result.output_to_source == (0, 1, 2, 3, 4, 5, 6, 0, 0)
	assert result.report.fan_assignments == ((0, 0, (0,)), (0, 7, (1,)), (0, 8, (2,)))
	assert result.report.separated_source_vertex_ids == (0,)
	assert result.report.appended_output_vertex_ids == (7, 8)
	assert np.array_equal(result.mesh.m_vertices[[0, 7, 8]], np.repeat(mesh.m_vertices[[0]], 3, axis=0))
	assert all("multiple_disconnected_face_fans" not in link.classifications
		for link in analyze_extended_mesh(result.mesh).vertex_links if link.vertex_id in (0, 7, 8))


def test_boundary_and_closed_interior_fans_can_be_mixed():
	vertices = [[0, 0, 0], [1, 0, 0], [0, 1, 0], [-1, 0, 0],
		[0, -1, 0], [0, 0, 1], [0, 0, -1]]
	polygons = [[0, 1, 2], [0, 2, 3], [0, 3, 1], [0, 4, 5], [0, 5, 6]]
	result = separate_nonmanifold_vertices(_mesh(vertices, polygons))
	assert result.report.eligible_source_vertex_ids == (0,)
	assert [row[2] for row in result.report.fan_assignments] == [(0, 1, 2), (3, 4)]
	assert len(result.source_to_outputs[0]) == 2


def test_two_multi_polygon_boundary_fans_and_two_closed_fans():
	boundary = _mesh([[0, 0, 0], [1, 0, 0], [2, 1, 0], [1, 2, 0],
		[-1, 0, 0], [-2, 1, 0], [-1, 2, 0]],
		[[0, 1, 2], [0, 2, 3], [0, 4, 5], [0, 5, 6]])
	boundary_result = separate_nonmanifold_vertices(boundary)
	assert boundary_result.report.fan_assignments == (
		(0, 0, (0, 1)), (0, 7, (2, 3)))
	closed = _mesh([[0, 0, 0], [1, 0, 0], [0, 1, 0], [-1, 0, 0],
		[0, -1, 0], [2, 0, 0], [0, 2, 0], [-2, 0, 0], [0, -2, 0]],
		[[0, 1, 2], [0, 2, 3], [0, 3, 1], [0, 4, 5], [0, 5, 6], [0, 6, 4]])
	closed_result = separate_nonmanifold_vertices(closed)
	assert closed_result.report.eligible_source_vertex_ids == (0,)
	assert [assignment[2] for assignment in closed_result.report.fan_assignments] == [(0, 1, 2), (3, 4, 5)]


def test_global_edge_connected_component_is_preserved_when_local_fans_split():
	# Two fans at 0 are joined elsewhere through a chain of shared source edges.
	vertices = [[0, 0, 0], [1, 0, 0], [0, 1, 0], [0, -1, 0],
		[-1, 0, 0], [2, 0, 0], [2, 1, 0], [-2, 0, 0]]
	polygons = [[0, 1, 2], [0, 3, 4], [1, 2, 5], [2, 5, 6], [3, 4, 7], [3, 7, 6], [2, 6, 3]]
	mesh = _mesh(vertices, polygons)
	before = analyze_extended_mesh(mesh)
	assert "multiple_disconnected_face_fans" in before.vertex_links[0].classifications
	assert len(before.orientation_groups) >= 1
	assert len(analyze_topology(mesh).components) == 1
	result = separate_nonmanifold_vertices(mesh)
	assert result.report.component_count_before == result.report.component_count_after == 1
	assert result.report.component_membership_validated
	assert result.report.separated_source_vertex_ids == (0,)


def test_selected_unsupported_nonmanifold_edge_is_skipped_and_remote_repair_runs():
	vertices = [[0, 0, 0], [1, 0, 0], [0, 1, 0], [0, -1, 0],
		[0, 0, 1], [4, 0, 0], [5, 0, 0], [4, 1, 0], [5, 1, 0], [6, 0, 0],
		[-1, 0, 0], [-1, 1, 0]]
	polygons = [[0, 1, 2], [1, 0, 3], [0, 1, 4], [0, 10, 11], [5, 6, 7], [5, 8, 9]]
	mesh = _mesh(vertices, polygons)
	result = separate_nonmanifold_vertices(mesh, vertex_ids=[5, 0, 5])
	assert result.report.skipped_vertices == ((0, "incident_to_nonmanifold_edge"),)
	assert result.report.separated_source_vertex_ids == (5,)
	assert result.source_to_outputs[0] == (0,)


def test_explicit_selection_does_not_separate_other_eligible_source_vertices():
	mesh = _mesh([[0, 0, 0], [1, 0, 0], [0, 1, 0], [-1, 0, 0], [0, -1, 0],
		[5, 0, 0], [6, 0, 0], [5, 1, 0], [4, 0, 0], [5, -1, 0]],
		[[0, 1, 2], [0, 3, 4], [5, 6, 7], [5, 8, 9]])
	result = separate_nonmanifold_vertices(mesh, vertex_ids=[0])
	assert result.report.selected_vertex_count == 1
	assert result.report.separated_source_vertex_ids == (0,)
	assert result.source_to_outputs[0] == (0, 10)
	assert result.source_to_outputs[5] == (5,)


def test_remote_nonmanifold_edge_and_orientation_conflict_are_preserved():
	vertices = [[0, 0, 0], [1, 0, 0], [0, 1, 0], [-1, 0, 0], [0, -1, 0],
		[5, 0, 0], [6, 0, 0], [5, 1, 0], [5, -1, 0], [6, 1, 0], [7, 0, 0]]
	polygons = [[0, 1, 2], [0, 3, 4], [5, 6, 7], [6, 5, 8], [5, 6, 9],
		[5, 10, 9], [6, 10, 9]]
	mesh = _mesh(vertices, polygons)
	before = analyze_topology(mesh)
	assert (5, 6) in before.non_manifold_edges
	assert (5, 10) in before.inconsistent_orientation_edges or before.inconsistent_orientation_edges
	result = separate_nonmanifold_vertices(mesh, vertex_ids=[0])
	assert result.report.separated_source_vertex_ids == (0,)
	assert (5, 6) in result.report.remaining_nonmanifold_edge_ids
	assert result.report.nonmanifold_edge_count_before == result.report.nonmanifold_edge_count_after
	assert analyze_topology(result.mesh).inconsistent_orientation_edges == before.inconsistent_orientation_edges


def test_malformed_selected_link_is_skipped_with_reason():
	mesh = Mesh()
	mesh.m_vertices = np.asarray([[0, 0, 0], [1, 0, 0], [0, 1, 0], [-1, 0, 0], [0, -1, 0]], dtype=np.float32)
	mesh.m_faces = np.asarray([[0, 1, 1], [0, 3, 4]], dtype=np.uint32)
	result = separate_nonmanifold_vertices(mesh, vertex_ids=[0])
	assert result.report.separated_source_vertex_ids == ()
	assert result.report.skipped_vertices == ((0, "malformed_or_unresolved_link"),)


def test_empty_selection_clean_and_isolated_vertices_return_detached_identity():
	mesh = _mesh([[0, 0, 0], [1, 0, 0], [0, 1, 0], [8, 8, 8]], [[0, 1, 2]])
	mesh.m_vcolors = np.arange(16, dtype=np.float32).reshape((4, 4))
	mesh.m_tcoords = np.asarray([[0, 0], [1, 0], [0, 1]], dtype=np.float32)
	mesh.m_tindices = np.asarray([[2, 0, 1]], dtype=np.uint32)
	result = separate_nonmanifold_vertices(mesh, vertex_ids=[])
	assert result.mesh is not mesh
	assert result.source_to_outputs == ((0,), (1,), (2,), (3,))
	assert result.report.eligible_source_vertex_ids == ()
	assert result.report.skipped_vertices == ()
	assert result.report.output_vertex_count == 4
	assert np.array_equal(result.mesh.m_vcolors, mesh.m_vcolors)
	assert np.array_equal(result.mesh.m_tcoords, mesh.m_tcoords)
	assert np.array_equal(result.mesh.m_tindices, mesh.m_tindices)
	all_result = separate_nonmanifold_vertices(mesh)
	assert all(ids == (i,) for i, ids in enumerate(all_result.source_to_outputs))
	with pytest.raises(ValueError, match="out of range"):
		separate_nonmanifold_vertices(mesh, vertex_ids=[4])
	with pytest.raises(TypeError, match="integer"):
		separate_nonmanifold_vertices(mesh, vertex_ids=[True])


def test_multiple_selected_vertices_remap_the_same_source_quad_corner_set_together():
	mesh = _mesh([[0, 0, 0], [2, 0, 0], [2, 2, .2], [0, 2, 0],
		[-1, 0, 0], [-1, 1, 0], [3, 0, 0], [3, 1, 0]],
		[[0, 4, 5], [1, 6, 7], [0, 1, 2, 3]])
	result = separate_nonmanifold_vertices(mesh)
	assert result.report.separated_source_vertex_ids == (0, 1)
	assert result.mesh.getPolygons()[2].tolist() == [8, 9, 2, 3]
	assert result.mesh.m_faces.tolist() == [[0, 4, 5], [1, 6, 7], [8, 9, 2], [8, 2, 3]]
	assert np.array_equal(mesh.m_vertices[mesh.m_faces], result.mesh.m_vertices[result.mesh.m_faces])


def test_uv_mapping_that_shared_geometric_vertex_indices_remains_independent():
	mesh = _mesh([[0, 0, 0], [1, 0, 0], [0, 1, 0], [-1, 0, 0], [0, -1, 0]],
		[[0, 1, 2], [0, 3, 4]])
	mesh.m_tcoords = mesh.m_vertices[:, :2].copy()
	mesh.m_tindices = mesh.m_faces.copy()
	result = separate_nonmanifold_vertices(mesh)
	assert len(result.mesh.m_vertices) == len(mesh.m_vertices) + 1
	assert np.array_equal(result.mesh.m_tcoords, mesh.m_tcoords)
	assert np.array_equal(result.mesh.m_tindices, mesh.m_tindices)
	assert not np.array_equal(result.mesh.m_tindices[1], result.mesh.m_faces[1])


def test_affected_degenerate_triangle_is_reported_but_not_modified():
	mesh = _mesh([[0, 0, 0], [1, 0, 0], [2, 0, 0], [-1, 0, 0], [0, 1, 0],
		[5, 0, 0], [6, 0, 0], [7, 0, 0]],
		[[0, 1, 2], [0, 3, 4], [5, 6, 7]])
	result = separate_nonmanifold_vertices(mesh)
	assert result.report.affected_degenerate_triangle_source_ids == (0,)
	assert np.array_equal(mesh.m_vertices[mesh.m_faces], result.mesh.m_vertices[result.mesh.m_faces])
	assert np.array_equal(result.mesh.m_vertices, mesh.m_vertices[list(result.output_to_source)])


def test_duplicate_polygons_create_parallel_link_edges_and_are_explicitly_skipped():
	mesh = _mesh([[0, 0, 0], [1, 0, 0], [0, 1, 0], [-1, 0, 0], [0, -1, 0]],
		[[0, 1, 2], [0, 1, 2], [0, 3, 4]])
	result = separate_nonmanifold_vertices(mesh, vertex_ids=[0])
	assert result.report.skipped_vertices == ((0, "malformed_or_unresolved_link"),)
	assert result.report.separated_source_vertex_ids == ()
	assert all(np.array_equal(a, b) for a, b in zip(result.mesh.getPolygons(), mesh.getPolygons()))


def test_malformed_neighbor_link_is_preserved_during_other_vertex_separation():
	mesh = Mesh()
	mesh.m_vertices = np.asarray([[0, 0, 0], [1, 0, 0], [0, 1, 0], [-1, 0, 0],
		[0, -1, 0], [2, 0, 0]], dtype=np.float32)
	mesh.m_faces = np.asarray([[0, 1, 2], [0, 3, 4], [1, 5, 5]], dtype=np.uint32)
	before = analyze_extended_mesh(mesh).vertex_links[1]
	assert "malformed_or_unresolved_link" in before.classifications
	result = separate_nonmanifold_vertices(mesh, vertex_ids=[0])
	assert result.report.separated_source_vertex_ids == (0,)
	after = analyze_extended_mesh(result.mesh).vertex_links[1]
	assert after.classifications == before.classifications
	assert tuple(sorted(fan.polygon_ids for fan in after.fans)) == tuple(sorted(fan.polygon_ids for fan in before.fans))
	assert result.mesh.getPolygons()[2].tolist() == [1, 5, 5]


def test_legacy_repeated_corner_in_unchanged_neighbor_link_is_preserved():
	mesh = Mesh()
	mesh.m_vertices = np.asarray([[0, 0, 0], [1, 0, 0], [0, 1, 0], [-1, 0, 0],
		[0, -1, 0], [2, 0, 0]], dtype=np.float32)
	mesh.m_faces = np.asarray([[0, 1, 2], [0, 3, 4], [1, 1, 5]], dtype=np.uint32)
	before_link = analyze_extended_mesh(mesh).vertex_links[1]
	assert "malformed_or_unresolved_link" in before_link.classifications
	result = separate_nonmanifold_vertices(mesh, vertex_ids=[0])
	assert result.report.separated_source_vertex_ids == (0,)
	assert result.polygon_source_to_output == (0, 1, 2)
	output_polygons_in_source_ids = [[result.output_to_source[int(vertex)] for vertex in row]
		for row in result.mesh.getPolygons()]
	assert output_polygons_in_source_ids == [row.tolist() for row in mesh.getPolygons()]
	assert result.mesh.getPolygons()[2].tolist() == [1, 1, 5]
	assert np.array_equal(result.mesh.m_vertices, mesh.m_vertices[list(result.output_to_source)])
	assert np.array_equal(mesh.m_vertices[mesh.m_faces], result.mesh.m_vertices[result.mesh.m_faces])
	self_loops = lambda polygons: tuple((pid, corner) for pid, row in enumerate(polygons)
		for corner, vertex in enumerate(row) if int(vertex) == int(row[(corner + 1) % len(row)]))
	assert self_loops(result.mesh.getPolygons()) == self_loops(mesh.getPolygons())
	after_link = analyze_extended_mesh(result.mesh).vertex_links[1]
	assert after_link.classifications == before_link.classifications
	assert tuple(sorted(fan.polygon_ids for fan in after_link.fans)) == tuple(
		sorted(fan.polygon_ids for fan in before_link.fans))


def test_unchanged_defective_neighbor_uses_incident_only_membership(monkeypatch):
	mesh = Mesh()
	mesh.m_vertices = np.asarray([[0, 0, 0], [1, 0, 0], [0, 1, 0], [-1, 0, 0],
		[0, -1, 0], [2, 0, 0]], dtype=np.float32)
	mesh.m_faces = np.asarray([[0, 1, 2], [0, 3, 4], [1, 5, 5]], dtype=np.uint32)
	original = separation_module._topology_summary
	incident_reads = []
	output_polygon_reads = []
	class Counted(tuple):
		def __iter__(self):
			incident_reads.append(1)
			return super().__iter__()
	def counted(polygons, vertex_count):
		summary = original(polygons, vertex_count)
		return SimpleNamespace(**{**vars(summary), "vertex_to_polygons": tuple(
			Counted(ids) if i == 1 else ids for i, ids in enumerate(summary.vertex_to_polygons))})
	original_shell = separation_module._copy_mesh_shell
	def counted_shell(source):
		output = original_shell(source)
		get_polygons = output.getPolygons
		def counted_get_polygons():
			output_polygon_reads.append(1)
			return get_polygons()
		output.getPolygons = counted_get_polygons
		return output
	monkeypatch.setattr(separation_module, "_topology_summary", counted)
	monkeypatch.setattr(separation_module, "_copy_mesh_shell", counted_shell)
	result = separate_nonmanifold_vertices(mesh)
	assert result.report.separated_source_vertex_ids == (0,)
	# Vertex 1 is read only through its incident polygon membership, never by a mesh scan.
	assert len(incident_reads) <= 4
	# Once for the cached constructed collection and once inside local-link analysis.
	assert len(output_polygon_reads) == 2


def test_fault_injection_rejects_incorrect_neighbor_link_edge_correspondence():
	mesh = Mesh()
	mesh.m_vertices = np.asarray([[0, 0, 0], [1, 0, 0], [0, 1, 0], [-1, 0, 0],
		[0, -1, 0], [2, 0, 0]], dtype=np.float32)
	mesh.m_faces = np.asarray([[0, 1, 2], [0, 3, 4], [1, 5, 5]], dtype=np.uint32)
	polygons = tuple(mesh.getPolygons())
	topology = separation_module._topology_summary(polygons, len(mesh.m_vertices))
	links = separation_module._vertex_links(mesh, topology)
	edge_outputs = {edge: edge for edge in topology.edges}
	endpoint_outputs = {edge: {edge[0]: edge[0], edge[1]: edge[1]} for edge in topology.edges}
	endpoint_outputs[(1, 5)][5] = 2
	with pytest.raises(RuntimeError, match="endpoint does not map"):
		separation_module._validate_unchanged_neighbor(1, 1, polygons, polygons,
			topology, topology, links, links, edge_outputs, endpoint_outputs)


def test_high_incidence_edge_membership_is_compared_once(monkeypatch):
	incidence_count = 40
	vertices = [[0, 0, 0], [1, 0, 0]] + [[i, 1 + (i % 3), 0] for i in range(2, incidence_count + 2)]
	polygons = [[0, 1, i] for i in range(2, incidence_count + 2)]
	vertices.extend([[5, 0, 0], [6, 0, 0], [5, 1, 0], [4, 0, 0], [5, -1, 0]])
	base = incidence_count + 2
	polygons.extend([[base, base + 1, base + 2], [base, base + 3, base + 4]])
	mesh = _mesh(vertices, polygons)
	original = separation_module._same_incident_polygon_ids
	checked = []
	def counted(source_incident, output_incident):
		if len(source_incident) == incidence_count:
			checked.append((len(source_incident), len(output_incident)))
		return original(source_incident, output_incident)
	monkeypatch.setattr(separation_module, "_same_incident_polygon_ids", counted)
	result = separate_nonmanifold_vertices(mesh, vertex_ids=[base])
	assert result.report.separated_source_vertex_ids == (base,)
	assert checked == [(incidence_count, incidence_count)]
	assert (0, 1) in analyze_topology(result.mesh).non_manifold_edges
	assert len(result.mesh.getPolygons()) == len(polygons)


def test_source_runtime_state_is_unchanged_on_success_and_validation_failure(monkeypatch):
	mesh = _two_fan_mesh()
	mesh._gpu_uploaded = True
	vertices = mesh.m_vertices.copy()
	faces = mesh.m_faces.copy()
	polygons = tuple(row.copy() for row in mesh.getPolygons())
	result = separate_nonmanifold_vertices(mesh)
	assert result.mesh is not mesh
	assert mesh._gpu_uploaded is True
	assert np.array_equal(mesh.m_vertices, vertices) and np.array_equal(mesh.m_faces, faces)
	assert all(np.array_equal(a, b) for a, b in zip(mesh.getPolygons(), polygons))
	original = separation_module._same_triangle_coordinates
	monkeypatch.setattr(separation_module, "_same_triangle_coordinates", lambda *_: False)
	with pytest.raises(RuntimeError, match="ordered derived triangle coordinates"):
		separate_nonmanifold_vertices(mesh)
	assert mesh._gpu_uploaded is True
	assert np.array_equal(mesh.m_vertices, vertices) and np.array_equal(mesh.m_faces, faces)
	assert all(np.array_equal(a, b) for a, b in zip(mesh.getPolygons(), polygons))


def _two_fan_mesh():
	return _mesh([[0, 0, 0], [1, 0, 0], [0, 1, 0], [-1, 0, 0], [0, -1, 0]],
		[[0, 1, 2], [0, 3, 4]])


@pytest.mark.parametrize("bad_membership", [(), (1, 1), (0,)])
def test_fault_injection_detects_missing_duplicated_or_wrong_fan_assignment(monkeypatch, bad_membership):
	original = separation_module._topology_summary
	calls = 0
	def corrupt(polygons, vertex_count):
		nonlocal calls
		calls += 1
		summary = original(polygons, vertex_count)
		if calls == 2:
			membership = list(summary.vertex_to_polygons)
			membership[5] = bad_membership
			return SimpleNamespace(**{**vars(summary), "vertex_to_polygons": tuple(membership)})
		return summary
	monkeypatch.setattr(separation_module, "_topology_summary", corrupt)
	with pytest.raises(RuntimeError, match="source polygon-to-fan assignment"):
		separate_nonmanifold_vertices(_two_fan_mesh())


def test_fault_injection_detects_unexpected_constructed_coordinate(monkeypatch):
	original = separation_module._copy_mesh_shell
	def corrupt(mesh):
		output = original(mesh)
		invalidate = output._invalidate_render_cache
		def invalidate_and_mutate():
			invalidate()
			output.m_vertices[-1, 0] += 0.25
		output._invalidate_render_cache = invalidate_and_mutate
		return output
	monkeypatch.setattr(separation_module, "_copy_mesh_shell", corrupt)
	with pytest.raises(RuntimeError, match="changed vertex coordinates"):
		separate_nonmanifold_vertices(_two_fan_mesh())


def test_fault_injection_detects_source_edge_incidence_split(monkeypatch):
	original = separation_module._polygon_edge_data
	calls = 0
	def corrupt(polygons):
		nonlocal calls
		calls += 1
		incidence, directions, malformed = original(polygons)
		if calls == 2:
			incidence = {edge: dict(uses) for edge, uses in incidence.items()}
			incidence[(0, 1)].pop(0)
		return incidence, directions, malformed
	monkeypatch.setattr(separation_module, "_polygon_edge_data", corrupt)
	with pytest.raises(RuntimeError, match="source edge polygon incidence changed"):
		separate_nonmanifold_vertices(_two_fan_mesh())


def test_fault_injection_detects_new_neighbor_link_defect(monkeypatch):
	original = separation_module._vertex_links
	calls = 0
	def corrupt(mesh, topology):
		nonlocal calls
		calls += 1
		links = list(original(mesh, topology))
		if calls == 2:
			links[1] = replace(links[1], classifications=("multiple_disconnected_face_fans",))
		return tuple(links)
	monkeypatch.setattr(separation_module, "_vertex_links", corrupt)
	with pytest.raises(RuntimeError, match="neighboring vertex-link defect"):
		separate_nonmanifold_vertices(_two_fan_mesh())


def test_fault_injection_detects_changed_edge_connected_membership(monkeypatch):
	original = separation_module._topology_summary
	calls = 0
	def corrupt(polygons, vertex_count):
		nonlocal calls
		calls += 1
		summary = original(polygons, vertex_count)
		if calls == 2:
			return SimpleNamespace(**{**vars(summary), "components": ((0, 1),)})
		return summary
	monkeypatch.setattr(separation_module, "_topology_summary", corrupt)
	with pytest.raises(RuntimeError, match="component membership"):
		separate_nonmanifold_vertices(_two_fan_mesh())


def test_legacy_triangles_attributes_and_independent_uv_indices_are_copied():
	mesh = Mesh()
	mesh.m_vertices = np.asarray([[0, 0, 0], [1, 0, 0], [0, 1, 0],
		[-1, 0, 0], [0, -1, 0]], dtype=np.float32)
	mesh.m_faces = np.asarray([[0, 1, 2], [0, 3, 4]], dtype=np.uint32)
	mesh.m_vcolors = np.arange(20, dtype=np.float32).reshape((5, 4))
	mesh.m_vnormals = np.arange(15, dtype=np.float32).reshape((5, 3))
	mesh.m_fcolors = np.asarray([[1, 0, 0, 1], [0, 1, 0, 1]], dtype=np.float32)
	mesh.m_fnormals = np.asarray([[0, 0, 1], [0, 0, -1]], dtype=np.float32)
	mesh.m_tcoords = np.asarray([[0, 0], [1, 0], [0, 1], [.2, .2]], dtype=np.float32)
	mesh.m_tindices = np.asarray([[0, 1, 2], [3, 2, 1]], dtype=np.uint32)
	before_vertices = mesh.m_vertices.copy()
	before_polygons = tuple(row.copy() for row in mesh.getPolygons())
	result = separate_nonmanifold_vertices(mesh)
	assert not result.mesh.hasPolygonTopology()
	assert result.mesh.m_vertices.shape == (6, 3)
	assert np.array_equal(result.mesh.m_vcolors[-1], mesh.m_vcolors[0])
	assert np.array_equal(result.mesh.m_vnormals[-1], mesh.m_vnormals[0])
	assert np.array_equal(result.mesh.m_fcolors, mesh.m_fcolors)
	assert np.array_equal(result.mesh.m_fnormals, mesh.m_fnormals)
	assert np.array_equal(result.mesh.m_tcoords, mesh.m_tcoords)
	assert np.array_equal(result.mesh.m_tindices, mesh.m_tindices)
	assert np.array_equal(mesh.m_vertices, before_vertices)
	assert all(np.array_equal(a, b) for a, b in zip(mesh.getPolygons(), before_polygons))
	assert result.report.attribute_preservation_validated


@pytest.mark.parametrize("polygons", [
	[[0, 1, 2], [0, 3, 4]],
	[[0, 1, 2, 3], [0, 4, 5, 6]],
	[[0, 1, 2, 3], [0, 4, 5]],
])
def test_authoritative_triangles_quads_and_mixed_polygons_preserve_triangle_coordinates(polygons):
	coords = [[0, 0, 0], [1, 0, 0], [0, 1, .1], [-1, 1, 0],
		[-1, 0, 0], [0, -1, .2], [1, -1, 0]]
	mesh = _mesh(coords, polygons)
	result = separate_nonmanifold_vertices(mesh)
	assert [len(row) for row in result.mesh.getPolygons()] == [len(row) for row in polygons]
	assert result.report.geometry_invariance_validated
	assert result.report.ordered_triangle_invariance_validated
	assert np.array_equal(mesh.m_vertices[mesh.m_faces], result.mesh.m_vertices[result.mesh.m_faces])
