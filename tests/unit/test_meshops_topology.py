import numpy as np
import pytest

from dpVision.mesh import Mesh
from dpVision.meshops import analyze_mesh, analyze_topology, trace_boundary_edges


def _planar_vertices(count, isolated=0):
	return np.asarray([[i % 4, i // 4, 0] for i in range(count)], dtype=np.float32)


def test_triangle_quad_mixed_and_no_artificial_quad_diagonal():
	quad = Mesh.createFromPolygons(_planar_vertices(4), [[0, 1, 2, 3]])
	topology = analyze_topology(quad)
	assert topology.edges == ((0, 1), (0, 3), (1, 2), (2, 3))
	assert topology.edge_to_polygons == ((0,),) * 4
	assert len(topology.boundary_edges) == 4
	assert analyze_topology(Mesh.create(_planar_vertices(3), [[0, 1, 2]])).edges == (
		(0, 1), (0, 2), (1, 2))
	mixed = Mesh.createFromPolygons(_planar_vertices(7), [[0, 1, 2], [1, 4, 5, 2]])
	assert analyze_topology(mixed).polygon_adjacency == ((1,), (0,))
	assert analyze_topology(mixed).components == ((0, 1),)

	triangle_report = analyze_mesh(Mesh.create(
		[[0, 0, 0], [2, 0, 0], [0, 2, 0]], [[0, 1, 2]]))
	quad_report = analyze_mesh(Mesh.createFromPolygons(
		[[0, 0, 0], [2, 0, 0], [2, 2, 0], [0, 2, 0]], [[0, 1, 2, 3]]))
	assert triangle_report.degenerate_polygon_ids == ()
	assert quad_report.degenerate_polygon_ids == ()


def test_vertex_only_contact_does_not_connect_polygon_components():
	mesh = Mesh.createFromPolygons(_planar_vertices(6), [[0, 1, 2], [0, 4, 5]])
	topology = analyze_topology(mesh)
	assert topology.vertex_to_polygons[0] == (0, 1)
	assert topology.polygon_adjacency == ((), ())
	assert topology.components == ((0,), (1,))


def test_boundary_loop_open_chain_and_branch_are_reported_separately():
	loop = Mesh.createFromPolygons(_planar_vertices(4), [[0, 1, 2, 3]])
	chains, branches = analyze_topology(loop).boundary_chains()
	assert len(chains) == 1 and chains[0].closed
	assert chains[0].vertices == (0, 1, 2, 3, 0)
	assert not branches

	chains, branches = trace_boundary_edges(((0, 1), (1, 2)))
	assert len(chains) == 1 and not chains[0].closed
	assert set(chains[0].edges) == {(0, 1), (1, 2)}
	assert not branches

	branched = Mesh.create(_planar_vertices(5), [[0, 1, 2], [0, 3, 4]])
	chains, branches = analyze_topology(branched).boundary_chains()
	assert not chains and len(branches) == 1
	assert 0 in branches[0].vertices


def test_boundary_tracer_normalizes_reversed_mixed_and_duplicate_edges():
	expected = trace_boundary_edges(((0, 1), (1, 2), (2, 3)))
	assert expected[0][0].vertices == (0, 1, 2, 3)
	assert expected[0][0].edges == ((0, 1), (1, 2), (2, 3))
	assert trace_boundary_edges(((1, 0), (2, 1))) == trace_boundary_edges(
		((0, 1), (1, 2)))
	assert trace_boundary_edges(((0, 1), (2, 1), (2, 3))) == expected
	assert trace_boundary_edges(((0, 1), (1, 0), (1, 2), (2, 1), (2, 3))) == expected
	loop_chains, loop_branches = trace_boundary_edges(((1, 0), (0, 3), (3, 2), (2, 1)))
	assert len(loop_chains) == 1 and loop_chains[0].closed
	assert loop_chains[0].vertices == (0, 1, 2, 3, 0)
	assert not loop_branches


def test_boundary_tracer_original_reversed_edge_scenario_completes():
	chains, branches = trace_boundary_edges(((1, 0), (2, 1)))
	assert len(chains) == 1
	assert chains[0].vertices == (0, 1, 2)
	assert chains[0].edges == ((0, 1), (1, 2))
	assert not chains[0].closed and not branches


@pytest.mark.parametrize("edges", [((0, 0),), ((0,),), ((0, 1, 2),), ((-1, 0),)])
def test_boundary_tracer_rejects_malformed_edges(edges):
	with pytest.raises(ValueError):
		trace_boundary_edges(edges)


def test_boundary_tracer_rejects_noninteger_endpoint_ids():
	with pytest.raises(TypeError, match="integer vertex IDs"):
		trace_boundary_edges(((0, 1.5),))
	with pytest.raises(TypeError, match="iterable"):
		trace_boundary_edges(None)


def test_nonmanifold_components_isolated_vertices_and_orientation():
	vertices = np.asarray([[0, 0, 0], [1, 0, 0], [0, 1, 0], [0, -1, 0], [0, 0, 1], [5, 5, 5]])
	mesh = Mesh.create(vertices, [[0, 1, 2], [1, 0, 3], [0, 1, 4]])
	topology = analyze_topology(mesh)
	assert topology.non_manifold_edges == ((0, 1),)
	assert topology.components == ((0, 1, 2),)
	assert topology.isolated_vertices == (5,)
	assert topology.inconsistent_orientation_edges == ()
	assert analyze_mesh(mesh).non_manifold_edge_count == 1
	orientation_mesh = Mesh.create(
		[[0, 0, 0], [1, 0, 0], [0, 1, 0], [0, -1, 0]],
		[[0, 1, 2], [0, 1, 3]],
	)
	assert analyze_topology(orientation_mesh).inconsistent_orientation_edges == ((0, 1),)


def test_degenerate_and_empty_reports_distinguish_geometric_from_topological():
	mesh = Mesh.create(
		[[0, 0, 0], [1, 0, 0], [2, 0, 0], [0, 1, 0], [9, 9, 9]],
		[[0, 1, 2], [0, 0, 3]],
	)
	report = analyze_mesh(mesh)
	assert report.repeated_vertex_polygon_ids == (1,)
	assert report.zero_area_polygon_ids == (0,)
	assert report.degenerate_polygon_ids == (0, 1)
	assert report.isolated_vertex_count == 1
	empty = analyze_mesh(Mesh.createFromPolygons(_planar_vertices(2), []))
	assert empty.polygon_count == empty.edge_count == empty.degenerate_polygon_count == 0
	assert empty.isolated_vertex_count == 2


def test_local_area_tolerance_handles_small_polygons_and_distant_isolated_vertices():
	mesh = Mesh.create(
		[[0, 0, 0], [1e-6, 0, 0], [0, 1e-6, 0], [2e-6, 0, 0], [1e8, 1e8, 1e8]],
		[[0, 1, 2], [0, 1, 3]],
	)
	report = analyze_mesh(mesh)
	assert report.zero_area_polygon_ids == (1,)
	assert report.degenerate_polygon_ids == (1,)
	assert report.isolated_vertex_count == 1


@pytest.mark.parametrize("tolerance", [float("nan"), float("inf"), float("-inf"), -1.0])
def test_analyze_mesh_rejects_nonfinite_or_negative_area_tolerance(tolerance):
	mesh = Mesh.create([[0, 0, 0], [1, 0, 0], [0, 1, 0]], [[0, 1, 2]])
	with pytest.raises(ValueError, match="finite and nonnegative"):
		analyze_mesh(mesh, relative_area_tolerance=tolerance)


def test_analyze_mesh_rejects_nonnumeric_area_tolerance():
	mesh = Mesh.create([[0, 0, 0], [1, 0, 0], [0, 1, 0]], [[0, 1, 2]])
	with pytest.raises(TypeError, match="finite nonnegative number"):
		analyze_mesh(mesh, relative_area_tolerance="small")


def test_legacy_repeated_edge_traversal_is_malformed_not_duplicate_incidence():
	degenerate = Mesh.create(
		[[0, 0, 0], [1, 0, 0], [0, 1, 0]], [[0, 1, 0]])
	topology = analyze_topology(degenerate)
	assert topology.edges == ((0, 1),)
	assert topology.edge_to_polygons == ((0,),)
	assert topology.non_manifold_edges == ()
	assert topology.polygon_adjacency == ((),)
	assert topology.components == ((0,),)
	assert topology.edge_orientations == ((0,),)
	assert topology.malformed_polygon_edges == (((0, 1), 0),)

	three_polygons = Mesh.create(
		[[0, 0, 0], [1, 0, 0], [0, 1, 0], [0, -1, 0], [0, 0, 1]],
		[[0, 1, 0], [0, 1, 2], [1, 0, 3], [0, 1, 4]],
	)
	topology = analyze_topology(three_polygons)
	assert topology.edge_to_polygons[0] == (0, 1, 2, 3)
	assert topology.non_manifold_edges == ((0, 1),)
	assert topology.polygon_adjacency[0] == (1, 2, 3)
	assert topology.inconsistent_orientation_edges == ()


def test_analysis_is_deterministic_read_only_and_scales_to_regular_quad_grid():
	width = 80
	vertices = np.asarray([[x, y, 0] for y in range(width) for x in range(width)], dtype=np.float32)
	polygons = []
	for y in range(width - 1):
		for x in range(width - 1):
			a = y * width + x
			polygons.append((a, a + 1, a + width + 1, a + width))
	mesh = Mesh.createFromPolygons(vertices, polygons)
	vertices_before = mesh.m_vertices.copy()
	polygons_before = tuple(row.copy() for row in mesh.getPolygons())
	first, second = analyze_topology(mesh), analyze_topology(mesh)
	assert first == second
	assert len(first.components) == 1 and len(first.components[0]) == (width - 1) ** 2
	assert len(first.edges) == 2 * width * (width - 1)
	assert len(first.boundary_edges) == 4 * (width - 1)
	assert np.array_equal(mesh.m_vertices, vertices_before)
	assert all(np.array_equal(a, b) for a, b in zip(mesh.getPolygons(), polygons_before))
