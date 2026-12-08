import numpy as np

from dpVision.mesh import Mesh
from dpVision.meshops import analyze_extended_mesh, analyze_topology


def test_duplicate_coordinates_and_polygon_cycles_are_distinct_and_deterministic():
	vertices = [[0, 0, 0], [1, 0, 0], [0, 1, 0], [0, 0, 0], [2, 0, 0], [2, 1, 0]]
	mesh = Mesh.createFromPolygons(vertices, [
		[0, 1, 2], [1, 2, 0], [2, 1, 0], [3, 4, 5], [3, 5, 4]])
	a = analyze_extended_mesh(mesh); b = analyze_extended_mesh(mesh)
	assert a == b
	assert a.duplicate_vertex_groups == ((0, 3),)
	assert a.duplicate_polygon_groups == (((0, 1, 2), (0, 1), (2,)), ((3, 4, 5), (3,), (4,)))


def test_cyclic_duplicate_quad_reports_same_and_reversed_winding():
	mesh = Mesh.createFromPolygons(
		[[0,0,0],[1,0,0],[1,1,0],[0,1,0]],
		[[0,1,2,3],[1,2,3,0],[3,2,1,0]])
	assert analyze_extended_mesh(mesh).duplicate_polygon_groups == (
		((0,1,2,3),(0,1),(2,)),)


def test_nearby_coordinates_and_noncyclic_quad_permutation_are_not_duplicates():
	mesh = Mesh.createFromPolygons(
		[[0,0,0],[1,0,0],[1,1,0],[0,1,0],[0,0,1],[1,0,1],[1,1,1],[0,1,1],
		 [np.nextafter(np.float32(1), np.float32(2)),0,0]],
		[[0,1,2,3],[0,2,1,3],[4,5,6,7]])
	assert mesh.m_vertices[1,0] != mesh.m_vertices[8,0]
	assert abs(float(mesh.m_vertices[1,0] - mesh.m_vertices[8,0])) < 1e-6
	assert analyze_extended_mesh(mesh).duplicate_vertex_groups == ()
	assert analyze_extended_mesh(mesh).duplicate_polygon_groups == ()


def test_vertex_links_distinguish_vertex_only_contact_and_closed_manifold():
	mesh = Mesh.createFromPolygons(
		[[0, 0, 0], [1, 0, 0], [0, 1, 0], [-1, 0, 0], [0, -1, 0], [8, 8, 8]],
		[[0, 1, 2], [0, 3, 4]])
	report = analyze_extended_mesh(mesh)
	assert "multiple_disconnected_face_fans" in report.vertex_links[0].classifications
	assert len(report.vertex_links[0].fans) == 2
	assert report.vertex_links[5].classifications == ("isolated",)


def test_closed_and_open_manifold_vertex_classifications():
	tetra = Mesh.createFromPolygons(
		[[0,0,0],[1,0,0],[0,1,0],[0,0,1]],
		[[0,2,1],[0,1,3],[1,2,3],[2,0,3]])
	assert all(v.classifications == ("interior_manifold",)
		for v in analyze_extended_mesh(tetra).vertex_links)
	open_disk = Mesh.createFromPolygons(
		[[0,0,0],[1,0,0],[0,1,0],[-1,0,0],[0,-1,0]],
		[[0,1,2],[0,2,3],[0,3,4],[0,4,1]])
	classes = tuple(v.classifications for v in analyze_extended_mesh(open_disk).vertex_links)
	assert classes[0] == ("interior_manifold",)
	assert all(classes[i] == ("boundary_manifold",) for i in range(1,5))


def test_disconnected_local_fans_can_belong_to_one_global_edge_component():
	mesh = Mesh.createFromPolygons(
		[[0,0,0],[1,0,0],[0,1,0],[-1,0,0],[0,-1,0],[1,1,1]],
		[[0,1,2],[0,3,4],[1,2,5],[2,3,5],[3,4,5]])
	report = analyze_extended_mesh(mesh)
	assert len(analyze_topology(mesh).components) == 1
	assert report.vertex_links[0].classifications == ("multiple_disconnected_face_fans",)
	assert tuple(f.polygon_ids for f in report.vertex_links[0].fans) == ((0,), (1,))


def test_orientation_propagation_and_quad_quality_provenance():
	mesh = Mesh.createFromPolygons(
		[[0, 0, 0], [1, 0, 0], [1, 1, 0], [0, 1, 0], [2, 0, 0]],
		[[0, 1, 2, 3], [1, 2, 4]])
	report = analyze_extended_mesh(mesh)
	assert report.orientation_groups[0].polygon_ids == (0, 1)
	assert report.orientation_groups[0].reversed_polygon_ids == (1,)
	assert tuple(q.source_polygon_id for q in report.triangle_quality) == (0, 0, 1)
	assert all(q.area > 0 and q.shape_quality > 0 for q in report.triangle_quality)


def test_conflicting_orientation_constraints_are_reported_without_mutation():
	mesh = Mesh.createFromPolygons(
		[[i, i % 2, i % 3] for i in range(6)],
		[[0, 1, 2], [0, 1, 3], [0, 2, 4], [0, 3, 5], [0, 4, 5],
		 [1, 2, 5], [1, 3, 4], [1, 4, 5], [2, 3, 4], [2, 3, 5]])
	before_v = mesh.m_vertices.copy(); before_p = tuple(tuple(x) for x in mesh.getPolygons())
	report = analyze_extended_mesh(mesh)
	assert report.orientation_groups[0].polygon_ids == tuple(range(10))
	assert report.orientation_groups[0].contradictory_edges == ((3,4),(3,5),(4,5))
	assert np.array_equal(mesh.m_vertices, before_v)
	assert tuple(tuple(x) for x in mesh.getPolygons()) == before_p


def test_diagnostics_preserve_geometry_attributes_and_runtime_state():
	mesh = Mesh.createFromPolygons(
		[[0,0,0],[1,0,0],[0,1,0],[0,0,1]],
		[[0,2,1],[0,1,3],[1,2,3],[2,0,3]])
	mesh.m_vcolors = np.arange(16, dtype=np.uint8).reshape(4,4)
	mesh.m_vnormals = np.arange(12, dtype=np.float32).reshape(4,3)
	mesh.m_fcolors = np.arange(16, dtype=np.uint8).reshape(4,4)
	mesh.m_fnormals = np.arange(12, dtype=np.float32).reshape(4,3)
	mesh.vBuf = object(); mesh.iBuf = object(); mesh._gpu_uploaded = True
	arrays = {name: getattr(mesh, name).copy() for name in
		("m_vertices","m_faces","m_vcolors","m_vnormals","m_fcolors","m_fnormals")}
	polygons_before = tuple(tuple(map(int,p)) for p in mesh.getPolygons())
	runtime = (mesh.vBuf, mesh.iBuf, mesh._gpu_uploaded)
	first = analyze_extended_mesh(mesh); second = analyze_extended_mesh(mesh)
	assert first == second
	assert tuple(tuple(map(int,p)) for p in mesh.getPolygons()) == polygons_before
	assert all(np.array_equal(getattr(mesh,name), value) for name,value in arrays.items())
	assert (mesh.vBuf, mesh.iBuf, mesh._gpu_uploaded) == runtime


def test_nonmanifold_edge_and_degenerate_triangle_quality():
	mesh = Mesh.create(
		[[0, 0, 0], [1, 0, 0], [0, 1, 0], [0, -1, 0], [0, 0, 1], [2, 0, 0]],
		[[0, 1, 2], [1, 0, 3], [0, 1, 4], [0, 1, 5]])
	report = analyze_extended_mesh(mesh)
	assert "incident_to_nonmanifold_edge" in report.vertex_links[0].classifications
	assert report.orientation_barrier_edges == ((0, 1),)
	assert all((0, 1) in group.barrier_edges for group in report.orientation_groups)


def test_malformed_two_polygon_nonzero_direction_edge_is_excluded(monkeypatch):
	# Host Mesh rejects repeated polygon vertex IDs, so inject the malformed
	# topology classification on an otherwise valid two-face shared edge.
	from dataclasses import replace
	import dpVision.meshops.extended_diagnostics as extended
	mesh = Mesh.createFromPolygons(
		[[0,0,0],[1,0,0],[0,1,0],[0,-1,0]],
		[[0,1,2],[1,0,3]])
	real_topology = analyze_topology(mesh)
	index = real_topology.edges.index((0,1))
	assert real_topology.edge_to_polygons[index] == (0,1)
	assert all(direction != 0 for direction in real_topology.edge_orientations[index])
	monkeypatch.setattr(extended, "analyze_topology", lambda _mesh:
		replace(real_topology, malformed_polygon_edges=(((0,1),0),)))
	report = extended.analyze_extended_mesh(mesh)
	assert (0,1) in report.orientation_barrier_edges
	assert tuple(group.polygon_ids for group in report.orientation_groups) == ((0,), (1,))
	assert all((0,1) in group.barrier_edges for group in report.orientation_groups)


def test_degenerate_triangle_quality_is_explicitly_invalid():
	mesh = Mesh.create([[0,0,0],[1,0,0],[2,0,0]], [[0,1,2]])
	quality = analyze_extended_mesh(mesh).triangle_quality[0]
	assert quality.degenerate
	assert np.isnan(quality.minimum_angle_degrees)
	assert np.isnan(quality.shape_quality)


def test_triangle_quality_uses_stable_angles_and_separates_quality_from_degeneracy():
	meshes = [
		Mesh.create([[0,0,0],[1,0,0],[0.5,np.sqrt(3)/2,0]], [[0,1,2]]),
		Mesh.create([[0,0,0],[1,0,0],[0,1,0]], [[0,1,2]]),
		Mesh.create([[0,0,0],[1000,0,0],[1000,1,0]], [[0,1,2]]),
		Mesh.create([[0,0,0],[1,0,0],[1,1e-12,0]], [[0,1,2]]),
	]
	q = [analyze_extended_mesh(mesh).triangle_quality[0] for mesh in meshes]
	assert abs(q[0].minimum_angle_degrees - 60) < 1e-5
	assert abs(q[0].shape_quality - 1) < 1e-6
	assert abs(q[1].minimum_angle_degrees - 45) < 1e-5
	assert q[2].minimum_angle_degrees < 0.1 and q[2].shape_quality < q[1].shape_quality
	assert not q[3].degenerate and 0 < q[3].minimum_angle_degrees < 1e-8
	assert q[3].shape_quality > 0


def test_mixed_manifold_and_nonmanifold_regions_have_source_ids():
	vertices = [[0,0,0],[1,0,0],[0,1,0],[0,0,1],[3,0,0],[4,0,0],[3,1,0],[3,-1,0],[3,0,1]]
	polygons = [[0,2,1],[0,1,3],[1,2,3],[2,0,3],[4,5,6],[5,4,7],[4,5,8]]
	report = analyze_extended_mesh(Mesh.createFromPolygons(vertices, polygons))
	assert all(report.vertex_links[i].classifications == ("interior_manifold",) for i in range(4))
	assert "incident_to_nonmanifold_edge" in report.vertex_links[4].classifications
	assert "incident_to_nonmanifold_edge" in report.vertex_links[5].classifications
