import numpy as np
import pytest
from collections import defaultdict, deque

from dpVision.mesh import Mesh
from dpVision.meshops import analyze_topology, segment_mesh_by_edge_barriers


def test_barrier_blocks_authoritative_shared_edge_and_reports_incidence():
	mesh = Mesh.create([[0, 0, 0], [1, 0, 0], [0, 1, 0], [1, 1, 0]],
		[[0, 1, 2], [1, 3, 2]])
	mesh.m_vcolors = np.arange(16, dtype=np.uint8).reshape(4, 4)
	mesh.m_vnormals = np.arange(12, dtype=np.float32).reshape(4, 3)
	mesh.m_fcolors = np.arange(8, dtype=np.uint8).reshape(2, 4)
	mesh.m_fnormals = np.arange(6, dtype=np.float32).reshape(2, 3)
	mesh.m_tcoords = np.arange(8, dtype=np.float32).reshape(4, 2)
	mesh.m_tindices = np.asarray([[0, 1, 2], [1, 3, 2]], dtype=np.uint32)
	before = (mesh.m_vertices.copy(), tuple(row.copy() for row in mesh.getPolygons()))
	attributes_before = {name: getattr(mesh, name).copy() for name in
		("m_vcolors", "m_vnormals", "m_fcolors", "m_fnormals", "m_tcoords", "m_tindices")}
	result = segment_mesh_by_edge_barriers(mesh, [(2, 1), (1, 2)])
	assert result.regions == ((0,), (1,))
	assert result.polygon_to_region == (0, 1)
	assert result.barrier_edges == ((1, 2),)
	assert result.barrier_incidence[0].polygon_ids == (0, 1)
	assert result.barrier_incidence[0].region_ids == (0, 1)
	assert result.source_component_count == 1
	assert np.array_equal(mesh.m_vertices, before[0])
	assert all(np.array_equal(a, b) for a, b in zip(mesh.getPolygons(), before[1]))
	assert all(np.array_equal(getattr(mesh, name), value) for name, value in attributes_before.items())
	assert segment_mesh_by_edge_barriers(mesh, []).regions == analyze_topology(mesh).components


def test_quads_mixed_edges_and_nonmanifold_incidence():
	quads = Mesh.createFromPolygons(
		[[x, y, 0] for y in range(2) for x in range(3)],
		[[0, 1, 4, 3], [1, 2, 5, 4]])
	assert segment_mesh_by_edge_barriers(quads, [(1, 4)]).regions == ((0,), (1,))
	with pytest.raises(ValueError, match="absent"):
		segment_mesh_by_edge_barriers(quads, [(0, 4)])
	mixed = Mesh.createFromPolygons(
		[[0, 0, 0], [1, 0, 0], [0, 1, 0], [1, 1, 0], [2, 1, 0]],
		[[0, 1, 2], [1, 3, 4, 2]])
	assert segment_mesh_by_edge_barriers(mixed, [(1, 2)]).regions == ((0,), (1,))
	nm = Mesh.create([[0,0,0],[1,0,0],[0,1,0],[0,-1,0],[0,0,1],[1,1,1]],
		[[0,1,2],[1,0,3],[0,1,4],[1,0,5]])
	open_result = segment_mesh_by_edge_barriers(nm, [])
	blocked = segment_mesh_by_edge_barriers(nm, [(1,0)])
	assert open_result.regions == ((0,1,2,3),)
	assert blocked.regions == ((0,), (1,), (2,), (3,))
	assert blocked.barrier_incidence[0].polygon_ids == (0,1,2,3)


def test_validation_and_empty_mesh():
	empty = Mesh.createFromPolygons(np.empty((0, 3)), [])
	assert segment_mesh_by_edge_barriers(empty, []).regions == ()
	mesh = Mesh.create([[0,0,0],[1,0,0],[0,1,0]], [[0,1,2]])
	assert segment_mesh_by_edge_barriers(mesh, []).regions == ((0,),)
	assert segment_mesh_by_edge_barriers(mesh, [(np.int64(0), np.int32(1))]).regions == ((0,),)
	assert segment_mesh_by_edge_barriers(mesh, [(1, 0)]).barrier_edges == ((0, 1),)
	for edges, error in [(None, TypeError), ([None], TypeError), ([(0,)], ValueError),
		([(0, 0)], ValueError), ([(-1, 0)], ValueError), ([(0, 9)], ValueError),
		([(0, 1.5)], TypeError), ([(True, 1)], TypeError), ([(1, 9)], ValueError)]:
		with pytest.raises(error):
			segment_mesh_by_edge_barriers(mesh, edges)


def _reference_regions(polygons, barriers):
	"""Independent edge-incidence and BFS oracle for small polygon fixtures."""
	incidence = defaultdict(list)
	for polygon_id, polygon in enumerate(polygons):
		for i, a in enumerate(polygon):
			b = polygon[(i + 1) % len(polygon)]
			if a != b:
				incidence[tuple(sorted((int(a), int(b))))].append(polygon_id)
	adjacency = [set() for _ in polygons]
	for edge, incident in incidence.items():
		if edge not in barriers:
			for a in incident:
				adjacency[a].update(b for b in incident if a != b)
	seen, regions = set(), []
	for start in range(len(polygons)):
		if start in seen:
			continue
		queue, component = deque([start]), []
		seen.add(start)
		while queue:
			current = queue.popleft(); component.append(current)
			for neighbor in adjacency[current]:
				if neighbor not in seen:
					seen.add(neighbor); queue.append(neighbor)
		regions.append(tuple(sorted(component)))
	return tuple(regions)


def test_seeded_barrier_subsets_match_independent_bfs_and_properties():
	width = 4
	vertices = [[x, y, 0] for y in range(width) for x in range(width)]
	polygons = []
	for y in range(width - 1):
		for x in range(width - 1):
			a = y * width + x
			polygons.extend(((a, a + 1, a + width + 1),
				(a, a + width + 1, a + width)))
	mesh = Mesh.create(vertices, polygons)
	topology = analyze_topology(mesh)
	rng = np.random.default_rng(3900)
	prior_partitions = []
	selection = set()
	selections = [()]
	for _ in range(30):
		selection.update(edge for edge in topology.edges if rng.random() < 0.15)
		selections.append(tuple(sorted(selection)))
	selections.append(tuple(topology.edges))
	for selection in selections:
		blocked = set(selection)
		result = segment_mesh_by_edge_barriers(mesh, selection)
		assert result.regions == _reference_regions(polygons, blocked)
		assert sorted(p for region in result.regions for p in region) == list(range(len(polygons)))
		assert all(all(result.polygon_to_region[p] == rid for p in region)
			for rid, region in enumerate(result.regions))
		assert all(len({result.polygon_to_region[p] for p in incident}) == 1
			for edge, incident in zip(topology.edges, topology.edge_to_polygons) if edge not in blocked)
		current = [set(region) for region in result.regions]
		if prior_partitions:
			earlier = prior_partitions[-1]
			assert all(not (a & b) or b <= a for a in earlier for b in current)
		prior_partitions.append(current)


def test_nonseparating_closed_barrier_on_triangulated_torus():
	count = 12
	vertices = []
	for u in range(count):
		for v in range(count):
			angle_u, angle_v = 2*np.pi*u/count, 2*np.pi*v/count
			radius = 3 + np.cos(angle_v)
			vertices.append((radius*np.cos(angle_u), radius*np.sin(angle_u), np.sin(angle_v)))
	polygons = []
	for u in range(count):
		for v in range(count):
			a = u*count+v; b=((u+1)%count)*count+v
			c=((u+1)%count)*count+(v+1)%count; d=u*count+(v+1)%count
			polygons.extend(((a,b,c),(a,c,d)))
	mesh = Mesh.create(vertices, polygons)
	barrier = tuple(tuple(sorted((u*count, ((u+1)%count)*count))) for u in range(count))
	result = segment_mesh_by_edge_barriers(mesh, barrier)
	assert len(barrier) == count
	assert result.regions == (tuple(range(len(polygons))),)
	assert all(len(record.region_ids) == 1 for record in result.barrier_incidence)


def test_shared_multiple_edges_vertex_contact_coincident_edges_and_isolated_vertices():
	# Two polygons share three topological edges; blocking only one leaves the others connected.
	multiple = Mesh.create([[0,0,0],[1,0,0],[0,1,0]], [[0,1,2],[2,1,0]])
	assert segment_mesh_by_edge_barriers(multiple, [(0,1)]).regions == ((0,1),)
	assert segment_mesh_by_edge_barriers(multiple, [(0,1),(1,2),(0,2)]).regions == ((0,), (1,))

	# Vertex contact and coordinate coincidence do not create polygon adjacency.
	vertex_only = Mesh.create([[0,0,0],[1,0,0],[0,1,0],[-1,0,0],[0,-1,0]],
		[[0,1,2],[0,3,4]])
	assert segment_mesh_by_edge_barriers(vertex_only, []).regions == ((0,), (1,))
	coincident = Mesh.create([[0,0,0],[1,0,0],[0,1,0],[0,0,0],[1,0,0],[0,-1,0]],
		[[0,1,2],[4,3,5]])
	assert segment_mesh_by_edge_barriers(coincident, [(0,1)]).regions == ((0,), (1,))

	isolated = Mesh.create([[0,0,0],[1,0,0],[0,1,0],[8,8,8]], [[0,1,2]])
	assert segment_mesh_by_edge_barriers(isolated, []).regions == ((0,),)


def test_nonmanifold_barrier_alternative_path_and_repeated_edge_traversal():
	# Four faces meet on (0,1), while a second shared edge keeps faces 0 and 1 connected.
	mesh = Mesh.create([[0,0,0],[1,0,0],[0,1,0],[0,-1,0],[0,0,1],[1,1,0]],
		[[0,1,2],[1,0,3],[0,1,4],[1,0,5],[0,2,1]])
	result = segment_mesh_by_edge_barriers(mesh, [(0,1)])
	assert result.regions == _reference_regions(mesh.getPolygons(), {(0,1)})
	assert result.polygon_to_region[0] == result.polygon_to_region[4]

	# A repeated traversal contributes one polygon incidence to an undirected edge.
	repeated = Mesh.create([[0,0,0],[1,0,0],[0,1,0],[0,-1,0]],
		[[0,1,2],[1,0,3]])
	# Legacy triangle topology permits malformed repeated traversal; preserve the
	# authoritative edge incidence rule of one polygon per undirected edge.
	repeated._faces[0] = (0,1,0)
	assert segment_mesh_by_edge_barriers(repeated, []).regions == ((0,1),)
	assert segment_mesh_by_edge_barriers(repeated, [(0,1)]).regions == ((0,), (1,))


def test_disconnected_components_winding_and_barrier_order_independence():
	vertices = [[0,0,0],[1,0,0],[0,1,0],[3,0,0],[4,0,0],[3,1,0],[9,9,9]]
	polygons = [[0,1,2],[1,3,2],[3,4,5]]
	mesh = Mesh.create(vertices, polygons)
	barriers = [(1,2)]
	expected = segment_mesh_by_edge_barriers(mesh, barriers).regions
	assert expected == ((0,), (1,), (2,))
	assert segment_mesh_by_edge_barriers(mesh, list(reversed(barriers))).regions == expected
	reversed_mesh = Mesh.create(vertices, [row[::-1] for row in polygons])
	assert segment_mesh_by_edge_barriers(reversed_mesh, barriers).regions == expected


def test_open_closed_and_branching_barrier_networks_separate_regions():
	# Open dual cut through a 2x2 quad patch.
	quads = Mesh.createFromPolygons([[x,y,0] for y in range(3) for x in range(3)],
		[[0,1,4,3],[1,2,5,4],[3,4,7,6],[4,5,8,7]])
	open_cut = [(1,4),(4,7)]
	assert len(segment_mesh_by_edge_barriers(quads, open_cut).regions) == 2

	# Closed perimeter of a central vertex and a branching barrier star.
	fan = Mesh.create([[0,0,0],[1,0,0],[0,1,0],[-1,0,0],[0,-1,0]],
		[[0,1,2],[0,2,3],[0,3,4],[0,4,1]])
	closed = [(0,1),(0,2),(0,3),(0,4)]
	assert len(segment_mesh_by_edge_barriers(fan, closed).regions) == 4
	branching = [(0,1),(0,2),(0,3)]
	assert len(segment_mesh_by_edge_barriers(fan, branching).regions) == 3


def test_bfs_oracle_on_several_deterministic_source_topologies():
	fixtures = [
		([[0,0,0],[1,0,0],[1,1,0],[0,1,0],[2,0,0],[2,1,0]],
		 [[0,1,2,3],[1,4,5,2]]),
		([[0,0,0],[1,0,0],[0,1,0],[0,-1,0],[0,0,1],[2,2,2]],
		 [[0,1,2],[1,0,3],[0,1,4]]),
		([[0,0,0],[1,0,0],[0,1,0],[3,0,0],[4,0,0],[3,1,0]],
		 [[0,1,2],[3,4,5]]),
	]
	rng = np.random.default_rng(3901)
	for vertices, polygons in fixtures:
		mesh = Mesh.createFromPolygons(vertices, polygons)
		edges = analyze_topology(mesh).edges
		selections = [(), tuple(edges)]
		selections.extend(tuple(edge for edge in edges if rng.random() < probability)
			for probability in (0.2, 0.5, 0.8) for _ in range(8))
		for selection in selections:
			assert segment_mesh_by_edge_barriers(mesh, selection).regions == _reference_regions(
				polygons, set(selection))
