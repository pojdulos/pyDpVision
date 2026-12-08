"""Canonical conditional completion planning regressions."""

import itertools

import numpy as np
import pytest

from dpVision.mesh import Mesh
from dpVision.meshops import (
	analyze_extended_mesh, analyze_topology, find_nonmanifold_edge_networks,
	plan_nonmanifold_edge_repair,
)


def _mesh(polygons, vertex_count=None):
	if vertex_count is None:
		vertex_count = max((max(row) for row in polygons if row), default=-1) + 1
	vertices = np.asarray([[i, (i * i) % 7, (i * 3) % 5]
		for i in range(vertex_count)], dtype=np.float32)
	return Mesh.createFromPolygons(vertices, polygons)


def _partition(result, edge):
	uses = {}
	for pid, row in enumerate(result.mesh.getPolygons()):
		for a, b in zip(row, np.roll(row, -1)):
			source_edge = tuple(sorted((result.output_to_source[int(a)], result.output_to_source[int(b)])))
			if source_edge == tuple(sorted(edge)):
				uses.setdefault(tuple(sorted((int(a), int(b)))), []).append(pid)
	return tuple(sorted(tuple(sorted(group)) for group in uses.values()))


def _witness():
	return _mesh([[0, 1, 2], [1, 0, 3], [0, 2, 3], [1, 3, 2], [0, 1, 4]], 5)


def _source_incidence(polygons):
	incidence = {}
	for pid, row in enumerate(polygons):
		for corner, a in enumerate(row):
			b = row[(corner + 1) % len(row)]
			edge = tuple(sorted((a, b)))
			uses = incidence.setdefault(edge, {})
			uses[pid] = {a: corner, b: (corner + 1) % len(row)}
	return incidence


def _independent_graph_completion(polygons, selected_edges, forced_partitions):
	"""Reconstruct conditional completion using direct corner graph traversal."""
	incidence = _source_incidence(polygons)
	selected = set(selected_edges)
	forced = {tuple(sorted(edge)): tuple(tuple(sorted(group)) for group in groups)
		for edge, groups in forced_partitions.items()}
	vertices = sorted({vertex for edge in selected for vertex in edge})
	corner_nodes = {vertex: tuple((pid, corner) for pid, row in enumerate(polygons)
		for corner, value in enumerate(row) if value == vertex) for vertex in vertices}
	adjacency = {vertex: {corner: set() for corner in nodes}
		for vertex, nodes in corner_nodes.items()}
	for edge, uses in incidence.items():
		if edge in selected:
			groups = forced.get(edge, ())
			if not groups:
				continue
		else:
			groups = (tuple(sorted(uses)),)
		for group in groups:
			for vertex in edge:
				if vertex not in adjacency or len(group) < 2:
					continue
				first = (group[0], uses[group[0]][vertex])
				for pid in group[1:]:
					other = (pid, uses[pid][vertex])
					adjacency[vertex][first].add(other)
					adjacency[vertex][other].add(first)
	component_ids = {}
	for vertex, graph in adjacency.items():
		unseen = set(graph)
		labels = {}
		label = 0
		while unseen:
			seed = min(unseen)
			stack = [seed]
			unseen.remove(seed)
			while stack:
				node = stack.pop()
				labels[node] = label
				for neighbor in graph[node]:
					if neighbor in unseen:
						unseen.remove(neighbor)
						stack.append(neighbor)
			label += 1
		component_ids[vertex] = labels
	induced = {}
	for edge in selected:
		groups = {}
		for pid, uses in incidence[edge].items():
			signature = tuple(component_ids[v][(pid, uses[v])] for v in edge)
			groups.setdefault(signature, []).append(pid)
		induced[edge] = tuple(sorted(tuple(sorted(group)) for group in groups.values()))
	feasible = all(induced[edge] == forced[edge] for edge in forced)
	feasible &= all(len(group) <= 2 for edge, groups in induced.items()
		if edge not in forced for group in groups)
	return feasible, induced


def _output_source_partitions(result, source_edges):
	actual = {tuple(sorted(edge)): {} for edge in source_edges}
	for pid, row in enumerate(result.mesh.getPolygons()):
		for corner, output_a in enumerate(row):
			output_b = row[(corner + 1) % len(row)]
			source_edge = tuple(sorted((result.output_to_source[int(output_a)],
				result.output_to_source[int(output_b)])))
			if source_edge in actual:
				output_edge = tuple(sorted((int(output_a), int(output_b))))
				actual[source_edge].setdefault(output_edge, []).append(pid)
	return {edge: tuple(sorted(tuple(sorted(group)) for group in groups.values()))
		for edge, groups in actual.items()}


def _assert_conflict_paths(plan, edge, polygon_a, polygon_b):
	diagnostics = dict((item[0], item[2]) for item in plan.failure_reasons)[edge]
	for endpoint in edge:
		paths = [row for row in diagnostics if row[0] == endpoint
			and {row[1], row[2]} == {polygon_a, polygon_b}]
		assert len(paths) == 1 and paths[0][3], (endpoint, diagnostics)


def test_no_nonmanifold_edges_empty_scope_and_deterministic_networks():
	clean = _mesh([[0, 1, 2]])
	assert find_nonmanifold_edge_networks(clean) == ()
	assert plan_nonmanifold_edge_repair(clean).feasible
	assert plan_nonmanifold_edge_repair(clean, selected_edges=[]).selected_edges == ()
	polygons = [[0, 1, 2], [0, 1, 3], [0, 1, 4],
		[1, 5, 6], [1, 5, 7], [1, 5, 8], [15, 16, 17], [15, 16, 18], [15, 16, 19]]
	mesh = _mesh(polygons, 20)
	networks = find_nonmanifold_edge_networks(mesh)
	assert len(networks) == 2
	assert networks == find_nonmanifold_edge_networks(mesh)
	assert networks[0].edge_ids == ((0, 1), (1, 5))
	assert networks[0].vertex_ids == (0, 1, 5)
	assert networks[0].polygon_ids == (0, 1, 2, 3, 4, 5)
	assert networks[0].edge_incidence_counts == (((0, 1), 3), ((1, 5), 3))
	assert networks[1].edge_ids == ((15, 16),)


def test_forced_exact_partition_executes_and_checks_actual_connectivity():
	mesh = _witness()
	plan = plan_nonmanifold_edge_repair(mesh,
		forced_partitions={(1, 0): [[4], [1, 0]]})
	assert plan.feasible
	assert plan.normalized_forced_partitions == (((0, 1), ((0, 1), (4,))),)
	assert plan.executable_partitions == plan.induced_partitions
	result = plan.execute(mesh)
	assert _partition(result, (0, 1)) == ((0, 1), (4,))
	assert result.report.realized_partitions == plan.executable_partitions
	assert result.report.remaining_nonmanifold_edges == ()
	assert plan.predicted_boundary_edge_count == result.report.boundary_edge_count_after


def test_infeasible_forced_singletons_have_paths_and_free_completion_succeeds():
	mesh = _witness()
	forced = plan_nonmanifold_edge_repair(mesh,
		forced_partitions={(0, 1): [[0], [1], [4]]})
	assert not forced.feasible
	assert forced.failing_edges == ((0, 1),)
	assert forced.induced_partitions == (((0, 1), ((0, 1), (4,))),)
	assert forced.pair_count == 1
	assert forced.singleton_count == 1
	base_boundaries = sum(len(uses) == 1 for uses in _source_incidence(
		[tuple(map(int, row)) for row in mesh.getPolygons()]).values())
	assert forced.predicted_boundary_edge_count == base_boundaries + 1
	_assert_conflict_paths(forced, (0, 1), 0, 1)
	free = plan_nonmanifold_edge_repair(mesh)
	assert free.feasible
	assert free.induced_partitions == (((0, 1), ((0, 1), (4,))),)
	assert free.execute(mesh).report.realized_partitions == free.executable_partitions


def test_interacting_forced_and_free_edges_match_independent_graph_and_output_audit():
	polygons = [[0, 1, 2], [1, 0, 3], [0, 2, 3], [1, 3, 2],
		[0, 1, 4], [0, 3, 5], [0, 2, 6]]
	mesh = _mesh(polygons, 7)
	forced = {(0, 1): [[0], [1, 4]]}
	forced_only = plan_nonmanifold_edge_repair(mesh,
		selected_edges=[(0, 1)], forced_partitions=forced)
	assert not forced_only.feasible
	selected = ((0, 1), (0, 2), (0, 3))
	plan = plan_nonmanifold_edge_repair(mesh,
		selected_edges=selected, forced_partitions=forced)
	assert plan.feasible
	assert plan.forced_edges == ((0, 1),)
	assert plan.free_edges == ((0, 2), (0, 3))
	partitions = dict(plan.induced_partitions)
	assert partitions[(0, 1)] == ((0,), (1, 4))
	assert all(len(group) <= 2 for edge in plan.free_edges
		for group in partitions[edge])
	oracle_feasible, oracle_partitions = _independent_graph_completion(
		polygons, selected, forced)
	assert oracle_feasible
	assert oracle_partitions == partitions
	result = plan.execute(mesh)
	assert result.report.realized_partitions == plan.induced_partitions
	actual = _output_source_partitions(result, selected)
	assert actual == partitions
	assert plan.predicted_boundary_edge_count == result.report.boundary_edge_count_after
	assert analyze_topology(result.mesh).non_manifold_edges == ()


def test_free_induced_group_over_two_is_infeasible_for_restricted_scope():
	polygons = [[0, 1, k] for k in range(2, 6)]
	polygons += [[0, k, k + 1] for k in range(2, 5)] + [[0, 5, 2]]
	polygons += [[1, k, k + 1] for k in range(2, 5)] + [[1, 5, 2]]
	plan = plan_nonmanifold_edge_repair(_mesh(polygons, 6), selected_edges=[(0, 1)])
	assert not plan.feasible
	assert plan.induced_partitions == (((0, 1), ((0, 1, 2, 3),)),)
	assert plan.failure_reasons[0][1] == "free_induced_group_exceeds_two"
	_assert_conflict_paths(plan, (0, 1), 0, 1)
	assert plan.executable_partitions == ()


def test_release_forced_partition_is_not_deactivation_and_scope_is_explicit():
	mesh = _witness()
	selected = plan_nonmanifold_edge_repair(mesh, selected_edges=[(0, 1)],
		forced_partitions={(0, 1): [[0], [1], [4]]})
	released = plan_nonmanifold_edge_repair(mesh, selected_edges=[(0, 1)])
	deactivated = plan_nonmanifold_edge_repair(mesh, selected_edges=[])
	assert not selected.feasible
	assert released.feasible and released.forced_edges == () and released.free_edges == ((0, 1),)
	assert deactivated.selected_edges == ()
	assert deactivated.remaining_unselected_nonmanifold_edges == ((0, 1),)
	assert len(deactivated.execute(mesh).report.remaining_nonmanifold_edges) == 1


def test_planned_one_endpoint_split_and_remote_vertex_link_defect_are_reported():
	polygons = [[0, 1, 2], [0, 1, 3], [0, 1, 4],
		[5, 0, 2], [5, 0, 3], [9, 10, 11], [9, 12, 13]]
	mesh = _mesh(polygons, 14)
	plan = plan_nonmanifold_edge_repair(mesh,
		forced_partitions={(0, 1): [[0], [1, 2]]})
	assert plan.feasible
	result = plan.execute(mesh)
	assert len(result.source_to_outputs[0]) == 1
	assert len(result.source_to_outputs[1]) == 2
	links = analyze_extended_mesh(result.mesh).vertex_links
	assert any("multiple_disconnected_face_fans" in link.classifications
		for link in links if result.output_to_source[link.vertex_id] == 9)


def test_unselected_nonmanifold_incidences_are_preserved_and_other_defects_reported():
	polygons = [[0, 1, 2], [0, 1, 3], [0, 1, 4],
		[0, 5, 6], [5, 0, 7], [0, 5, 8]]
	mesh = _mesh(polygons, 9)
	plan = plan_nonmanifold_edge_repair(mesh, selected_edges=[(0, 1)])
	assert plan.feasible
	assert plan.remaining_unselected_nonmanifold_edges == ((0, 5),)
	result = plan.execute(mesh)
	assert len(result.report.remaining_nonmanifold_edges) == 1
	remaining_copies = dict(result.report.source_edge_to_outputs)[(0, 5)]
	assert any(edge in result.report.remaining_nonmanifold_edges for edge in remaining_copies)
	assert _partition(result, (0, 1)) == plan.executable_partitions[0][1]


def test_stale_topology_rejected_but_coordinate_change_is_topologically_compatible():
	mesh = _witness()
	plan = plan_nonmanifold_edge_repair(mesh)
	changed_geometry = _witness()
	changed_geometry.m_vertices[4, 0] += 1
	assert plan.execute(changed_geometry).report.realized_partitions == plan.executable_partitions
	changed_topology = _mesh([[1, 0, 2], [1, 0, 3], [1, 0, 4], [0, 2, 3], [1, 3, 2]], 5)
	with pytest.raises(ValueError, match="topology has changed"):
		plan.execute(changed_topology)


def test_empty_selection_is_immutable_and_invalid_inputs_are_distinct_from_infeasible():
	mesh = _witness()
	vertices = np.array(mesh.m_vertices, copy=True)
	polygons = tuple(tuple(map(int, row)) for row in mesh.getPolygons())
	plan = plan_nonmanifold_edge_repair(mesh, selected_edges=[], forced_partitions={})
	assert plan.feasible and plan.executable_partitions == ()
	assert np.array_equal(vertices, mesh.m_vertices)
	assert polygons == tuple(tuple(map(int, row)) for row in mesh.getPolygons())
	with pytest.raises(TypeError):
		plan_nonmanifold_edge_repair(mesh, selected_edges=[(True, 1)])
	with pytest.raises(ValueError, match="must belong to selected"):
		plan_nonmanifold_edge_repair(mesh, selected_edges=[], forced_partitions={(0, 1): [[0], [1], [4]]})
	with pytest.raises(ValueError, match="not nonmanifold"):
		plan_nonmanifold_edge_repair(_mesh([[0, 1, 2]]), selected_edges=[(0, 1)])
	with pytest.raises(ValueError, match="partition"):
		plan_nonmanifold_edge_repair(mesh, forced_partitions={(0, 1): [[0], [1]]})
	unsupported_uv = _witness()
	unsupported_uv.m_tcoords = np.asarray([[0, 0]], dtype=np.float32)
	with pytest.raises(ValueError, match="without explicit m_tindices"):
		plan_nonmanifold_edge_repair(unsupported_uv)


def test_mixed_polygon_uv_attributes_survive_planned_execution():
	mesh = Mesh.createFromPolygons(
		np.asarray([[i, i % 3, 0] for i in range(6)], dtype=np.float32),
		[[0, 1, 2], [1, 0, 3], [0, 1, 4, 5]])
	mesh.m_tcoords = np.asarray([[0, 0], [1, 0], [0, 1], [1, 1]], dtype=np.float32)
	mesh.m_tindices = np.asarray([[0, 1, 2], [1, 0, 3], [0, 1, 2], [0, 2, 3]], dtype=np.int32)
	mesh.m_vcolors = np.arange(24, dtype=np.float32).reshape((6, 4))
	before_polygons = tuple(tuple(map(int, row)) for row in mesh.getPolygons())
	before_uv = np.array(mesh.m_tcoords, copy=True)
	before_uv_indices = np.array(mesh.m_tindices, copy=True)
	before_colors = np.array(mesh.m_vcolors, copy=True)
	plan = plan_nonmanifold_edge_repair(mesh)
	result = plan.execute(mesh)
	assert tuple(tuple(result.output_to_source[v] for v in row)
		for row in result.mesh.getPolygons()) == before_polygons
	assert np.array_equal(result.mesh.m_tcoords, before_uv)
	assert np.array_equal(result.mesh.m_tindices, before_uv_indices)
	assert np.array_equal(result.mesh.m_vcolors,
		before_colors[np.asarray(result.output_to_source)])
	assert analyze_topology(result.mesh).non_manifold_edges == ()


def test_bounded_independent_corner_assignment_oracle_for_forced_and_free_requests():
	polygons = [[0, 1, 2], [1, 0, 3], [0, 2, 3], [1, 3, 2], [0, 1, 4]]
	mesh = _mesh(polygons, 5)
	# For each request, enumerate independent corner labels at both endpoints.
	# Every preserved source edge imposes equal endpoint labels directly.
	corner_lists = {v: [(pid, ci) for pid, row in enumerate(polygons)
		for ci, value in enumerate(row) if value == v] for v in (0, 1)}
	def partitions(n):
		labels = [0] * n
		def visit(i, maximum):
			if i == n:
				yield tuple(labels)
				return
			for label in range(maximum + 2):
				labels[i] = label
				yield from visit(i + 1, max(maximum, label))
		yield from visit(1, 0)
	requests = [({}, True), ({(0, 1): [[0], [1], [4]]}, False),
		({(0, 1): [[0, 1], [4]]}, True)]
	for forced, expected in requests:
		selected = ((0, 1),)
		found = False
		for labels0, labels1 in itertools.product(partitions(len(corner_lists[0])),
			partitions(len(corner_lists[1]))):
			labels = {v: dict(zip(corner_lists[v], row)) for v, row in
				((0, labels0), (1, labels1))}
			valid = True
			for pid, row in enumerate(polygons):
				for ci, a in enumerate(row):
					b = row[(ci + 1) % len(row)]
					edge = tuple(sorted((a, b)))
					if edge == selected[0]:
						continue
					uses = [(p, c) for p, r in enumerate(polygons) for c, x in enumerate(r)
						if tuple(sorted((x, r[(c + 1) % len(r)]))) == edge]
					if len(uses) > 1:
						for vertex in edge:
							if vertex not in labels:
								continue
							corner_labels = set()
							for p, c in uses:
								row = polygons[p]
								corner = c if row[c] == vertex else (c + 1) % len(row)
								corner_labels.add(labels[vertex][(p, corner)])
							if len(corner_labels) > 1:
								valid = False
				if not valid:
					break
			if not valid:
				continue
			induced = {}
			for pid, row in enumerate(polygons):
				if 0 in row and 1 in row and abs(row.index(0) - row.index(1)) in (1, len(row)-1):
					i0 = row.index(0); i1 = row.index(1)
					induced.setdefault((labels[0][(pid, i0)], labels[1][(pid, i1)]), []).append(pid)
			groups = tuple(sorted(tuple(sorted(g)) for g in induced.values()))
			if forced:
				expected_groups = tuple(sorted(tuple(sorted(g)) for g in forced[(0, 1)]))
				valid = groups == expected_groups
			else:
				valid = all(len(g) <= 2 for g in groups)
			found |= valid
		plan = plan_nonmanifold_edge_repair(mesh, selected_edges=[(0, 1)], forced_partitions=forced)
		assert found is expected
		assert plan.feasible is expected
