"""Controlled nonmanifold edge separation regressions."""

import itertools
import random
import numpy as np
import pytest

from dpVision.mesh import Mesh
from dpVision.meshops import (
	EdgeSeparationError, analyze_extended_mesh, analyze_topology,
	separate_nonmanifold_edges, separate_nonmanifold_vertices,
)


def _mesh(polygons, vertex_count=None):
	if vertex_count is None:
		vertex_count = max((max(row) for row in polygons if row), default=-1) + 1
	vertices = np.asarray([[i, (i * i) % 7, (i * 3) % 5] for i in range(vertex_count)], dtype=np.float32)
	return Mesh.createFromPolygons(vertices, polygons)


def _output_partition(result, edge, source_polygons):
	groups = {}
	for pid in source_polygons:
		row = result.mesh.getPolygons()[pid]
		pair = tuple(sorted(int(value) for value in row if result.output_to_source[int(value)] in edge))
		groups.setdefault(pair, []).append(pid)
	return tuple(sorted(tuple(sorted(group)) for group in groups.values()))


def _polygons(mesh):
	return tuple(tuple(map(int, row)) for row in mesh.getPolygons())


def test_basic_two_plus_one_partition_preserves_polygons_and_creates_boundary():
	mesh = _mesh([[0, 1, 2], [1, 0, 3], [0, 1, 4]])
	source_vertices = np.array(mesh.m_vertices, copy=True)
	source_polygons = _polygons(mesh)
	result = separate_nonmanifold_edges(mesh, edge_partitions={(0, 1): [[0, 1], [2]]})
	assert _output_partition(result, (0, 1), range(3)) == ((0, 1), (2,))
	assert result.report.new_boundary_edges
	assert tuple(tuple(result.output_to_source[v] for v in row) for row in _polygons(result.mesh)) == _polygons(mesh)
	assert result.report.polygon_invariance_validated
	assert result.report.geometry_invariance_validated
	assert np.array_equal(mesh.m_vertices, source_vertices)
	assert _polygons(mesh) == source_polygons


def test_partition_can_split_only_one_endpoint():
	mesh = _mesh([[0, 1, 2], [0, 1, 3], [0, 1, 4], [5, 0, 2], [5, 0, 3]], 6)
	result = separate_nonmanifold_edges(mesh, edge_partitions={(0, 1): [[0], [1, 2]]})
	assert _output_partition(result, (0, 1), range(3)) == ((0,), (1, 2))
	assert len(result.source_to_outputs[1]) > 1
	assert len(result.source_to_outputs[0]) == 1
	links = analyze_extended_mesh(result.mesh).vertex_links
	assert links[0].classifications == ("boundary_manifold",)
	assert links[1].classifications == ("boundary_manifold",)


def test_unselected_nonmanifold_edge_sharing_selected_endpoint_is_preserved():
	polygons = [[0, 1, 2], [0, 1, 3], [0, 1, 4],
		[0, 5, 6], [5, 0, 7], [0, 5, 8]]
	result = separate_nonmanifold_edges(_mesh(polygons, 9), edge_partitions={(0, 1): [[0], [1, 2]]})
	mapped = dict(result.report.source_edge_to_outputs)[(0, 5)]
	assert len(mapped) == 1
	assert _edge_incident_polygons(result.mesh, mapped[0]) == {3, 4, 5}
	assert len(result.report.remaining_nonmanifold_edges) == 1


def test_nonincident_polygon_corner_propagates_and_order_is_deterministic():
	polygons = [[0, 1, 2], [0, 1, 3], [0, 1, 4], [5, 0, 4]]
	first = separate_nonmanifold_edges(_mesh(polygons, 6), edge_partitions={(0, 1): [[0, 1], [2]]})
	second = separate_nonmanifold_edges(_mesh(polygons, 6), edge_partitions={(1, 0): [[2], [1, 0]]})
	assert _polygons(first.mesh) == _polygons(second.mesh)
	assert first.source_to_outputs == second.source_to_outputs
	rows = _polygons(first.mesh)
	assert rows[2][0] == rows[3][1]
	assert rows[2][0] != rows[0][0]
	assert first.output_to_source[rows[2][0]] == 0
	mapped = dict(first.report.source_edge_to_outputs)[(0, 4)]
	assert len(mapped) == 1
	assert _edge_incident_polygons(first.mesh, mapped[0]) == {2, 3}
	# Reassigning only selected-edge incident polygons would leave polygon 3 at ID 0.
	assert rows[3][1] != 0


def test_propagation_crosses_a_genuine_two_edge_chain():
	polygons = [[0, 1, 2], [0, 1, 3], [0, 1, 4], [4, 0, 5], [5, 0, 6]]
	result = separate_nonmanifold_edges(_mesh(polygons, 7), edge_partitions={(0, 1): [[0, 1], [2]]})
	rows = _polygons(result.mesh)
	assert rows[2][0] == rows[3][1] == rows[4][1]
	assert rows[2][0] != rows[0][0]
	for edge, pids in (((0, 4), {2, 3}), ((0, 5), {3, 4})):
		mapped = dict(result.report.source_edge_to_outputs)[edge]
		assert len(mapped) == 1
		assert _edge_incident_polygons(result.mesh, mapped[0]) == pids


def _edge_incident_polygons(mesh, edge):
	key = tuple(sorted(edge))
	return {pid for pid, row in enumerate(mesh.getPolygons())
		if any(tuple(sorted((int(row[i]), int(row[(i + 1) % len(row)])))) == key
			for i in range(len(row)))}


def test_tetrahedron_bridge_is_rejected_with_labeled_paths_at_both_endpoints():
	vertices = [[0, 0, 0], [2, 0, 0], [1, 1, 0], [1, 0, 1], [1, -1, 0]]
	mesh = Mesh.createFromPolygons(np.asarray(vertices, dtype=np.float32),
		[[0, 1, 2], [1, 0, 3], [0, 2, 3], [1, 3, 2], [0, 1, 4]])
	with pytest.raises(EdgeSeparationError) as caught:
		separate_nonmanifold_edges(mesh, edge_partitions={(0, 1): [[0], [1, 4]]})
	bridges = caught.value.diagnostics
	assert {bridge[0] for bridge in bridges} == {0, 1}
	assert all(bridge[1:3] == (0, 1) and bridge[3] for bridge in bridges)
	labels = {step[2][0] for bridge in bridges for step in bridge[3]}
	assert labels <= {"preserved_edge", "selected_group"}
	assert "preserved_edge" in labels
	accepted = separate_nonmanifold_edges(mesh, edge_partitions={(0, 1): [[0, 1], [4]]})
	assert _output_partition(accepted, (0, 1), (0, 1, 4)) == ((0, 1), (4,))


def test_three_selected_edges_sharing_vertex_are_solved_together():
	polygons = [[0, 1, 2], [0, 2, 3], [0, 3, 1], [0, 1, 4], [0, 2, 5], [0, 3, 6]]
	parts = {(0, 1): [[0, 3], [2]], (0, 2): [[0, 1], [4]], (0, 3): [[1, 2], [5]]}
	vertices = [[0, 0, 0], [1, 0, 0], [0, 1, 0], [0, -1, 0],
		[0, 0, 1], [1, 1, 1], [-1, -1, 1]]
	result = separate_nonmanifold_edges(Mesh.createFromPolygons(
		np.asarray(vertices, dtype=np.float32), polygons), edge_partitions=parts)
	permuted_parts = dict(reversed(tuple(parts.items())))
	permuted_parts = {edge: list(reversed(groups)) for edge, groups in permuted_parts.items()}
	permuted = separate_nonmanifold_edges(Mesh.createFromPolygons(
		np.asarray(vertices, dtype=np.float32), polygons), edge_partitions=permuted_parts)
	assert _polygons(result.mesh) == _polygons(permuted.mesh)
	assert result.report.requested_partitions == permuted.report.requested_partitions
	assert len(result.report.realized_partitions) == 3
	assert result.report.realized_partitions == tuple(sorted((edge,
		tuple(sorted(tuple(sorted(group)) for group in groups))) for edge, groups in parts.items()))


@pytest.mark.parametrize("incidence", [3, 4, 6])
def test_even_odd_and_high_incidence(incidence):
	polygons = [[0, 1, i + 2] for i in range(incidence)]
	groups = [[i] for i in range(incidence)]
	result = separate_nonmanifold_edges(_mesh(polygons), edge_partitions={(0, 1): groups})
	assert _output_partition(result, (0, 1), range(incidence)) == tuple(tuple([i]) for i in range(incidence))


def test_multiple_independent_edges_and_unrelated_nonmanifold_defect_are_preserved():
	polygons = [[0, 1, 2], [0, 1, 3], [0, 1, 4], [5, 6, 7], [5, 6, 8], [5, 6, 9],
		[10, 11, 12], [10, 11, 13], [10, 11, 14]]
	before = analyze_topology(_mesh(polygons, 15))
	parts = {(0, 1): [[0], [1, 2]], (5, 6): [[3, 4], [5]]}
	result = separate_nonmanifold_edges(_mesh(polygons, 15), edge_partitions=parts)
	assert (10, 11) in result.report.remaining_nonmanifold_edges
	assert len(result.report.remaining_nonmanifold_edges) == 1


def test_mixed_quad_attributes_and_unreferenced_vertices_are_retained():
	mesh = _mesh([[0, 1, 2, 3], [0, 1, 4], [1, 0, 5], [0, 1, 6]], 8)
	mesh.label = "edge separation fixture"
	mesh.description = "metadata preservation"
	mesh.m_vcolors = np.arange(32, dtype=np.uint8).reshape(8, 4)
	mesh.m_vnormals = np.arange(24, dtype=np.float32).reshape(8, 3)
	mesh.m_fcolors = np.arange(20, dtype=np.uint8).reshape(5, 4)
	mesh.m_tcoords = np.arange(30, dtype=np.float32).reshape(15, 2)
	mesh.m_tindices = np.arange(15, dtype=np.uint32).reshape(5, 3)
	result = separate_nonmanifold_edges(mesh, edge_partitions={(0, 1): [[0, 1], [2], [3]]})
	assert result.mesh.hasPolygonTopology()
	assert len(result.mesh.m_vertices) > len(mesh.m_vertices)
	assert np.array_equal(result.mesh.m_vertices[-1], mesh.m_vertices[result.output_to_source[-1]])
	assert np.array_equal(result.mesh.m_vcolors, mesh.m_vcolors[np.asarray(result.output_to_source)])
	assert np.array_equal(result.mesh.m_fcolors, mesh.m_fcolors)
	assert np.array_equal(result.mesh.m_tindices, mesh.m_tindices)
	assert result.mesh.label == mesh.label
	assert result.mesh.description == mesh.description
	assert len(result.mesh.getPolygons()[0]) == 4
	assert np.array_equal(result.mesh.m_faces[:2], mesh.m_faces[:2])


def test_empty_selection_returns_detached_identity_and_vertex_operation_remains_separate():
	mesh = _mesh([[0, 1, 2], [0, 1, 3], [0, 1, 4]])
	result = separate_nonmanifold_edges(mesh, edge_partitions={})
	assert result.mesh is not mesh
	assert _polygons(result.mesh) == _polygons(mesh)
	assert result.source_to_outputs == tuple((i,) for i in range(len(mesh.m_vertices)))
	vertex_result = separate_nonmanifold_vertices(result.mesh, vertex_ids=[])
	assert vertex_result.mesh is not result.mesh
	assert _output_partition(vertex_result, (0, 1), range(3)) == ((0, 1, 2),)


def test_free_components_at_affected_vertices_split_but_unaffected_vertices_do_not():
	polygons = [[0, 1, 2], [0, 1, 3], [0, 1, 4], [0, 5, 6],
		[7, 8, 9], [7, 10, 11]]
	result = separate_nonmanifold_edges(_mesh(polygons, 12), edge_partitions={(0, 1): [[0], [1, 2]]})
	assert len(result.source_to_outputs[0]) == 3
	assert result.source_to_outputs[7] == (7,)


def test_later_vertex_separation_does_not_undo_selected_edge_partition():
	polygons = [[0, 1, 2], [0, 1, 3], [0, 1, 4], [5, 6, 7], [5, 8, 9]]
	result = separate_nonmanifold_edges(_mesh(polygons, 10), edge_partitions={(0, 1): [[0], [1, 2]]})
	assert "multiple_disconnected_face_fans" in analyze_extended_mesh(result.mesh).vertex_links[5].classifications
	vertex_result = separate_nonmanifold_vertices(result.mesh, vertex_ids=[5])
	assert _output_partition(vertex_result, (0, 1), range(3)) == ((0,), (1, 2))
	assert vertex_result.report.separated_source_vertex_ids == (5,)


def test_infeasible_batch_returns_no_partial_result_and_leaves_source_unchanged():
	polygons = [[0, 1, 2], [1, 0, 3], [0, 2, 3], [1, 3, 2], [0, 1, 4],
		[5, 6, 7], [5, 6, 8], [5, 6, 9]]
	mesh = _mesh(polygons, 10)
	before = _polygons(mesh)
	with pytest.raises(EdgeSeparationError):
		separate_nonmanifold_edges(mesh, edge_partitions={
			(0, 1): [[0], [1, 4]], (5, 6): [[5], [6, 7]]})
	assert _polygons(mesh) == before


@pytest.mark.parametrize("parts", [
	{(0, 1): [[0], [1]]}, {(0, 1): [[0], [1, 2], [2]]},
	{(0, 1): [[0], [1, 2, 3]]}, {(0, 1): [[0, 1, 2]]},
	{(0, 1): [[0], [1, 2]], (1, 0): [[0, 1], [2]]},
	{(0, 9): [[0], [1, 2]]},
])
def test_invalid_partition_is_explicit(parts):
	with pytest.raises((TypeError, ValueError)):
		separate_nonmanifold_edges(_mesh([[0, 1, 2], [0, 1, 3], [0, 1, 4]]), edge_partitions=parts)


def test_manifold_edge_is_not_accepted_as_a_separation_target():
	mesh = _mesh([[0, 1, 2], [1, 0, 3]])
	with pytest.raises(ValueError, match="not nonmanifold"):
		separate_nonmanifold_edges(mesh, edge_partitions={(0, 1): [[0], [1]]})


def test_quad_internal_fan_diagonal_is_not_a_source_polygon_edge():
	polygons = [[0, 1, 2, 3], [0, 2, 4], [2, 0, 5]]
	mesh = _mesh(polygons, 6)
	topology = analyze_topology(mesh)
	assert (0, 2) in topology.edges
	assert topology.edge_to_polygons[topology.edges.index((0, 2))] == (1, 2)
	with pytest.raises(ValueError, match="not nonmanifold"):
		separate_nonmanifold_edges(mesh, edge_partitions={(0, 2): [[1], [2]]})


def test_nontrivial_mesh_transform_is_detached_without_changing_local_topology():
	from dpVision.transform import Transform

	matrix = np.eye(4, dtype=np.float64)
	matrix[:3, 3] = [17.0, -4.5, 2.25]
	transform = Transform(matrix=matrix)
	mesh = _mesh([[0, 1, 2], [0, 1, 3], [0, 1, 4]])
	mesh.parent = transform
	result = separate_nonmanifold_edges(mesh, edge_partitions={(0, 1): [[0], [1, 2]]})
	assert result.mesh.parent is None
	assert np.array_equal(result.mesh.m_vertices, mesh.m_vertices[np.asarray(result.output_to_source)])
	assert np.array_equal(transform.matrix, matrix)


def test_independent_direct_incidence_oracle_on_bounded_corner_assignments():
	"""Compare production feasibility with direct, exhaustive corner identities."""
	topologies = [
		[[0, 1, 2], [0, 1, 3], [0, 1, 4], [0, 2, 5]],
		[[0, 1, 2], [1, 0, 3], [0, 2, 3], [1, 3, 2], [0, 1, 4]],
		[[0, 1, 2], [0, 1, 3], [0, 1, 4], [0, 2, 5], [0, 2, 6], [1, 2, 7]],
	]
	requests = [
		[{(0, 1): [[0], [1, 2]]}, {(0, 1): [[0, 1], [2]]},
		 {(0, 1): [[0], [1], [2]]}],
		[{(0, 1): [[0], [1, 4]]}, {(0, 1): [[0, 1], [4]]}],
		[{(0, 1): [[0], [1, 2]]}, {(0, 2): [[0], [3, 4]]},
		 {(0, 1): [[0], [1, 2]], (0, 2): [[0], [3, 4]]}],
	]
	counts = {"topologies": len(topologies), "requests": 0, "feasible": 0,
		"infeasible": 0, "assignments": 0, "mismatches": 0}
	def set_partitions(size):
		labels = []
		def visit(prefix, maximum):
			if len(prefix) == size:
				labels.append(tuple(prefix))
				return
			for label in range(maximum + 2):
				visit(prefix + [label], max(maximum, label))
		visit([0], 0)
		return labels
	for polygons, topology_requests in zip(topologies, requests):
		mesh = _mesh(polygons)
		for requested in topology_requests:
			counts["requests"] += 1
			affected = sorted({v for edge in requested for v in edge})
			corners = {v: [(pid, ci) for pid, row in enumerate(polygons) for ci, x in enumerate(row) if x == v]
				for v in affected}
			found = False
			for label_sets in itertools.product(*(set_partitions(len(corners[v])) for v in affected)):
				counts["assignments"] += 1
				identity = {(pid, ci): (v, label) for v, labels in zip(affected, label_sets)
					for (pid, ci), label in zip(corners[v], labels)}
				def corner_id(pid, ci):
					v = polygons[pid][ci]
					return identity.get((pid, ci), (v, 0))
				valid = True
				# Every source edge incidence is checked, not only requested edges.
				edge_uses = {}
				for pid, row in enumerate(polygons):
					for ci, a in enumerate(row):
						b = row[(ci + 1) % len(row)]
						if a != b:
							edge_uses.setdefault(tuple(sorted((a, b))), []).append((pid, ci, (a, b)))
				for edge, uses in edge_uses.items():
					pairs = []
					for pid, ci, direction in uses:
						pair = (corner_id(pid, ci), corner_id(pid, (ci + 1) % len(polygons[pid])))
						pairs.append(pair if direction == edge else pair[::-1])
					groups = requested.get(edge)
					if groups is None:
						valid &= len(set(pairs)) == 1
					else:
						actual = {frozenset(pid for (pid, _, _), pair in zip(uses, pairs)
							if pair == target) for target in set(pairs)}
						expected = {frozenset(group) for group in groups}
						valid &= actual == expected
					if not valid:
						break
				if valid:
					found = True
					break
			try:
				separate_nonmanifold_edges(mesh, edge_partitions=requested)
				production = True
			except EdgeSeparationError:
				production = False
			counts["feasible" if found else "infeasible"] += 1
			counts["mismatches"] += production != found
			assert production == found, (polygons, requested, found, production)
	assert counts == {"topologies": 3, "requests": 8, "feasible": 7,
		"infeasible": 1, "assignments": counts["assignments"], "mismatches": 0}
	print("independent edge separation oracle:", counts)


def test_individually_infeasible_partition_can_become_feasible_when_another_edge_is_selected():
	# Added selected constraints cut both equality bridges on endpoint 0.
	polygons = [[0, 1, 2], [1, 0, 3], [0, 2, 3], [1, 3, 2], [0, 1, 4],
		[0, 3, 5], [0, 2, 6]]
	mesh = _mesh(polygons, 7)
	first = {(0, 1): [[0], [1, 4]]}
	with pytest.raises(EdgeSeparationError):
		separate_nonmanifold_edges(mesh, edge_partitions=first)
	combined = separate_nonmanifold_edges(mesh, edge_partitions={
		**first, (0, 3): [[1], [2], [5]], (0, 2): [[0], [2], [6]]})
	assert dict(combined.report.realized_partitions)[(0, 1)] == ((0,), (1, 4))


def test_bounded_deterministic_randomized_partitions_and_edge_expansion():
	seed = 340034
	rng = random.Random(seed)
	accepted = []
	for case_id in range(30):
		incidence = rng.randint(3, 6)
		polygons = [[0, 1, index + 2] for index in range(incidence)]
		ids = list(range(incidence))
		rng.shuffle(ids)
		groups = []
		while ids:
			width = min(len(ids), rng.choice((1, 2)))
			groups.append(ids[:width])
			ids = ids[width:]
		if len(groups) == 1:
			groups = [[groups[0][0]], groups[0][1:]]
		groups = [group for group in groups if group]
		parts = {(0, 1): groups}
		if case_id % 2 == 0:
			# Add an independent eligible edge; prior feasibility must remain stable.
			offset = incidence + 2
			base_pid = len(polygons)
			polygons.extend([[offset, offset + 1, offset + 2],
				[offset, offset + 1, offset + 3], [offset, offset + 1, offset + 4]])
			parts[(offset, offset + 1)] = [[base_pid], [base_pid + 1, base_pid + 2]]
		result = separate_nonmanifold_edges(_mesh(polygons), edge_partitions=parts)
		assert dict(result.report.realized_partitions)[(0, 1)] == tuple(sorted(tuple(sorted(g)) for g in groups))
		accepted.append((incidence, tuple(sorted(tuple(sorted(g)) for g in groups))))
	assert len(accepted) == 30


def test_interacting_shared_endpoint_monotonicity_and_infeasible_requests():
	seed = 340034
	polygons = [[0, 1, 2], [0, 2, 3], [0, 3, 1], [0, 1, 4], [0, 2, 5], [0, 3, 6]]
	mesh = _mesh(polygons, 7)
	parts = {(0, 1): [[0, 3], [2]], (0, 2): [[0, 1], [4]],
		(0, 3): [[1, 2], [5]]}
	individually_feasible = 0
	for edge, groups in parts.items():
		separate_nonmanifold_edges(mesh, edge_partitions={edge: groups})
		individually_feasible += 1
	combined = separate_nonmanifold_edges(mesh, edge_partitions=parts)
	assert len(combined.report.realized_partitions) == 3
	assert all(dict(combined.report.realized_partitions)[edge] ==
		tuple(sorted(tuple(sorted(group)) for group in groups)) for edge, groups in parts.items())
	# Increasing selected-edge sets preserves prior requests on this same interacting topology.
	for count in (1, 2, 3):
		selected = dict(tuple(parts.items())[:count])
		result = separate_nonmanifold_edges(mesh, edge_partitions=selected)
		assert dict(result.report.realized_partitions) == dict((edge,
			tuple(sorted(tuple(sorted(group)) for group in groups))) for edge, groups in selected.items())
	# A fixed tetrahedral source topology supplies a genuine infeasible request.
	infeasible_mesh = _mesh([[0, 1, 2], [1, 0, 3], [0, 2, 3], [1, 3, 2], [0, 1, 4]], 5)
	infeasible = {(0, 1): [[0], [1, 4]]}
	with pytest.raises(EdgeSeparationError):
		separate_nonmanifold_edges(infeasible_mesh, edge_partitions=infeasible)
	print({"seed": seed, "topologies": 2, "interacting_selected_edges": 3,
		"individual_feasible_requests": individually_feasible, "combined_feasible_requests": 3,
		"infeasible_requests": 1, "counterexamples": 0})
