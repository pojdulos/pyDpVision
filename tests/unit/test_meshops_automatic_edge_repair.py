"""Geometry-guided whole-edge preference planning regressions."""

from dataclasses import fields

import numpy as np
import pytest
import dpVision.meshops.automatic_edge_repair as automatic_edge_repair_module
import dpVision.meshops.alternative_edge_repair as alternative_edge_repair_module

from dpVision.mesh import Mesh
from dpVision.meshops import (
	analyze_topology, plan_automatic_nonmanifold_edge_repair,
	plan_nonmanifold_edge_repair, plan_alternative_nonmanifold_edge_repair,
	prepare_edge_repair_context,
)
from dpVision.meshops.automatic_edge_repair import (
	_edge_polygon_direction, _geometry_fingerprint,
)
from dpVision.meshops.edge_repair_planning import (
	_plan_prepared_edge_repair, _prepare_edge_repair_context,
)


def _mesh(rays, *, quads=False):
	vertices = [[0, 0, 0], [0, 0, 1]]
	for x, y in rays:
		vertices.append([x, y, 0.5])
	polygons = []
	for i in range(len(rays)):
		polygons.append([0, 1, i + 2] if i % 2 == 0 else [1, 0, i + 2])
	if quads:
		# Each quad's source boundary direction uses its fixed-fan adjacent triangle.
		polygons = [[0, 1, i + 2, i + 2 + len(rays)] for i in range(len(rays))]
		vertices.extend([[x, y, 1.5] for x, y in rays])
	return Mesh.createFromPolygons(np.asarray(vertices, dtype=np.float32), polygons)


def _actual_source_partition(result, source_edge):
	groups = {}
	for pid, row in enumerate(result.mesh.getPolygons()):
		for i, output_a in enumerate(row):
			output_b = row[(i + 1) % len(row)]
			source_pair = tuple(sorted((result.output_to_source[int(output_a)],
				result.output_to_source[int(output_b)])))
			if source_pair == source_edge:
				groups.setdefault(tuple(sorted((int(output_a), int(output_b)))), []).append(pid)
	return tuple(sorted(tuple(sorted(group)) for group in groups.values()))


def test_conservative_selects_unambiguous_flat_pair_and_executes():
	mesh = _mesh([(1, 0), (-1, 0), (0, 1)])
	plan = plan_automatic_nonmanifold_edge_repair(mesh)
	assert plan.feasible
	assert plan.final_partitions == (((0, 1), ((0, 1), (2,))),)
	assert plan.geometry_preferred_pairs == (((0, 1), ((0, 1),)),)
	assert plan.final_pair_count >= plan.baseline_pair_count
	assert plan.feasibility_evaluation_count == 2
	realized = {((0, 1), pair) for edge, groups in plan.final_partitions
		for pair in groups if len(pair) == 2}
	assert realized == {((0, 1), (0, 1))}
	assert all((row.edge, row.polygon_ids) not in realized for row in plan.unavailable_pairs)
	assert {row.polygon_ids for row in plan.unavailable_pairs} == {(0, 2), (1, 2)}
	result = plan.execute(mesh)
	assert analyze_topology(result.mesh).non_manifold_edges == ()
	assert result.report.realized_partitions == plan.final_partitions
	assert _actual_source_partition(result, (0, 1)) == ((0, 1), (2,))
	assert all((row.edge, row.polygon_ids) != ((0, 1), (0, 1))
		for row in plan.unavailable_pairs)


def test_symmetric_pairs_remain_ambiguous_and_geometry_is_winding_independent():
	mesh = _mesh([(1, 0), (-0.5, 0.8660254), (-0.5, -0.8660254)])
	first = plan_automatic_nonmanifold_edge_repair(mesh, max_deviation_deg=70.0)
	assert not first.geometry_preferred_pairs
	assert len(first.ambiguous_pairs) == 3
	assert first.final_partitions == (((0, 1), ((0,), (1,), (2,))),)
	assert not plan_automatic_nonmanifold_edge_repair(mesh,
		max_deviation_deg=70.0, min_margin_deg=0.0).ambiguous_pairs
	connectivity = plan_automatic_nonmanifold_edge_repair(mesh, policy="connectivity")
	assert connectivity.final_partitions == (((0, 1), ((0, 1), (2,))),)
	reversed_mesh = Mesh.createFromPolygons(mesh.m_vertices,
		[tuple(reversed(row)) for row in mesh.getPolygons()])
	second = plan_automatic_nonmanifold_edge_repair(reversed_mesh, max_deviation_deg=70.0)
	scores_a = [(row.polygon_ids, row.continuation_deviation_deg) for row in first.pair_evaluations]
	scores_b = [(row.polygon_ids, row.continuation_deviation_deg) for row in second.pair_evaluations]
	assert scores_a == scores_b


def test_connectivity_policy_uses_deterministic_disjoint_pairs():
	mesh = _mesh([(1, 0), (-1, 0), (0, 1), (0, -1)])
	plan = plan_automatic_nonmanifold_edge_repair(mesh, policy="connectivity")
	assert plan.feasible
	assert plan.final_pair_count == 2
	assert plan.final_partitions == plan_automatic_nonmanifold_edge_repair(
		mesh, policy="connectivity").final_partitions
	result = plan.execute(mesh)
	assert len(mesh.m_vertices) == 6 and len(result.mesh.m_vertices) == 8
	assert result.report.realized_partitions == plan.final_partitions
	assert analyze_topology(result.mesh).non_manifold_edges == ()


def test_topology_induced_realized_pair_is_not_reported_unavailable():
	polygons = [[0, 1, 2], [1, 0, 3], [0, 1, 4],
		[0, 3, 5], [0, 5, 4], [1, 3, 6], [1, 6, 4]]
	vertices = np.asarray([[0, 0, 0], [0, 0, 1], [1, 0, .5], [0, 1, .5],
		[0, -1, .5], [-1, 0, .5], [1, 0, .5]], dtype=np.float32)
	plan = plan_automatic_nonmanifold_edge_repair(Mesh.createFromPolygons(vertices, polygons),
		max_deviation_deg=0.0, min_margin_deg=181.0)
	realized = {((0, 1), pair) for edge, groups in plan.final_partitions
		for pair in groups if len(pair) == 2}
	assert realized == {((0, 1), (1, 2))}
	assert plan.topology_induced_pairs == (((0, 1), ((1, 2),)),)
	assert all((row.edge, row.polygon_ids) not in realized for row in plan.unavailable_pairs)
	assert {row.polygon_ids for row in plan.unavailable_pairs} == {(0, 1), (0, 2)}


def test_quads_use_source_boundary_edges_and_fixed_fan_adjacent_triangles():
	mesh = _mesh([(1, 0), (-1, 0), (0, 1)], quads=True)
	plan = plan_automatic_nonmanifold_edge_repair(mesh)
	assert plan.geometry_preferred_pairs == (((0, 1), ((0, 1),)),)
	assert all(row.edge == (0, 1) for row in plan.pair_evaluations)
	assert plan.execute(mesh).report.realized_partitions == plan.final_partitions


def test_nonplanar_quad_uses_correct_fixed_fan_triangle_for_every_boundary_side():
	vertices = np.asarray([[0, 0, 0], [2, 0, 0], [2, 2, 0.1], [0, 2, 3]], dtype=np.float64)
	row = (0, 1, 2, 3)
	anchored_reversal = (0, 3, 2, 1)
	third_by_side = (2, 0, 0, 2)
	for i, third_position in enumerate(third_by_side):
		edge = tuple(sorted((row[i], row[(i + 1) % 4])))
		direction, reason = _edge_polygon_direction(edge, row, vertices)
		reversed_direction, reversed_reason = _edge_polygon_direction(edge, anchored_reversal, vertices)
		assert reason == reversed_reason == ""
		assert np.allclose(direction, reversed_direction, atol=1e-14)
		p0, p1, p2 = vertices[edge[0]], vertices[edge[1]], vertices[row[third_position]]
		edge_unit = (p1 - p0) / np.linalg.norm(p1 - p0)
		expected = np.cross(np.cross(p1 - p0, p2 - p0), edge_unit)
		expected /= np.linalg.norm(expected)
		assert np.allclose(direction, expected, atol=1e-14)


def test_mixed_triangle_quad_automatic_execution_preserves_indexed_uv_and_input():
	mesh = Mesh.createFromPolygons(
		np.asarray([[0, 0, 0], [0, 0, 1], [1, 0, .5], [-1, 0, .5],
			[0, 1, .5], [1, 1, .5]], dtype=np.float32),
		[[0, 1, 2], [1, 0, 3], [0, 1, 4, 5]])
	mesh.m_tcoords = np.asarray([[0, 0], [1, 0], [0, 1], [1, 1]], dtype=np.float32)
	mesh.m_tindices = np.asarray([[0, 1, 2], [1, 0, 3], [0, 1, 2], [0, 2, 3]], dtype=np.int32)
	polygons = tuple(tuple(map(int, row)) for row in mesh.getPolygons())
	coordinates = np.array(mesh.m_vertices, copy=True)
	uv = np.array(mesh.m_tcoords, copy=True)
	indices = np.array(mesh.m_tindices, copy=True)
	plan = plan_automatic_nonmanifold_edge_repair(mesh)
	result = plan.execute(mesh)
	assert tuple(tuple(result.output_to_source[int(v)] for v in row)
		for row in result.mesh.getPolygons()) == polygons
	assert np.array_equal(result.mesh.m_vertices, coordinates[np.asarray(result.output_to_source)])
	assert np.array_equal(result.mesh.m_tcoords, uv)
	assert np.array_equal(result.mesh.m_tindices, indices)
	assert tuple(tuple(map(int, row)) for row in mesh.getPolygons()) == polygons
	assert np.array_equal(mesh.m_vertices, coordinates)


def _without_fields(value, *excluded):
	return tuple((field.name, getattr(value, field.name)) for field in fields(value)
		if field.name not in excluded)


def test_reusable_context_repeats_all_planners_and_matches_standalone():
	mesh = _mesh([(1, 0), (-1, 0), (0, 1)])
	context = prepare_edge_repair_context(mesh)
	assert (context.source_vertex_count, context.source_polygon_count) == (5, 3)
	assert context.source_nonmanifold_edges == ((0, 1),)
	assert context.incident_polygon_ids((1, 0)) == (0, 1, 2)
	assert context.nonmanifold_edge_networks()[0].edge_ids == ((0, 1),)
	for _ in range(2):
		canonical = context.plan()
		standalone_canonical = plan_nonmanifold_edge_repair(mesh)
		assert _without_fields(canonical, "phase_seconds") == _without_fields(
			standalone_canonical, "phase_seconds")
		automatic = context.plan_automatic()
		standalone_automatic = plan_automatic_nonmanifold_edge_repair(mesh)
		assert dict(standalone_automatic.phase_seconds)["planning_total"] >= \
			dict(standalone_automatic.phase_seconds)["source_indexing"]
		assert _without_fields(automatic, "phase_seconds", "_final_plan") == _without_fields(
			standalone_automatic, "phase_seconds", "_final_plan")
		alternative = context.plan_alternative(max_evaluations_per_network=20)
		standalone_alternative = plan_alternative_nonmanifold_edge_repair(
			mesh, max_evaluations_per_network=20)
		assert dict(standalone_alternative.phase_seconds)["planning_total"] >= \
			dict(standalone_alternative.phase_seconds)["source_indexing"]
		assert _without_fields(alternative, "phase_seconds", "preparation_count", "_final_plan") == \
			_without_fields(standalone_alternative, "phase_seconds", "preparation_count", "_final_plan")
		assert dict(alternative.phase_seconds)["source_indexing"] == 0.0
		assert alternative.preparation_count == 0
		assert dict(automatic.phase_seconds)["source_indexing"] == 0.0
	first_forced = context.plan(selected_edges=[(0, 1)],
		forced_partitions={(0, 1): [[0, 1], [2]]})
	second_forced = context.plan(selected_edges=[(0, 1)],
		forced_partitions={(0, 1): [[0], [1, 2]]})
	assert first_forced.feasible and second_forced.feasible
	assert first_forced.induced_partitions != second_forced.induced_partitions
	assert context.plan(selected_edges=[]).selected_edges == ()
	assert context.plan(selected_edges=[(0, 1)]).induced_partitions == canonical.induced_partitions
	assert context.plan(selected_edges=[]).selected_edges == ()
	assert context.plan_automatic(selected_edges=[]).selected_edges == ()
	assert context.plan_alternative(selected_edges=[]).selected_edges == ()


def test_reusable_context_has_independent_immutable_snapshot_and_plan_lifetime():
	mesh = _mesh([(1, 0), (-1, 0), (0, 1)])
	context = prepare_edge_repair_context(mesh)
	plan = context.plan()
	automatic = context.plan_automatic()
	alternative = context.plan_alternative(max_evaluations_per_network=20)
	vertices_snapshot = context._prepared.vertices.copy()
	polygons_snapshot = tuple(row.copy() for row in context._prepared.polygons)
	mesh.m_vertices[2, 0] += 7
	mesh.setPolygons([[0, 1, 2], [1, 0, 3], [0, 2, 4]])
	assert np.array_equal(context._prepared.vertices, vertices_snapshot)
	assert all(np.array_equal(a, b) for a, b in zip(context._prepared.polygons, polygons_snapshot))
	assert context.plan().induced_partitions == plan.induced_partitions
	assert context.plan_automatic().final_partitions == automatic.final_partitions
	assert context.plan_alternative(max_evaluations_per_network=20).final_partitions == \
		alternative.final_partitions
	with pytest.raises(ValueError, match="topology has changed"):
		plan.execute(mesh)
	del context
	unchanged = _mesh([(1, 0), (-1, 0), (0, 1)])
	assert plan.execute(unchanged).mesh is not unchanged
	assert automatic.execute(unchanged).mesh is not unchanged
	assert alternative.execute(unchanged).mesh is not unchanged


def test_context_plan_stale_geometry_rules_match_plan_type():
	mesh = _mesh([(1, 0), (-1, 0), (0, 1)])
	context = prepare_edge_repair_context(mesh)
	canonical = context.plan()
	automatic = context.plan_automatic()
	alternative = context.plan_alternative(max_evaluations_per_network=20)
	changed = _mesh([(1, 0), (-1, 0), (0, 1)])
	changed.m_vertices[2, 0] += 0.25
	assert canonical.execute(changed).mesh is not changed
	with pytest.raises(ValueError, match="geometry has changed"):
		automatic.execute(changed)
	with pytest.raises(ValueError, match="geometry has changed"):
		alternative.execute(changed)


def test_reusable_context_performs_one_global_preparation(monkeypatch):
	mesh = _mesh([(1, 0), (-1, 0), (0, 1)])
	import dpVision.meshops.edge_repair_planning as planning_module
	import dpVision.meshops.automatic_edge_repair as automatic_module
	prepare = planning_module._prepare_edge_repair_context
	topology_fingerprint = planning_module._topology_fingerprint
	geometry_fingerprint = automatic_module._geometry_fingerprint
	calls = {"prepare": 0, "topology_fingerprint": 0, "geometry_fingerprint": 0}
	def counted_prepare(*args, **kwargs):
		calls["prepare"] += 1
		return prepare(*args, **kwargs)
	def counted_topology(*args, **kwargs):
		calls["topology_fingerprint"] += 1
		return topology_fingerprint(*args, **kwargs)
	def counted_geometry(*args, **kwargs):
		calls["geometry_fingerprint"] += 1
		return geometry_fingerprint(*args, **kwargs)
	monkeypatch.setattr(planning_module, "_prepare_edge_repair_context", counted_prepare)
	monkeypatch.setattr(planning_module, "_topology_fingerprint", counted_topology)
	monkeypatch.setattr(automatic_module, "_geometry_fingerprint", counted_geometry)
	context = prepare_edge_repair_context(mesh)
	assert calls == {"prepare": 1, "topology_fingerprint": 1, "geometry_fingerprint": 1}
	for _ in range(3):
		context.plan()
		context.plan_automatic()
		context.plan_alternative(max_evaluations_per_network=20)
	assert calls["prepare"] == 1
	assert calls["topology_fingerprint"] == 1
	assert calls["geometry_fingerprint"] == 1
	assert context.preparation_seconds >= 0.0
	assert dict(context.plan().phase_seconds)["input_validation_and_source_incidence"] == 0.0


def test_empty_mesh_context_and_unknown_edge_queries():
	mesh = Mesh.createFromPolygons(np.asarray([[0, 0, 0], [1, 0, 0], [0, 1, 0]],
		dtype=np.float32), [[0, 1, 2]])
	context = prepare_edge_repair_context(mesh)
	assert context.source_nonmanifold_edges == ()
	assert context.nonmanifold_edge_networks() == ()
	assert context.plan().feasible and context.plan().selected_edges == ()
	assert context.plan_automatic().feasible
	assert context.plan_alternative().feasible
	assert context.incident_polygon_ids((0, 1)) == (0,)
	with pytest.raises(ValueError, match="not present"):
		context.incident_polygon_ids((1, 3))


def test_context_infeasible_and_feasible_scope_requests_do_not_leak():
	polygons = [[0, 1, 2], [1, 0, 3], [0, 2, 3], [1, 3, 2],
		[0, 1, 4], [0, 3, 5], [0, 2, 6]]
	vertices = np.asarray([[i, (i * i) % 7, (i * 3) % 5] for i in range(7)], dtype=np.float32)
	context = prepare_edge_repair_context(Mesh.createFromPolygons(vertices, polygons))
	forced = {(0, 1): [[0], [1, 4]]}
	infeasible = context.plan(selected_edges=[(0, 1)], forced_partitions=forced)
	assert not infeasible.feasible
	feasible = context.plan(selected_edges=[(0, 1), (0, 2), (0, 3)],
		forced_partitions=forced)
	assert feasible.feasible
	assert dict(feasible.induced_partitions)[(0, 1)] == ((0,), (1, 4))
	assert not context.plan(selected_edges=[(0, 1)], forced_partitions=forced).feasible
	assert context.plan(selected_edges=[]).feasible


def test_conservative_angle_threshold_and_invalid_parameters_are_explicit():
	mesh = _mesh([(1, 0), (0, 1), (0.7071068, 0.7071068)])
	strict = plan_automatic_nonmanifold_edge_repair(mesh, max_deviation_deg=10.0)
	permissive = plan_automatic_nonmanifold_edge_repair(mesh, max_deviation_deg=100.0)
	assert not strict.geometry_preferred_pairs
	assert permissive.geometry_preferred_pairs
	with pytest.raises(ValueError, match="finite and nonnegative"):
		plan_automatic_nonmanifold_edge_repair(mesh, min_margin_deg=float("nan"))


def test_undefined_geometry_is_not_scored_and_geometry_change_stales_plan():
	mesh = _mesh([(0, 0), (1, 0), (-1, 0)])
	plan = plan_automatic_nonmanifold_edge_repair(mesh, policy="connectivity")
	assert plan.undefined_pairs
	assert all(row.continuation_deviation_deg is None for row in plan.undefined_pairs)
	changed = _mesh([(0, 0), (1, 0), (-1, 0)])
	changed.m_vertices[2, 2] += 0.25
	with pytest.raises(ValueError, match="geometry has changed"):
		plan.execute(changed)
	nonfinite = _mesh([(1, 0), (-1, 0), (0, 1)])
	nonfinite.m_vertices[2, 0] = np.nan
	invalid = plan_automatic_nonmanifold_edge_repair(nonfinite)
	assert any(row.invalid_reason == "nonfinite_source_geometry"
		and row.continuation_deviation_deg is None for row in invalid.undefined_pairs)
	zero_edge = _mesh([(1, 0), (-1, 0), (0, 1)])
	zero_edge.m_vertices[1] = zero_edge.m_vertices[0]
	degenerate = plan_automatic_nonmanifold_edge_repair(zero_edge)
	assert degenerate.undefined_pairs
	assert all(row.invalid_reason == "zero_length_or_nonfinite_source_edge"
		for row in degenerate.undefined_pairs)


def test_collinearity_predicate_handles_nonaxis_exact_and_near_collinear_geometry():
	collinear = np.asarray([[0, 0, 0], [1, 2, 3], [2, 4, 6]], dtype=np.float64)
	assert _edge_polygon_direction((0, 1), (0, 1, 2), collinear) == (None, "degenerate_adjacent_triangle")
	small = np.asarray([[0, 0, 0], [1e-100, 2e-100, 3e-100],
		[0, 1e-100, 0]], dtype=np.float64)
	direction, reason = _edge_polygon_direction((0, 1), (0, 1, 2), small)
	assert reason == "" and np.all(np.isfinite(direction))
	near = np.asarray([[0, 0, 0], [1, 2, 3], [2, 4 + 1e-12, 6 - 2e-12]], dtype=np.float64)
	direction, reason = _edge_polygon_direction((0, 1), (0, 1, 2), near)
	assert reason == "" and np.all(np.isfinite(direction))


def test_geometry_fingerprint_does_not_mutate_contiguous_float64_negative_zero():
	vertices = np.ascontiguousarray([[0.0, -0.0, 1.0]], dtype=np.float64)
	before = vertices.tobytes()
	_geometry_fingerprint(vertices)
	assert vertices.tobytes() == before


def test_infeasible_restricted_scope_is_reported_without_scope_expansion():
	polygons = [[0, 1, k] for k in range(2, 6)]
	polygons += [[0, k, k + 1] for k in range(2, 5)] + [[0, 5, 2]]
	polygons += [[1, k, k + 1] for k in range(2, 5)] + [[1, 5, 2]]
	mesh = Mesh.createFromPolygons(
		np.asarray([[i, i % 3, i % 5] for i in range(6)], dtype=np.float32), polygons)
	baseline = plan_nonmanifold_edge_repair(mesh, selected_edges=[(0, 1)])
	assert not baseline.feasible
	plan = plan_automatic_nonmanifold_edge_repair(mesh, selected_edges=[(0, 1)])
	assert not plan.feasible
	assert plan.selected_edges == ((0, 1),)
	assert tuple(network.edge_ids for network in plan.networks) == (((0, 1),),)
	assert plan.failing_edges == baseline.failing_edges
	assert plan.remaining_unselected_nonmanifold_edges == baseline.remaining_unselected_nonmanifold_edges


def test_sequential_connectivity_choices_can_be_suboptimal_and_reject_a_preference():
	polygons = [[0, 1, 2], [1, 0, 3], [0, 2, 3], [1, 3, 2],
		[0, 1, 4], [0, 3, 5], [0, 2, 6]]
	vertices = np.asarray([
		[0.1257302165, -0.1321048588, 0.6404226422],
		[0.1049001142, -0.5356693864, 0.3615950644],
		[1.3040000200, 0.9470809698, -0.7037352324],
		[-1.2654215097, -0.6232744455, 0.0413259789],
		[-2.3250308037, -0.2187916636, -1.2459110022],
		[-0.7322673798, -0.5442590117, -0.3163001537],
		[0.4116305411, 1.0425133705, -0.1285346597]], dtype=np.float32)
	mesh = Mesh.createFromPolygons(vertices, polygons)
	automatic = plan_automatic_nonmanifold_edge_repair(mesh, policy="connectivity")
	assert automatic.final_pair_count == 2
	assert any(not decision.accepted and decision.reason == "topologically_infeasible"
		for decision in automatic.decisions)
	rejected = next(decision for decision in automatic.decisions
		if not decision.accepted and decision.reason == "topologically_infeasible")
	assert rejected.feasibility_failure_reasons
	# Bounded independent alternatives show that another earlier whole-edge
	# partition permits three pairs; the sequential heuristic does not backtrack.
	alternative = plan_nonmanifold_edge_repair(mesh, forced_partitions={
		(0, 1): [[0, 1], [4]], (0, 2): [[0, 2], [6]],
		(0, 3): [[1, 2], [5]]})
	assert alternative.feasible and alternative.pair_count == 3


def test_empty_selection_and_no_nonmanifold_mesh_are_valid():
	mesh = Mesh.createFromPolygons([[0, 0, 0], [1, 0, 0], [0, 1, 0]], [[0, 1, 2]])
	assert plan_automatic_nonmanifold_edge_repair(mesh).feasible
	assert plan_automatic_nonmanifold_edge_repair(mesh, selected_edges=[]).selected_edges == ()


def test_prepared_topology_matches_public_planner_for_feasible_and_infeasible_requests():
	interacting_polygons = [[0, 1, 2], [1, 0, 3], [0, 2, 3], [1, 3, 2],
		[0, 1, 4], [0, 3, 5], [0, 2, 6]]
	interacting_vertices = np.asarray([
		[.1257302165, -.1321048588, .6404226422], [.1049001142, -.5356693864, .3615950644],
		[1.30400002, .9470809698, -.7037352324], [-1.2654215097, -.6232744455, .0413259789],
		[-2.3250308037, -.2187916636, -1.2459110022], [-.7322673798, -.5442590117, -.3163001537],
		[.4116305411, 1.0425133705, -.1285346597]], dtype=np.float32)
	infeasible_polygons = [[0, 1, k] for k in range(2, 6)]
	infeasible_polygons += [[0, k, k + 1] for k in range(2, 5)] + [[0, 5, 2]]
	infeasible_polygons += [[1, k, k + 1] for k in range(2, 5)] + [[1, 5, 2]]
	infeasible_vertices = np.asarray([[i, i % 3, i % 5] for i in range(6)], dtype=np.float32)
	mixed = Mesh.createFromPolygons(np.asarray([[0, 0, 0], [0, 0, 1], [1, 0, .5],
		[-1, 0, .5], [0, 1, .5], [1, 1, .5]], dtype=np.float32),
		[[0, 1, 2], [1, 0, 3], [0, 1, 4, 5]])
	cases = [
		(Mesh.createFromPolygons(np.asarray([[0, 0, 0], [0, 0, 1], [1, 0, .5],
			[-1, 0, .5], [0, 1, .5]], dtype=np.float32), [[0, 1, 2], [1, 0, 3], [0, 1, 4]]),
			None, {(0, 1): [[0, 1], [2]]}),
		(Mesh.createFromPolygons(interacting_vertices, interacting_polygons), None,
			{(0, 1): [[0, 1], [4]], (0, 2): [[0, 2], [6]], (0, 3): [[1, 2], [5]]}),
		(Mesh.createFromPolygons(infeasible_vertices, infeasible_polygons), [(0, 1)], {}),
		(mixed, None, {(0, 1): [[0, 1], [2]]}),
	]
	for mesh, selected, forced in cases:
		ordinary = plan_nonmanifold_edge_repair(mesh, selected_edges=selected,
			forced_partitions=forced)
		context = _prepare_edge_repair_context(mesh)
		prepared = _plan_prepared_edge_repair(context, selected_edges=selected,
			forced_partitions=forced)
		for field in ("selected_edges", "forced_edges", "free_edges", "induced_partitions",
			"feasible", "failing_edges", "failure_reasons", "executable_partitions",
			"pair_count", "singleton_count", "predicted_boundary_edge_count",
			"remaining_unselected_nonmanifold_edges"):
			assert getattr(prepared, field) == getattr(ordinary, field), (field, mesh)


def test_automatic_planner_prepares_topology_once_and_reuses_accepted_plan(monkeypatch):
	mesh = _mesh([(1, 0), (-1, 0), (0, 1)])
	prepare = automatic_edge_repair_module._prepare_edge_repair_context
	calls = []
	def counted_prepare(source):
		calls.append(source)
		return prepare(source)
	monkeypatch.setattr(automatic_edge_repair_module, "_prepare_edge_repair_context", counted_prepare)
	plan = plan_automatic_nonmanifold_edge_repair(mesh)
	assert calls == [mesh]
	assert plan.feasibility_evaluation_count == 2
	assert dict(plan.phase_seconds)["final_plan_construction"] == 0.0


def test_alternative_partition_counts_and_lazy_partitions_are_exact_and_unique():
	from dpVision.meshops.alternative_edge_repair import _iter_partitions, _partition_count
	for n, expected in zip(range(3, 9), (4, 10, 26, 76, 232, 764)):
		assert _partition_count(n) == expected
		ids = tuple(range(n))
		pairs = {pid: tuple(other for other in ids if other != pid) for pid in ids}
		parts = tuple(_iter_partitions(ids, pairs))
		assert len(parts) == expected == len(set(parts))
		for groups in parts:
			flat = [pid for group in groups for pid in group]
			assert sorted(flat) == list(ids)
			assert all(len(group) in (1, 2) for group in groups)


def test_alternative_generators_do_not_use_python_recursion():
	from dpVision.meshops.alternative_edge_repair import _iter_partitions, _iter_products
	ids = tuple(range(80))
	pairs = {pid: tuple(other for other in ids if other != pid) for pid in ids}
	old_limit = __import__("sys").getrecursionlimit()
	try:
		__import__("sys").setrecursionlimit(60)
		first = next(_iter_partitions(ids, pairs))
		assert len(first) == 40
		assert next(_iter_products([lambda i=i: iter((i,)) for i in range(1200)])) == tuple(range(1200))
	finally:
		__import__("sys").setrecursionlimit(old_limit)


def test_alternative_api_is_connectivity_only_and_returns_its_plan_type():
	mesh = _mesh([(1, 0), (-1, 0), (0, 1)])
	plan = plan_alternative_nonmanifold_edge_repair(mesh)
	assert isinstance(plan, alternative_edge_repair_module.AlternativeNonmanifoldEdgeRepairPlan)
	with pytest.raises(TypeError):
		plan_alternative_nonmanifold_edge_repair(mesh, policy="conservative")


def _single_edge_constraint_mesh(endpoint_one_groups, endpoint_zero_groups):
	"""Build four quads whose adjacent edges encode endpoint partitions."""
	vertices = [[0, 0, 0], [0, 0, 1]]
	def labels(groups):
		return {pid: group_index for group_index, group in enumerate(groups) for pid in group}
	one = labels(endpoint_one_groups)
	zero = labels(endpoint_zero_groups)
	one_ids = {label: 10 + label for label in set(one.values())}
	zero_ids = {label: 20 + label for label in set(zero.values())}
	polygons = []
	seen_endpoint_pairs = set()
	for pid in range(4):
		a, b = one_ids[one[pid]], zero_ids[zero[pid]]
		if (a, b) in seen_endpoint_pairs:
			polygons.append([1, 0, b, a])
		else:
			polygons.append([0, 1, a, b])
		seen_endpoint_pairs.add((a, b))
	vertices.extend([[i, i % 3, (i * 2) % 5] for i in range(2, 24)])
	return Mesh.createFromPolygons(np.asarray(vertices, dtype=np.float32), polygons)


def _all_four_face_partitions():
	from itertools import combinations
	ids = tuple(range(4))
	for mask in range(1 << 6):
		possible = tuple(combinations(ids, 2))
		pairs = tuple(possible[i] for i in range(6) if mask & (1 << i))
		flat = tuple(pid for pair in pairs for pid in pair)
		if len(flat) != len(set(flat)):
			continue
		yield tuple(sorted(tuple(sorted(group)) for group in
			pairs + tuple((pid,) for pid in ids if pid not in flat)))


def _single_edge_reference(mesh):
	from dpVision.meshops.automatic_edge_repair import _evaluate_pairs
	partitions = tuple(_all_four_face_partitions())
	scores = {row.polygon_ids: row for row in _evaluate_pairs(
		(0, 1), mesh.getPolygons(), mesh.m_vertices, (0, 1, 2, 3))}
	feasible = []
	for groups in partitions:
		result = plan_nonmanifold_edge_repair(mesh, selected_edges=[(0, 1)],
			forced_partitions={(0, 1): groups})
		if result.feasible:
			pairs = [(0, pair) for pair_group in groups if len(pair_group) == 2
				for pair in (pair_group,)]
			valid = [scores[pair].continuation_deviation_deg for edge, pair in pairs
				if scores[pair].geometrically_valid]
			objective = (len(pairs), len(valid), -sum(valid), groups)
			feasible.append((groups, objective))
	return partitions, feasible


@pytest.mark.parametrize("x_groups,y_groups,expected_feasible", [
	(((0, 1), (2,), (3,)), ((0, 3), (1, 2)), 6),
	(((0, 1, 2), (3,)), ((0, 2, 3), (1,)), 1),
])
def test_alternative_single_edge_incidence_four_matches_all_ten_t10_partitions(
		x_groups, y_groups, expected_feasible):
	mesh = _single_edge_constraint_mesh(x_groups, y_groups)
	partitions, feasible = _single_edge_reference(mesh)
	assert len(partitions) == 10
	assert len(feasible) == expected_feasible
	plan = plan_alternative_nonmanifold_edge_repair(mesh, selected_edges=[(0, 1)],
		max_evaluations_per_network=11, max_total_evaluations=11)
	assert plan.feasible
	search = plan.network_searches[0]
	assert search.full_objective_optimality_proven
	assert search.enumeration_evaluations == 10
	assert search.enumeration_feasible_configurations == len(feasible)
	assert search.enumeration_rejected_configurations == 10 - len(feasible)
	best_reference = max(feasible, key=lambda row:
		(row[1][:3], tuple(tuple(-v for v in g) for g in row[0])))
	assert dict(plan.final_partitions)[(0, 1)] == best_reference[0]
	assert search.best_objective == best_reference[1][:3]
	if expected_feasible == 6:
		preferred = plan_nonmanifold_edge_repair(mesh, selected_edges=[(0, 1)],
			forced_partitions={(0, 1): ((0, 2), (1, 3))})
		alternative = plan_nonmanifold_edge_repair(mesh, selected_edges=[(0, 1)],
			forced_partitions={(0, 1): ((0, 1), (2, 3))})
		assert not preferred.feasible and alternative.feasible
	else:
		assert all(not plan_nonmanifold_edge_repair(mesh, selected_edges=[(0, 1)],
			forced_partitions={(0, 1): groups}).feasible for groups in (
			((0, 1), (2, 3)), ((0, 2), (1, 3)), ((0, 3), (1, 2))))
		assert any(len(groups) == 3 for groups, _ in feasible)


def test_single_edge_incidence_four_singleton_completion_has_pair_alternative():
	"""Every singleton-feasible endpoint model has a pair-containing completion.

	For a single selected edge, its four polygon corners are classified
	independently by connectivity at each endpoint. A requested complete
	partition is feasible only when merging the requested equalities induces
	exactly that partition. Exhausting all endpoint partition pairs and all ten
	complete singleton/pair requests shows a singleton-feasible model also has
	a feasible completion containing at least one pair. This does not imply that
	an exact request containing only one pair is feasible.
	"""
	def set_partitions(ids):
		if not ids:
			yield ()
			return
		first = ids[0]
		for tail in set_partitions(ids[1:]):
			yield ((first,),) + tail
			for index, group in enumerate(tail):
				yield tail[:index] + ((first,) + group,) + tail[index + 1:]
	def canonical(groups):
		return tuple(sorted(tuple(sorted(group)) for group in groups))
	domains = tuple(dict.fromkeys(canonical(value) for value in
		set_partitions((0, 1, 2, 3))))
	complete_partitions = tuple(_all_four_face_partitions())
	assert len(complete_partitions) == 10
	def merge_requested_groups(endpoint_groups, request):
		parent = list(range(4))
		def find(value):
			while parent[value] != value:
				parent[value] = parent[parent[value]]
				value = parent[value]
			return value
		for group in endpoint_groups:
			for value in group[1:]:
				parent[find(value)] = find(group[0])
		for group in request:
			for value in group[1:]:
				parent[find(value)] = find(group[0])
		components = {}
		for value in range(4):
			components.setdefault(find(value), []).append(value)
		return canonical(components.values())
	def induced_partition(endpoint_a, endpoint_b, request):
		merged_a = merge_requested_groups(endpoint_a, request)
		merged_b = merge_requested_groups(endpoint_b, request)
		cells = {}
		for value in range(4):
			label_a = next(i for i, group in enumerate(merged_a) if value in group)
			label_b = next(i for i, group in enumerate(merged_b) if value in group)
			cells.setdefault((label_a, label_b), []).append(value)
		return canonical(cells.values())
	def feasible(endpoint_a, endpoint_b, request):
		return induced_partition(endpoint_a, endpoint_b, request) == request
	singletons = ((0,), (1,), (2,), (3,))
	pair_containing = tuple(request for request in complete_partitions
		if any(len(group) == 2 for group in request))
	for endpoint_a in domains:
		for endpoint_b in domains:
			if feasible(endpoint_a, endpoint_b, singletons):
				assert any(feasible(endpoint_a, endpoint_b, request)
					for request in pair_containing)

	# Forcing (0, 1) in this crossing endpoint model also induces (2, 3).
	endpoint_u = ((0, 1), (2, 3))
	endpoint_v = ((0, 2), (1, 3))
	exact_one_pair = ((0, 1), (2,), (3,))
	completed_pairs = ((0, 1), (2, 3))
	assert induced_partition(endpoint_u, endpoint_v, exact_one_pair) == completed_pairs
	assert not feasible(endpoint_u, endpoint_v, exact_one_pair)
	assert feasible(endpoint_u, endpoint_v, completed_pairs)


def test_alternative_incidence_safety_limit_is_reported_separately(monkeypatch):
	mesh = _mesh([(1, 0), (-1, 0), (0, 1), (0, -1)])
	monkeypatch.setattr(alternative_edge_repair_module,
		"_MAX_EXACT_PARTITION_INCIDENCE", 3)
	plan = plan_alternative_nonmanifold_edge_repair(mesh)
	search = plan.network_searches[0]
	assert plan.feasible and search.enumeration_safety_limit_reason
	assert search.enumeration_evaluations == 0
	assert not search.full_objective_optimality_proven


def test_alternative_search_finds_three_pair_witness_and_keeps_greedy_unchanged():
	polygons = [[0, 1, 2], [1, 0, 3], [0, 2, 3], [1, 3, 2],
		[0, 1, 4], [0, 3, 5], [0, 2, 6]]
	vertices = np.asarray([
		[0.1257302165, -0.1321048588, 0.6404226422],
		[0.1049001142, -0.5356693864, 0.3615950644],
		[1.3040000200, 0.9470809698, -0.7037352324],
		[-1.2654215097, -0.6232744455, 0.0413259789],
		[-2.3250308037, -0.2187916636, -1.2459110022],
		[-0.7322673798, -0.5442590117, -0.3163001537],
		[0.4116305411, 1.0425133705, -0.1285346597]], dtype=np.float32)
	mesh = Mesh.createFromPolygons(vertices, polygons)
	greedy = plan_automatic_nonmanifold_edge_repair(mesh, policy="connectivity")
	assert greedy.final_pair_count == 2
	plan = plan_alternative_nonmanifold_edge_repair(mesh)
	assert plan.initial_greedy_pair_count == greedy.final_pair_count
	assert plan.feasible and plan.final_pair_count == 3
	assert plan.network_searches[0].pair_count_optimality_proven
	assert plan.network_searches[0].full_objective_optimality_proven
	assert plan.network_searches[0].status == "feasible_full_objective_optimum_proven"
	assert plan.execute(mesh).report.realized_partitions == plan.final_partitions
	assert greedy.final_pair_count == 2


def test_alternative_search_prepares_topology_once(monkeypatch):
	mesh = _mesh([(1, 0), (-1, 0), (0, 1)])
	prepare = alternative_edge_repair_module._prepare_edge_repair_context
	calls = []
	def counted_prepare(source):
		calls.append(source)
		return prepare(source)
	monkeypatch.setattr(alternative_edge_repair_module, "_prepare_edge_repair_context", counted_prepare)
	plan = plan_alternative_nonmanifold_edge_repair(mesh)
	assert calls == [mesh]
	assert plan.preparation_count == 1


def test_alternative_witness_matches_independent_exhaustive_t10_reference():
	from itertools import combinations
	from dpVision.meshops.automatic_edge_repair import _evaluate_pairs
	polygons = [[0, 1, 2], [1, 0, 3], [0, 2, 3], [1, 3, 2],
		[0, 1, 4], [0, 3, 5], [0, 2, 6]]
	vertices = np.asarray([
		[0.1257302165, -0.1321048588, 0.6404226422], [0.1049001142, -0.5356693864, 0.3615950644],
		[1.3040000200, 0.9470809698, -0.7037352324], [-1.2654215097, -0.6232744455, 0.0413259789],
		[-2.3250308037, -0.2187916636, -1.2459110022], [-0.7322673798, -0.5442590117, -0.3163001537],
		[0.4116305411, 1.0425133705, -0.1285346597]], dtype=np.float32)
	mesh = Mesh.createFromPolygons(vertices, polygons)
	# Independent matching-mask enumeration: choose disjoint pairs from all
	# polygon pairs, then add uncovered singletons. No production generator used.
	def domains(ids):
		possible = tuple(combinations(ids, 2))
		for mask in range(1 << len(possible)):
			pairs = tuple(possible[i] for i in range(len(possible)) if mask & (1 << i))
			flat = [pid for pair in pairs for pid in pair]
			if len(flat) != len(set(flat)):
				continue
			yield tuple(sorted(pairs + tuple((pid,) for pid in ids if pid not in flat)))
	incident = {(0, 1): (0, 1, 4), (0, 2): (0, 2, 6), (0, 3): (1, 2, 5)}
	edges = tuple(incident)
	scores = {(edge, row.polygon_ids): row for edge, ids in incident.items()
		for row in _evaluate_pairs(edge, mesh.getPolygons(), mesh.m_vertices, ids)}
	best_key = None
	for config in __import__('itertools').product(*(tuple(domains(incident[edge])) for edge in edges)):
		request = dict(zip(edges, config))
		check = plan_nonmanifold_edge_repair(mesh, forced_partitions=request)
		if not check.feasible:
			continue
		pairs = [(edge, pair) for edge, groups in check.induced_partitions
			for pair in groups if len(pair) == 2]
		valid = [scores[(edge, pair)].continuation_deviation_deg for edge, pair in pairs
			if scores[(edge, pair)].geometrically_valid]
		key = (len(pairs), len(valid), -sum(valid), tuple(groups for _, groups in check.induced_partitions))
		if best_key is None or key[:3] > best_key[:3] or (key[:3] == best_key[:3] and key[3] < best_key[3]):
			best_key = key
	plan = plan_alternative_nonmanifold_edge_repair(mesh, max_evaluations_per_network=1000,
		max_total_evaluations=1000)
	actual = (plan.final_pair_count,
		sum(1 for _, _, _, valid, _ in plan.geometry_pair_evaluations if valid),
		-sum(angle for _, _, angle, valid, _ in plan.geometry_pair_evaluations if valid),
		tuple(groups for _, groups in plan.final_partitions))
	assert actual == best_key


def test_alternative_search_budget_retains_canonical_incumbent_and_forced_request():
	mesh = _mesh([(1, 0), (-1, 0), (0, 1)])
	plan = plan_alternative_nonmanifold_edge_repair(mesh,
		forced_partitions={(0, 1): [[0, 1], [2]]}, max_evaluations_per_network=1,
		max_total_evaluations=1)
	assert plan.feasible and plan.final_pair_count >= plan.initial_canonical_pair_count
	assert plan.network_searches[0].status == "feasible_full_objective_optimum_proven"
	assert plan.network_searches[0].greedy_candidate_evaluations == 0
	assert plan.network_searches[0].enumeration_evaluations == 1
	assert dict(plan.final_partitions)[(0, 1)] == ((0, 1), (2,))


def test_alternative_search_budget_limit_is_not_infeasibility():
	mesh = _mesh([(1, 0), (-1, 0), (0, 1), (0, -1)])
	plan = plan_alternative_nonmanifold_edge_repair(mesh,
		max_evaluations_per_network=1, max_total_evaluations=1)
	assert plan.feasible
	assert plan.network_searches[0].greedy_candidate_evaluations == 1
	assert plan.network_searches[0].enumeration_evaluations == 0
	assert plan.network_searches[0].status == "feasible_pair_count_optimum_proven"
	assert plan.network_searches[0].pair_count_optimality_proven
	assert not plan.network_searches[0].full_objective_optimality_proven


def test_alternative_search_composes_independent_network_optima_and_preserves_scope():
	base = _mesh([(1, 0), (-1, 0), (0, 1)])
	vertices = np.concatenate((base.m_vertices, base.m_vertices + np.asarray([10, 0, 0], dtype=np.float32)))
	polygons = [tuple(map(int, row)) for row in base.getPolygons()]
	polygons += [tuple(int(value) + len(base.m_vertices) for value in row) for row in base.getPolygons()]
	mesh = Mesh.createFromPolygons(vertices, polygons)
	plan = plan_alternative_nonmanifold_edge_repair(mesh, selected_edges=[(0, 1)])
	assert len(plan.network_searches) == 1
	assert plan.remaining_unselected_nonmanifold_edges == ((5, 6),)
	assert dict(plan.final_partitions)[(0, 1)]
	result = plan.execute(mesh)
	assert (5, 6) in analyze_topology(result.mesh).non_manifold_edges

	all_plan = plan_alternative_nonmanifold_edge_repair(mesh)
	assert len(all_plan.network_searches) == 2
	assert all(row.full_objective_optimality_proven for row in all_plan.network_searches)
	assert all_plan.final_pair_count == 2


def test_alternative_search_rejects_infeasible_canonical_scope_without_search():
	polygons = [[0, 1, k] for k in range(2, 6)]
	polygons += [[0, k, k + 1] for k in range(2, 5)] + [[0, 5, 2]]
	polygons += [[1, k, k + 1] for k in range(2, 5)] + [[1, 5, 2]]
	mesh = Mesh.createFromPolygons(np.asarray([[i, i % 3, i % 5] for i in range(6)], dtype=np.float32), polygons)
	plan = plan_alternative_nonmanifold_edge_repair(mesh, selected_edges=[(0, 1)])
	assert not plan.feasible and plan.failing_edges == ((0, 1),)
	assert plan.feasibility_evaluation_count == 1


def test_alternative_search_handles_undefined_scores_and_rejects_stale_geometry():
	mesh = _mesh([(0, 0), (1, 0), (-1, 0)])
	plan = plan_alternative_nonmanifold_edge_repair(mesh)
	assert plan.feasible and plan.pair_evaluations
	assert any(not row.geometrically_valid and row.continuation_deviation_deg is None
		for row in plan.pair_evaluations)
	changed = _mesh([(0, 0), (1, 0), (-1, 0)])
	changed.m_vertices[2, 2] += 0.25
	with pytest.raises(ValueError, match="geometry has changed"):
		plan.execute(changed)
	changed_topology = Mesh.createFromPolygons(mesh.m_vertices,
		[[1, 0, 2], [0, 1, 3], [0, 1, 4]])
	with pytest.raises(ValueError, match="topology has changed"):
		plan.execute(changed_topology)


def test_alternative_execution_preserves_mixed_polygon_partition_and_indexed_uv():
	mesh = Mesh.createFromPolygons(
		np.asarray([[0, 0, 0], [0, 0, 1], [1, 0, .5], [-1, 0, .5],
			[0, 1, .5], [1, 1, .5]], dtype=np.float32),
		[[0, 1, 2], [1, 0, 3], [0, 1, 4, 5]])
	mesh.m_tcoords = np.asarray([[0, 0], [1, 0], [0, 1], [1, 1]], dtype=np.float32)
	mesh.m_tindices = np.asarray([[0, 1, 2], [1, 0, 3], [0, 1, 2], [0, 2, 3]], dtype=np.int32)
	polygons = tuple(tuple(map(int, row)) for row in mesh.getPolygons())
	uv, indices = np.array(mesh.m_tcoords, copy=True), np.array(mesh.m_tindices, copy=True)
	plan = plan_alternative_nonmanifold_edge_repair(mesh)
	result = plan.execute(mesh)
	assert result.report.realized_partitions == plan.final_partitions
	assert tuple(tuple(result.output_to_source[int(v)] for v in row)
		for row in result.mesh.getPolygons()) == polygons
	assert np.array_equal(result.mesh.m_tcoords, uv)
	assert np.array_equal(result.mesh.m_tindices, indices)
