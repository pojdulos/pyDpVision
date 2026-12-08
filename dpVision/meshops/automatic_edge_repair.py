"""Geometry-guided preferences with exact conditional edge-repair planning."""

from bisect import bisect_left, bisect_right
from collections import defaultdict, deque
from dataclasses import dataclass
import hashlib
import math
import time
from fractions import Fraction

import numpy as np

from .edge_repair_planning import (
	NonmanifoldEdgeNetwork, _plan_prepared_edge_repair,
	_prepare_edge_repair_context, _topology_fingerprint,
)
from .operations import _validate_input_mesh


@dataclass(frozen=True)
class EdgePairEvaluation:
	"""Winding-independent local continuation score for two source polygons."""

	edge: tuple
	polygon_ids: tuple
	continuation_deviation_deg: object
	geometrically_valid: bool
	winding_compatible: object
	invalid_reason: str


@dataclass(frozen=True)
class AutomaticEdgeRepairDecision:
	"""One complete proposed partition and its conditional feasibility outcome."""

	edge: tuple
	proposed_partition: tuple
	accepted: bool
	reason: str
	feasibility_failure_reasons: tuple = ()


@dataclass(frozen=True)
class AutomaticNonmanifoldEdgeRepairPlan:
	"""Immutable geometry-bound plan; execution delegates to the strict executor."""

	selected_edges: tuple
	networks: tuple
	policy: str
	max_deviation_deg: float
	min_margin_deg: float
	pair_evaluations: tuple
	proposed_partitions: tuple
	decisions: tuple
	final_partitions: tuple
	geometry_preferred_pairs: tuple
	topology_induced_pairs: tuple
	ambiguous_pairs: tuple
	undefined_pairs: tuple
	feasible: bool
	failing_edges: tuple
	failure_reasons: tuple
	baseline_pair_count: int
	baseline_singleton_count: int
	final_pair_count: int
	final_singleton_count: int
	baseline_boundary_edge_count: int
	final_boundary_edge_count: int
	feasibility_evaluation_count: int
	remaining_unselected_nonmanifold_edges: tuple
	phase_seconds: tuple
	_final_plan: object
	_topology_fingerprint: str
	_geometry_fingerprint: str
	unavailable_pairs: tuple = ()

	def execute(self, mesh):
		"""Reject stale topology or coordinates, then execute the exact plan."""
		if not self.feasible:
			raise ValueError("infeasible automatic edge repair plan cannot be executed")
		vertices, polygons = _validate_input_mesh(mesh)
		if _topology_fingerprint(polygons, len(vertices)) != self._topology_fingerprint:
			raise ValueError("automatic edge repair plan source topology has changed")
		if _geometry_fingerprint(vertices) != self._geometry_fingerprint:
			raise ValueError("automatic edge repair plan source geometry has changed")
		return self._final_plan.execute(mesh)


def _geometry_fingerprint(vertices):
	array = np.array(vertices, dtype=np.float64, order="C", copy=True)
	array[array == 0] = 0.0  # canonicalize signed zero; dtype is not geometry.
	digest = hashlib.sha256()
	digest.update(repr(array.shape).encode("ascii"))
	digest.update(array.tobytes())
	return digest.hexdigest()


def _exact_cross_direction(p0, p1, p2):
	"""Return a scaled exact cross product for nearly collinear float inputs."""
	points = [[Fraction.from_float(float(value)) for value in point]
		for point in (p0, p1, p2)]
	direction = [points[1][i] - points[0][i] for i in range(3)]
	offset = [points[2][i] - points[0][i] for i in range(3)]
	cross = [direction[1] * offset[2] - direction[2] * offset[1],
		direction[2] * offset[0] - direction[0] * offset[2],
		direction[0] * offset[1] - direction[1] * offset[0]]
	scale = max(map(abs, cross))
	if scale == 0:
		return None
	return np.asarray([float(value / scale) for value in cross], dtype=np.float64)


def _edge_polygon_direction(edge, polygon, vertices):
	"""Return the fixed-fan triangle transverse vector adjacent to a polygon edge."""
	row = tuple(map(int, polygon))
	for i, a in enumerate(row):
		b = row[(i + 1) % len(row)]
		if {a, b} == set(edge):
			if len(row) == 3:
				third = row[(i + 2) % 3]
			elif len(row) == 4:
				# Host fixed fan is (0,1,2) and (0,2,3); quad
				# boundary sides therefore use these adjacent third corners.
				third = row[(2, 0, 0, 2)[i]]
			else:
				return None, "unsupported_source_polygon_size"
			break
	else:
		return None, "source_edge_not_in_polygon"
	p0, p1, p2 = (np.asarray(vertices[k], dtype=np.float64) for k in (edge[0], edge[1], third))
	if not (np.all(np.isfinite(p0)) and np.all(np.isfinite(p1)) and np.all(np.isfinite(p2))):
		return None, "nonfinite_source_geometry"
	direction = p1 - p0
	offset = p2 - p0
	if not np.all(np.isfinite(direction)) or not np.all(np.isfinite(offset)):
		return None, "nonfinite_source_geometry"
	direction_scale = float(np.max(np.abs(direction)))
	offset_scale = float(np.max(np.abs(offset)))
	if direction_scale == 0.0:
		return None, "zero_length_or_nonfinite_source_edge"
	if offset_scale == 0.0:
		return None, "degenerate_adjacent_triangle"
	direction_scaled = direction / direction_scale
	unit = direction_scaled / float(np.linalg.norm(direction_scaled))
	offset_scaled = offset / offset_scale
	products = ((direction_scaled[1] * offset_scaled[2], direction_scaled[2] * offset_scaled[1]),
		(direction_scaled[2] * offset_scaled[0], direction_scaled[0] * offset_scaled[2]),
		(direction_scaled[0] * offset_scaled[1], direction_scaled[1] * offset_scaled[0]))
	cross = np.asarray([math.fsum((left, -right)) for left, right in products], dtype=np.float64)
	product_scale = max(sum(abs(value) for value in pair) for pair in products)
	roundoff_bound = 8.0 * np.finfo(np.float64).eps * product_scale
	if float(np.max(np.abs(cross))) <= roundoff_bound:
		# Only near the floating-point cancellation bound, use exact rational
		# arithmetic on the stored binary coordinates. This rejects exact
		# collinearity without imposing a geometric tolerance; nonzero exact
		# determinants preserve near-collinear, representable triangles.
		cross = _exact_cross_direction(p0, p1, p2)
		if cross is None:
			return None, "degenerate_adjacent_triangle"
	else:
		cross /= float(np.max(np.abs(cross)))
	transverse = np.cross(cross, unit)
	norm = float(np.linalg.norm(transverse))
	if not np.all(np.isfinite(transverse)) or not np.isfinite(norm):
		return None, "nonfinite_transverse_direction"
	if norm == 0.0:
		return None, "degenerate_adjacent_triangle"
	return transverse / norm, ""


def _evaluate_pairs(edge, polygons, vertices, incident):
	ids = tuple(sorted(incident))
	directions = {pid: _edge_polygon_direction(edge, polygons[pid], vertices) for pid in ids}
	# Existing winding information is diagnostic only and never enters the score.
	winding = {}
	for pid in ids:
		row = tuple(map(int, polygons[pid]))
		directed = [(row[i], row[(i + 1) % len(row)]) for i in range(len(row))]
		winding[pid] = next((1 if pair == edge else -1 for pair in directed
			if set(pair) == set(edge)), None)
	result = []
	for i, left in enumerate(ids):
		for right in ids[i + 1:]:
			a, reason_a = directions[left]
			b, reason_b = directions[right]
			valid = a is not None and b is not None
			angle = None
			if valid:
				angle = math.degrees(math.acos(float(np.clip(-np.dot(a, b), -1.0, 1.0))))
			result.append(EdgePairEvaluation(edge, (left, right), angle, valid,
				None if winding[left] is None or winding[right] is None else winding[left] != winding[right],
				reason_a or reason_b))
	return tuple(result)


def _selected_networks(selected_edges, incidence):
	"""Build edge-connected components restricted to the fixed selected scope."""
	by_vertex = defaultdict(list)
	for edge in selected_edges:
		for vertex in edge:
			by_vertex[vertex].append(edge)
	remaining = set(selected_edges)
	networks = []
	expanded_vertices = set()
	while remaining:
		seed = min(remaining)
		remaining.remove(seed)
		queue = deque([seed])
		component = []
		while queue:
			edge = queue.popleft()
			component.append(edge)
			for vertex in edge:
				if vertex in expanded_vertices:
					continue
				expanded_vertices.add(vertex)
				for adjacent in by_vertex[vertex]:
					if adjacent in remaining:
						remaining.remove(adjacent)
						queue.append(adjacent)
		component = tuple(sorted(component))
		vertices = tuple(sorted({vertex for edge in component for vertex in edge}))
		polygons = tuple(sorted({pid for edge in component for pid in incidence[edge]}))
		networks.append(NonmanifoldEdgeNetwork(component, vertices, polygons,
			tuple((edge, len(incidence[edge])) for edge in component)))
	return tuple(networks)


def _candidate_partition(edge, current, evaluations, policy, max_deviation, min_margin):
	"""Build bounded disjoint pairs, retaining every pair already induced by T10."""
	groups = [tuple(group) for group in current]
	pairs = [group for group in groups if len(group) == 2]
	available = {pid for group in groups if len(group) == 1 for pid in group}
	candidates = [row for row in evaluations if row.geometrically_valid
		and set(row.polygon_ids).issubset(available)]
	if policy == "conservative":
		by_polygon = defaultdict(list)
		for row in candidates:
			for pid in row.polygon_ids:
				by_polygon[pid].append(row)
		for rows in by_polygon.values():
			rows.sort(key=lambda item: (item.continuation_deviation_deg, item.polygon_ids))
		qualified = []
		for row in candidates:
			if row.continuation_deviation_deg > max_deviation:
				continue
			competitors = []
			for pid in row.polygon_ids:
				rows = by_polygon[pid]
				other = rows[1] if rows[0] is row and len(rows) > 1 else rows[0] if rows[0] is not row else None
				if other is not None:
					competitors.append(other.continuation_deviation_deg)
			if competitors and min(competitors) - row.continuation_deviation_deg < min_margin:
				continue
			qualified.append(row)
		candidates = qualified
	# Greedy deterministic disjoint matching, prioritizing smallest deviation then IDs.
	for row in sorted(candidates, key=lambda item: (item.continuation_deviation_deg, item.polygon_ids)):
		if set(row.polygon_ids).issubset(available):
			pairs.append(row.polygon_ids)
			available.difference_update(row.polygon_ids)
	return tuple(sorted(pairs + [(pid,) for pid in available]))


def plan_automatic_nonmanifold_edge_repair(mesh, *, selected_edges=None,
		policy="conservative", max_deviation_deg=30.0, min_margin_deg=10.0):
	"""Plan geometric edge preferences using one operation-scoped preparation."""
	started = time.perf_counter()
	_validate_automatic_parameters(policy, max_deviation_deg, min_margin_deg)
	context = _prepare_edge_repair_context(mesh)
	return _plan_automatic_prepared(context, selected_edges=selected_edges,
		policy=policy, max_deviation_deg=max_deviation_deg,
		min_margin_deg=min_margin_deg, include_preparation=True,
		started=started, validate_parameters=False)


def _validate_automatic_parameters(policy, max_deviation_deg, min_margin_deg):
	if policy not in ("conservative", "connectivity"):
		raise ValueError("policy must be 'conservative' or 'connectivity'")
	for name, value in (("max_deviation_deg", max_deviation_deg), ("min_margin_deg", min_margin_deg)):
		if isinstance(value, (bool, np.bool_)) or not np.isfinite(value) or value < 0:
			raise ValueError(f"{name} must be finite and nonnegative")


def _plan_automatic_prepared(context, *, selected_edges=None, policy="conservative",
		max_deviation_deg=30.0, min_margin_deg=10.0, include_preparation=True,
		started=None, validate_parameters=True):
	"""Rank geometric continuation pairs and validate whole-edge requests with T10.

	The conservative ambiguity margin is the required angular gap between a
	candidate and every competing pair sharing either polygon. Connectivity uses
	greedy disjoint matching. Neither policy is a calibrated probability or an
	exact optimizer.
	"""
	if started is None:
		started = time.perf_counter()
	if validate_parameters:
		_validate_automatic_parameters(policy, max_deviation_deg, min_margin_deg)
	max_deviation_deg, min_margin_deg = float(max_deviation_deg), float(min_margin_deg)
	vertices, polygons, incidence = context.vertices, context.polygons, context.incidence
	# The prepared planner owns the exact same edge-selection validation and
	# normalization as the public topology-only API.
	baseline_started = time.perf_counter()
	baseline = _plan_prepared_edge_repair(context, selected_edges=selected_edges,
		include_preparation=include_preparation)
	selected_edges_normalized = baseline.selected_edges
	baseline_seconds = time.perf_counter() - baseline_started
	geometry_started = time.perf_counter()
	by_edge = {edge: _evaluate_pairs(edge, polygons, vertices, incidence[edge])
		for edge in selected_edges_normalized}
	evaluations = tuple(row for edge in selected_edges_normalized for row in by_edge[edge])
	geometry_seconds = time.perf_counter() - geometry_started
	accepted = {}
	decisions = []
	proposals = []
	checks = 1  # canonical all-free baseline
	diagnostic_clock = [0.0]
	accepted_geometry_pairs = {}
	last_accepted_plan = baseline
	feasibility_started = time.perf_counter()
	if baseline.feasible:
		current = dict(baseline.induced_partitions)
		for edge in selected_edges_normalized:
			proposal = _candidate_partition(edge, current[edge], by_edge[edge], policy,
				max_deviation_deg, min_margin_deg)
			proposals.append((edge, proposal))
			if proposal == current[edge]:
				reason = ("no_new_geometric_preference" if any(len(group) == 2 for group in proposal)
					else "no_accepted_geometric_pair")
				decisions.append(AutomaticEdgeRepairDecision(edge, proposal, False, reason))
				continue
			forced = dict(accepted)
			forced[edge] = proposal
			candidate = _plan_prepared_edge_repair(context,
				selected_edges=selected_edges_normalized, forced_partitions=forced,
				diagnostic_seconds=diagnostic_clock, include_preparation=False)
			checks += 1
			candidate_pairs = candidate.pair_count
			current_pairs = sum(len(group) == 2 for groups in current.values() for group in groups)
			candidate_partitions = dict(candidate.induced_partitions)
			preserves_pairs = all({group for group in groups if len(group) == 2}.issubset(
				{group for group in candidate_partitions.get(other_edge, ()) if len(group) == 2})
				for other_edge, groups in current.items())
			if candidate.feasible and candidate_pairs >= current_pairs and preserves_pairs:
				accepted[edge] = proposal
				old_pairs = {group for group in current[edge] if len(group) == 2}
				accepted_geometry_pairs[edge] = tuple(group for group in proposal
					if len(group) == 2 and group not in old_pairs)
				current = dict(candidate.induced_partitions)
				last_accepted_plan = candidate
				decisions.append(AutomaticEdgeRepairDecision(edge, proposal, True, "feasible_without_pair_count_reduction"))
			else:
				reason = ("topologically_infeasible" if not candidate.feasible else
					"pair_count_would_decrease" if candidate_pairs < current_pairs else
					"previously_induced_pair_would_be_lost")
				decisions.append(AutomaticEdgeRepairDecision(edge, proposal, False, reason,
					candidate.failure_reasons if not candidate.feasible else ()))
		feasibility_seconds = time.perf_counter() - feasibility_started
		final = last_accepted_plan
		final_plan_seconds = 0.0
	else:
		final = baseline
		feasibility_seconds = 0.0
		final_plan_seconds = 0.0
	final_partitions = dict(final.induced_partitions)
	base_partitions = dict(baseline.induced_partitions)
	geometry_pairs = tuple((edge, accepted_geometry_pairs[edge])
		for edge in selected_edges_normalized if accepted_geometry_pairs.get(edge))
	geometry_pair_set = {(edge, pair) for edge, pairs in geometry_pairs for pair in pairs}
	topology_pairs = tuple((edge, tuple(group for group in final_partitions.get(edge, ()) if len(group) == 2
		and (edge, group) not in geometry_pair_set)) for edge in selected_edges_normalized if edge in final_partitions)
	polygon_scores_by_edge = defaultdict(lambda: defaultdict(list))
	for row in evaluations:
		if row.geometrically_valid:
			for pid in row.polygon_ids:
				polygon_scores_by_edge[row.edge][pid].append(row.continuation_deviation_deg)
	for edge_scores in polygon_scores_by_edge.values():
		for scores in edge_scores.values():
			scores.sort()
	ambiguous = tuple(row for row in evaluations if row.geometrically_valid and policy == "conservative"
		and min_margin_deg > 0.0
		and row.continuation_deviation_deg <= max_deviation_deg
		and any(bisect_left(polygon_scores_by_edge[row.edge][pid],
				row.continuation_deviation_deg + min_margin_deg)
			- bisect_right(polygon_scores_by_edge[row.edge][pid],
				row.continuation_deviation_deg - min_margin_deg) > 1
			for pid in row.polygon_ids))
	undefined = tuple(row for row in evaluations if not row.geometrically_valid)
	unavailable = tuple(row for row in evaluations if row.geometrically_valid
		and any(row.polygon_ids != group and set(row.polygon_ids) & set(group)
			for group in final_partitions.get(row.edge, ()) if len(group) == 2))
	count = lambda parts, n: sum(len(group) == n for groups in parts.values() for group in groups)
	return AutomaticNonmanifoldEdgeRepairPlan(selected_edges_normalized,
		_selected_networks(selected_edges_normalized, incidence), policy, max_deviation_deg, min_margin_deg,
		evaluations, tuple(proposals), tuple(decisions), final.induced_partitions,
		geometry_pairs, topology_pairs, ambiguous, undefined, final.feasible,
		final.failing_edges, final.failure_reasons, count(base_partitions, 2),
		count(base_partitions, 1), final.pair_count, final.singleton_count,
		baseline.predicted_boundary_edge_count, final.predicted_boundary_edge_count, checks,
		final.remaining_unselected_nonmanifold_edges,
		(("source_indexing", context.preparation_seconds if include_preparation else 0.0),
			("canonical_baseline_evaluation", baseline_seconds),
			("geometric_candidate_evaluation", geometry_seconds),
			("conditional_feasibility_evaluation", feasibility_seconds),
			("conflict_diagnostic_evaluation", diagnostic_clock[0]),
			("final_plan_construction", final_plan_seconds), ("planning_total", time.perf_counter()-started)),
		final, context.topology_fingerprint,
		context.geometry_fingerprint or _geometry_fingerprint(vertices),
		unavailable_pairs=unavailable)
