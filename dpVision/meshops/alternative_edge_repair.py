"""Bounded deterministic search over alternative nonmanifold edge partitions."""

from dataclasses import dataclass
import time

import numpy as np

from .automatic_edge_repair import (
	_candidate_partition, _evaluate_pairs, _geometry_fingerprint, _selected_networks,
)
from .edge_repair_planning import (
	_plan_prepared_edge_repair, _prepare_edge_repair_context, _topology_fingerprint,
)
from .operations import _validate_input_mesh

_MAX_EXACT_PARTITION_INCIDENCE = 256


def _partition_count(n):
	"""Count singleton/pair partitions without constructing the domain."""
	if n < 2:
		return 1
	previous, current = 1, 1
	for size in range(2, n + 1):
		previous, current = current, current + (size - 1) * previous
	return current


def _iter_partitions(ids, pair_order):
	"""Lazily yield each singleton/pair partition once, pair branches first."""
	ids = tuple(ids)
	choices = {pid: tuple(other for other in pair_order.get(pid, ()) if other in ids)
		for pid in ids}
	stack = [(ids, ())]
	while stack:
		remaining, groups = stack.pop()
		if not remaining:
			yield tuple(sorted(tuple(sorted(group)) for group in groups))
			continue
		first = remaining[0]
		tail = remaining[1:]
		tail_set = set(tail)
		# Push the singleton last so preferred pair branches are visited first.
		stack.append((tail, groups + ((first,),)))
		for other in reversed(choices[first]):
			if other in tail_set:
				stack.append((tuple(pid for pid in tail if pid != other),
					groups + ((first, other),)))


def _iter_products(iterables):
	"""Yield a product without itertools.product's eager pool conversion."""
	if not iterables:
		yield ()
		return
	iterators = [iter(iterables[0]())]
	values = []
	depth = 0
	while depth >= 0:
		try:
			value = next(iterators[depth])
		except StopIteration:
			iterators.pop()
			if len(values) > depth:
				values.pop()
			depth -= 1
			continue
		if len(values) == depth:
			values.append(value)
		else:
			values[depth] = value
		if depth == len(iterables) - 1:
			yield tuple(values)
		else:
			depth += 1
			iterators.append(iter(iterables[depth]()))


@dataclass(frozen=True)
class AlternativeNetworkSearch:
	"""Bounded search summary for one independent selected-edge network."""
	edge_ids: tuple
	edge_incidence_counts: tuple
	estimated_unrestricted_configurations: int
	declared_domain: str
	initial_objective: tuple
	best_objective: tuple
	greedy_candidate_evaluations: int
	enumeration_evaluations: int
	enumeration_feasible_configurations: int
	enumeration_rejected_configurations: int
	status: str
	enumeration_safety_limit_reason: object
	pair_count_upper_bound: int
	pair_count_optimality_proven: bool
	full_objective_optimality_proven: bool
	selected_partitions: tuple


@dataclass(frozen=True)
class AlternativeNonmanifoldEdgeRepairPlan:
	"""Immutable geometry-bound bounded search result with strict execution."""
	selected_edges: tuple
	forced_edges: tuple
	networks: tuple
	network_searches: tuple
	policy: str
	feasible: bool
	failing_edges: tuple
	failure_reasons: tuple
	initial_canonical_pair_count: int
	initial_greedy_pair_count: object
	final_pair_count: int
	final_singleton_count: int
	predicted_boundary_edge_count: int
	retained_pairs: tuple
	replaced_pairs: tuple
	newly_selected_pairs: tuple
	geometry_pair_evaluations: tuple
	remaining_unselected_nonmanifold_edges: tuple
	preparation_count: int
	feasibility_evaluation_count: int
	phase_seconds: tuple
	_final_plan: object
	_topology_fingerprint: str
	_geometry_fingerprint: str
	pair_evaluations: tuple = ()

	def execute(self, mesh):
		"""Reject stale geometry/topology and use strict detached execution."""
		if not self.feasible:
			raise ValueError("infeasible alternative edge repair plan cannot be executed")
		vertices, polygons = _validate_input_mesh(mesh)
		if _topology_fingerprint(polygons, len(vertices)) != self._topology_fingerprint:
			raise ValueError("alternative edge repair source topology has changed")
		if _geometry_fingerprint(vertices) != self._geometry_fingerprint:
			raise ValueError("alternative edge repair source geometry has changed")
		return self._final_plan.execute(mesh)

	@property
	def final_partitions(self):
		"""Return the exact complete partition map selected for execution."""
		return self._final_plan.executable_partitions


def _objective(partitions, scores):
	pairs = [(edge, tuple(pair)) for edge, groups in partitions
		for pair in groups if len(pair) == 2]
	valid = [scores[(edge, pair)].continuation_deviation_deg for edge, pair in pairs
		if (edge, pair) in scores and scores[(edge, pair)].geometrically_valid]
	return (len(pairs), len(valid), -float(sum(valid)))


def plan_alternative_nonmanifold_edge_repair(mesh, *, selected_edges=None,
		forced_partitions=None, max_evaluations_per_network=4096,
		max_total_evaluations=20000):
	"""Search alternative partitions using one operation-scoped preparation."""
	started = time.perf_counter()
	_validate_search_budgets(max_evaluations_per_network, max_total_evaluations)
	context = _prepare_edge_repair_context(mesh)
	return _plan_alternative_prepared(context, selected_edges=selected_edges,
		forced_partitions=forced_partitions,
		max_evaluations_per_network=max_evaluations_per_network,
		max_total_evaluations=max_total_evaluations, include_preparation=True,
		started=started, validate_budgets=False)


def _validate_search_budgets(max_evaluations_per_network, max_total_evaluations):
	for name, value in (("max_evaluations_per_network", max_evaluations_per_network),
			("max_total_evaluations", max_total_evaluations)):
		if isinstance(value, (bool, np.bool_)) or not isinstance(value, (int, np.integer)) or value < 1:
			raise ValueError(f"{name} must be a positive integer")


def _plan_alternative_prepared(context, *, selected_edges=None,
		forced_partitions=None, max_evaluations_per_network=4096,
		max_total_evaluations=20000, include_preparation=True, started=None,
		validate_budgets=True):
	"""Search deterministic complete singleton/pair partitions within fixed scope.

	Connectivity admits undefined-score pairs and ranks them below defined pairs
	when pair counts tie. This entry point has no policy selector; conservative
	planning remains available through the existing automatic planner.
	"""
	if started is None:
		started = time.perf_counter()
	if validate_budgets:
		_validate_search_budgets(max_evaluations_per_network, max_total_evaluations)
	baseline_started = time.perf_counter()
	baseline = _plan_prepared_edge_repair(context, selected_edges=selected_edges,
		forced_partitions=forced_partitions, include_preparation=include_preparation)
	baseline_seconds = time.perf_counter() - baseline_started
	if not baseline.feasible:
		return _infeasible_result(context, baseline, started, baseline_seconds,
			include_preparation)
	selected = baseline.selected_edges
	forced = dict(baseline.normalized_forced_partitions)
	networks = _selected_networks(selected, context.incidence)
	geometry_started = time.perf_counter()
	score_rows_list = []
	for edge in selected:
		if edge in forced or len(context.incidence[edge]) <= _MAX_EXACT_PARTITION_INCIDENCE:
			score_rows_list.extend(_evaluate_pairs(
				edge, context.polygons, context.vertices, context.incidence[edge]))
	score_rows = tuple(score_rows_list)
	geometry_seconds = time.perf_counter() - geometry_started
	scores = {(row.edge, row.polygon_ids): row for row in score_rows}
	pair_order = {}
	scores_by_edge = {edge: [] for edge in selected}
	for row in score_rows:
		scores_by_edge[row.edge].append(row)
	for edge in selected:
		ids = tuple(sorted(context.incidence[edge]))
		if edge not in forced and len(ids) > _MAX_EXACT_PARTITION_INCIDENCE:
			continue
		valid = sorted((row for row in scores_by_edge[edge] if row.geometrically_valid),
			key=lambda row: (row.continuation_deviation_deg, row.polygon_ids))
		order = {pid: [] for pid in ids}
		for row in valid:
			for pid in row.polygon_ids:
				order[pid].append(row.polygon_ids[1] if row.polygon_ids[0] == pid else row.polygon_ids[0])
		for pid in ids:
			order[pid].extend(other for other in ids if other != pid and other not in order[pid])
		pair_order[edge] = order
	initial = dict(baseline.induced_partitions)
	search_started = time.perf_counter()
	greedy_parts_by_network = {}
	greedy_counts = {}
	greedy_total = 0
	greedy_complete = True
	for network in networks:
		current = dict(initial)
		accepted = dict(forced)
		greedy_counts[network.edge_ids] = 0
		for edge in network.edge_ids:
			if edge in forced or len(context.incidence[edge]) > _MAX_EXACT_PARTITION_INCIDENCE:
				continue
			proposal = _candidate_partition(edge, current[edge],
					tuple(scores_by_edge[edge]), "connectivity", 30.0, 10.0)
			if proposal == current[edge]:
				continue
			if (greedy_counts[network.edge_ids] >= int(max_evaluations_per_network) or
					greedy_total >= int(max_total_evaluations)):
				greedy_complete = False
				break
			request = dict(accepted)
			request[edge] = proposal
			candidate = _plan_prepared_edge_repair(context, selected_edges=selected,
				forced_partitions=request, include_preparation=False)
			greedy_counts[network.edge_ids] += 1
			greedy_total += 1
			candidate_parts = dict(candidate.induced_partitions)
			current_pairs = sum(len(group) == 2 for groups in current.values() for group in groups)
			preserves = all({group for group in groups if len(group) == 2}.issubset(
				{group for group in candidate_parts.get(other, ()) if len(group) == 2})
				for other, groups in current.items())
			if candidate.feasible and candidate.pair_count >= current_pairs and preserves:
				accepted[edge] = proposal
				current = candidate_parts
		greedy_parts_by_network[network.edge_ids] = tuple(
			(edge, current[edge]) for edge in network.edge_ids)
		if not greedy_complete:
			break
	best_by_network = []
	rows = []
	search_evaluations = 0
	for network in networks:
		edges = network.edge_ids
		free = tuple(edge for edge in edges if edge not in forced)
		initial_parts = greedy_parts_by_network.get(edges,
			tuple((edge, initial[edge]) for edge in edges))
		initial_obj = _objective(initial_parts, scores)
		count = 1
		for edge in free:
			count *= _partition_count(len(context.incidence[edge]))
		best_obj, best_parts = initial_obj, initial_parts
		feasible_count = rejected_count = evaluations = 0
		exhausted = True
		# The first T10 call establishes the canonical feasible incumbent. Search
		# calls below count one complete requested network configuration each.
		greedy_count = greedy_counts.get(edges, 0)
		limit = min(int(max_evaluations_per_network) - greedy_count,
			int(max_total_evaluations) - greedy_total - search_evaluations)
		safety_reason = None
		if any(len(context.incidence[edge]) > _MAX_EXACT_PARTITION_INCIDENCE for edge in free):
			safety_reason = (f"exact partition enumeration is limited to incidence <= "
				f"{_MAX_EXACT_PARTITION_INCIDENCE}")
			exhausted = False
		elif limit <= 0:
			exhausted = False
		else:
			iterables = [lambda edge=edge: _iter_partitions(
				tuple(sorted(context.incidence[edge])), pair_order[edge])
				for edge in free]
			for selection in (_iter_products(iterables) if iterables else ((),)):
				if evaluations >= limit:
					exhausted = False
					break
				request = dict(forced)
				request.update(zip(free, selection))
				candidate = _plan_prepared_edge_repair(context, selected_edges=selected,
					forced_partitions=request, include_preparation=False)
				evaluations += 1
				search_evaluations += 1
				if not candidate.feasible:
					rejected_count += 1
					continue
				feasible_count += 1
				parts = tuple((edge, dict(candidate.induced_partitions)[edge]) for edge in edges)
				obj = _objective(parts, scores)
				key = (obj[0], obj[1], obj[2], tuple(tuple(group for group in groups)
					for _, groups in parts))
				best_key = (best_obj[0], best_obj[1], best_obj[2], tuple(groups for _, groups in best_parts))
				if key[:3] > best_key[:3] or (key[:3] == best_key[:3] and key[3] < best_key[3]):
					best_obj, best_parts = obj, parts
			if evaluations == limit and count > evaluations:
				exhausted = False
		best_by_network.append((network, best_parts))
		upper = sum(sum(len(group) == 2 for group in forced[edge]) if edge in forced
			else len(context.incidence[edge]) // 2 for edge in edges)
		pair_optimal = exhausted or best_obj[0] == upper
		full_optimal = exhausted
		status = ("feasible_full_objective_optimum_proven" if full_optimal else
			"feasible_pair_count_optimum_proven" if pair_optimal else
			"feasible_enumeration_safety_limit" if safety_reason else
			"feasible_budget_exhausted")
		rows.append(AlternativeNetworkSearch(edges, network.edge_incidence_counts, count,
			"all complete singleton/pair partitions; exact caller-forced partitions fixed",
			initial_obj, best_obj, greedy_count, evaluations,
			feasible_count, rejected_count, status, safety_reason,
			upper, pair_optimal, full_optimal, best_parts))
	search_seconds = time.perf_counter() - search_started
	combined = dict(initial)
	for _, partitions in best_by_network:
		combined.update(partitions)
	final_started = time.perf_counter()
	final = _plan_prepared_edge_repair(context, selected_edges=selected,
		forced_partitions=combined, include_preparation=False)
	final_seconds = time.perf_counter() - final_started
	if not final.feasible:
		raise RuntimeError("independent network optima failed global T10 composition")
	greedy_pairs = {(edge, group) for partitions in greedy_parts_by_network.values()
		for edge, groups in partitions for group in groups if len(group) == 2}
	incumbent_partitions = dict(initial)
	for partitions in greedy_parts_by_network.values():
		incumbent_partitions.update(partitions)
	incumbent_pairs = {(edge, group) for edge, groups in incumbent_partitions.items()
		for group in groups if len(group) == 2}
	final_pairs = {(edge, group) for edge, groups in final.induced_partitions for group in groups if len(group) == 2}
	geometry_pairs = tuple((row.edge, row.polygon_ids, row.continuation_deviation_deg,
		row.geometrically_valid, row.winding_compatible) for row in score_rows
		if (row.edge, row.polygon_ids) in final_pairs)
	return AlternativeNonmanifoldEdgeRepairPlan(selected, baseline.forced_edges, networks,
		tuple(rows), "connectivity", True, (), (), baseline.pair_count,
		sum(1 for _ in greedy_pairs) if greedy_complete else None, final.pair_count,
		final.singleton_count, final.predicted_boundary_edge_count,
		tuple(sorted(incumbent_pairs & final_pairs)), tuple(sorted(incumbent_pairs - final_pairs)),
		tuple(sorted(final_pairs - incumbent_pairs)), geometry_pairs,
		final.remaining_unselected_nonmanifold_edges, 1 if include_preparation else 0,
		2 + greedy_total + search_evaluations,
		(("source_indexing", context.preparation_seconds if include_preparation else 0.0),
		 ("canonical_baseline_evaluation", baseline_seconds),
		 ("geometric_candidate_evaluation", geometry_seconds),
		 ("greedy_and_bounded_search", search_seconds),
		 ("final_validation", final_seconds),
		 ("planning_total", time.perf_counter()-started)), final, context.topology_fingerprint,
		context.geometry_fingerprint or _geometry_fingerprint(context.vertices), score_rows)


def _infeasible_result(context, baseline, started, baseline_seconds, include_preparation=True):
	return AlternativeNonmanifoldEdgeRepairPlan(baseline.selected_edges, baseline.forced_edges,
		(), (), "connectivity", False, baseline.failing_edges, baseline.failure_reasons,
		baseline.pair_count, None, baseline.pair_count, baseline.singleton_count,
		baseline.predicted_boundary_edge_count, (), (), (), (),
		baseline.remaining_unselected_nonmanifold_edges, 1 if include_preparation else 0, 1,
		(("source_indexing", context.preparation_seconds if include_preparation else 0.0),
		 ("canonical_baseline_evaluation", baseline_seconds),
		 ("planning_total", time.perf_counter()-started)),
		baseline, context.topology_fingerprint,
		context.geometry_fingerprint or _geometry_fingerprint(context.vertices))
