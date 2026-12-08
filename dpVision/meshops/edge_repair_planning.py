"""Read-only canonical completion planning for nonmanifold source edges."""

from collections import defaultdict, deque
from dataclasses import dataclass
import hashlib
import time

import numpy as np

from .edge_separation import (
	_integer, _normalize_partitions, _polygon_corner_maps,
	_constraint_components, _infeasibility_chains, separate_nonmanifold_edges,
)
from .operations import _validate_input_mesh, _validate_custom_mesh_attributes
from .welding import _polygon_edge_data


@dataclass(frozen=True)
class NonmanifoldEdgeNetwork:
	"""One edge-connected component of source nonmanifold edges."""

	edge_ids: tuple
	vertex_ids: tuple
	polygon_ids: tuple
	edge_incidence_counts: tuple


@dataclass(frozen=True)
class NonmanifoldEdgeRepairPlan:
	"""Immutable topology-bound plan; execution delegates to strict separation."""

	selected_edges: tuple
	forced_edges: tuple
	free_edges: tuple
	normalized_forced_partitions: tuple
	induced_partitions: tuple
	feasible: bool
	failing_edges: tuple
	failure_reasons: tuple
	executable_partitions: tuple
	pair_count: int
	singleton_count: int
	predicted_boundary_edge_count: int
	remaining_unselected_nonmanifold_edges: tuple
	phase_seconds: tuple
	_topology_fingerprint: str

	def execute(self, mesh):
		"""Execute a feasible plan on the same authoritative source topology."""
		if not self.feasible:
			raise ValueError("infeasible edge repair plan cannot be executed")
		vertices, polygons = _validate_input_mesh(mesh)
		if _topology_fingerprint(polygons, len(vertices)) != self._topology_fingerprint:
			raise ValueError("edge repair plan source topology has changed")
		return separate_nonmanifold_edges(mesh,
			edge_partitions=dict(self.executable_partitions))


def _topology_fingerprint(polygons, vertex_count):
	rows = tuple(tuple(map(int, row)) for row in polygons)
	value = repr((int(vertex_count), rows)).encode("ascii")
	return hashlib.sha256(value).hexdigest()


def _edge_selection(values, incidence, what):
	if values is None:
		return tuple(sorted(edge for edge, uses in incidence.items() if len(uses) > 2))
	try:
		iterator = iter(values)
	except TypeError as exc:
		raise TypeError(f"{what} must be an iterable of source edges") from exc
	selected = set()
	for raw in iterator:
		try:
			pair = tuple(raw)
		except TypeError as exc:
			raise TypeError("each source edge must contain two integer vertex IDs") from exc
		if len(pair) != 2:
			raise ValueError("each source edge must contain two integer vertex IDs")
		a, b = (_integer(x, "edge endpoint") for x in pair)
		if a == b:
			raise ValueError("self-loop source edges are unsupported")
		edge = (min(a, b), max(a, b))
		if edge not in incidence or len(incidence[edge]) <= 2:
			raise ValueError(f"selected source edge {edge} is not nonmanifold")
		selected.add(edge)
	return tuple(sorted(selected))


def find_nonmanifold_edge_networks(mesh):
	"""Group source nonmanifold edges by shared source vertex identity.

	Coordinate coincidence and derived triangulation diagonals do not connect
	networks. Separate networks are independent because supported equality
	constraints only join corners at the same source vertex ID.
	"""
	vertices, polygons = _validate_input_mesh(mesh)
	incidence, _, malformed = _polygon_edge_data(polygons)
	if malformed:
		raise ValueError(f"mesh contains malformed repeated source edges: {malformed[:8]}")
	edges = tuple(sorted(edge for edge, uses in incidence.items() if len(uses) > 2))
	by_vertex = defaultdict(list)
	for edge in edges:
		for vertex in edge:
			by_vertex[vertex].append(edge)
	remaining = set(edges)
	networks = []
	expanded_vertices = set()
	while remaining:
		seed = min(remaining)
		queue = deque([seed])
		remaining.remove(seed)
		component = []
		while queue:
			edge = queue.popleft()
			component.append(edge)
			for vertex in edge:
				if vertex in expanded_vertices:
					continue
				expanded_vertices.add(vertex)
				for neighbor in by_vertex[vertex]:
					if neighbor in remaining:
						remaining.remove(neighbor)
						queue.append(neighbor)
		component = tuple(sorted(component))
		vertices_in = tuple(sorted({v for edge in component for v in edge}))
		polygons_in = tuple(sorted({pid for edge in component for pid in incidence[edge]}))
		networks.append(NonmanifoldEdgeNetwork(component, vertices_in, polygons_in,
			tuple((edge, len(incidence[edge])) for edge in component)))
	return tuple(networks)


@dataclass(frozen=True)
class _PreparedEdgeRepairContext:
	"""Operation-scoped validated topology reused across conditional plans."""

	vertices: object
	polygons: object
	incidence: object
	vertex_corners: object
	edge_corners: object
	vertex_edges: object
	topology_fingerprint: str
	source_boundary_edge_count: int
	nonmanifold_edges: tuple
	preparation_seconds: float
	geometry_fingerprint: str = ""


def _prepare_edge_repair_context(mesh, *, snapshot=False):
	"""Validate and index authoritative topology once for one planning operation."""
	started = time.perf_counter()
	vertices, polygons = _validate_input_mesh(mesh)
	_validate_custom_mesh_attributes(mesh)
	if np.asarray(mesh.m_tcoords).size and not np.asarray(mesh.m_tindices).size:
		raise ValueError("populated m_tcoords without explicit m_tindices is ambiguous")
	if snapshot:
		vertices = np.array(vertices, copy=True)
	incidence, _, malformed = _polygon_edge_data(polygons)
	if malformed:
		raise ValueError(f"mesh contains malformed repeated source edges: {malformed[:8]}")
	vertex_corners, edge_corners, vertex_edges = _polygon_corner_maps(polygons)
	fingerprint = _topology_fingerprint(polygons, len(vertices))
	geometry_fingerprint = ""
	if snapshot:
		from .automatic_edge_repair import _geometry_fingerprint
		geometry_fingerprint = _geometry_fingerprint(vertices)
		vertices.setflags(write=False)
		for polygon in polygons:
			polygon.setflags(write=False)
	source_boundary_edge_count = sum(len(uses) == 1 for uses in incidence.values())
	nonmanifold_edges = tuple(sorted(edge for edge, uses in incidence.items() if len(uses) > 2))
	return _PreparedEdgeRepairContext(vertices, polygons, incidence, vertex_corners,
		edge_corners, vertex_edges, fingerprint, source_boundary_edge_count,
		nonmanifold_edges, time.perf_counter() - started, geometry_fingerprint)


@dataclass(frozen=True, repr=False, eq=False)
class EdgeRepairPlanningContext:
	"""Reusable immutable topology and geometry snapshot for edge-repair planning.

	The context does not track changes to its source Mesh. Prepare a new context
	for modified source data. Returned plans retain their own execution checks.
	"""

	_prepared: object

	@property
	def source_vertex_count(self):
		return len(self._prepared.vertices)

	@property
	def source_polygon_count(self):
		return len(self._prepared.polygons)

	@property
	def source_nonmanifold_edges(self):
		return self._prepared.nonmanifold_edges

	@property
	def preparation_seconds(self):
		return self._prepared.preparation_seconds

	def incident_polygon_ids(self, edge):
		"""Return sorted source polygon IDs incident to a source edge."""
		key = _normalize_query_edge(edge)
		if key not in self._prepared.incidence:
			raise ValueError(f"source edge {key} is not present")
		return tuple(sorted(self._prepared.incidence[key]))

	def nonmanifold_edge_networks(self, selected_edges=None):
		"""Return immutable networks restricted to the requested source scope."""
		selected = _edge_selection(selected_edges, self._prepared.incidence, "selected_edges")
		from .automatic_edge_repair import _selected_networks
		return _selected_networks(selected, self._prepared.incidence)

	def plan(self, selected_edges=None, forced_partitions=None):
		"""Return a canonical completion plan for one request against this snapshot."""
		return _plan_prepared_edge_repair(self._prepared,
			selected_edges=selected_edges, forced_partitions=forced_partitions,
			include_preparation=False)

	def plan_automatic(self, selected_edges=None, policy="conservative",
			max_deviation_deg=30.0, min_margin_deg=10.0):
		"""Run the existing automatic planner with its accepted policy parameters."""
		from .automatic_edge_repair import _plan_automatic_prepared
		return _plan_automatic_prepared(self._prepared, selected_edges=selected_edges,
			policy=policy, max_deviation_deg=max_deviation_deg,
			min_margin_deg=min_margin_deg, include_preparation=False)

	def plan_alternative(self, selected_edges=None, forced_partitions=None,
			max_evaluations_per_network=4096, max_total_evaluations=20000):
		"""Run bounded alternative search with its existing budgets and semantics."""
		from .alternative_edge_repair import _plan_alternative_prepared
		return _plan_alternative_prepared(self._prepared, selected_edges=selected_edges,
			forced_partitions=forced_partitions,
			max_evaluations_per_network=max_evaluations_per_network,
			max_total_evaluations=max_total_evaluations, include_preparation=False)


def _normalize_query_edge(edge):
	try:
		values = tuple(edge)
		a, b = (_integer(value, "edge endpoint") for value in values)
	except (TypeError, ValueError) as exc:
		raise ValueError("edge must contain two integer vertex IDs") from exc
	if len(values) != 2 or a == b:
		raise ValueError("edge must contain two distinct integer vertex IDs")
	return min(a, b), max(a, b)


def prepare_edge_repair_context(mesh):
	"""Validate and capture an immutable source snapshot for repeated planning."""
	return EdgeRepairPlanningContext(_prepare_edge_repair_context(mesh, snapshot=True))


def plan_nonmanifold_edge_repair(mesh, *, selected_edges=None, forced_partitions=None):
	"""Compute the finest feasible singleton/pair completion without mutation.

	Selected edges without a forced partition are free. Unselected edges retain
	full incidence. The induced signature partition is the canonical finest
	completion; no pair preference or pair-count optimization is applied.
	"""
	context = _prepare_edge_repair_context(mesh)
	return _plan_prepared_edge_repair(context, selected_edges=selected_edges,
		forced_partitions=forced_partitions)


def _plan_prepared_edge_repair(context, *, selected_edges=None, forced_partitions=None,
		diagnostic_seconds=None, include_preparation=True):
	"""Evaluate one partition request against a private prepared topology."""
	started = time.perf_counter()
	vertices, polygons = context.vertices, context.polygons
	normalization_started = time.perf_counter()
	selected = _edge_selection(selected_edges, context.incidence, "selected_edges")
	selected_set = set(selected)
	if forced_partitions is None:
		forced_partitions = {}
	forced_rows, _ = _normalize_partitions(forced_partitions, polygons, len(vertices),
		incidence=context.incidence)
	forced = dict(forced_rows)
	if not set(forced).issubset(selected_set):
		extra = tuple(sorted(set(forced) - selected_set))
		raise ValueError(f"forced partitions must belong to selected edges: {extra}")
	forced_edges = tuple(sorted(forced))
	forced_set = set(forced_edges)
	free_edges = tuple(edge for edge in selected if edge not in forced_set)
	free_set = set(free_edges)
	normalization_seconds = time.perf_counter() - normalization_started
	completion_started = time.perf_counter()
	components, edge_corners = _constraint_components(forced_rows,
		context.vertex_corners, context.edge_corners, context.vertex_edges,
		selected_edges=selected)
	component_ids = {vertex: {corner: index for index, group in enumerate(groups)
		for corner in group} for vertex, groups in components.items()}
	induced = []
	failures = []
	all_partitions = {}
	for edge in selected:
		groups = defaultdict(list)
		for pid in sorted(context.incidence[edge]):
			uses = edge_corners[edge][pid]
			signature = tuple(component_ids[vertex][uses[vertex]] for vertex in edge)
			groups[signature].append(pid)
		partition = tuple(sorted(tuple(group) for group in groups.values()))
		induced.append((edge, partition))
		all_partitions[edge] = partition
		if edge in forced_set and partition != forced[edge]:
			failures.append((edge, "forced_partition_not_realized"))
		elif edge in free_set and any(len(group) > 2 for group in partition):
			failures.append((edge, "free_induced_group_exceeds_two"))
	boundary_count = context.source_boundary_edge_count
	for edge in selected:
		boundary_count += sum(len(group) == 1 for group in all_partitions[edge])
	remaining = tuple(edge for edge in context.nonmanifold_edges if edge not in selected_set)
	diagnostics_by_edge = {}
	if failures:
		for edge, reason in failures:
			diagnostic_started = time.perf_counter()
			if edge in forced_set:
				diagnostics_by_edge[edge] = _infeasibility_chains(
					edge, forced[edge], edge_corners, forced_rows, free_edges,
					vertex_edges=context.vertex_edges)
			else:
				overfull = next(group for group in all_partitions[edge] if len(group) > 2)
				witness_groups = tuple((pid,) for pid in overfull[:3])
				diagnostics_by_edge[edge] = _infeasibility_chains(
					edge, witness_groups, edge_corners, forced_rows, free_edges,
					vertex_edges=context.vertex_edges)
			if diagnostic_seconds is not None:
				diagnostic_seconds[0] += time.perf_counter() - diagnostic_started
	failure_reasons = tuple((edge, reason, diagnostics_by_edge.get(edge, ()))
		for edge, reason in failures)
	feasible = not failures
	completion_seconds = time.perf_counter() - completion_started
	partition_rows = tuple((edge, all_partitions[edge]) for edge in selected)
	pairs = sum(len(group) == 2 for _, groups in partition_rows for group in groups)
	singletons = sum(len(group) == 1 for _, groups in partition_rows for group in groups)
	preparation_seconds = context.preparation_seconds if include_preparation else 0.0
	return NonmanifoldEdgeRepairPlan(selected, forced_edges, free_edges, forced_rows,
		 tuple(induced), feasible, tuple(edge for edge, _ in failures), failure_reasons,
		 partition_rows if feasible else (), pairs, singletons, boundary_count, remaining,
		 (("input_validation_and_source_incidence", preparation_seconds),
		  ("selection_and_forced_partition_normalization", normalization_seconds),
		  ("corner_components_and_conditional_completion", completion_seconds),
		  ("planning_total", preparation_seconds + time.perf_counter() - started)),
		 context.topology_fingerprint)
