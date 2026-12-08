"""Explicit separation of selected nonmanifold source edges."""

from collections import defaultdict
from dataclasses import dataclass
from numbers import Integral
import time

import numpy as np

from dpVision.mesh import Mesh

from .operations import (
	_copy_mesh_shell, _validate_input_mesh, _validate_custom_mesh_attributes,
)
from .welding import _polygon_edge_data, _topology_summary


class EdgeSeparationError(ValueError):
	"""A requested source-edge partition cannot be realized safely."""

	def __init__(self, message, *, diagnostics=()):
		super().__init__(message)
		self.diagnostics = tuple(diagnostics)


@dataclass(frozen=True)
class EdgeSeparationReport:
	"""Topology, provenance, validation and timing data for one transaction."""

	selected_source_edges: tuple
	requested_partitions: tuple
	realized_partitions: tuple
	source_to_outputs: tuple
	output_to_source: tuple
	source_edge_to_outputs: tuple
	created_vertex_ids: tuple
	created_vertex_link_status: tuple
	new_boundary_edges: tuple
	remaining_nonmanifold_edges: tuple
	remaining_vertex_link_defects: tuple
	input_vertex_count: int
	output_vertex_count: int
	input_polygon_count: int
	output_polygon_count: int
	input_triangle_count: int
	output_triangle_count: int
	boundary_edge_count_before: int
	boundary_edge_count_after: int
	nonmanifold_edge_count_before: int
	nonmanifold_edge_count_after: int
	component_count_before: int
	component_count_after: int
	geometry_invariance_validated: bool
	polygon_invariance_validated: bool
	attribute_preservation_validated: bool
	operation_seconds: float
	phase_seconds: tuple


@dataclass(frozen=True)
class EdgeSeparationResult:
	"""Detached mesh and complete source/output identity provenance."""

	mesh: Mesh
	source_to_outputs: tuple
	output_to_source: tuple
	polygon_source_to_output: tuple
	triangle_source_to_output: tuple
	report: EdgeSeparationReport


class _UnionFind:
	def __init__(self, values):
		self.parent = {value: value for value in values}

	def find(self, value):
		parent = self.parent[value]
		while parent != self.parent[parent]:
			self.parent[parent] = self.parent[self.parent[parent]]
			parent = self.parent[parent]
		self.parent[value] = parent
		return parent

	def union(self, values):
		values = iter(values)
		try:
			first = next(values)
		except StopIteration:
			return
		root = self.find(first)
		for value in values:
			other = self.find(value)
			if root != other:
				low, high = sorted((root, other))
				self.parent[high] = low
				root = low


def _integer(value, what):
	if isinstance(value, (bool, np.bool_)) or not isinstance(value, Integral):
		raise TypeError(f"{what} must be an integer")
	return int(value)


def _normalize_partitions(edge_partitions, polygons, vertex_count, *, incidence=None):
	if not hasattr(edge_partitions, "items"):
		raise TypeError("edge_partitions must be a mapping of source edges to polygon groups")
	if incidence is None:
		incidence, _, malformed = _polygon_edge_data(polygons)
		if malformed:
			raise ValueError(f"mesh contains malformed repeated source edges: {malformed[:8]}")
	rows = {}
	for raw_edge, raw_groups in edge_partitions.items():
		try:
			values = tuple(raw_edge)
		except TypeError as exc:
			raise TypeError("each selected edge must contain two integer source vertex IDs") from exc
		if len(values) != 2:
			raise ValueError("each selected edge must contain two integer source vertex IDs")
		a, b = (_integer(x, "edge endpoint") for x in values)
		if a < 0 or b < 0 or a >= vertex_count or b >= vertex_count:
			raise ValueError(f"source edge {(a, b)} references an out-of-range vertex")
		if a == b:
			raise ValueError("self-loop source edges cannot be separated")
		edge = (min(a, b), max(a, b))
		if edge in rows:
			raise ValueError(f"conflicting duplicate or reversed source edge specification: {edge}")
		if edge not in incidence:
			raise ValueError(f"selected source edge {edge} does not exist")
		incident = tuple(sorted(incidence[edge]))
		if len(incident) < 3:
			raise ValueError(f"selected source edge {edge} is not nonmanifold")
		try:
			groups = tuple(tuple(_integer(pid, "source polygon ID") for pid in group)
				for group in raw_groups)
		except TypeError as exc:
			raise TypeError(f"groups for source edge {edge} must be iterables of polygon IDs") from exc
		if len(groups) < 2 or any(not group for group in groups):
			raise ValueError(f"source edge {edge} requires at least two nonempty groups")
		if any(len(group) > 2 for group in groups):
			raise ValueError(f"source edge {edge} groups may contain at most two polygons")
		flat = tuple(pid for group in groups for pid in group)
		if len(set(flat)) != len(flat) or set(flat) != set(incident):
			raise ValueError(f"groups for source edge {edge} must partition incident source polygons {incident}")
		rows[edge] = tuple(sorted(tuple(sorted(group)) for group in groups))
	return tuple((edge, rows[edge]) for edge in sorted(rows)), incidence


def _polygon_corner_maps(polygons):
	vertex_corners = defaultdict(list)
	edge_corners = defaultdict(dict)
	vertex_edges = defaultdict(set)
	for pid, row in enumerate(polygons):
		ids = tuple(map(int, row))
		if len(set(ids)) != len(ids):
			raise ValueError(f"source polygon {pid} repeats a vertex ID; corner identity is ambiguous")
		for corner, vertex in enumerate(ids):
			vertex_corners[vertex].append((pid, corner))
			other = ids[(corner + 1) % len(ids)]
			if vertex != other:
				edge = tuple(sorted((vertex, other)))
				vertex_edges[vertex].add(edge)
				vertex_edges[other].add(edge)
				edge_corners[edge].setdefault(pid, {})[vertex] = (pid, corner)
				other_corner = (corner + 1) % len(ids)
				edge_corners[edge][pid][other] = (pid, other_corner)
	return vertex_corners, edge_corners, vertex_edges


def _constraint_components(constraints, vertex_corners, edge_corners, vertex_edges,
		selected_edges=None):
	selected = dict(constraints)
	selected_edges = set(selected) if selected_edges is None else set(selected_edges)
	affected_vertices = {vertex for edge in selected_edges for vertex in edge}
	union_finds = {vertex: _UnionFind(vertex_corners.get(vertex, ())) for vertex in affected_vertices}
	constraint_edges = set(selected)
	for vertex in affected_vertices:
		constraint_edges.update(vertex_edges.get(vertex, ()))
	for edge in sorted(constraint_edges):
		polygon_uses = edge_corners[edge]
		groups = selected.get(edge)
		if groups is None:
			if edge in selected_edges:
				continue
			for endpoint in edge:
				if endpoint in union_finds:
					union_finds[endpoint].union(polygon_uses[pid][endpoint] for pid in sorted(polygon_uses))
		else:
			for group in groups:
				for endpoint in edge:
					union_finds[endpoint].union(polygon_uses[pid][endpoint] for pid in group)
	components = {}
	for vertex, uf in union_finds.items():
		by_root = defaultdict(list)
		for corner in uf.parent:
			by_root[uf.find(corner)].append(corner)
		components[vertex] = tuple(sorted((tuple(sorted(corners)) for corners in by_root.values()), key=lambda c: c[0]))
	return components, edge_corners


def _edge_partition(edge, groups, edge_corners, corner_output):
	by_output_edge = defaultdict(set)
	for group in groups:
		for pid in group:
			uses = edge_corners[edge][pid]
			if set(uses) != set(edge):
				raise RuntimeError("selected source edge endpoint correspondence was lost")
			output_edge = tuple(sorted(corner_output[uses[endpoint]] for endpoint in edge))
			by_output_edge[output_edge].add(pid)
	return tuple(sorted((tuple(sorted(pids)) for pids in by_output_edge.values())))


def separate_nonmanifold_edges(mesh, *, edge_partitions):
	"""Duplicate vertex identities to realize explicit source-polygon edge groups.

	All requested edges are solved against one original source topology and
	committed as a single detached transaction. No polygon is changed or
	reconstructed; only corner vertex identities may be reassigned.
	"""
	started = time.perf_counter()
	preparation_started = time.perf_counter()
	vertices, polygons = _validate_input_mesh(mesh)
	_validate_custom_mesh_attributes(mesh)
	if np.asarray(mesh.m_tcoords).size and not np.asarray(mesh.m_tindices).size:
		raise ValueError("populated m_tcoords without explicit m_tindices is ambiguous")
	constraints, old_incidence = _normalize_partitions(edge_partitions, polygons, len(vertices))
	selected_partitions = dict(constraints)
	before = _topology_summary(polygons, len(vertices))
	preparation_seconds = time.perf_counter() - preparation_started
	if not constraints:
		from .operations import _make_retained_polygon_result
		identity = _make_retained_polygon_result(mesh, vertices, polygons,
			range(len(polygons)), compact_vertices=False, operation="separate_nonmanifold_edges")
		from .extended_diagnostics import _vertex_links
		links = _vertex_links(identity.mesh, before)
		remaining = tuple((link.vertex_id, tuple(link.classifications)) for link in links
			if any(kind in ("multiple_disconnected_face_fans", "incident_to_nonmanifold_edge",
				"malformed_or_unresolved_link") for kind in link.classifications))
		elapsed = time.perf_counter() - started
		report = EdgeSeparationReport((), (), (), tuple((i,) for i in range(len(vertices))),
			 tuple(range(len(vertices))), tuple((edge, (edge,)) for edge in before.edges), (), (), (),
			tuple(before.non_manifold_edges), remaining, len(vertices), len(vertices), len(polygons),
			len(polygons), len(mesh.m_faces), len(mesh.m_faces), len(before.boundary_edges),
			len(before.boundary_edges), len(before.non_manifold_edges), len(before.non_manifold_edges),
			len(before.components), len(before.components), True, True, True, elapsed,
			(("input_validation_and_topology_indexing", preparation_seconds),
			 ("equality_components", 0.0), ("detached_copy_and_identity_validation", elapsed)))
		return EdgeSeparationResult(identity.mesh, report.source_to_outputs, report.output_to_source,
			tuple(range(len(polygons))), tuple(range(len(mesh.m_faces))), report)
	vertex_corners, edge_corners, vertex_edges = _polygon_corner_maps(polygons)
	preparation_seconds = time.perf_counter() - preparation_started
	component_started = time.perf_counter()
	components, edge_corners = _constraint_components(constraints, vertex_corners,
		edge_corners, vertex_edges)
	component_seconds = time.perf_counter() - component_started

	# Deterministic IDs: the earliest source corner component retains its source ID.
	mapping_started = time.perf_counter()
	output_vertices = [np.array(row, copy=True) for row in vertices]
	output_to_source = list(range(len(vertices)))
	source_to_outputs = [ [i] for i in range(len(vertices)) ]
	corner_output = {}
	for vertex in sorted(components):
		for index, component in enumerate(components[vertex]):
			output_id = vertex if index == 0 else len(output_vertices)
			if index:
				output_vertices.append(np.array(vertices[vertex], copy=True))
				output_to_source.append(vertex)
				source_to_outputs[vertex].append(output_id)
			for corner in component:
				corner_output[corner] = output_id
	output_polygons = tuple(np.asarray([corner_output.get((pid, corner), int(row[corner]))
		for corner in range(len(row))], dtype=np.asarray(row).dtype)
		for pid, row in enumerate(polygons))
	realized = tuple(tuple(map(int, row)) for row in output_polygons)
	output_vertices = np.asarray(output_vertices, dtype=np.asarray(vertices).dtype).reshape((-1, 3))

	# Check the critical pair condition directly: partitions use output edge pairs,
	# so a difference at either endpoint is sufficient.
	realized_partitions = []
	for edge, groups in constraints:
		actual = _edge_partition(edge, groups, edge_corners, corner_output)
		expected = tuple(sorted(tuple(sorted(group)) for group in groups))
		if actual != expected:
			diagnostics = _infeasibility_chains(edge, groups, edge_corners, constraints,
				vertex_edges=vertex_edges)
			raise EdgeSeparationError(
				f"source edge {edge} partition is infeasible under equality constraints",
				diagnostics=diagnostics)
		realized_partitions.append((edge, actual))

	# Build source-to-output edge provenance from actual polygon side occurrences.
	new_incidence, _, malformed = _polygon_edge_data(output_polygons)
	if malformed:
		raise RuntimeError("edge separation introduced malformed polygon edges")
	source_edge_outputs = defaultdict(set)
	output_edge_sources = defaultdict(set)
	for pid, (source_row, output_row) in enumerate(zip(polygons, output_polygons)):
		for corner, source_a in enumerate(source_row):
			source_b = int(source_row[(corner + 1) % len(source_row)])
			if int(source_a) == source_b:
				continue
			source_edge = tuple(sorted((int(source_a), source_b)))
			output_a, output_b = int(output_row[corner]), int(output_row[(corner + 1) % len(output_row)])
			output_edge = tuple(sorted((output_a, output_b)))
			source_edge_outputs[source_edge].add(output_edge)
			output_edge_sources[output_edge].add(source_edge)
	for output_edge, source_edges in output_edge_sources.items():
		if len(source_edges) != 1:
			raise RuntimeError("separation merged edge identities from different source edges")
	if any(not outputs for outputs in source_edge_outputs.values()):
		raise RuntimeError("source edge mapping is incomplete")
	for edge, groups in constraints:
		outputs = source_edge_outputs[edge]
		if _edge_partition(edge, groups, edge_corners, corner_output) != tuple(sorted(tuple(sorted(g)) for g in groups)):
			raise RuntimeError("selected edge incidence does not match its requested partition")
	for edge in old_incidence:
		mapped_edges = source_edge_outputs[edge]
		if edge not in selected_partitions:
			if len(mapped_edges) != 1:
				raise RuntimeError(f"non-selected source edge {edge} was split")
			output_edge = next(iter(mapped_edges))
			if set(new_incidence[output_edge]) != set(old_incidence[edge]):
				raise RuntimeError(f"non-selected source edge {edge} incidence changed")
		else:
			actual = tuple(sorted(tuple(sorted(new_incidence[o])) for o in mapped_edges))
			expected = tuple(sorted(tuple(sorted(group)) for group in selected_partitions[edge]))
			if actual != expected:
				raise RuntimeError(f"selected source edge {edge} incidence differs from requested groups")
	for output_edge, sources in output_edge_sources.items():
		source_edge = next(iter(sources))
		if len(new_incidence[output_edge]) > len(old_incidence[source_edge]):
			raise RuntimeError("separation increased source edge incidence")

	mapping_seconds = time.perf_counter() - mapping_started
	construction_started = time.perf_counter()
	output = _copy_mesh_shell(mesh)
	output.m_vertices = output_vertices
	if mesh.hasPolygonTopology():
		output.setPolygons(output_polygons)
	else:
		output.m_faces = np.asarray(output_polygons, dtype=np.asarray(mesh.m_faces).dtype).reshape((-1, 3))
	appended_sources = tuple(output_to_source[len(vertices):])
	for name in ("m_vcolors", "m_vnormals"):
		array = np.asarray(getattr(mesh, name))
		setattr(output, name, np.concatenate((array, array[np.asarray(appended_sources, dtype=np.int64)]), axis=0)
			if array.size else np.array(array, copy=True))
	for name in ("m_fcolors", "m_fnormals", "m_tcoords", "m_tindices"):
		setattr(output, name, np.array(getattr(mesh, name), copy=True))
	output._invalidate_render_cache()
	output.invalidate_bb()
	construction_seconds = time.perf_counter() - construction_started
	output_validation_started = time.perf_counter()
	constructed = tuple(tuple(map(int, row)) for row in output.getPolygons())
	if constructed != realized or not np.array_equal(output.m_vertices, output_vertices):
		raise RuntimeError("constructed Mesh changed vertex coordinates or source polygons")
	expected_faces = []
	for row in constructed:
		if len(row) == 3:
			expected_faces.append(row)
		else:
			expected_faces.extend(((row[0], row[1], row[2]), (row[0], row[2], row[3])))
	if not np.array_equal(output.m_faces, np.asarray(expected_faces, dtype=np.asarray(mesh.m_faces).dtype).reshape((-1, 3))):
		raise RuntimeError("constructed Mesh changed fixed-fan derived triangulation")
	if not np.array_equal(np.asarray(mesh.m_vertices)[np.asarray(mesh.m_faces)],
		output.m_vertices[np.asarray(output.m_faces)]):
		raise RuntimeError("separation changed ordered derived triangle coordinates")
	if not np.array_equal(np.asarray(mesh.m_vertices)[np.asarray(output_to_source)], output.m_vertices):
		raise RuntimeError("duplicated vertex coordinates differ from their source")
	if tuple(tuple(output_to_source[vertex] for vertex in row) for row in constructed) != tuple(
		 tuple(map(int, row)) for row in polygons):
		raise RuntimeError("source polygon corner order or source identity changed")
	if len(output.getPolygons()) != len(polygons) or len(output.m_faces) != len(mesh.m_faces):
		raise RuntimeError("source polygon or derived triangle count changed")
	for name in ("m_fcolors", "m_fnormals", "m_tcoords", "m_tindices"):
		if not np.array_equal(getattr(output, name), getattr(mesh, name)):
			raise RuntimeError(f"source attribute {name} changed")
	output_to_source = tuple(output_to_source)
	for name in ("m_vcolors", "m_vnormals"):
		before_attr = np.asarray(getattr(mesh, name))
		if before_attr.size and not np.array_equal(np.asarray(getattr(output, name)), before_attr[np.asarray(output_to_source)], equal_nan=True):
			raise RuntimeError(f"duplicated vertex attribute {name} changed")

	after = _topology_summary(constructed, len(output_vertices))
	new_boundaries = tuple(sorted(edge for edge, pids in new_incidence.items()
		if len(pids) == 1 and len(old_incidence[next(iter(output_edge_sources[edge]))]) > 1))
	from .extended_diagnostics import _vertex_links
	after_links = _vertex_links(output, after)
	remaining_links = tuple((link.vertex_id, tuple(link.classifications)) for link in after_links
		if any(kind in ("multiple_disconnected_face_fans", "incident_to_nonmanifold_edge",
			"malformed_or_unresolved_link") for kind in link.classifications))
	created_link_status = tuple((vertex, tuple(after_links[vertex].classifications),
		len(after_links[vertex].fans)) for vertex in range(len(vertices), len(output_vertices)))
	output_validation_seconds = time.perf_counter() - output_validation_started
	seconds = time.perf_counter() - started
	report = EdgeSeparationReport(
		tuple(edge for edge, _ in constraints), constraints, tuple(realized_partitions),
		tuple(tuple(row) for row in source_to_outputs), output_to_source,
		tuple((edge, tuple(sorted(outputs))) for edge, outputs in sorted(source_edge_outputs.items())),
		tuple(range(len(vertices), len(output_vertices))), created_link_status, new_boundaries,
		tuple(after.non_manifold_edges), remaining_links, len(vertices), len(output_vertices),
		len(polygons), len(constructed), len(mesh.m_faces), len(output.m_faces),
		len(before.boundary_edges), len(after.boundary_edges), len(before.non_manifold_edges),
		len(after.non_manifold_edges), len(before.components), len(after.components),
		True, True, True, seconds,
		(("input_validation_and_topology_indexing", preparation_seconds),
		 ("equality_components", component_seconds), ("mapping_and_edge_provenance", mapping_seconds),
		 ("detached_mesh_construction", construction_seconds),
		 ("output_topology_attribute_and_geometry_validation", output_validation_seconds)))
	return EdgeSeparationResult(output, report.source_to_outputs, output_to_source,
		tuple(range(len(polygons))), tuple(range(len(mesh.m_faces))), report)


def _infeasibility_chains(edge, groups, edge_corners, constraints, inactive_edges=(),
		vertex_edges=None):
	"""Trace labeled equality paths at both endpoints for representative groups."""
	adjacency = defaultdict(list)
	selected = dict(constraints)
	inactive_edges = set(inactive_edges)
	if vertex_edges is None:
		relevant_edges = edge_corners
	else:
		relevant_edges = set().union(*(vertex_edges.get(vertex, ()) for vertex in edge))
	for source_edge in relevant_edges:
		uses = edge_corners[source_edge]
		if source_edge in inactive_edges:
			continue
		requested = selected.get(source_edge)
		sets = (((tuple(sorted(uses)), "preserved_edge", None),) if requested is None else
			tuple((group, "selected_group", index) for index, group in enumerate(requested)))
		for polygon_ids, kind, group_index in sets:
			if len(polygon_ids) < 2:
				continue
			for endpoint in source_edge:
				first = uses[polygon_ids[0]][endpoint]
				for pid in polygon_ids[1:]:
					other = uses[pid][endpoint]
					label = (kind, source_edge, group_index)
					adjacency[first].append((other, label))
					adjacency[other].append((first, label))
	bridges = []
	for endpoint in edge:
		for left_index, left_group in enumerate(groups):
			for right_group in groups[left_index + 1:]:
				start = edge_corners[edge][left_group[0]][endpoint]
				goal = edge_corners[edge][right_group[0]][endpoint]
				queue = [start]
				previous = {start: None}
				for node in queue:
					if node == goal:
						break
					for neighbor, label in sorted(adjacency[node], key=lambda item: (item[0], item[1])):
						if neighbor not in previous:
							previous[neighbor] = (node, label)
							queue.append(neighbor)
				chain = []
				if goal in previous:
					cursor = goal
					while previous[cursor] is not None:
						parent, label = previous[cursor]
						chain.append((parent, cursor, label))
						cursor = parent
					chain.reverse()
				bridges.append((endpoint, left_group[0], right_group[0], tuple(chain)))
	return tuple(bridges)
