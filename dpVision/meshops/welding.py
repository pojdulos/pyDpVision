"""Conservative candidate discovery and transactional vertex welding."""

from collections import defaultdict
from dataclasses import dataclass
from numbers import Integral
from types import SimpleNamespace
import time

import numpy as np
from scipy.spatial import cKDTree
from dpVision.mesh import Mesh

from .extended_diagnostics import _canonical_cycle, _vertex_links
from .operations import (
	_copy_mesh_shell, _validate_input_mesh, _validate_custom_mesh_attributes,
	_triangle_polygon_ids,
)


@dataclass(frozen=True)
class WeldCandidateReport:
	"""Compact deterministic summary of representative-radius discovery."""

	vertex_count: int
	eligible_vertex_count: int
	candidate_group_count: int
	group_sizes: tuple
	tolerance: float
	ordering_dependent: bool = True
	elapsed_seconds: float = 0.0


@dataclass(frozen=True)
class WeldCandidateResult:
	"""Immutable candidate groups and their discovery report."""

	groups: tuple
	report: WeldCandidateReport


@dataclass(frozen=True)
class VertexWeldReport:
	"""Source-ID and output-ID accounting for one accepted weld transaction."""

	input_vertex_count: int
	output_vertex_count: int
	input_polygon_count: int
	output_polygon_count: int
	input_triangle_count: int
	output_triangle_count: int
	requested_groups: tuple
	accepted_groups: tuple
	retained_representatives: tuple
	removed_source_vertex_ids: tuple
	representative_positions: tuple
	group_max_displacements: tuple
	maximum_displacement: float
	attribute_conflicts: tuple
	attribute_policy: str
	changed_edge_incidence: tuple
	boundary_edges_before: tuple
	boundary_edges_after: tuple
	nonmanifold_edges_before: tuple
	nonmanifold_edges_after: tuple
	affected_vertex_links: tuple
	component_count_before: int
	component_count_after: int
	component_changes: tuple
	orientation_changes: tuple
	geometry_validation: tuple
	operation_seconds: float
	validation_seconds: float
	warnings: tuple = ()
	phase_seconds: tuple = ()


@dataclass(frozen=True)
class VertexWeldResult:
	"""Detached welded mesh with complete many-to-one source provenance."""

	mesh: Mesh
	source_to_output: tuple
	output_to_representative: tuple
	output_to_sources: tuple
	polygon_source_to_output: tuple
	triangle_source_to_output: tuple
	report: VertexWeldReport


class WeldValidationError(ValueError):
	"""Rejected all-or-nothing weld with immutable machine-readable details."""

	def __init__(self, message, *, diagnostics=()):
		super().__init__(message)
		self.diagnostics = tuple(diagnostics)


def _tolerance(value):
	if isinstance(value, (bool, np.bool_)):
		raise TypeError("tolerance must be a finite nonnegative number")
	try:
		value = float(value)
	except (TypeError, ValueError, OverflowError) as exc:
		raise TypeError("tolerance must be a finite nonnegative number") from exc
	if not np.isfinite(value) or value < 0:
		raise ValueError("tolerance must be finite and nonnegative")
	return value


def find_weld_candidates(mesh, *, tolerance, vertex_ids=None):
	"""Group eligible source IDs within tolerance of deterministic representatives.

	Positive tolerances use a cKDTree radius query. Groups do not expand through
	members, so results are ordering-dependent and group diameter is at most twice
	the requested tolerance, subject to float64 distance rounding.
	"""
	started = time.perf_counter()
	tolerance = _tolerance(tolerance)
	if not isinstance(mesh, Mesh):
		raise TypeError("mesh must be a dpVision Mesh")
	vertices = np.asarray(mesh.m_vertices)
	if vertices.ndim != 2 or vertices.shape[1:] != (3,):
		raise ValueError("mesh vertices must have shape (N, 3)")
	points = np.asarray(vertices, dtype=np.float64)
	if not np.all(np.isfinite(points)):
		raise ValueError("mesh contains nonfinite vertex coordinates")
	if vertex_ids is None:
		eligible = tuple(range(len(points)))
	else:
		try:
			values = tuple(vertex_ids)
		except TypeError as exc:
			raise TypeError("vertex_ids must be an iterable of integer source IDs") from exc
		selected = set()
		for value in values:
			if isinstance(value, (bool, np.bool_)) or not isinstance(value, Integral):
				raise TypeError("vertex_ids must contain integer source IDs")
			value = int(value)
			if value < 0 or value >= len(points):
				raise ValueError(f"vertex ID {value} is out of range")
			selected.add(value)
		eligible = tuple(sorted(selected))
	groups = []
	if tolerance == 0:
		buckets = defaultdict(list)
		for vertex_id in eligible:
			buckets[tuple(points[vertex_id])].append(vertex_id)
		groups = [tuple(ids) for ids in buckets.values() if len(ids) > 1]
		groups.sort(key=lambda group: group[0])
	else:
		if eligible:
			tree = cKDTree(points[np.asarray(eligible, dtype=np.int64)])
			assigned = set()
			for representative in eligible:
				if representative in assigned:
					continue
				local = tree.query_ball_point(points[representative], tolerance)
				members = tuple(sorted(eligible[i] for i in local
					if eligible[i] not in assigned and np.linalg.norm(
						points[eligible[i]] - points[representative]) <= tolerance))
				if representative not in members:
					members = (representative,)
				assigned.update(members)
				if len(members) > 1:
					groups.append(members)
	return WeldCandidateResult(tuple(groups), WeldCandidateReport(
		vertex_count=len(points), eligible_vertex_count=len(eligible),
		candidate_group_count=len(groups), group_sizes=tuple(map(len, groups)),
		tolerance=tolerance, elapsed_seconds=time.perf_counter()-started))


def _normalize_groups(groups, vertex_count):
	try:
		groups = tuple(groups)
	except TypeError as exc:
		raise TypeError("groups must be an iterable of vertex-ID groups") from exc
	normalized = []
	used = set()
	for group_index, group in enumerate(groups):
		try:
			members = tuple(group)
		except TypeError as exc:
			raise TypeError(f"group {group_index} must be iterable") from exc
		if len(members) < 2:
			raise ValueError(f"group {group_index} must contain at least two IDs")
		ids = []
		for value in members:
			if isinstance(value, (bool, np.bool_)) or not isinstance(value, Integral):
				raise TypeError(f"group {group_index} IDs must be integers")
			value = int(value)
			if value < 0 or value >= vertex_count:
				raise ValueError(f"group {group_index} vertex ID {value} is out of range")
			ids.append(value)
		if len(set(ids)) != len(ids):
			raise ValueError(f"group {group_index} contains repeated IDs")
		ids = tuple(sorted(ids))
		overlap = used.intersection(ids)
		if overlap:
			raise ValueError(f"weld groups overlap at source vertex IDs {tuple(sorted(overlap))}")
		used.update(ids)
		normalized.append(ids)
	return tuple(sorted(normalized, key=lambda row: row[0]))


def _link_defects(link):
	return tuple(name for name in link.classifications if name in (
		"multiple_disconnected_face_fans", "incident_to_nonmanifold_edge",
		"malformed_or_unresolved_link"))


def _vertex_link_signature(polygons, vertex_id, incident_polygon_ids, map_ids=None):
	"""Return incident corner/link rows and their distinct source neighbors."""
	rows = []
	neighbors = set()
	for pid in incident_polygon_ids:
		polygon = polygons[pid]
		row = tuple(map(int, polygon))
		positions = tuple(i for i, value in enumerate(row) if value == vertex_id)
		corners = []
		for index in positions:
			before, after = row[index-1], row[(index+1) % len(row)]
			neighbors.update((before, after))
			if map_ids is not None:
				before, after = int(map_ids[before]), int(map_ids[after])
			corners.append((index, before, after))
		incident_edges = []
		for index, a in enumerate(row):
			b = row[(index + 1) % len(row)]
			if a != vertex_id and b != vertex_id:
				continue
			if map_ids is not None:
				a, b = int(map_ids[a]), int(map_ids[b])
			incident_edges.append((index, a, b))
		rows.append((pid, len(row), tuple(corners), tuple(incident_edges)))
	return tuple(rows), tuple(sorted(neighbors))


def _polygon_edge_data(polygons):
	incidence = defaultdict(dict)
	direction_uses = defaultdict(lambda: defaultdict(list))
	malformed = []
	for pid, row in enumerate(polygons):
		ids = tuple(map(int, row))
		for i, a in enumerate(ids):
			b = ids[(i+1) % len(ids)]
			if a == b:
				continue
			edge = (min(a, b), max(a, b))
			incidence[edge][pid] = 1
			direction_uses[edge][pid].append(1 if (a, b) == edge else -1)
	for edge, by_polygon in direction_uses.items():
		for pid, uses in by_polygon.items():
			if len(uses) > 1:
				malformed.append((edge, pid))
	directions = {edge: {pid: uses[0] if all(x == uses[0] for x in uses) else 0
		for pid, uses in by_polygon.items()} for edge, by_polygon in direction_uses.items()}
	return incidence, directions, tuple(sorted(malformed))


def _topology_summary(polygons, vertex_count):
	"""Build incidence, vertex adjacency, links and components without pair expansion."""
	incidence, directions, malformed = _polygon_edge_data(polygons)
	vertex_faces = [[] for _ in range(vertex_count)]
	vertex_adjacency = [set() for _ in range(vertex_count)]
	parent = list(range(len(polygons)))
	def find(value):
		while parent[value] != value:
			parent[value] = parent[parent[value]]
			value = parent[value]
		return value
	def union(left, right):
		left, right = find(left), find(right)
		if left != right:
			parent[max(left, right)] = min(left, right)
	for pid, row in enumerate(polygons):
		ids = tuple(map(int, row))
		for vertex in set(ids):
			if 0 <= vertex < vertex_count:
				vertex_faces[vertex].append(pid)
		for i, a in enumerate(ids):
			b = ids[(i+1) % len(ids)]
			if a != b and 0 <= a < vertex_count and 0 <= b < vertex_count:
				vertex_adjacency[a].add(b); vertex_adjacency[b].add(a)
	for incident in incidence.values():
		ids = sorted(incident)
		for pid in ids[1:]:
			union(ids[0], pid)
	components = defaultdict(list)
	for pid in range(len(polygons)):
		components[find(pid)].append(pid)
	return SimpleNamespace(
		edges=tuple(sorted(incidence)),
		edge_to_polygons=tuple(tuple(sorted(incidence[e])) for e in sorted(incidence)),
		edge_orientations=tuple(tuple(directions[e][pid] for pid in sorted(incidence[e]))
			for e in sorted(incidence)),
		vertex_to_polygons=tuple(tuple(row) for row in vertex_faces),
		vertex_adjacency=tuple(tuple(sorted(row)) for row in vertex_adjacency),
		components=tuple(sorted((tuple(sorted(row)) for row in components.values()),
			key=lambda row: row[0])),
		isolated_vertices=tuple(i for i, row in enumerate(vertex_faces) if not row),
		boundary_edges=tuple(e for e, row in incidence.items() if len(row) == 1),
		non_manifold_edges=tuple(e for e, row in incidence.items() if len(row) > 2),
		malformed_polygon_edges=malformed)


def _reject(message, diagnostics):
	raise WeldValidationError(message, diagnostics=diagnostics)


def weld_vertices(mesh, *, groups, tolerance, representative="first",
		allow_component_joining=False, attribute_conflicts="reject",
		vertex_normals="preserve", face_normals="preserve", min_area_ratio=0.01):
	"""Apply explicit weld groups as one validated, detached transaction.

	Source topology, derived triangle correspondence and attributes are validated
	against the combined final mapping. Any failed check raises
	``WeldValidationError`` and returns no partial mesh.
	"""
	started = time.perf_counter()
	tolerance = _tolerance(tolerance)
	if representative not in ("first", "centroid"):
		raise ValueError("representative must be 'first' or 'centroid'")
	if attribute_conflicts not in ("reject", "representative"):
		raise ValueError("attribute_conflicts must be 'reject' or 'representative'")
	if vertex_normals not in ("preserve", "recompute"):
		raise ValueError("vertex_normals must be 'preserve' or 'recompute'")
	if face_normals not in ("preserve", "recompute"):
		raise ValueError("face_normals must be 'preserve' or 'recompute'")
	if not isinstance(allow_component_joining, (bool, np.bool_)):
		raise TypeError("allow_component_joining must be boolean")
	try:
		min_area_ratio = float(min_area_ratio)
	except (TypeError, ValueError, OverflowError) as exc:
		raise TypeError("min_area_ratio must be finite and nonnegative") from exc
	if not np.isfinite(min_area_ratio) or min_area_ratio < 0:
		raise ValueError("min_area_ratio must be finite and nonnegative")
	vertices, polygons = _validate_input_mesh(mesh)
	_validate_custom_mesh_attributes(mesh)
	if (np.asarray(mesh.m_tcoords).size and not np.asarray(mesh.m_tindices).size):
		_reject("populated m_tcoords without explicit m_tindices is ambiguous for welding",
			(("attribute", "m_tcoords"), ("coordinate_count", len(mesh.m_tcoords))))
	points = np.asarray(vertices, dtype=np.float64)
	if not np.all(np.isfinite(points)):
		raise ValueError("mesh contains nonfinite vertex coordinates")
	groups = _normalize_groups(groups, len(vertices))
	if not groups:
		# Empty request is a stable detached identity operation.
		from .operations import _make_retained_polygon_result
		identity = _make_retained_polygon_result(mesh, vertices, polygons,
			range(len(polygons)), compact_vertices=False, operation="weld_vertices")
		sources = tuple((i,) for i in range(len(vertices)))
		topology = _topology_summary(polygons, len(vertices))
		elapsed = time.perf_counter() - started
		return VertexWeldResult(mesh=identity.mesh,
			source_to_output=tuple(range(len(vertices))),
			output_to_representative=tuple(range(len(vertices))), output_to_sources=sources,
			polygon_source_to_output=tuple(range(len(polygons))),
			triangle_source_to_output=tuple(range(len(mesh.m_faces))),
			report=VertexWeldReport(
				input_vertex_count=len(vertices), output_vertex_count=len(vertices),
				input_polygon_count=len(polygons), output_polygon_count=len(polygons),
				input_triangle_count=len(mesh.m_faces), output_triangle_count=len(mesh.m_faces),
				requested_groups=(), accepted_groups=(), retained_representatives=(),
				removed_source_vertex_ids=(), representative_positions=(),
				group_max_displacements=(), maximum_displacement=0.0,
				attribute_conflicts=(), attribute_policy=(
					f"attribute_conflicts={attribute_conflicts}; vertex_normals={vertex_normals}; "
					f"face_normals={face_normals}; empty groups preserve normals without recomputation"),
				changed_edge_incidence=(), boundary_edges_before=topology.boundary_edges,
				boundary_edges_after=topology.boundary_edges,
				nonmanifold_edges_before=topology.non_manifold_edges,
				nonmanifold_edges_after=topology.non_manifold_edges,
				affected_vertex_links=(), component_count_before=len(topology.components),
				component_count_after=len(topology.components), component_changes=(),
				orientation_changes=(), geometry_validation=(), operation_seconds=elapsed,
				validation_seconds=elapsed, warnings=identity.report.warnings,
				phase_seconds=(("mapping_and_coordinates", 0.0), ("triangle_geometry", 0.0),
					("edge_incidence_and_duplicate_classes", 0.0),
					("vertex_links_components_orientation", 0.0),
					("output_assembly_and_reporting", elapsed))))
	# First source ID is always the identity representative.
	mapping_started = time.perf_counter()
	map_source = np.arange(len(vertices), dtype=np.int64)
	positions = {}
	group_displacements = []
	attribute_conflict_rows = []
	for group in groups:
		representative_id = group[0]
		position = (points[representative_id] if representative == "first"
			else np.mean(points[np.asarray(group)], axis=0, dtype=np.float64))
		stored_position = np.asarray(position, dtype=vertices.dtype).astype(np.float64)
		displacements = np.linalg.norm(points[np.asarray(group)] - stored_position, axis=1)
		maximum = float(np.max(displacements))
		if maximum > tolerance:
			_reject("representative displacement exceeds tolerance after storage conversion",
				(("group", group), ("representative_source_id", representative_id),
				 ("maximum_displacement", maximum), ("tolerance", tolerance)))
		positions[representative_id] = stored_position
		group_displacements.append((group, maximum))
		for member in group[1:]:
			map_source[member] = representative_id
		for name in ("m_vcolors", "m_vnormals"):
			if name == "m_vnormals" and vertex_normals == "recompute":
				continue
			array = np.asarray(getattr(mesh, name))
			if not array.size:
				continue
			values = array[np.asarray(group)]
			if not all(np.array_equal(values[0], row, equal_nan=True) for row in values[1:]):
				conflicting_sources = tuple(group[index+1] for index, row in enumerate(values[1:])
					if not np.array_equal(values[0], row, equal_nan=True))
				attribute_conflict_rows.append((group, name, representative_id, conflicting_sources))
	if attribute_conflict_rows and attribute_conflicts == "reject":
		_reject("weld groups contain conflicting vertex attributes", tuple(attribute_conflict_rows))
	for source, target in enumerate(map_source):
		if source != target:
			map_source[source] = target
	output_sources = defaultdict(list)
	for source, representative_id in enumerate(map_source):
		output_sources[int(representative_id)].append(source)
	retained_sources = tuple(sorted(output_sources))
	source_to_output = np.full(len(vertices), -1, dtype=np.int64)
	for output_id, representative_id in enumerate(retained_sources):
		for source in output_sources[representative_id]:
			source_to_output[source] = output_id
	output_vertices = np.array(vertices[np.asarray(retained_sources)], copy=True)
	for output_id, representative_id in enumerate(retained_sources):
		if representative_id in positions:
			output_vertices[output_id] = positions[representative_id]
	output_polygons = tuple(np.asarray(source_to_output[row], dtype=np.uint32 if mesh.hasPolygonTopology()
		else np.asarray(mesh.m_faces).dtype) for row in polygons)
	mapping_seconds = time.perf_counter() - mapping_started
	validation_started = time.perf_counter()
	# Connectivity and geometry checks use the complete proposed output.
	for pid, (old, new) in enumerate(zip(polygons, output_polygons)):
		if any(int(new[i]) == int(new[j]) and int(old[i]) != int(old[j])
				for i in range(len(new)) for j in range(i+1, len(new))):
			_reject("weld identifies distinct corners of one source polygon",
				(("source_polygon_id", pid), ("source_vertices", tuple(map(int, old))),
				 ("output_vertices", tuple(map(int, new)))) )
	old_faces = np.asarray(mesh.m_faces, dtype=np.int64).reshape((-1, 3))
	new_faces = np.asarray([source_to_output[row] for row in old_faces], dtype=np.int64).reshape((-1, 3))
	old_triangles = points[old_faces]
	new_triangles = np.asarray(output_vertices, dtype=np.float64)[new_faces]
	geometry_rows = []
	tri_poly = _triangle_polygon_ids(mesh, len(polygons))
	for tid, (old_tri, new_tri) in enumerate(zip(old_triangles, new_triangles)):
		source_ids = old_faces[tid]
		triangle_affected = any(
			int(map_source[source_id]) != int(source_id)
			or not np.array_equal(points[source_id], new_tri[corner])
			for corner, source_id in enumerate(source_ids))
		if not triangle_affected:
			continue
		old_area_vec = np.cross(old_tri[1]-old_tri[0], old_tri[2]-old_tri[0])
		old_area = 0.5 * float(np.linalg.norm(old_area_vec))
		if not np.isfinite(old_tri).all() or not np.isfinite(new_tri).all():
			_reject("weld produces nonfinite derived triangle coordinates",
				(("source_triangle_id", tid), ("source_polygon_id", int(tri_poly[tid]))))
		if not np.isfinite(old_area) or old_area == 0.0:
			_reject("weld directly affects a pre-existing degenerate derived triangle",
				(("source_triangle_id", tid), ("source_polygon_id", int(tri_poly[tid])),
				 ("source_vertices", tuple(map(int, old_faces[tid])))))
		new_area_vec = np.cross(new_tri[1]-new_tri[0], new_tri[2]-new_tri[0])
		new_area = 0.5 * float(np.linalg.norm(new_area_vec))
		dot = float(np.dot(old_area_vec, new_area_vec))
		geometry_rows.append((tid, old_area, new_area, dot))
		if (not np.isfinite(new_area) or not np.isfinite(dot) or new_area == 0.0
				or dot <= 0.0 or new_area < min_area_ratio * old_area):
			_reject("combined weld fails derived triangle geometry validation",
				(("source_triangle_id", tid), ("source_polygon_id", int(tri_poly[tid])),
				 ("source_vertices", tuple(map(int, old_faces[tid]))),
				 ("original_area", old_area), ("result_area", new_area),
				 ("area_vector_dot", dot), ("min_area_ratio", min_area_ratio)))
	geometry_seconds = time.perf_counter() - validation_started
	edge_started = time.perf_counter()
	# Build candidate topology directly from authoritative source polygons.
	old_inc, old_dirs, _ = _polygon_edge_data(polygons)
	new_inc, new_dirs, _ = _polygon_edge_data(output_polygons)
	old_to_new_edge_sources = defaultdict(list)
	for edge, incident in old_inc.items():
		mapped = tuple(sorted((int(source_to_output[edge[0]]), int(source_to_output[edge[1]]))))
		if mapped[0] != mapped[1]:
			old_to_new_edge_sources[mapped].append((edge, set(incident)))
	for edge, incident in new_inc.items():
		if len(incident) <= 2:
			continue
		contributors = old_to_new_edge_sources.get(edge, ())
		prior_maximum = max((len(source_incident) for _, source_incident in contributors), default=0)
		prior_polygons = set().union(*(source_incident for _, source_incident in contributors)) if contributors else set()
		if len(incident) > prior_maximum or not set(incident).issubset(prior_polygons):
			_reject("combined weld creates a nonmanifold edge",
				(("output_edge_id", edge), ("source_edge_ids", tuple(e for e, _ in contributors)),
				 ("incident_source_polygon_ids", tuple(sorted(incident)))))
	# Newly cyclic-duplicate source polygons are rejected by source identity.
	new_cycles = defaultdict(set)
	old_class_by_pid = []
	for pid, (old, new) in enumerate(zip(polygons, output_polygons)):
		old_fwd, old_rev = _canonical_cycle(tuple(map(int, old)))
		old_class_by_pid.append(min(old_fwd, old_rev))
		new_fwd, new_rev = _canonical_cycle(tuple(map(int, new)))
		new_cycles[min(new_fwd, new_rev)].add(pid)
	for cycle, members in new_cycles.items():
		if len({old_class_by_pid[pid] for pid in members}) > 1:
			_reject("weld creates a cyclic duplicate polygon relationship",
				(("source_polygon_ids", tuple(sorted(members))), ("result_cycle", cycle)))
	edge_duplicate_seconds = time.perf_counter() - edge_started
	links_started = time.perf_counter()
	# Valid resulting links may repair source defects. Remaining defects require
	# exact incident-corner correspondence and injective source-neighbor mapping.
	before_topology = _topology_summary(polygons, len(vertices))
	after_topology = _topology_summary(output_polygons, len(output_vertices))
	from .extended_diagnostics import _vertex_links
	before_links = _vertex_links(mesh, before_topology)
	post_shell = _copy_mesh_shell(mesh)
	post_shell.m_vertices = output_vertices
	if mesh.hasPolygonTopology():
		post_shell.setPolygons(output_polygons)
	else:
		post_shell.m_faces = np.asarray(output_polygons, dtype=np.asarray(mesh.m_faces).dtype).reshape((-1, 3))
	after_links = _vertex_links(post_shell, after_topology)
	affected_output = {int(source_to_output[v]) for group in groups for v in group}
	affected_output.update(int(source_to_output[n]) for group in groups for v in group
		for n in before_topology.vertex_adjacency[v])
	link_changes = []
	for out_id in sorted(affected_output):
		sources = output_sources[retained_sources[out_id]]
		baseline = {defect for src in sources for defect in _link_defects(before_links[src])}
		result_defects = set(_link_defects(after_links[out_id]))
		introduced = result_defects - baseline
		changed_existing_defect = []
		if result_defects:
			result_signature, _ = _vertex_link_signature(
				output_polygons, out_id, after_topology.vertex_to_polygons[out_id])
			for src in sources:
				if not _link_defects(before_links[src]):
					continue
				source_signature, source_neighbors = _vertex_link_signature(
					polygons, src, before_topology.vertex_to_polygons[src], source_to_output)
				mapped_neighbors = tuple(int(source_to_output[n]) for n in source_neighbors)
				if (source_signature != result_signature
						or len(set(mapped_neighbors)) != len(source_neighbors)):
					changed_existing_defect.append(src)
		if introduced or changed_existing_defect:
			_reject("combined weld creates or worsens a local vertex link",
				(("output_vertex_id", out_id), ("source_vertex_ids", tuple(sources)),
				 ("source_defects", tuple(sorted(baseline))),
				 ("result_defects", tuple(sorted(result_defects))),
				 ("changed_preexisting_defect_sources", tuple(changed_existing_defect)),
				 ("result_fans", after_links[out_id].fans)))
		link_changes.append((out_id, tuple(sources), tuple(sorted(baseline)), tuple(sorted(result_defects))))
	# Component joining compares actual source polygon components with result IDs.
	component_of = {}
	for component_id, component in enumerate(before_topology.components):
		for pid in component:
			component_of[pid] = component_id
	joined_components = []
	for component in after_topology.components:
		origins = tuple(sorted({component_of[pid] for pid in component}))
		if len(origins) > 1:
			joined_components.append((component, origins))
	if joined_components and not allow_component_joining:
		_reject("weld joins distinct edge-connected source polygon components; set allow_component_joining=True",
			tuple((('result_polygon_component', comp), ('source_component_ids', origins))
				for comp, origins in joined_components))
	# Detect new orientation conflicts by source polygon pair correspondence.
	old_pair_conflicts = set()
	for edge, incident in old_inc.items():
		if len(incident) == 2:
			ids = sorted(incident)
			mapped_edge = tuple(sorted((int(source_to_output[edge[0]]), int(source_to_output[edge[1]]))))
			if (mapped_edge[0] != mapped_edge[1]
					and old_dirs[edge][ids[0]] != 0
					and old_dirs[edge][ids[0]] == old_dirs[edge][ids[1]]):
				old_pair_conflicts.add((mapped_edge, tuple(ids)))
	orientation_changes = []
	for edge, incident in new_inc.items():
		if len(incident) == 2:
			ids = sorted(incident)
			conflict = (new_dirs[edge][ids[0]] != 0
				and new_dirs[edge][ids[0]] == new_dirs[edge][ids[1]])
			if conflict and (edge, tuple(ids)) not in old_pair_conflicts:
				_reject("weld introduces inconsistent orientation across a manifold edge",
					(("output_edge_id", edge), ("source_polygon_ids", tuple(ids))))
			orientation_changes.append((edge, tuple(ids), conflict))
	validation_seconds = time.perf_counter() - validation_started
	links_components_seconds = time.perf_counter() - links_started
	assembly_started = time.perf_counter()
	# Construct detached result with many-to-one geometry mapping.
	output = _copy_mesh_shell(mesh)
	output.m_vertices = np.array(output_vertices, copy=True)
	if mesh.hasPolygonTopology():
		output.setPolygons(output_polygons)
	else:
		output.m_faces = np.asarray(output_polygons, dtype=np.asarray(mesh.m_faces).dtype).reshape((-1, 3))
	if (not np.array_equal(output.m_vertices, output_vertices)
			or tuple(tuple(map(int, row)) for row in output.getPolygons()) !=
			tuple(tuple(map(int, row)) for row in output_polygons)
			or not np.array_equal(output.m_faces, new_faces)):
		_reject("constructed mesh differs from validated coordinates or connectivity", ())
	output.m_vcolors = (np.array(np.asarray(mesh.m_vcolors)[np.asarray(retained_sources)], copy=True)
		if np.asarray(mesh.m_vcolors).size else np.array(mesh.m_vcolors, copy=True))
	output.m_vnormals = (np.array(np.asarray(mesh.m_vnormals)[np.asarray(retained_sources)], copy=True)
		if np.asarray(mesh.m_vnormals).size else np.array(mesh.m_vnormals, copy=True))
	if vertex_normals == "recompute":
		output.calcVN()
		if output.m_vnormals.shape != output.m_vertices.shape or not np.isfinite(output.m_vnormals).all():
			_reject("recomputed vertex normals have invalid shape or nonfinite values", ())
	output.m_fcolors = np.array(mesh.m_fcolors, copy=True)
	if face_normals == "recompute":
		output.calcFN()
		if output.m_fnormals.shape != (len(output.m_faces), 3) or not np.isfinite(output.m_fnormals).all():
			_reject("recomputed face normals have invalid shape or nonfinite values", ())
	else:
		output.m_fnormals = np.array(mesh.m_fnormals, copy=True)
	# UV indices address the independent coordinate table. Never compact the
	# table merely because it previously shared geometric vertex indices.
	output.m_tcoords = np.array(mesh.m_tcoords, copy=True)
	output.m_tindices = np.array(mesh.m_tindices, copy=True)
	output._invalidate_render_cache(); output.invalidate_bb()
	incidence_changes = []
	for source_edge, source_incident in sorted(old_inc.items()):
		out_edge = tuple(sorted((int(source_to_output[source_edge[0]]),
			int(source_to_output[source_edge[1]]))))
		result_incident = tuple(sorted(new_inc.get(out_edge, {}))) if out_edge[0] != out_edge[1] else ()
		if (out_edge[0] == out_edge[1]
				or tuple(sorted(source_incident)) != result_incident
				or source_edge != out_edge):
			incidence_changes.append((source_edge, out_edge if out_edge[0] != out_edge[1] else None,
				tuple(sorted(source_incident)), result_incident))
	changed_incidence = tuple(incidence_changes)
	boundary_before = tuple(sorted(e for e, ids in old_inc.items() if len(ids) == 1))
	boundary_after = tuple(sorted(e for e, ids in new_inc.items() if len(ids) == 1))
	nonmanifold_before = tuple(sorted(e for e, ids in old_inc.items() if len(ids) > 2))
	nonmanifold_after = tuple(sorted(e for e, ids in new_inc.items() if len(ids) > 2))
	max_displacement = max((value for _, value in group_displacements), default=0.0)
	warnings = ()
	if any(getattr(material, "dTexture", None) is not None
			for material in mesh.materials.values()):
		warnings = ("Context-bound GPU textures are not copied; copied CPU texture images "
			"remain available for lazy re-upload.",)
	report = VertexWeldReport(len(vertices), len(output_vertices), len(polygons),
		len(polygons), len(mesh.m_faces), len(output.m_faces), groups, groups,
		tuple((g[0], int(source_to_output[g[0]])) for g in groups),
		tuple(source for g in groups for source in g[1:]),
		tuple((source, tuple(float(x) for x in positions[source])) for source in sorted(positions)),
		tuple(group_displacements), max_displacement, tuple(attribute_conflict_rows),
		f"attribute_conflicts={attribute_conflicts}; vertex_normals={vertex_normals}; face_normals={face_normals}",
		changed_incidence, boundary_before, boundary_after, nonmanifold_before,
		nonmanifold_after, tuple(link_changes), len(before_topology.components),
		len(after_topology.components), tuple(joined_components),
		tuple(orientation_changes), tuple(geometry_rows),
		time.perf_counter()-started, validation_seconds, warnings,
		(("mapping_and_coordinates", mapping_seconds),
		 ("triangle_geometry", geometry_seconds),
		 ("edge_incidence_and_duplicate_classes", edge_duplicate_seconds),
		 ("vertex_links_components_orientation", links_components_seconds),
		 ("output_assembly_and_reporting", time.perf_counter()-assembly_started)))
	return VertexWeldResult(output, tuple(map(int, source_to_output)),
		tuple(int(x) for x in retained_sources),
		tuple(tuple(output_sources[src]) for src in retained_sources),
		tuple(range(len(polygons))), tuple(range(len(mesh.m_faces))), report)
