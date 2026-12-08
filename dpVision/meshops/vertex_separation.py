"""Conservative separation of disconnected local polygon fans."""

from collections import defaultdict
from dataclasses import dataclass
import time
from numbers import Integral

import numpy as np

from dpVision.mesh import Mesh

from .extended_diagnostics import _vertex_links
from .operations import (
	_copy_mesh_shell, _validate_input_mesh, _validate_custom_mesh_attributes,
)
from .welding import _canonical_cycle, _polygon_edge_data, _topology_summary


@dataclass(frozen=True)
class VertexSeparationReport:
	"""Counts, eligibility decisions, provenance and validation timings."""

	input_vertex_count: int
	output_vertex_count: int
	input_polygon_count: int
	output_polygon_count: int
	input_triangle_count: int
	output_triangle_count: int
	selected_vertex_count: int
	eligible_source_vertex_ids: tuple
	separated_source_vertex_ids: tuple
	appended_output_vertex_ids: tuple
	appended_source_vertex_ids: tuple
	fan_assignments: tuple
	skipped_vertices: tuple
	repaired_disconnected_vertex_links: int
	remaining_unsupported_defects: tuple
	remaining_nonmanifold_edge_ids: tuple
	remaining_malformed_polygon_edges: tuple
	boundary_edge_count_before: int
	boundary_edge_count_after: int
	nonmanifold_edge_count_before: int
	nonmanifold_edge_count_after: int
	component_count_before: int
	component_count_after: int
	component_membership_validated: bool
	geometry_invariance_validated: bool
	ordered_triangle_invariance_validated: bool
	affected_degenerate_triangle_source_ids: tuple
	attribute_preservation_validated: bool
	operation_seconds: float
	phase_seconds: tuple


@dataclass(frozen=True)
class VertexSeparationResult:
	"""Detached mesh plus complete one-to-many vertex and identity mappings."""

	mesh: Mesh
	source_to_outputs: tuple
	output_to_source: tuple
	polygon_source_to_output: tuple
	triangle_source_to_output: tuple
	report: VertexSeparationReport


def _normalize_selection(vertex_ids, vertex_count):
	if vertex_ids is None:
		return tuple(range(vertex_count))
	try:
		values = tuple(vertex_ids)
	except TypeError as exc:
		raise TypeError("vertex_ids must be an iterable of integer source IDs") from exc
	selected = set()
	for value in values:
		if isinstance(value, (bool, np.bool_)) or not isinstance(value, Integral):
			raise TypeError("vertex_ids must contain integer source IDs")
		value = int(value)
		if value < 0 or value >= vertex_count:
			raise ValueError(f"vertex ID {value} is out of range")
		selected.add(value)
	return tuple(sorted(selected))


def _skip_reason(link, incident_polygons):
	classes = set(link.classifications)
	if "isolated" in classes or len(incident_polygons) < 2:
		return None
	if "incident_to_nonmanifold_edge" in classes:
		return "incident_to_nonmanifold_edge"
	if "malformed_or_unresolved_link" in classes:
		return "malformed_or_unresolved_link"
	if "multiple_disconnected_face_fans" not in classes:
		return None
	if len(link.fans) < 2:
		return "malformed_or_unresolved_link"
	for fan in link.fans:
		if fan.malformed:
			return "branched_or_malformed_local_link"
		if not fan.boundary and len(fan.link_vertices) < 3:
			return "malformed_or_unresolved_link"
		if not fan.polygon_ids:
			return "ambiguous_face_fan_partition"
	assigned = [pid for fan in link.fans for pid in fan.polygon_ids]
	if sorted(assigned) != sorted(incident_polygons) or len(set(assigned)) != len(assigned):
		return "ambiguous_face_fan_partition"
	return ""


def _same_triangle_coordinates(source, output):
	sv = np.asarray(source.m_vertices)
	ov = np.asarray(output.m_vertices)
	# Triangle corner order is the contract, including the host's quad diagonal.
	sf = np.asarray(source.m_faces, dtype=np.int64).reshape((-1, 3))
	of = np.asarray(output.m_faces, dtype=np.int64).reshape((-1, 3))
	if sf.shape != of.shape:
		return False
	return np.array_equal(sv[sf], ov[of])


def _derived_faces(polygons, dtype):
	triangles = []
	for row in polygons:
		ids = tuple(map(int, row))
		if len(ids) == 3:
			triangles.append(ids)
		elif len(ids) == 4:
			triangles.extend(((ids[0], ids[1], ids[2]), (ids[0], ids[2], ids[3])))
		else:
			raise ValueError("only triangle and quad source polygons are supported")
	return np.asarray(triangles, dtype=dtype).reshape((-1, 3))


def _same_incident_polygon_ids(source_incident, output_incident):
	"""Compare one mapped edge's polygon membership, independent of corner count."""
	return set(source_incident) == set(output_incident)


def _mapped_edge_endpoint(source_edge, source_vertex, source_edge_to_output,
		 source_endpoint_to_output):
	output_edge = source_edge_to_output[source_edge]
	output_vertex = source_endpoint_to_output[source_edge][source_vertex]
	if output_vertex not in output_edge:
		raise RuntimeError("source edge endpoint does not map to its output edge")
	return output_vertex


def _validate_unchanged_neighbor(source_id, output_id, polygons, output_polygons,
		 before, after, before_links, after_links, source_edge_to_output,
		 source_endpoint_to_output):
	"""Validate an unchanged local link using source rows and edge provenance."""
	source_incident = tuple(before.vertex_to_polygons[source_id])
	output_incident = tuple(after.vertex_to_polygons[output_id])
	if source_incident != output_incident:
		raise RuntimeError("neighboring vertex incident polygon membership changed")
	source_corners = []
	output_corners = []
	neighbor_map = {}
	reverse_neighbor_map = {}
	source_link_edges = defaultdict(list)
	output_link_edges = defaultdict(list)
	source_self_loop_occurrences = []
	output_self_loop_occurrences = []
	for pid in source_incident:
		row = tuple(map(int, polygons[pid]))
		out_row = tuple(map(int, output_polygons[pid]))
		positions = [i for i, value in enumerate(row) if value == source_id]
		out_positions = [i for i, value in enumerate(out_row) if value == output_id]
		if positions != out_positions:
			raise RuntimeError("neighboring vertex corner occurrences changed")
		for corner in positions:
			source_corners.append((pid, corner, len(row)))
			output_corners.append((pid, corner, len(out_row)))
			for side, (neighbor, out_neighbor) in enumerate((
					(row[corner - 1], out_row[corner - 1]),
					(row[(corner + 1) % len(row)], out_row[(corner + 1) % len(row)]))):
				if neighbor == source_id:
					source_self_loop_occurrences.append((pid, corner, side))
				if out_neighbor == output_id:
					output_self_loop_occurrences.append((pid, corner, side))
				if neighbor == source_id:
					if out_neighbor != output_id:
						raise RuntimeError("neighboring vertex self-loop corner changed")
					continue
				if out_neighbor == output_id:
					raise RuntimeError("separation introduced a neighboring vertex self-loop")
				edge = tuple(sorted((source_id, neighbor)))
				mapped = _mapped_edge_endpoint(edge, neighbor, source_edge_to_output,
					source_endpoint_to_output)
				if mapped == output_id:
					raise RuntimeError("neighbor correspondence collapsed onto its center")
				if neighbor in neighbor_map and neighbor_map[neighbor] != mapped:
					raise RuntimeError("one source neighbor maps to multiple local link vertices")
				if mapped in reverse_neighbor_map and reverse_neighbor_map[mapped] != neighbor:
					raise RuntimeError("source neighbor correspondence is not injective")
				neighbor_map[neighbor] = mapped
				reverse_neighbor_map[mapped] = neighbor
				source_link_edges[tuple(sorted((source_id, neighbor)))].append(pid)
				output_link_edges[tuple(sorted((output_id, out_neighbor)))].append(pid)
				if mapped != out_neighbor:
					raise RuntimeError("source edge provenance disagrees with neighboring link")
	if source_corners != output_corners:
		raise RuntimeError("neighboring vertex corner structure changed")
	if source_self_loop_occurrences != output_self_loop_occurrences:
		raise RuntimeError("neighboring vertex self-loop occurrences changed")
	if len(source_link_edges) != len(output_link_edges):
		raise RuntimeError("neighboring link edge multiplicity changed")
	for source_edge, memberships in source_link_edges.items():
		out_edge = source_edge_to_output[source_edge]
		if sorted(memberships) != sorted(output_link_edges.get(out_edge, ())):
			raise RuntimeError("neighboring link edge polygon membership changed")
	def fan_signature(link):
		return sorted((tuple(sorted(fan.polygon_ids)), fan.boundary, fan.malformed)
			for fan in link.fans)
	if fan_signature(before_links[source_id]) != fan_signature(after_links[output_id]):
		raise RuntimeError("neighboring vertex-link connectivity changed")


def separate_nonmanifold_vertices(mesh, *, vertex_ids=None):
	"""Duplicate identities for selected vertices with disconnected valid fans.

	All eligible source partitions are found on the original topology and applied
	as one detached transaction. Coordinates remain exactly coincident. Defective
	selected vertices that cannot be partitioned safely are skipped and reported;
	mandatory validation failures reject the complete transaction.
	"""
	started = time.perf_counter()
	vertices, polygons = _validate_input_mesh(mesh)
	_validate_custom_mesh_attributes(mesh)
	if np.asarray(mesh.m_tcoords).size and not np.asarray(mesh.m_tindices).size:
		raise ValueError("populated m_tcoords without explicit m_tindices is ambiguous")
	selected = _normalize_selection(vertex_ids, len(vertices))
	diagnostics_started = time.perf_counter()
	before = _topology_summary(polygons, len(vertices))
	before_links = _vertex_links(mesh, before)
	diagnostics_seconds = time.perf_counter() - diagnostics_started
	partition_started = time.perf_counter()
	eligible = []
	skipped = []
	fans_by_vertex = {}
	for vertex_id in selected:
		link = before_links[vertex_id]
		if "multiple_disconnected_face_fans" not in link.classifications:
			if "incident_to_nonmanifold_edge" in link.classifications:
				skipped.append((vertex_id, "incident_to_nonmanifold_edge"))
			elif "malformed_or_unresolved_link" in link.classifications:
				skipped.append((vertex_id, "malformed_or_unresolved_link"))
			elif any(c not in ("boundary_manifold", "interior_manifold", "isolated")
					for c in link.classifications):
				skipped.append((vertex_id, "unsupported_vertex_link_configuration"))
			continue
		reason = _skip_reason(link, before.vertex_to_polygons[vertex_id])
		if reason:
			skipped.append((vertex_id, reason))
			continue
		fans = tuple(sorted(link.fans, key=lambda fan: (min(fan.polygon_ids), fan.polygon_ids)))
		eligible.append(vertex_id)
		fans_by_vertex[vertex_id] = fans
	partition_seconds = time.perf_counter() - partition_started
	map_started = time.perf_counter()
	copy_count = sum(len(fans_by_vertex[source_id]) - 1 for source_id in eligible)
	output_vertices = np.empty((len(vertices) + copy_count, 3), dtype=np.asarray(vertices).dtype)
	output_vertices[:len(vertices)] = vertices
	next_output_vertex = len(vertices)
	source_to_outputs = [[i] for i in range(len(vertices))]
	polygon_corner_map = [list(map(int, row)) for row in polygons]
	fan_assignments = []
	for source_id in eligible:
		for fan_index, fan in enumerate(fans_by_vertex[source_id]):
			output_id = source_id if fan_index == 0 else next_output_vertex
			if fan_index:
				output_vertices[next_output_vertex] = vertices[source_id]
				next_output_vertex += 1
				source_to_outputs[source_id].append(output_id)
			for polygon_id in fan.polygon_ids:
				row = polygons[polygon_id]
				positions = [i for i, value in enumerate(row) if int(value) == source_id]
				if len(positions) != 1:
					raise RuntimeError("validated source fan has ambiguous polygon corners")
				polygon_corner_map[polygon_id][positions[0]] = output_id
			fan_assignments.append((source_id, output_id, tuple(fan.polygon_ids)))
	polygon_dtype = np.uint32 if mesh.hasPolygonTopology() else np.asarray(mesh.m_faces).dtype
	output_polygons = tuple(np.asarray(row, dtype=polygon_dtype) for row in polygon_corner_map)
	mapping_seconds = time.perf_counter() - map_started

	validation_started = time.perf_counter()
	# Check source edge occurrence correspondence, including edges repeated by
	# multiple source polygons and simultaneous neighboring vertex partitions.
	old_inc, _, _ = _polygon_edge_data(polygons)
	new_inc, _, _ = _polygon_edge_data(output_polygons)
	new_edge_to_sources = defaultdict(set)
	source_endpoint_to_output = defaultdict(dict)
	source_edge_to_outputs = defaultdict(set)
	for pid, (old_row, new_row) in enumerate(zip(polygons, output_polygons)):
		for corner, old_a in enumerate(old_row):
			old_b = int(old_row[(corner + 1) % len(old_row)])
			new_a = int(new_row[corner]); new_b = int(new_row[(corner + 1) % len(new_row)])
			old_edge = tuple(sorted((int(old_a), old_b)))
			new_edge = tuple(sorted((new_a, new_b)))
			if old_a == old_b or new_a == new_b:
				if old_a != old_b or new_a != new_b:
					raise RuntimeError("separation changed a source polygon edge occurrence")
				continue
			new_edge_to_sources[new_edge].add(old_edge)
			source_edge_to_outputs[old_edge].add(new_edge)
			for source_endpoint, output_endpoint in ((int(old_a), new_a), (old_b, new_b)):
				previous = source_endpoint_to_output[old_edge].setdefault(source_endpoint, output_endpoint)
				if previous != output_endpoint:
					raise RuntimeError("one source edge endpoint maps inconsistently across polygons")
	for output_edge, source_edges in new_edge_to_sources.items():
		if len(source_edges) != 1:
			raise RuntimeError("separation merged distinct source edges")
		if len(new_inc[output_edge]) > 2 and all(len(old_inc[e]) <= 2 for e in source_edges):
			raise RuntimeError("separation introduced nonmanifold edge incidence")
		for source_edge in source_edges:
			if tuple(sorted(source_endpoint_to_output[source_edge].values())) != output_edge:
				raise RuntimeError("source edge traversal does not map to its output edge")
	# Compare incidence once per mapped edge, after occurrence correspondence is known.
	if any(len(edges) != 1 for edges in source_edge_to_outputs.values()):
		raise RuntimeError("separation split a source edge into multiple output edges")
	source_edge_to_output = {edge: next(iter(outputs))
		for edge, outputs in source_edge_to_outputs.items()}
	for source_edge, output_edge in source_edge_to_output.items():
		if not _same_incident_polygon_ids(old_inc.get(source_edge, {}), new_inc.get(output_edge, {})):
			raise RuntimeError("source edge polygon incidence changed during separation")
	old_duplicate_classes = []
	new_duplicate_classes = defaultdict(set)
	for pid, (old_row, new_row) in enumerate(zip(polygons, output_polygons)):
		old_forward, old_reverse = _canonical_cycle(tuple(map(int, old_row)))
		old_duplicate_classes.append(min(old_forward, old_reverse))
		new_forward, new_reverse = _canonical_cycle(tuple(map(int, new_row)))
		new_duplicate_classes[min(new_forward, new_reverse)].add(pid)
	for members in new_duplicate_classes.values():
		if len({old_duplicate_classes[pid] for pid in members}) > 1:
			raise RuntimeError("separation introduced a cyclic duplicate polygon relationship")

	# Rebuild an actual Mesh so its constructor, polygon storage and fixed-fan
	# derived triangulation are included in validation.
	assembly_started = time.perf_counter()
	output = _copy_mesh_shell(mesh)
	output.m_vertices = output_vertices
	if mesh.hasPolygonTopology():
		output.setPolygons(output_polygons)
	else:
		output.m_faces = np.asarray(output_polygons, dtype=np.asarray(mesh.m_faces).dtype).reshape((-1, 3))
	if not np.array_equal(output.m_vertices, output_vertices):
		raise RuntimeError("constructed Mesh changed vertex coordinates")
	constructed_polygons = tuple(np.asarray(row) for row in output.getPolygons())
	if tuple(tuple(map(int, row)) for row in constructed_polygons) != tuple(tuple(map(int, row)) for row in output_polygons):
		raise RuntimeError("constructed Mesh changed polygon connectivity")
	if not _same_triangle_coordinates(mesh, output):
		raise RuntimeError("constructed Mesh changed ordered derived triangle coordinates")
	output_construction_seconds = time.perf_counter() - assembly_started
	# Verify every accepted copy has exactly the intended polygons and one valid fan.
	after = _topology_summary(constructed_polygons, len(output.m_vertices))
	after_links = _vertex_links(output, after)
	for source_id in eligible:
		for fan_index, fan in enumerate(fans_by_vertex[source_id]):
			output_id = source_to_outputs[source_id][fan_index]
			assigned = tuple(fan.polygon_ids)
			actual = after.vertex_to_polygons[output_id]
			if tuple(actual) != assigned:
				raise RuntimeError("source polygon-to-fan assignment mismatch")
			link = after_links[output_id]
			if len(link.fans) != 1 or link.classifications[0] not in ("boundary_manifold", "interior_manifold"):
				raise RuntimeError("separated output vertex does not have one valid local fan")
	# Previously valid neighboring links cannot become defective. For a remote
	# pre-existing defective neighbor, compare its exact polygon-corner/link-edge
	# signature after applying the transaction's per-corner mapping.
	affected_neighbors = {n for source_id in eligible for n in before.vertex_adjacency[source_id]}
	for neighbor in affected_neighbors:
		if neighbor in eligible:
			continue
		if before_links[neighbor].classifications[0] in ("boundary_manifold", "interior_manifold"):
			out_id = source_to_outputs[neighbor][0]
			if after_links[out_id].classifications[0] not in ("boundary_manifold", "interior_manifold"):
				raise RuntimeError("separation introduced a neighboring vertex-link defect")
		else:
			out_id = source_to_outputs[neighbor][0]
			_validate_unchanged_neighbor(neighbor, out_id, polygons, constructed_polygons,
				before, after, before_links, after_links, source_edge_to_output,
				source_endpoint_to_output)
	# Edge-connected polygon memberships are compared as sets, not counts.
	if before.components != after.components:
		raise RuntimeError("separation changed edge-connected polygon component membership")
	# Preserve source fan and triangle attributes exactly. UVs remain independent.
	# Attribute rows follow appended source IDs in output order.
	appended_sources = tuple(source for source, outputs in enumerate(source_to_outputs) for _ in outputs[1:])
	for name in ("m_vcolors", "m_vnormals"):
		array = np.asarray(getattr(mesh, name))
		setattr(output, name, np.concatenate((array, array[np.asarray(appended_sources, dtype=np.int64)]), axis=0)
			if array.size else np.array(array, copy=True))
	for name in ("m_fcolors", "m_fnormals", "m_tcoords", "m_tindices"):
		setattr(output, name, np.array(getattr(mesh, name), copy=True))
	output._invalidate_render_cache(); output.invalidate_bb()
	expected_faces = _derived_faces(output_polygons, np.asarray(mesh.m_faces).dtype)
	if not np.array_equal(output.m_faces, expected_faces):
		raise RuntimeError("constructed Mesh changed derived triangulation correspondence")
	# Compare exact serialized attribute tables after assembly.
	for name in ("m_fcolors", "m_fnormals", "m_tcoords", "m_tindices"):
		if not np.array_equal(getattr(output, name), getattr(mesh, name)):
			raise RuntimeError(f"constructed Mesh changed {name}")
	output_to_source_list = list(range(len(vertices)))
	output_to_source_list.extend(appended_sources)
	if not np.array_equal(output.m_vertices, vertices[np.asarray(output_to_source_list, dtype=np.int64)]):
		raise RuntimeError("constructed Mesh changed source vertex coordinates")
	for name in ("m_vcolors", "m_vnormals"):
		array = np.asarray(getattr(mesh, name))
		expected = (array[np.asarray(output_to_source_list, dtype=np.int64)]
			if array.size else array)
		if not np.array_equal(np.asarray(getattr(output, name)), expected, equal_nan=True):
			raise RuntimeError(f"constructed Mesh changed {name} correspondence")
	validation_seconds = max(0.0, time.perf_counter() - validation_started - output_construction_seconds)
	output_ids = tuple(tuple(row) for row in source_to_outputs)
	output_to_source = tuple(output_to_source_list)
	remaining = tuple((i, link.classifications) for i, link in enumerate(after_links)
		if any(c in ("multiple_disconnected_face_fans", "incident_to_nonmanifold_edge", "malformed_or_unresolved_link") for c in link.classifications))
	affected = set(eligible)
	affected_degenerate = []
	coordinates = np.asarray(vertices, dtype=np.float64)
	for triangle_id, face in enumerate(np.asarray(mesh.m_faces, dtype=np.int64).reshape((-1, 3))):
		if not affected.intersection(map(int, face)):
			continue
		points = coordinates[face]
		area2 = float(np.linalg.norm(np.cross(points[1] - points[0], points[2] - points[0])))
		if not np.isfinite(area2) or area2 == 0.0:
			affected_degenerate.append(triangle_id)
	seconds = time.perf_counter() - started
	return VertexSeparationResult(output, output_ids, output_to_source,
		tuple(range(len(polygons))), tuple(range(len(mesh.m_faces))),
		VertexSeparationReport(len(vertices), len(output_vertices), len(polygons), len(output_polygons),
			len(mesh.m_faces), len(output.m_faces), len(selected), tuple(eligible), tuple(eligible),
		tuple(range(len(vertices), len(output_vertices))), appended_sources, tuple(fan_assignments),
			tuple(skipped), len(eligible), remaining, tuple(after.non_manifold_edges),
		tuple(after.malformed_polygon_edges),
		len(before.boundary_edges), len(after.boundary_edges),
		len(before.non_manifold_edges), len(after.non_manifold_edges), len(before.components),
		len(after.components), True, True, True, tuple(affected_degenerate), True, seconds,
		(("topology_and_vertex_link_diagnostics", diagnostics_seconds),
		 ("eligibility_and_partition", partition_seconds), ("mapping", mapping_seconds),
		 ("output_construction", output_construction_seconds),
		 ("combined_topology_validation", validation_seconds))))
