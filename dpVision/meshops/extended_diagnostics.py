"""Extended read-only topology and derived-triangle quality diagnostics."""

from collections import defaultdict, deque
from dataclasses import dataclass
import math

import numpy as np

from .topology import analyze_topology


@dataclass(frozen=True)
class VertexFan:
	"""One connected local incident-face fan at a source vertex."""

	polygon_ids: tuple
	link_vertices: tuple
	boundary: bool
	malformed: bool


@dataclass(frozen=True)
class VertexLinkDiagnostic:
	"""Local vertex-link classification; a vertex can carry several defects."""

	vertex_id: int
	classifications: tuple
	fans: tuple


@dataclass(frozen=True)
class OrientationGroup:
	"""Orientation propagation component over exactly-two-polygon edges."""

	polygon_ids: tuple
	reversed_polygon_ids: tuple
	contradictory_edges: tuple
	barrier_edges: tuple


@dataclass(frozen=True)
class TriangleQuality:
	"""Float64 metrics for one derived triangle and its source polygon."""

	triangle_id: int
	source_polygon_id: int
	area: float
	minimum_angle_degrees: float
	maximum_edge_length: float
	shape_quality: float
	degenerate: bool


@dataclass(frozen=True)
class ExtendedMeshDiagnostics:
	"""Deterministic source-ID diagnostics; all records are read-only."""

	duplicate_vertex_groups: tuple
	duplicate_polygon_groups: tuple
	vertex_links: tuple
	orientation_groups: tuple
	orientation_barrier_edges: tuple
	triangle_quality: tuple


def _canonical_cycle(ids):
	"""Canonical cyclic sequence preserving winding, including reverse form."""
	forward = min(ids[i:] + ids[:i] for i in range(len(ids)))
	reversed_ids = tuple(reversed(ids))
	reverse = min(reversed_ids[i:] + reversed_ids[:i] for i in range(len(ids)))
	return forward, reverse


def _duplicates(mesh):
	vertices = np.asarray(mesh.m_vertices)
	by_position = defaultdict(list)
	for vertex_id, xyz in enumerate(vertices):
		by_position[tuple(float(x) for x in xyz)].append(vertex_id)
	duplicate_vertices = tuple(sorted(tuple(ids) for ids in by_position.values() if len(ids) > 1))
	by_cycle = defaultdict(lambda: {"same": [], "opposite": []})
	for polygon_id, row in enumerate(mesh.getPolygons()):
		ids = tuple(int(x) for x in row)
		forward, reverse = _canonical_cycle(ids)
		key = min(forward, reverse)
		by_cycle[key]["same" if forward == key else "opposite"].append(polygon_id)
	groups = []
	for key, directions in sorted(by_cycle.items()):
		ids = directions["same"] + directions["opposite"]
		if len(ids) > 1:
			groups.append((key, tuple(sorted(directions["same"])), tuple(sorted(directions["opposite"]))))
	return duplicate_vertices, tuple(groups)


def _vertex_links(mesh, topology):
	polygons = mesh.getPolygons()
	nonmanifold_edges = set(topology.non_manifold_edges)
	malformed_edges = {edge for edge, _ in topology.malformed_polygon_edges}
	results = []
	for vertex_id, incident in enumerate(topology.vertex_to_polygons):
		if not incident:
			results.append(VertexLinkDiagnostic(vertex_id, ("isolated",), ()))
			continue
		link_edges = defaultdict(list)
		malformed = False
		has_nonmanifold_edge = False
		for polygon_id in incident:
			ids = tuple(int(x) for x in polygons[polygon_id])
			positions = [i for i, value in enumerate(ids) if value == vertex_id]
			if len(positions) != 1 or len(ids) < 3:
				malformed = True
				continue
			i = positions[0]
			prev, nxt = ids[(i - 1) % len(ids)], ids[(i + 1) % len(ids)]
			if prev == nxt or prev == vertex_id or nxt == vertex_id:
				malformed = True
				continue
			link_edges[tuple(sorted((prev, nxt)))].append(polygon_id)
			for edge in ((vertex_id, prev), (vertex_id, nxt)):
				edge = tuple(sorted(edge))
				if edge in nonmanifold_edges:
					has_nonmanifold_edge = True
				if edge in malformed_edges:
					malformed = True
		# Connected components of the link graph identify local face fans.
		graph = defaultdict(set)
		link_edge_polygons = defaultdict(list)
		for a, b in link_edges:
			edge = (a, b)
			graph[a].add(b); graph[b].add(a)
			link_edge_polygons[a].append(edge)
			link_edge_polygons[b].append(edge)
		remaining = set(graph)
		remaining_link_edges = set(link_edges)
		fans = []
		while remaining:
			seed = min(remaining); stack = [seed]; nodes = set(); fan_edges = set()
			while stack:
				current = stack.pop()
				if current in nodes: continue
				nodes.add(current); remaining.discard(current)
				for edge in link_edge_polygons[current]:
					if edge in remaining_link_edges:
						fan_edges.add(edge)
						remaining_link_edges.remove(edge)
				stack.extend(sorted(graph[current] - nodes, reverse=True))
			face_ids = sorted(pid for edge in fan_edges for pid in link_edges[edge])
			degrees = [len(graph[node]) for node in nodes]
			boundary = len(nodes) > 1 and sum(d == 1 for d in degrees) == 2 and all(d <= 2 for d in degrees)
			cycle = bool(nodes) and all(d == 2 for d in degrees)
			fan_bad = not (boundary or cycle) or any(len(link_edges[edge]) > 1 for edge in fan_edges)
			fans.append(VertexFan(tuple(face_ids), tuple(sorted(nodes)), boundary, fan_bad))
		classes = []
		if len(fans) > 1: classes.append("multiple_disconnected_face_fans")
		if has_nonmanifold_edge: classes.append("incident_to_nonmanifold_edge")
		if malformed or any(fan.malformed for fan in fans): classes.append("malformed_or_unresolved_link")
		if not classes:
			classes.append("boundary_manifold" if fans[0].boundary else "interior_manifold")
		results.append(VertexLinkDiagnostic(vertex_id, tuple(classes), tuple(fans)))
	return tuple(results)


def _orientation_groups(mesh, topology):
	polygons = mesh.getPolygons()
	barriers = set(topology.non_manifold_edges) | {edge for edge, _ in topology.malformed_polygon_edges}
	barrier_polygons = defaultdict(set)
	for edge, incident in zip(topology.edges, topology.edge_to_polygons):
		if edge in barriers:
			for polygon_id in incident:
				barrier_polygons[polygon_id].add(edge)
	constraints = [[] for _ in polygons]
	for edge, incident, dirs in zip(topology.edges, topology.edge_to_polygons, topology.edge_orientations):
		if edge not in barriers and len(incident) == 2 and all(direction != 0 for direction in dirs):
			# Flip parity 1 is required when both faces currently traverse alike.
			parity = int(dirs[0] == dirs[1])
			a, b = incident
			constraints[a].append((b, parity, edge)); constraints[b].append((a, parity, edge))
	seen = set(); groups = []
	for start in range(len(polygons)):
		if start in seen: continue
		assignment = {start: 0}; queue = deque([start]); seen.add(start); contradictions = set()
		while queue:
			current = queue.popleft()
			for other, parity, edge in sorted(constraints[current], key=lambda x: (x[0], x[2])):
				expected = assignment[current] ^ parity
				if other not in assignment:
					assignment[other] = expected; seen.add(other); queue.append(other)
				elif assignment[other] != expected:
					contradictions.add(edge)
		members = tuple(sorted(assignment))
		group_barriers = tuple(sorted({edge for pid in members for edge in barrier_polygons[pid]}))
		groups.append(OrientationGroup(members, tuple(pid for pid in members if assignment[pid]), tuple(sorted(contradictions)), group_barriers))
	return tuple(groups), tuple(sorted(barriers))


def _triangle_quality(mesh):
	vertices = np.asarray(mesh.m_vertices, dtype=np.float64)
	faces = np.asarray(mesh.m_faces, dtype=np.int64).reshape((-1, 3))
	provenance_values = mesh.getTriangleToPolygon()
	provenance = (np.arange(len(faces), dtype=np.int64) if provenance_values is None
		else np.asarray(provenance_values, dtype=np.int64))
	results = []
	for triangle_id, ids in enumerate(faces):
		p = vertices[ids]
		a, b, c = (float(np.linalg.norm(p[(i + 1) % 3] - p[i])) for i in range(3))
		edges = (a, b, c); max_edge = max(edges)
		area = 0.5 * float(np.linalg.norm(np.cross(p[1] - p[0], p[2] - p[0])))
		degenerate = not math.isfinite(area) or area <= 0.0 or min(edges) <= 0.0
		if degenerate:
			minimum_angle = float("nan"); quality = float("nan")
		else:
			angles = []
			for i in range(3):
				u = p[(i + 1) % 3] - p[i]
				v = p[(i + 2) % 3] - p[i]
				cross_magnitude = float(np.linalg.norm(np.cross(u, v)))
				dot = float(np.dot(u, v))
				angles.append(math.atan2(cross_magnitude, dot))
			minimum_angle = math.degrees(min(angles))
			quality = 4.0 * math.sqrt(3.0) * area / sum(x*x for x in edges)
		results.append(TriangleQuality(triangle_id, int(provenance[triangle_id]), area, minimum_angle, max_edge, quality, degenerate))
	return tuple(results)


def analyze_extended_mesh(mesh):
	"""Return exact-coordinate, cyclic-duplicate, vertex-link, winding and quality diagnostics.

	No mesh arrays or runtime state are modified. All topology is derived from
	authoritative source polygons; quality measures use the host-derived triangles.
	"""
	topology = analyze_topology(mesh)
	duplicate_vertices, duplicate_polygons = _duplicates(mesh)
	orientation_groups, barriers = _orientation_groups(mesh, topology)
	return ExtendedMeshDiagnostics(duplicate_vertices, duplicate_polygons,
		_vertex_links(mesh, topology), orientation_groups, barriers, _triangle_quality(mesh))
