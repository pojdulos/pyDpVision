"""Deterministic, read-only polygon topology analysis."""

from collections import deque
from dataclasses import dataclass
from numbers import Integral


@dataclass(frozen=True)
class BoundaryChain:
	"""An ordered boundary path; closed paths repeat their first vertex."""

	vertices: tuple
	edges: tuple
	closed: bool


@dataclass(frozen=True)
class BoundaryBranch:
	"""A connected boundary-edge component containing a degree greater than two."""

	vertices: tuple
	edges: tuple


@dataclass(frozen=True)
class MeshTopology:
	"""Topology indexed by source polygon and original vertex IDs.

	Edges are sorted endpoint pairs. Public sequences use deterministic ID order.
	Each edge orientation entry corresponds to one distinct incident polygon and
	is +1, -1 or 0 for forward, reverse or mixed repeated traversal.
	"""

	edges: tuple
	edge_to_polygons: tuple
	vertex_to_polygons: tuple
	polygon_adjacency: tuple
	vertex_adjacency: tuple
	boundary_edges: tuple
	non_manifold_edges: tuple
	components: tuple
	isolated_vertices: tuple
	edge_orientations: tuple
	malformed_polygon_edges: tuple = ()

	@property
	def inconsistent_orientation_edges(self):
		"""Return two-polygon edges with same-direction incident polygon uses."""
		return tuple(edge for edge, incident, directions in zip(
			self.edges, self.edge_to_polygons, self.edge_orientations)
			if len(incident) == 2 and directions[0] != 0
			and directions[0] == directions[1])

	def boundary_chains(self):
		"""Trace simple boundary chains; return branched components separately."""
		return trace_boundary_edges(self.boundary_edges)


def _edge(a, b):
	return (a, b) if a < b else (b, a)


def analyze_topology(mesh):
	"""Build incidence and edge-connected components from a Mesh.

	Uses ``Mesh.getPolygons()`` so authoritative quads are analyzed as source
	polygons and their rendering triangulation diagonals are excluded.
	"""
	vertex_count = len(mesh.m_vertices)
	polygons = mesh.getPolygons()
	edge_polygon_directions = {}
	vertex_faces = [[] for _ in range(vertex_count)]
	vertex_neighbors = [set() for _ in range(vertex_count)]
	for polygon_id, row in enumerate(polygons):
		ids = tuple(int(value) for value in row)
		for vertex in sorted(set(ids)):
			if 0 <= vertex < vertex_count:
				vertex_faces[vertex].append(polygon_id)
		for i, a in enumerate(ids):
			b = ids[(i + 1) % len(ids)]
			if a == b:
				continue
			edge = _edge(a, b)
			edge_polygon_directions.setdefault(edge, {}).setdefault(polygon_id, []).append(
				1 if (a, b) == edge else -1)
			if 0 <= a < vertex_count and 0 <= b < vertex_count:
				vertex_neighbors[a].add(b)
				vertex_neighbors[b].add(a)
	edges = tuple(sorted(edge_polygon_directions))
	incidence = tuple(tuple(sorted(edge_polygon_directions[e])) for e in edges)
	directions = tuple(tuple(
		uses[0] if all(direction == uses[0] for direction in uses) else 0
		for _, uses in sorted(edge_polygon_directions[edge].items())) for edge in edges)
	malformed = tuple((edge, polygon_id) for edge in edges
		for polygon_id, uses in sorted(edge_polygon_directions[edge].items())
		if len(uses) > 1)
	adjacency = [set() for _ in polygons]
	for incident in incidence:
		for i, left in enumerate(incident):
			for right in incident[i + 1:]:
				adjacency[left].add(right)
				adjacency[right].add(left)
	seen = set()
	components = []
	for start in range(len(polygons)):
		if start in seen:
			continue
		seen.add(start)
		queue = deque([start])
		component = []
		while queue:
			current = queue.popleft()
			component.append(current)
			for neighbor in sorted(adjacency[current]):
				if neighbor not in seen:
					seen.add(neighbor)
					queue.append(neighbor)
		components.append(tuple(sorted(component)))
	return MeshTopology(
		edges=edges, edge_to_polygons=incidence, edge_orientations=directions,
		vertex_to_polygons=tuple(tuple(row) for row in vertex_faces),
		polygon_adjacency=tuple(tuple(sorted(row)) for row in adjacency),
		vertex_adjacency=tuple(tuple(sorted(row)) for row in vertex_neighbors),
		boundary_edges=tuple(e for e, row in zip(edges, incidence) if len(row) == 1),
		non_manifold_edges=tuple(e for e, row in zip(edges, incidence) if len(row) > 2),
		components=tuple(components),
		isolated_vertices=tuple(i for i, row in enumerate(vertex_faces) if not row),
		malformed_polygon_edges=malformed,
	)


def trace_boundary_edges(boundary_edges):
	"""Trace unordered edge pairs into simple paths and branched components.

	Endpoint order is normalized, duplicate undirected edges are collapsed, and
	malformed pairs or vertex IDs raise clear exceptions before graph traversal.
	"""
	try:
		input_edges = iter(boundary_edges)
	except TypeError as exc:
		raise TypeError("boundary_edges must be an iterable of endpoint pairs") from exc
	unique_edges = set()
	for edge in input_edges:
		try:
			endpoints = tuple(edge)
		except TypeError as exc:
			raise TypeError("each boundary edge must contain two integer vertex IDs") from exc
		if len(endpoints) != 2:
			raise ValueError("each boundary edge must contain exactly two vertex IDs")
		a, b = endpoints
		if (isinstance(a, bool) or isinstance(b, bool)
				or not isinstance(a, Integral) or not isinstance(b, Integral)):
			raise TypeError("boundary edge endpoints must be integer vertex IDs")
		a, b = int(a), int(b)
		if a < 0 or b < 0:
			raise ValueError("boundary edge vertex IDs cannot be negative")
		if a == b:
			raise ValueError("boundary edges cannot be self-edges")
		unique_edges.add(_edge(a, b))
	edges = tuple(sorted(unique_edges))
	graph = {}
	for a, b in edges:
		graph.setdefault(a, set()).add(b)
		graph.setdefault(b, set()).add(a)
	remaining = set(edges)
	chains, branches = [], []
	while remaining:
		remaining_before = len(remaining)
		seed = min(remaining)
		vertices = set(seed)
		stack = list(seed)
		while stack:
			vertex = stack.pop()
			for neighbor in graph[vertex]:
				if neighbor not in vertices:
					vertices.add(neighbor)
					stack.append(neighbor)
		component_edges = tuple(sorted(
			_edge(vertex, neighbor)
			for vertex in vertices for neighbor in graph[vertex] if vertex < neighbor))
		if any(len(graph[v]) > 2 for v in vertices):
			branches.append(BoundaryBranch(tuple(sorted(vertices)), component_edges))
			remaining.difference_update(component_edges)
			if len(remaining) >= remaining_before:
				raise RuntimeError("boundary branch traversal made no progress")
			continue
		ends = sorted(v for v in vertices if len(graph[v]) == 1)
		start = ends[0] if ends else min(vertices)
		ordered = [start]
		previous = None
		while True:
			current = ordered[-1]
			choices = sorted(v for v in graph[current]
				if v != previous and _edge(current, v) in remaining)
			if not choices:
				break
			next_vertex = choices[0]
			remaining.remove(_edge(current, next_vertex))
			previous = current
			ordered.append(next_vertex)
		closed = len(ordered) > 2 and ordered[-1] == ordered[0]
		chains.append(BoundaryChain(tuple(ordered), component_edges, closed))
		remaining.difference_update(component_edges)
		if len(remaining) >= remaining_before:
			raise RuntimeError("boundary chain traversal made no progress")
	return tuple(chains), tuple(branches)
