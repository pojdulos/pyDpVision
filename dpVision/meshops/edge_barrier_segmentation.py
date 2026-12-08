"""Read-only segmentation of source polygons by blocked source edges."""

from dataclasses import dataclass
from numbers import Integral

from dpVision.mesh import Mesh
from .topology import analyze_topology


@dataclass(frozen=True)
class BarrierIncidence:
	"""Source polygons and resulting regions incident to one barrier edge."""

	edge: tuple
	polygon_ids: tuple
	region_ids: tuple


@dataclass(frozen=True)
class EdgeBarrierSegmentation:
	"""Deterministic source-polygon regions after blocking selected edges."""

	regions: tuple
	polygon_to_region: tuple
	barrier_edges: tuple
	barrier_incidence: tuple
	source_component_count: int


def segment_mesh_by_edge_barriers(mesh, barrier_edges):
	"""Return edge-connected source-polygon regions without crossing barriers.

	Connectivity follows authoritative ``Mesh.getPolygons()`` edges. This is a
	read-only topology operation; it does not geometrically cut or extract mesh
	fragments.
	"""
	if not isinstance(mesh, Mesh):
		raise TypeError("mesh must be a dpVision Mesh")
	if barrier_edges is None:
		raise TypeError("barrier_edges must be an iterable of source edge pairs")
	try:
		requested = iter(barrier_edges)
	except TypeError as exc:
		raise TypeError("barrier_edges must be an iterable of source edge pairs") from exc
	vertex_count = len(mesh.m_vertices)
	try:
		polygons = mesh.getPolygons()
	except (TypeError, ValueError, IndexError) as exc:
		raise ValueError("source polygon topology cannot be analyzed") from exc
	for polygon_id, polygon in enumerate(polygons):
		for raw in polygon:
			if isinstance(raw, bool) or not isinstance(raw, Integral):
				raise TypeError("source polygon vertex IDs must be integers")
			if int(raw) < 0 or int(raw) >= vertex_count:
				raise ValueError(f"source polygon {polygon_id} has an out-of-range vertex ID")
	topology = analyze_topology(mesh)
	known = set(topology.edges)
	barriers = set()
	for raw_edge in requested:
		try:
			pair = tuple(raw_edge)
		except TypeError as exc:
			raise TypeError("each barrier must be an iterable of two integer vertex IDs") from exc
		if len(pair) != 2:
			raise ValueError("each barrier must contain exactly two vertex IDs")
		a, b = pair
		if isinstance(a, bool) or isinstance(b, bool) or not isinstance(a, Integral) or not isinstance(b, Integral):
			raise TypeError("barrier endpoints must be integer vertex IDs")
		a, b = int(a), int(b)
		if a < 0 or b < 0 or a >= vertex_count or b >= vertex_count:
			raise ValueError("barrier endpoint is out of range")
		if a == b:
			raise ValueError("barrier edges cannot be self-edges")
		edge = (a, b) if a < b else (b, a)
		if edge not in known:
			raise ValueError(f"barrier edge {edge} is absent from source polygon topology")
		barriers.add(edge)
	barrier_edges = tuple(sorted(barriers))
	parent = list(range(len(polygons)))
	def find(item):
		while parent[item] != item:
			parent[item] = parent[parent[item]]
			item = parent[item]
		return item
	def union(left, right):
		root_left, root_right = find(left), find(right)
		if root_left != root_right:
			parent[max(root_left, root_right)] = min(root_left, root_right)
	for edge, incident in zip(topology.edges, topology.edge_to_polygons):
		if edge in barriers or not incident:
			continue
		first = incident[0]
		for polygon_id in incident[1:]:
			union(first, polygon_id)
	groups = {}
	for polygon_id in range(len(polygons)):
		groups.setdefault(find(polygon_id), []).append(polygon_id)
	regions = tuple(sorted((tuple(group) for group in groups.values()), key=lambda group: group[0]))
	polygon_to_region_list = [0] * len(polygons)
	for region_id, region in enumerate(regions):
		for polygon_id in region:
			polygon_to_region_list[polygon_id] = region_id
	incidence_by_edge = dict(zip(topology.edges, topology.edge_to_polygons))
	incidences = tuple(BarrierIncidence(edge,
		incidence_by_edge[edge], tuple(sorted({polygon_to_region_list[p] for p in incidence_by_edge[edge]})))
		for edge in barrier_edges)
	return EdgeBarrierSegmentation(regions, tuple(polygon_to_region_list), barrier_edges,
		incidences, len(topology.components))
