"""Compact read-only mesh topology and geometric degeneracy report."""

from dataclasses import dataclass
import math

import numpy as np

from .topology import analyze_topology


@dataclass(frozen=True)
class MeshDiagnostics:
	"""Counts and source polygon IDs for basic topology and geometric defects."""

	vertex_count: int
	polygon_count: int
	edge_count: int
	boundary_edge_count: int
	non_manifold_edge_count: int
	component_sizes: tuple
	isolated_vertex_count: int
	degenerate_polygon_count: int
	repeated_vertex_polygon_ids: tuple
	zero_area_polygon_ids: tuple
	degenerate_polygon_ids: tuple
	inconsistent_orientation_edge_count: int


def _polygon_area_twice(points):
	"""Return twice the area of the polygon's fixed fan triangulation."""
	origin = points[0]
	return sum(np.linalg.norm(np.cross(points[i] - origin, points[i + 1] - origin))
		for i in range(1, len(points) - 1))


def _polygon_scale_squared(points):
	"""Return the squared length of the polygon's longest boundary edge."""
	edges = np.roll(points, -1, axis=0) - points
	return float(np.max(np.einsum("ij,ij->i", edges, edges)))


def analyze_mesh(mesh, relative_area_tolerance=1e-12):
	"""Analyze source polygons with a scale-relative area tolerance.

	Repeated vertex IDs are topological invalidity. Near-zero area is geometric
	degeneracy, measured as the fixed-fan area against the longest local boundary
	edge squared times the relative tolerance. Isolated vertices do not affect
	this threshold. The combined count is the union of both polygon ID sets.
	Edge incidence cannot establish global manifoldness.
	"""
	try:
		tolerance = float(relative_area_tolerance)
	except (TypeError, ValueError, OverflowError) as exc:
		raise TypeError("relative_area_tolerance must be a finite nonnegative number") from exc
	if not math.isfinite(tolerance) or tolerance < 0:
		raise ValueError("relative_area_tolerance must be finite and nonnegative")
	topology = analyze_topology(mesh)
	vertices = np.asarray(mesh.m_vertices, dtype=np.float64)
	repeated, zero_area = [], []
	for polygon_id, row in enumerate(mesh.getPolygons()):
		ids = tuple(int(value) for value in row)
		if len(set(ids)) != len(ids):
			repeated.append(polygon_id)
			continue
		points = vertices[list(ids)]
		area_tolerance_twice = tolerance * _polygon_scale_squared(points)
		if _polygon_area_twice(points) <= area_tolerance_twice:
			zero_area.append(polygon_id)
	degenerate = tuple(sorted(set(repeated) | set(zero_area)))
	return MeshDiagnostics(
		vertex_count=len(vertices), polygon_count=mesh.polygonCount(),
		edge_count=len(topology.edges), boundary_edge_count=len(topology.boundary_edges),
		non_manifold_edge_count=len(topology.non_manifold_edges),
		component_sizes=tuple(len(component) for component in topology.components),
		isolated_vertex_count=len(topology.isolated_vertices),
		degenerate_polygon_count=len(degenerate),
		repeated_vertex_polygon_ids=tuple(repeated), zero_area_polygon_ids=tuple(zero_area),
		degenerate_polygon_ids=degenerate,
		inconsistent_orientation_edge_count=len(topology.inconsistent_orientation_edges),
	)
