"""Read-only mesh analysis utilities."""

from .diagnostics import MeshDiagnostics, analyze_mesh
from .topology import (
	BoundaryBranch, BoundaryChain, MeshTopology, analyze_topology,
	trace_boundary_edges,
)
from .operations import (
	MeshOperationReport, MeshOperationResult, remove_degenerate_polygons,
	remove_unused_vertices,
)
from .spatial import ClosestPointResult, MeshSpatialIndex, RaycastResult
from .intersection import (
	IntersectionContour, IntersectionGraph, PlaneIntersectionResult,
	contours_to_annotation_paths, intersect_mesh_plane,
)

__all__ = [
	"BoundaryBranch", "BoundaryChain", "MeshDiagnostics", "MeshTopology",
	"MeshOperationReport", "MeshOperationResult", "analyze_mesh",
	"analyze_topology", "remove_degenerate_polygons", "remove_unused_vertices",
	"ClosestPointResult", "MeshSpatialIndex", "RaycastResult",
	"IntersectionContour", "IntersectionGraph", "PlaneIntersectionResult",
	"intersect_mesh_plane", "contours_to_annotation_paths",
	"trace_boundary_edges",
]
