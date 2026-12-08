"""Read-only mesh analysis utilities."""

from .diagnostics import MeshDiagnostics, analyze_mesh
from .topology import (
	BoundaryBranch, BoundaryChain, MeshTopology, analyze_topology,
	trace_boundary_edges,
)
from .operations import (
	MeshOperationReport, MeshOperationResult, extract_submesh,
	remove_degenerate_polygons, remove_unused_vertices, split_connected_components,
)
from .spatial import ClosestPointResult, MeshSpatialIndex, RaycastResult
from .intersection import (
	IntersectionContour, IntersectionGraph, PlaneIntersectionResult,
	contours_to_annotation_paths, intersect_mesh_plane,
)
from .mesh_mesh_intersection import (
	MeshIntersectionSegment, MeshIntersectionStatistics, MeshMeshIntersectionResult,
	MeshTriangleContact, intersect_meshes,
)
from .heightfield import HeightFieldProjection, project_meshes_to_height_field
from .clipping import MeshPlaneClipResult, clip_mesh_by_plane
from .hole_filling import (
	PlanarFillingDomain, PlanarHoleFillResult, UnsupportedFillingError,
	fill_planar_hole,
)
from .patching import (
	BoundaryPatchProposal, MeshPatchResult, PatchDiagnostic, PatchValidation,
	apply_boundary_patch, propose_boundary_bridge, propose_boundary_patch,
	validate_boundary_patch,
)
from .concatenation import (
	MeshConcatenationReport, MeshConcatenationResult, concatenate_meshes,
)
from .surface_overlap import (
	SurfaceOverlapDirection, SurfaceOverlapResult, analyze_surface_overlap,
)
from .face_splitting import (
	FaceConstraint, FaceSplitReport, FaceSplitResult, split_mesh_faces,
)

__all__ = [
	"BoundaryBranch", "BoundaryChain", "MeshDiagnostics", "MeshTopology",
	"MeshOperationReport", "MeshOperationResult", "extract_submesh",
	"split_connected_components", "analyze_mesh",
	"analyze_topology", "remove_degenerate_polygons", "remove_unused_vertices",
	"ClosestPointResult", "MeshSpatialIndex", "RaycastResult",
	"IntersectionContour", "IntersectionGraph", "PlaneIntersectionResult",
	"intersect_mesh_plane", "contours_to_annotation_paths",
	"MeshTriangleContact", "MeshIntersectionSegment", "MeshIntersectionStatistics",
	"MeshMeshIntersectionResult", "intersect_meshes",
	"trace_boundary_edges",
	"HeightFieldProjection", "project_meshes_to_height_field",
	"MeshPlaneClipResult", "clip_mesh_by_plane",
	"PlanarFillingDomain", "PlanarHoleFillResult", "fill_planar_hole",
	"UnsupportedFillingError",
	"BoundaryPatchProposal", "PatchDiagnostic", "PatchValidation", "MeshPatchResult",
	"propose_boundary_patch", "validate_boundary_patch", "apply_boundary_patch",
	"propose_boundary_bridge",
	"MeshConcatenationReport", "MeshConcatenationResult", "concatenate_meshes",
	"SurfaceOverlapDirection", "SurfaceOverlapResult", "analyze_surface_overlap",
	"FaceConstraint", "FaceSplitReport", "FaceSplitResult", "split_mesh_faces",
]
