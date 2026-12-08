"""Read-only mesh analysis utilities."""

from .diagnostics import MeshDiagnostics, analyze_mesh
from .extended_diagnostics import (
	ExtendedMeshDiagnostics, OrientationGroup, TriangleQuality,
	VertexFan, VertexLinkDiagnostic, analyze_extended_mesh,
)
from .topology import (
	BoundaryBranch, BoundaryChain, MeshTopology, analyze_topology,
	trace_boundary_edges,
)
from .edge_barrier_segmentation import (
	BarrierIncidence, EdgeBarrierSegmentation, segment_mesh_by_edge_barriers,
)
from .operations import (
	MeshOperationReport, MeshOperationResult, extract_submesh,
	remove_degenerate_polygons, remove_unused_vertices, split_connected_components,
	remove_duplicate_polygons, orient_polygons_consistently,
)
from .spatial import ClosestPointResult, MeshSpatialIndex, RaycastResult
from .ray_intersection import (
	CLASSIFICATION_TOLERANCE, HIT_EDGE, HIT_VERTEX, MeshRayIntersections,
	cast_mesh_rays, intersect_mesh_rays,
)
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
from .welding import (
	WeldCandidateReport, WeldCandidateResult, VertexWeldReport,
	VertexWeldResult, WeldValidationError, find_weld_candidates, weld_vertices,
)
from .vertex_separation import (
	VertexSeparationReport, VertexSeparationResult, separate_nonmanifold_vertices,
)
from .edge_separation import (
	EdgeSeparationError, EdgeSeparationReport, EdgeSeparationResult,
	separate_nonmanifold_edges,
)
from .edge_repair_planning import (
	EdgeRepairPlanningContext, NonmanifoldEdgeNetwork, NonmanifoldEdgeRepairPlan,
	find_nonmanifold_edge_networks, plan_nonmanifold_edge_repair,
	prepare_edge_repair_context,
)
from .automatic_edge_repair import (
	EdgePairEvaluation, AutomaticEdgeRepairDecision,
	AutomaticNonmanifoldEdgeRepairPlan,
	plan_automatic_nonmanifold_edge_repair,
)
from .alternative_edge_repair import (
	AlternativeNetworkSearch, AlternativeNonmanifoldEdgeRepairPlan,
	plan_alternative_nonmanifold_edge_repair,
)
from .mesh_cutting import MeshCutError, MeshCutResult, MeshCutSideResult, cut_mesh_by_mesh

__all__ = [
	"BoundaryBranch", "BoundaryChain", "MeshDiagnostics", "MeshTopology",
	"MeshOperationReport", "MeshOperationResult", "extract_submesh",
	"split_connected_components", "analyze_mesh",
	"remove_duplicate_polygons", "orient_polygons_consistently",
	"analyze_topology", "remove_degenerate_polygons", "remove_unused_vertices",
	"BarrierIncidence", "EdgeBarrierSegmentation", "segment_mesh_by_edge_barriers",
	"ClosestPointResult", "MeshSpatialIndex", "RaycastResult",
	"MeshRayIntersections", "cast_mesh_rays", "intersect_mesh_rays",
	"HIT_EDGE", "HIT_VERTEX", "CLASSIFICATION_TOLERANCE",
	"IntersectionContour", "IntersectionGraph", "PlaneIntersectionResult",
	"intersect_mesh_plane", "contours_to_annotation_paths",
	"MeshTriangleContact", "MeshIntersectionSegment", "MeshIntersectionStatistics",
	"MeshMeshIntersectionResult", "intersect_meshes",
	"trace_boundary_edges",
	"HeightFieldProjection", "project_meshes_to_height_field",
	"MeshPlaneClipResult", "clip_mesh_by_plane",
	"PlanarFillingDomain", "PlanarHoleFillResult", "fill_planar_hole",
	"UnsupportedFillingError",
	"ExtendedMeshDiagnostics", "OrientationGroup", "TriangleQuality",
	"VertexFan", "VertexLinkDiagnostic", "analyze_extended_mesh",
	"BoundaryPatchProposal", "PatchDiagnostic", "PatchValidation", "MeshPatchResult",
	"propose_boundary_patch", "validate_boundary_patch", "apply_boundary_patch",
	"propose_boundary_bridge",
	"MeshConcatenationReport", "MeshConcatenationResult", "concatenate_meshes",
	"SurfaceOverlapDirection", "SurfaceOverlapResult", "analyze_surface_overlap",
	"FaceConstraint", "FaceSplitReport", "FaceSplitResult", "split_mesh_faces",
	"WeldCandidateReport", "WeldCandidateResult", "VertexWeldReport",
	"VertexWeldResult", "WeldValidationError", "find_weld_candidates",
	"weld_vertices",
	"VertexSeparationReport", "VertexSeparationResult", "separate_nonmanifold_vertices",
	"EdgeSeparationError", "EdgeSeparationReport", "EdgeSeparationResult",
	"separate_nonmanifold_edges",
	"EdgeRepairPlanningContext", "NonmanifoldEdgeNetwork", "NonmanifoldEdgeRepairPlan",
	"find_nonmanifold_edge_networks", "plan_nonmanifold_edge_repair",
	"prepare_edge_repair_context",
	"EdgePairEvaluation", "AutomaticEdgeRepairDecision",
	"AutomaticNonmanifoldEdgeRepairPlan", "plan_automatic_nonmanifold_edge_repair",
	"AlternativeNetworkSearch", "AlternativeNonmanifoldEdgeRepairPlan",
	"plan_alternative_nonmanifold_edge_repair",
	"MeshCutError", "MeshCutResult", "MeshCutSideResult", "cut_mesh_by_mesh",
]
