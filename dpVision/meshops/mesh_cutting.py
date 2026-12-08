"""Composed mesh-to-mesh intersection embedding and region segmentation."""

from collections import Counter
from dataclasses import dataclass
from numbers import Integral
from time import perf_counter
from typing import Optional, Union

import numpy as np

from .edge_barrier_segmentation import EdgeBarrierSegmentation, segment_mesh_by_edge_barriers
from .face_splitting import FaceConstraint, FaceSplitResult, split_mesh_faces
from .mesh_mesh_intersection import MeshMeshIntersectionResult, intersect_meshes
from .operations import MeshOperationResult, extract_submesh
from .spatial import _as_matrix


class MeshCutError(RuntimeError):
	"""A failed cut phase with the completed intersection retained for diagnosis."""

	def __init__(self, phase, message, *, intersection=None, target=None, cause=None):
		self.phase = phase
		self.intersection = intersection
		self.target = target
		self.cause = cause
		scope = f" for target {target!r}" if target is not None else ""
		super().__init__(f"mesh cut failed during {phase}{scope}: {message}")


@dataclass(frozen=True)
class MeshCutSideResult:
	"""One requested side's detached output, barriers, regions and timings.

	Polygon IDs in ``segmentation`` and region extraction refer to the output
	mesh. ``subdivision`` is a FaceSplitResult after a transverse embedding, or
	a MeshOperationResult identity-topology detached copy when no intersection
	was found. Its provenance uses the respective operation's documented source
	ID space. The contained Mesh is mutable; callers must not mutate it before
	using the stored segmentation or extraction mappings.
	"""

	subdivision: Union[FaceSplitResult, MeshOperationResult]
	segmentation: EdgeBarrierSegmentation
	transform: np.ndarray
	phase_seconds: tuple

	@property
	def mesh(self):
		"""Return the detached subdivided or unchanged output mesh."""
		return self.subdivision.mesh

	@property
	def split_result(self):
		"""Return FaceSplitResult for an embedded cut, otherwise ``None``."""
		return self.subdivision if isinstance(self.subdivision, FaceSplitResult) else None

	@property
	def region_count(self):
		"""Return the number of output-topology regions."""
		return len(self.segmentation.regions)

	def _region_id(self, region_id):
		if isinstance(region_id, (bool, np.bool_)) or not isinstance(region_id, Integral):
			raise TypeError("region_id must be an integer")
		region_id = int(region_id)
		if region_id < 0 or region_id >= self.region_count:
			raise ValueError(f"region_id {region_id} is out of range")
		return region_id

	def extract_region(self, region_id, *, compact_vertices=True):
		"""Extract one output-topology region on demand."""
		region_id = self._region_id(region_id)
		return extract_submesh(self.mesh, self.segmentation.regions[region_id],
			compact_vertices=compact_vertices)

	def extract_all_regions(self, *, compact_vertices=True):
		"""Extract all output-topology regions on demand, in region order."""
		return tuple(self.extract_region(region_id, compact_vertices=compact_vertices)
			for region_id in range(self.region_count))


@dataclass(frozen=True)
class MeshCutResult:
	"""Intersection evidence and requested detached cut-side results."""

	intersection: MeshMeshIntersectionResult
	a: Optional[MeshCutSideResult]
	b: Optional[MeshCutSideResult]
	requested_targets: tuple
	status: str
	phase_seconds: tuple

	@property
	def has_transverse_intersection(self):
		"""Return whether the validated intersection contains segments."""
		return bool(self.intersection.segments)


def _targets(value):
	if not isinstance(value, str):
		raise ValueError("targets must be 'a', 'b', or 'both'")
	if value == "a":
		return ("a",)
	if value == "b":
		return ("b",)
	if value == "both":
		return ("a", "b")
	raise ValueError("targets must be 'a', 'b', or 'both'")


def _source_feature(triangles, triangle_id, barycentric):
	"""Return the source vertex/edge represented by one pair-local barycentric."""
	weights=np.asarray(barycentric,dtype=np.float64)
	if weights.shape!=(3,) or not np.all(np.isfinite(weights)):
		return None
	active=np.flatnonzero(weights>1e-10)
	if not 1<=len(active)<=2:
		return None
	return tuple(sorted(int(triangles[int(triangle_id),i]) for i in active))


def _redundant_point_contacts_supported(result, mesh_a, mesh_b):
	"""Accept point contacts only when both source edges carry incident segments.

	A point-only triangle-pair record is redundant only at a graph vertex of
	degree at least two, and every incident segment must meet the same source
	vertex/edge feature on both meshes. This retains pair-specific provenance;
	graph coordinate coincidence alone is insufficient.
	"""
	if not result.point_contacts:
		return True
	triangles=(np.asarray(mesh_a.getTriangles(),dtype=np.int64),
		np.asarray(mesh_b.getTriangles(),dtype=np.int64))
	segments_by_vertex={}
	for segment in result.segments:
		for endpoint in segment.vertex_ids:
			segments_by_vertex.setdefault(int(endpoint),[]).append(segment)
	for contact in result.contacts:
		if contact.kind not in ("point",):
			continue
		for point_id, bary_pair in zip(contact.point_ids,contact.endpoint_barycentrics):
			incident=segments_by_vertex.get(int(point_id),())
			if len(incident)<2:
				return False
		for side in (0,1):
			feature=_source_feature(triangles[side],
				contact.triangle_id_a if side==0 else contact.triangle_id_b,
				bary_pair[side])
			if feature is None:
				return False
			for segment in incident:
				endpoint_index=segment.vertex_ids.index(int(point_id))
				for pair_record in segment.pair_barycentrics:
					pair=pair_record[0]
					triangle_id=int(pair[side])
					barycentric=pair_record[1+side+2*endpoint_index]
					if _source_feature(triangles[side],triangle_id,barycentric)!=feature:
						return False
	return True


def _check_intersection(result, mesh_a, mesh_b):
	"""Apply conservative support checks, allowing only proven redundant points."""
	checks = (
		("ambiguous triangle pairs", result.ambiguous_pairs),
		("ambiguous endpoint associations", result.ambiguous_endpoint_associations),
		("unresolved graph configurations", result.unresolved_graph_configurations),
		("coplanar contacts", result.coplanar_contacts),
		("degenerate triangles on mesh a", result.degenerate_triangle_ids_a),
		("degenerate triangles on mesh b", result.degenerate_triangle_ids_b),
	)
	for label, records in checks:
		if records:
			raise MeshCutError("intersection validation", f"unsupported {label}: {records[:5]!r}",
				intersection=result)
	if result.point_contacts and not _redundant_point_contacts_supported(result,mesh_a,mesh_b):
		raise MeshCutError("intersection validation",
			f"unsupported point contacts: {result.point_contacts[:5]!r}",intersection=result)
	if not result.contours_complete:
		raise MeshCutError("intersection validation", "intersection contours or graph are incomplete",
			intersection=result)


def _constraints(mesh, side, intersection):
	triangles = np.asarray(mesh.getTriangles(), dtype=np.int64)
	vertices = np.asarray(mesh.m_vertices, dtype=np.float64)
	constraints = []
	for segment_id, segment in enumerate(intersection.segments):
		start_id, end_id = segment.vertex_ids
		for pair, bary_start_a, bary_start_b, bary_end_a, bary_end_b in segment.pair_barycentrics:
			triangle_id = int(pair[0 if side == "a" else 1])
			bary_start = bary_start_a if side == "a" else bary_start_b
			bary_end = bary_end_a if side == "a" else bary_end_b
			triangle_vertices = vertices[triangles[triangle_id]]
			start = np.asarray(bary_start, dtype=np.float64) @ triangle_vertices
			end = np.asarray(bary_end, dtype=np.float64) @ triangle_vertices
			constraints.append(FaceConstraint(triangle_id, tuple(start), tuple(end),
				(segment_id, tuple(pair)), int(start_id), int(end_id)))
	return tuple(constraints)


def _verify_chains(constraints, report):
	requested = Counter(row.identity for row in constraints)
	recovered = Counter(identity for _, identity, path in report.constraint_edge_chains
		if len(path) >= 2)
	if requested != recovered:
		raise ValueError("constraint chain identity coverage differs: "
			f"missing={requested - recovered}, unexpected={recovered - requested}")
	barriers = set()
	for _, _, path in report.constraint_edge_chains:
		if len(path) < 2:
			raise ValueError("recovered constraint chain has fewer than two vertices")
		for first, second in zip(path, path[1:]):
			first, second = int(first), int(second)
			if first == second:
				raise ValueError("recovered constraint chain contains a self-edge")
			barriers.add((first, second) if first < second else (second, first))
	return tuple(sorted(barriers))


def _detached_no_intersection(mesh):
	"""Use the established extraction operation for an identity-topology copy."""
	return extract_submesh(mesh, range(mesh.polygonCount()), compact_vertices=False)


def _cut_side(mesh, side, transform, constraints, intersection, subdiv_tolerance):
	phases = []
	if not intersection.segments:
		started = perf_counter()
		try:
			subdivision = _detached_no_intersection(mesh)
		except Exception as exc:
			raise MeshCutError("detached no-intersection output", str(exc),
				intersection=intersection, target=side, cause=exc) from exc
		phases.append(("subdivision", perf_counter() - started))
		barriers = ()
	else:
		started = perf_counter()
		try:
			subdivision = split_mesh_faces(mesh, constraints, tolerance=subdiv_tolerance)
		except Exception as exc:
			raise MeshCutError("subdivision", str(exc), intersection=intersection,
				target=side, cause=exc) from exc
		phases.append(("subdivision", perf_counter() - started))
		started = perf_counter()
		try:
			barriers = _verify_chains(constraints, subdivision.report)
		except Exception as exc:
			raise MeshCutError("barrier recovery", str(exc), intersection=intersection,
				target=side, cause=exc) from exc
		phases.append(("barrier_recovery", perf_counter() - started))
	started = perf_counter()
	try:
		segmentation = segment_mesh_by_edge_barriers(subdivision.mesh, barriers)
	except Exception as exc:
		raise MeshCutError("segmentation", str(exc), intersection=intersection,
			target=side, cause=exc) from exc
	phases.append(("segmentation", perf_counter() - started))
	transform_snapshot = np.array(transform, dtype=np.float64, copy=True)
	transform_snapshot.flags.writeable = False
	return MeshCutSideResult(subdivision, segmentation, transform_snapshot, tuple(phases))


def cut_mesh_by_mesh(mesh_a, mesh_b, *, targets="both", transform_a=None,
		transform_b=None, intersection_tolerance=None,
		subdivision_tolerance_a=None, subdivision_tolerance_b=None):
	"""Embed one mesh's intersection into either or both detached mesh outputs.

	Transforms map each input's local XYZ coordinates to a shared calculation
	frame. Intersection tolerance is in that frame; each subdivision tolerance
	is independently in its target's local frame. Scene parents are not read.
	"""
	started = perf_counter()
	requested = _targets(targets)
	try:
		matrix_a, matrix_b = _as_matrix(transform_a), _as_matrix(transform_b)
	except Exception as exc:
		raise MeshCutError("transform validation", str(exc), cause=exc) from exc
	intersection_started = perf_counter()
	try:
		intersection = intersect_meshes(mesh_a, mesh_b, transform_a=matrix_a,
			transform_b=matrix_b, tolerance=intersection_tolerance)
	except Exception as exc:
		raise MeshCutError("intersection", str(exc), cause=exc) from exc
	intersection_seconds = perf_counter() - intersection_started
	try:
		_check_intersection(intersection,mesh_a,mesh_b)
	except MeshCutError:
		raise
	sides = {"a": (mesh_a, matrix_a, subdivision_tolerance_a),
		"b": (mesh_b, matrix_b, subdivision_tolerance_b)}
	results = {"a": None, "b": None}
	constraint_seconds = 0.0
	for side in requested:
		mesh, transform, tolerance = sides[side]
		constraints = ()
		if intersection.segments:
			constraint_started = perf_counter()
			try:
				constraints = _constraints(mesh, side, intersection)
			except Exception as exc:
				raise MeshCutError("constraint preparation", str(exc),
					intersection=intersection, target=side, cause=exc) from exc
			constraint_seconds += perf_counter() - constraint_started
		results[side] = _cut_side(mesh, side, transform, constraints, intersection, tolerance)
	any_separating = any(side.region_count > side.segmentation.source_component_count
		for side in results.values() if side is not None)
	status = ("no_intersection" if not intersection.segments else
		"embedded_separating" if any_separating else "embedded_non_separating")
	return MeshCutResult(intersection, results["a"], results["b"], requested, status,
		(("intersection", intersection_seconds), ("constraint_preparation", constraint_seconds),
		 ("total", perf_counter() - started)))
