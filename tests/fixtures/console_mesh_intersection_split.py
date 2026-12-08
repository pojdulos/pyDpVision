"""Bounded mesh-intersection and local-subdivision console experiment.

Select two base Mesh objects by checking their workspace boxes. They must
already use the same coordinate frame; scene parent transforms are not
inspected or applied by these meshops APIs.
"""

import numpy as np
from time import perf_counter

from dpVision import Mesh
from dpVision.meshops import FaceConstraint, intersect_meshes, split_mesh_faces

total_start = perf_counter()
checked_objects = checked()
input_meshes = [obj for obj in checked_objects if isinstance(obj, Mesh)]
unsupported_checked = [obj for obj in checked_objects if not isinstance(obj, Mesh)]
if unsupported_checked:
	raise TypeError(
		"Uncheck non-mesh objects before running this example: "
		+ ", ".join(obj.label for obj in unsupported_checked)
	)
if len(input_meshes) != 2:
	raise ValueError(
		f"Check exactly two Mesh objects; found {len(input_meshes)}"
	)
if any(type(mesh) is not Mesh for mesh in input_meshes):
	raise TypeError("This example requires base dpVision Mesh objects")

mesh_a, mesh_b = input_meshes
triangles_a = mesh_a.getTriangles()
triangles_b = mesh_b.getTriangles()
print(
	"Inputs: "
	f"A={len(mesh_a.m_vertices)} vertices/{len(triangles_a)} triangles, "
	f"B={len(mesh_b.m_vertices)} vertices/{len(triangles_b)} triangles"
)
print("Progress: calculating mesh intersection")
intersection_start = perf_counter()
intersection = intersect_meshes(mesh_a, mesh_b)
intersection_seconds = perf_counter() - intersection_start
intersection_diagnostics = {
	"ambiguous_pairs": len(intersection.ambiguous_pairs),
	"ambiguous_endpoints": len(intersection.ambiguous_endpoint_associations),
	"unresolved_graph": len(intersection.unresolved_graph_configurations),
	"degenerate_a": len(intersection.degenerate_triangle_ids_a),
	"degenerate_b": len(intersection.degenerate_triangle_ids_b),
	"coplanar_contacts": len(intersection.coplanar_contacts),
	"point_contacts": len(intersection.point_contacts),
	"incomplete_contours": int(not intersection.contours_complete),
}
if any(intersection_diagnostics.values()):
	raise ValueError(
		"Review intersection diagnostics before subdivision: "
		+ ", ".join(
			f"{name}={count}"
			for name, count in intersection_diagnostics.items()
			if count
		)
	)

print(
	"Progress: intersection complete; "
	f"{intersection.statistics.broad_phase_candidate_count} broad-phase candidates, "
	f"{len(intersection.segments)} segments"
)
constraint_start = perf_counter()
constraints_a = []
constraints_b = []
for segment_id, segment in enumerate(intersection.segments):
	for (
		pair,
		bary_a_start,
		bary_b_start,
		bary_a_end,
		bary_b_end,
	) in segment.pair_barycentrics:
		triangle_a, triangle_b = pair
		vertices_a = mesh_a.m_vertices[triangles_a[triangle_a]]
		vertices_b = mesh_b.m_vertices[triangles_b[triangle_b]]
		start_a = bary_a_start @ vertices_a
		end_a = bary_a_end @ vertices_a
		start_b = bary_b_start @ vertices_b
		end_b = bary_b_end @ vertices_b
		point_start, point_end = intersection.points[list(segment.vertex_ids)]
		coordinate_scale = max(
			1.0,
			float(np.max(np.abs(vertices_a))),
			float(np.max(np.abs(vertices_b))),
			float(np.max(np.abs(point_start))),
			float(np.max(np.abs(point_end))),
		)
		roundoff_bound = 64 * np.finfo(np.float64).eps * coordinate_scale
		allowed_error = intersection.tolerance + roundoff_bound
		for mesh_name, reconstructed, expected in (
			("A", (start_a, end_a), (point_start, point_end)),
			("B", (start_b, end_b), (point_start, point_end)),
		):
			for endpoint_name, actual, target in zip(
				("start", "end"), reconstructed, expected
			):
				if np.linalg.norm(actual - target) > allowed_error:
					raise ValueError(
						f"Pair barycentrics do not reconstruct mesh {mesh_name} "
						f"{endpoint_name} endpoint within tolerance"
					)
		identity = (segment_id, pair)
		start_identity, end_identity = segment.vertex_ids
		constraints_a.append(FaceConstraint(
			triangle_a, start_a, end_a, identity, start_identity, end_identity))
		constraints_b.append(FaceConstraint(
			triangle_b, start_b, end_b, identity, start_identity, end_identity))

if not constraints_a:
	raise ValueError("No transverse intersection segments were found")

# Compute both detached results before making either visible in the workspace.
constraint_seconds = perf_counter() - constraint_start
print(
	"Progress: constraints prepared; "
	f"A={len(constraints_a)}, B={len(constraints_b)} face constraints"
)
print("Progress: subdividing mesh A")
split_a_start = perf_counter()
ra = split_mesh_faces(mesh_a, constraints_a)
split_a_seconds = perf_counter() - split_a_start
print("Progress: subdividing mesh B")
split_b_start = perf_counter()
rb = split_mesh_faces(mesh_b, constraints_b)
split_b_seconds = perf_counter() - split_b_start
ra.mesh.label = f"{mesh_a.label} - intersection split A"
rb.mesh.label = f"{mesh_b.label} - intersection split B"
ra.mesh.checked = False
rb.mesh.checked = False

# The input objects and their geometry remain untouched. Rerunning this script
# adds another pair of detached, unchecked result objects to the workspace.
AP.addObject(ra.mesh)
AP.addObject(rb.mesh)

print(
	"Intersection: "
	f"{len(intersection.contacts)} contacts, "
	f"{len(intersection.segments)} transverse segments, "
	f"{len(intersection.contours)} contours"
)
print(
	f"{ra.mesh.label}: {ra.report.inserted_vertex_count} inserted vertices, "
	f"{ra.report.output_triangle_count} output triangles"
)
print(
	f"{rb.mesh.label}: {rb.report.inserted_vertex_count} inserted vertices, "
	f"{rb.report.output_triangle_count} output triangles"
)
for name, source, result in (("A", mesh_a, ra), ("B", mesh_b, rb)):
	triangle_to_polygon = source.getTriangleToPolygon()
	if triangle_to_polygon is None:
		affected_triangles = len(set(result.report.affected_source_polygons))
	else:
		affected_polygons = set(result.report.affected_source_polygons)
		affected_triangles = sum(int(polygon_id) in affected_polygons
			for polygon_id in triangle_to_polygon)
	print(
		f"Mesh {name}: {affected_triangles} affected source triangles, "
		f"{len(result.report.affected_source_polygons)} affected polygons"
	)
print(
	"Timing (seconds): "
	f"intersection={intersection_seconds:.6f}, "
	f"constraint preparation={constraint_seconds:.6f}, "
	f"subdivision A={split_a_seconds:.6f}, "
	f"subdivision B={split_b_seconds:.6f}, "
	f"total={perf_counter() - total_start:.6f}"
)
