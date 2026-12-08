"""Detached triangle-fragment clipping of Mesh geometry by a plane."""

from dataclasses import dataclass
from numbers import Real

import numpy as np

from dpVision.mesh import Mesh
from .intersection import _matrix, _points
from .operations import _validate_input_mesh


@dataclass(frozen=True)
class MeshPlaneClipResult:
	"""Clipped meshes, source-polygon provenance and per-side diagnostics."""

	negative: Mesh
	positive: Mesh
	negative_source_polygons: tuple
	positive_source_polygons: tuple
	negative_ambiguous_triangles: tuple
	positive_ambiguous_triangles: tuple
	negative_degenerate_triangles: tuple
	positive_degenerate_triangles: tuple
	origin: np.ndarray
	normal: np.ndarray
	tolerance: float


def clip_mesh_by_plane(mesh, origin, normal, *, keep="both", tolerance=None, transform=None):
	"""Clip derived triangles, returning detached meshes for negative/positive sides.

	Signed distance is ``dot(point-origin, normalized_normal)``. On-plane
	vertices within tolerance are classified on-plane without moving their
	coordinates; wholly on-plane triangles are retained in both outputs.
	Intersections are keyed by source vertex/edge IDs, so shared source edges
	share generated vertices without coordinate welding. Explicit transforms
	apply the inverse-transpose normal map and normalize, aligning normals with
	the retained vertex winding under reflections.
	"""
	if not isinstance(mesh, Mesh) or type(mesh) is not Mesh:
		raise TypeError("mesh must be a base dpVision Mesh")
	if keep not in ("both", "negative", "positive"):
		raise ValueError("keep must be 'both', 'negative', or 'positive'")
	o = _points(origin, "origin")
	n = _points(normal, "normal")
	norm = float(np.linalg.norm(n))
	if norm == 0 or not np.isfinite(norm):
		raise ValueError("normal must be nonzero")
	n = n / norm
	mat = _matrix(transform)
	vertices, _ = _validate_input_mesh(mesh)
	if vertices.dtype.kind not in "iuf" or not np.all(np.isfinite(vertices)):
		raise ValueError("mesh vertices must be finite real coordinates")
	triangles = np.asarray(mesh.getTriangles())
	if triangles.ndim != 2 or triangles.shape[1:] != (3,):
		raise ValueError("derived triangles must have shape (T, 3)")
	frame = np.asarray(vertices, dtype=np.float64) @ mat[:3, :3].T + mat[:3, 3]
	if not np.all(np.isfinite(frame)):
		raise ValueError("transformed coordinates are non-finite")
	extent = float(np.linalg.norm(np.ptp(frame, axis=0))) if len(frame) else 0.0
	if tolerance is None:
		tol = max(extent, 1.0) * 1e-12
	else:
		if isinstance(tolerance, bool) or not isinstance(tolerance, Real):
			raise TypeError("tolerance must be a real number")
		tol = float(tolerance)
		if not np.isfinite(tol) or tol < 0:
			raise ValueError("tolerance must be finite and nonnegative")
	# Texture indices are triangle-corner data and cannot be represented safely
	# after shared geometric vertices are generated without introducing seams.
	if np.asarray(mesh.m_tcoords).size or np.asarray(mesh.m_tindices).size:
		raise ValueError("populated texture coordinates/indices are unsupported by plane clipping")
	for ti, ids in enumerate(triangles):
		if np.any(ids < 0) or np.any(ids >= len(frame)):
			raise ValueError(f"derived triangle {ti} has an out-of-range vertex index")
		if len(set(map(int, ids))) != 3:
			raise ValueError(f"derived triangle {ti} has repeated vertex indices")
		p = frame[ids]
		if np.linalg.norm(np.cross(p[1]-p[0], p[2]-p[0])) == 0:
			raise ValueError(f"derived triangle {ti} has zero area")
	apply_normal_transform = transform is not None
	linear = mat[:3, :3]
	if apply_normal_transform:
		for name in ("m_vnormals", "m_fnormals"):
			value = np.asarray(getattr(mesh, name))
			if value.size and (value.dtype.kind not in "fiu" or not np.all(np.isfinite(value))):
				raise ValueError(f"populated {name} must contain finite numeric values")
	normal_matrix = np.linalg.inv(linear).T
	winding_sign = float(np.linalg.slogdet(linear)[0])
	d = (frame - o) @ n
	# The tolerance classifies near-plane vertices as on-plane but does not
	# project their coordinates. Snapping signed distances makes adjacent
	# triangles share a consistent boundary at those source vertices.
	classified_d = np.where(np.abs(d) <= tol, 0.0, d)
	tri_to_poly = (np.asarray(mesh.getTriangleToPolygon(), dtype=np.int64)
		if mesh.hasPolygonTopology() else np.arange(len(triangles), dtype=np.int64))
	results = {}
	for side in ("negative", "positive"):
		if keep not in ("both", side):
			results[side] = (Mesh.createFromPolygons(np.empty((0, 3), dtype=np.float32), []), (), (), ())
			continue
		out_points, key_ids, faces, provenance, source_triangles, ambiguous, degenerate = [], {}, [], [], [], [], []
		def add(key, point):
			if key not in key_ids:
				key_ids[key] = len(out_points)
				out_points.append(np.asarray(point, dtype=np.float64))
			return key_ids[key]
		for ti, ids_array in enumerate(triangles):
			ids = list(map(int, ids_array))
			s = classified_d[ids]
			if np.all(s == 0):
				faces.append([add(("v", i), frame[i]) for i in ids])
				provenance.append(int(tri_to_poly[ti]))
				source_triangles.append(ti)
				continue
			inside = s <= 0 if side == "negative" else s >= 0
			if np.any(np.abs(np.abs(d[ids]) - tol) <= 8*np.finfo(float).eps*max(extent, 1.0)) and tol:
				ambiguous.append(ti)
			poly = [(('v', ids[j]), frame[ids[j]], float(s[j]), ids[j]) for j in range(3)]
			clipped = []
			for a in range(3):
				cur, nxt = poly[a], poly[(a+1) % 3]
				ic, inn = inside[a], inside[(a+1) % 3]
				if ic:
					clipped.append(cur)
				if ic != inn:
					ia, ib = cur[3], nxt[3]
					if cur[2] == 0:
						clipped.append(cur)
					elif nxt[2] == 0:
						clipped.append(nxt)
					else:
						lo, hi = sorted((ia, ib))
						t = classified_d[lo] / (classified_d[lo] - classified_d[hi])
						key = ("e", lo, hi)
						clipped.append((key, frame[lo] + t*(frame[hi]-frame[lo]), 0.0, -1))
			# Remove consecutive duplicate topological keys, then fan triangulate.
			clean = []
			for item in clipped:
				if not clean or item[0] != clean[-1][0]: clean.append(item)
			if len(clean) > 1 and clean[0][0] == clean[-1][0]: clean.pop()
			if len(clean) < 3:
				if np.any(inside): degenerate.append(ti)
				continue
			for j in range(1, len(clean)-1):
				frag = [clean[0], clean[j], clean[j+1]]
				coords = np.asarray([x[1] for x in frag])
				if np.linalg.norm(np.cross(coords[1]-coords[0], coords[2]-coords[0])) == 0:
					degenerate.append(ti)
					continue
				faces.append([add(x[0], x[1]) for x in frag])
				provenance.append(int(tri_to_poly[ti]))
				source_triangles.append(ti)
		out = _build_output(mesh, out_points, faces, source_triangles,
			key_ids, classified_d, normal_matrix, winding_sign,
			apply_normal_transform)
		results[side] = out, tuple(provenance), tuple(ambiguous), tuple(sorted(set(degenerate)))
	return MeshPlaneClipResult(results["negative"][0], results["positive"][0],
		results["negative"][1], results["positive"][1], results["negative"][2],
		results["positive"][2], results["negative"][3], results["positive"][3],
		o.copy(), n.copy(), tol)


def _build_output(source, points, faces, source_triangles, key_ids,
		distances, normal_matrix, winding_sign, apply_normal_transform):
	"""Copy ordinary mesh state while rebuilding indexed geometry and attributes."""
	vertex_count = len(points)
	coords = np.asarray(points, dtype=np.float32).reshape((-1, 3))
	faces = np.asarray(faces, dtype=np.uint32).reshape((-1, 3))
	if len(faces):
		stored = coords[faces]
		areas = np.linalg.norm(np.cross(stored[:, 1]-stored[:, 0], stored[:, 2]-stored[:, 0]), axis=1)
		if np.any(areas == 0):
			raise ValueError("clipped triangle collapses to zero area in Mesh float32 storage")
	out = source.deep_copy()
	if out.hasPolygonTopology(): out.discardPolygonTopology()
	out.m_vertices = coords
	out.m_faces = faces
	keys = [None] * vertex_count
	for key, index in key_ids.items(): keys[index] = key
	for name, width in (("m_vcolors", 4), ("m_vnormals", 3)):
		value = np.asarray(getattr(source, name))
		if not value.size:
			setattr(out, name, np.empty((0, width), dtype=value.dtype))
			continue
		rows = []
		for key in keys:
			if key[0] == "v":
				rows.append(np.asarray(value[key[1]], dtype=np.float64))
			else:
				lo, hi = key[1:]
				# The parameter is computed in the source affine frame. It is
				# invariant under every nonsingular affine transform.
				# Generated edge intersections use only endpoints outside the
				# tolerance band, whose classified distances equal raw distances.
				t = float(distances[lo] / (distances[lo] - distances[hi]))
				rows.append((1-t)*np.asarray(value[lo], dtype=np.float64) + t*np.asarray(value[hi], dtype=np.float64))
		rows = np.asarray(rows, dtype=np.float64).reshape((-1, width))
		transform_attribute = name == "m_vnormals" and apply_normal_transform
		if transform_attribute:
			rows = _transform_normals(rows, normal_matrix, winding_sign, name)
		output_dtype = value.dtype if value.dtype.kind == "f" or not transform_attribute else np.float32
		setattr(out, name, np.asarray(rows, dtype=output_dtype).reshape((-1, width)))
	for name in ("m_fcolors", "m_fnormals"):
		value = np.asarray(getattr(source, name))
		if value.size:
			tri_attr = value
			rows = []
			for tri_id in source_triangles:
				rows.append(tri_attr[tri_id])
			rows = np.asarray(rows, dtype=np.float64).reshape((-1, value.shape[1]))
			transform_attribute = name == "m_fnormals" and apply_normal_transform
			if transform_attribute:
				rows = _transform_normals(rows, normal_matrix, winding_sign, name)
			output_dtype = value.dtype if value.dtype.kind == "f" or not transform_attribute else np.float32
			setattr(out, name, np.asarray(rows, dtype=output_dtype).reshape((-1, value.shape[1])))
	out.m_tcoords = np.empty((0, 2), dtype=np.float32)
	out.m_tindices = np.empty((0, 3), dtype=np.uint32)
	out._invalidate_render_cache(); out.invalidate_bb()
	return out


def _transform_normals(normals, normal_matrix, winding_sign, name):
	"""Apply inverse-transpose, align to retained winding, and normalize rows."""
	transformed = np.asarray(normals, dtype=np.float64) @ normal_matrix.T
	transformed *= winding_sign
	lengths = np.linalg.norm(transformed, axis=1)
	if not np.all(np.isfinite(transformed)) or not np.all(np.isfinite(lengths)):
		raise ValueError(f"transformed {name} contains non-finite values")
	nonzero = lengths > 0
	transformed[nonzero] /= lengths[nonzero, None]
	return transformed
