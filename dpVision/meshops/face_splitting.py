"""Local constrained subdivision of derived mesh triangles."""

from dataclasses import dataclass
from math import fsum
from numbers import Real
from time import perf_counter

import numpy as np
from scipy.spatial import Delaunay, QhullError

from dpVision.mesh import Mesh
from .operations import (
	_copy_mesh_shell, _triangle_polygon_ids, _validate_input_geometry,
	_validate_attributes,
)
from .topology import analyze_topology


@dataclass(frozen=True)
class FaceConstraint:
	"""A segment with optional segment and endpoint identities.

	Endpoints are finite mesh-local XYZ coordinates. ``triangle_id`` indexes
	``Mesh.getTriangles()``; endpoint association uses the documented distance
	tolerance and does not apply scene transforms. ``identity`` identifies the
	constraint record. ``start_identity`` and ``end_identity`` identify graph
	vertices shared by constraints within one ``split_mesh_faces`` call. Endpoint
	identities support integers, strings, bytes, and recursively composed tuples
	of those types. ``None`` preserves coordinate-only conservative association.
	Equal endpoint identities must have tolerance-consistent coordinates and
	resolve to the same source vertex, source edge, or source derived triangle.
	"""

	triangle_id: int
	start: tuple
	end: tuple
	identity: object = None
	start_identity: object = None
	end_identity: object = None


@dataclass(frozen=True)
class FaceSplitReport:
	"""Counts, validation notes and elapsed time for local face splitting."""

	input_constraint_count: int
	unique_constraint_count: int
	affected_source_polygons: tuple
	inserted_vertex_count: int
	output_triangle_count: int
	constraint_edge_chains: tuple
	vertex_provenance: tuple
	output_polygon_provenance: tuple
	output_triangle_provenance: tuple
	area_change: float
	tolerance: float
	diagnostics: tuple
	seconds: float
	phase_seconds: tuple = ()


@dataclass(frozen=True)
class FaceSplitResult:
	"""Detached subdivided mesh, mappings and operation report."""

	mesh: Mesh
	polygon_old_to_new: tuple
	polygon_new_to_old: tuple
	report: FaceSplitReport


def _point(value, name):
	arr = np.array(value, dtype=np.float64, copy=True)
	if arr.shape != (3,) or not np.all(np.isfinite(arr)):
		raise ValueError(f"{name} must be a finite mesh-local XYZ point")
	return arr


def _validate_endpoint_identity(value):
	"""Validate stable scalar/tuple endpoint tokens without accepting bools."""
	if value is None:
		return
	if isinstance(value, bool):
		raise TypeError("endpoint identities cannot be booleans")
	if isinstance(value, (int, str, bytes)):
		return
	if isinstance(value, tuple):
		for item in value:
			_validate_endpoint_identity(item)
		return
	raise TypeError("endpoint identities must be integers, strings, bytes, or tuples of those types")


def _canonical_identity_points(points, tolerance):
	"""Build order-independent float64 representatives for explicit identities."""
	canonical = {}
	for identity, coordinates in points.items():
		ordered = sorted(tuple(float(value) for value in point) for point in coordinates)
		array = np.asarray(ordered, dtype=np.float64)
		if np.linalg.norm(np.ptp(array, axis=0)) > tolerance:
			raise ValueError(f"endpoint identity {identity!r} has inconsistent coordinates")
		canonical[identity] = np.asarray(
			[fsum(float(point[axis]) for point in ordered) / len(ordered) for axis in range(3)],
			dtype=np.float64)
	return canonical


def _local_uv_from_provenance(source_vertices, source_faces, triangle_id,
		vertex_ids, vertex_provenance, output_vertices, origin, basis):
	"""Construct local coordinates from source provenance and verify XYZ agreement."""
	local_xyz=source_vertices[source_faces[triangle_id]]
	local_uv=(local_xyz-origin)@basis
	local_scale=max(float(np.ptp(local_uv,axis=0).max()),np.finfo(float).tiny)
	projected=[]
	for vertex_id in vertex_ids:
		provenance=vertex_provenance[vertex_id]
		if provenance[0]=="source_vertex":
			source_xyz=source_vertices[provenance[1]]
			uv=(source_xyz-origin)@basis
		elif provenance[0]=="source_edge":
			a,b=provenance[1];parameter=float(provenance[2])
			source_xyz=source_vertices[a]+parameter*(source_vertices[b]-source_vertices[a])
			uv=local_uv[np.flatnonzero(source_faces[triangle_id]==a)[0]]+parameter*(
				local_uv[np.flatnonzero(source_faces[triangle_id]==b)[0]]-
				local_uv[np.flatnonzero(source_faces[triangle_id]==a)[0]])
		elif provenance[0]=="source_triangle":
			source_triangle=int(provenance[1]);weights=np.asarray(provenance[2],dtype=np.float64)
			triangle_xyz=source_vertices[source_faces[source_triangle]]
			source_xyz=weights@triangle_xyz
			triangle_uv=(triangle_xyz-origin)@basis
			uv=weights@triangle_uv
		else:
			raise ValueError(f"unsupported local vertex provenance {provenance[0]!r}")
		actual_xyz=np.asarray(output_vertices[vertex_id],dtype=np.float64)
		xyz_scale=max(local_scale,float(np.max(np.abs(source_xyz))),
			float(np.max(np.abs(actual_xyz))),np.finfo(float).tiny)
		xyz_bound=32*np.finfo(float).eps*xyz_scale
		if np.linalg.norm(actual_xyz-source_xyz)>xyz_bound:
			raise ValueError(f"local vertex {vertex_id} disagrees with its source provenance in XYZ")
		actual_uv=(actual_xyz-origin)@basis
		projection_scale=max(local_scale,float(np.max(np.abs(actual_xyz))),
			float(np.max(np.abs(origin))),np.finfo(float).tiny)
		projection_bound=32*np.finfo(float).eps*projection_scale*max(
			float(np.sum(np.abs(basis),axis=0).max()),1.0)
		if np.linalg.norm(actual_uv-uv)>projection_bound:
			raise ValueError(f"local vertex {vertex_id} provenance projection disagrees with its XYZ coordinate")
		projected.append(np.asarray(uv,dtype=np.float64))
	return np.asarray(projected,dtype=np.float64)


def _validate_new_internal_edges(output_edge_faces):
	"""Require generated interior edges to pair within one source triangle."""
	for edge, incident_faces in output_edge_faces.items():
		if (len(incident_faces)!=2 or incident_faces[0][0]!=incident_faces[1][0]
				or incident_faces[0][1]==incident_faces[1][1]):
			raise ValueError(f"new internal output edge {edge} must have two oppositely directed triangles from one source triangle")


def _validate_component_membership(source_components, output_components, output_polygon_provenance):
	"""Prove each output component maps to exactly one complete source component."""
	source_component_by_polygon={}
	for component_id, component in enumerate(source_components):
		for polygon_id in component:
			source_component_by_polygon[polygon_id]=component_id
	component_outputs={component_id:[] for component_id in range(len(source_components))}
	for output_component in output_components:
		source_polygons={int(output_polygon_provenance[output_polygon])
			for output_polygon in output_component}
		source_components_for_output={source_component_by_polygon[polygon_id]
			for polygon_id in source_polygons}
		if len(source_components_for_output)!=1:
			raise ValueError("output component joins distinct source components")
		component_id=next(iter(source_components_for_output))
		if source_polygons!=set(source_components[component_id]):
			raise ValueError("output component does not preserve its source component membership")
		component_outputs[component_id].append(output_component)
	if any(len(rows)!=1 for rows in component_outputs.values()):
		raise ValueError("subdivision split or omitted a source component")


def _cross2(a, b, c):
	u=b-a;v=c-a
	return float(u[0]*v[1]-u[1]*v[0])


def _edge_incidence(triangles):
	incidence={}
	for face in triangles:
		for a,b in ((face[0],face[1]),(face[1],face[2]),(face[2],face[0])):
			key=tuple(sorted((int(a),int(b))))
			incidence[key]=incidence.get(key,0)+1
	return incidence


def _remove_roundoff_boundary_slivers(points, triangles, boundary_points,
		required_edges, expected_boundary):
	"""Remove only roundoff-degenerate triangles proven to lie on one source edge.

	A proposal is accepted only when it repairs the complete local boundary and
	retains every required edge and point. The area threshold bounds float64
	projection noise relative to the local coordinate scale; source-edge
	provenance prevents it from acting as a general small-triangle filter.
	"""
	initial_incidence=_edge_incidence(triangles)
	initial_boundary={edge for edge,count in initial_incidence.items() if count==1}
	if (not any(count>2 for count in initial_incidence.values()) and
			initial_boundary==set(expected_boundary)):
		return triangles, (), None
	scale=max(float(np.ptp(points,axis=0).max()),np.finfo(float).tiny)
	area_bound=64*np.finfo(float).eps*scale*scale
	candidates=[]
	for triangle_index,face in enumerate(triangles):
		vertices=set(map(int,face))
		edge=next((source_edge for source_edge,members in boundary_points.items()
			if vertices.issubset(members)),None)
		if edge is None:
			continue
		if abs(_cross2(*points[list(face)]))<=area_bound:
			candidates.append((triangle_index,tuple(map(int,face)),edge))
	if not candidates:
		return triangles, (), None
	candidate_indices={row[0] for row in candidates}
	proposal=[face for index,face in enumerate(triangles) if index not in candidate_indices]
	incidence=_edge_incidence(proposal)
	boundary={edge for edge,count in incidence.items() if count==1}
	used={int(vertex) for face in proposal for vertex in face}
	required={tuple(sorted(map(int,edge))) for edge in required_edges}
	if any(count>2 for count in incidence.values()):
		return triangles, tuple(candidates), "candidate removal leaves an overconnected edge"
	if boundary!=set(expected_boundary):
		return triangles, tuple(candidates), "candidate removal does not restore the expected boundary"
	if not required.issubset(incidence):
		return triangles, tuple(candidates), "candidate removal loses a required edge"
	if used!=set(range(len(points))):
		return triangles, tuple(candidates), "candidate removal omits a required point"
	return proposal, tuple(candidates), None


def _local_triangulation_topology_error(triangle_id, point_count, triangles,
		expected_boundary, correction_candidates=(), correction_reason=None):
	incidence=_edge_incidence(triangles)
	actual_boundary={edge for edge,count in incidence.items() if count==1}
	missing=sorted(set(expected_boundary)-actual_boundary)
	unexpected=sorted(actual_boundary-set(expected_boundary))
	overconnected=sorted((edge,count) for edge,count in incidence.items() if count>2)
	detail=(f"local triangulation for source derived triangle {triangle_id} has "
		f"inconsistent edge incidence or source boundary subdivision "
		f"(local point count {point_count}; expected boundary edges "
		f"{len(expected_boundary)}; actual {len(actual_boundary)}; "
		f"missing {missing}; unexpected {unexpected}; "
		f"overconnected {overconnected})")
	if correction_candidates and correction_reason:
		detail+=f"; roundoff boundary candidate removal rejected: {correction_reason}"
	return detail


def _strictly_inside(point, triangle, area_tol):
	values=[_cross2(triangle[i],triangle[(i+1)%3],point) for i in range(3)]
	return min(values)>area_tol or max(values)<-area_tol


def _proper_edges_cross(a, b, c, d, area_tol):
	o1,o2=_cross2(a,b,c),_cross2(a,b,d)
	o3,o4=_cross2(c,d,a),_cross2(c,d,b)
	return ((o1>area_tol and o2 < -area_tol) or (o1 < -area_tol and o2>area_tol)) and ((o3>area_tol and o4 < -area_tol) or (o3 < -area_tol and o4>area_tol))


def _float32_rounding_bound(point):
	"""Conservative Euclidean one-ULP bound for float32 coordinate storage."""
	stored=np.asarray(point,dtype=np.float32)
	return float(np.linalg.norm(np.abs(np.spacing(stored).astype(np.float64)) +
		8*np.finfo(np.float64).eps*max(float(np.linalg.norm(point)),np.finfo(float).tiny)))


def _predicate_rounding_bound(triangle, point):
	"""Bound length error from float64 plane and barycentric predicates.

	The bound scales with the local triangle and its edge-matrix conditioning;
	it covers arithmetic residuals only and is separate from float32 storage
	error and caller subdivision tolerance.
	"""
	tri=np.asarray(triangle,dtype=np.float64)
	edges=np.column_stack((tri[1]-tri[0],tri[2]-tri[0]))
	scale=max(float(np.max(np.linalg.norm(edges,axis=0))),
		float(np.linalg.norm(np.asarray(point,dtype=np.float64)-tri[0])),
		np.finfo(float).tiny)
	condition=float(np.linalg.cond(edges))
	return 64*np.finfo(float).eps*scale*max(1.0,condition)


def _recover_constraints(points, triangles, constraints):
	"""Recover noncrossing PSLG edges by bounded local triangle flips."""
	faces = [tuple(map(int, row)) for row in triangles]
	scale = max(float(np.ptp(points, axis=0).max()), np.finfo(float).tiny)
	orient_tol = 64 * np.finfo(float).eps * scale * scale
	protected = set()
	for target in constraints:
		a, b = target
		for _ in range(max(32, len(faces) * 8)):
			edges = {}
			for fi, face in enumerate(faces):
				for i in range(3):
					x, y = face[i], face[(i + 1) % 3]
					edges.setdefault(tuple(sorted((x, y))), []).append((fi, face[(i + 2) % 3]))
			if tuple(sorted(target)) in edges:
				break
			crossing = []
			for edge, inc in edges.items():
				if len(inc) != 2 or set(edge) & set(target):
					continue
				u, v = edge
				p, q = points[a], points[b]
				r, s = points[u], points[v]
				if (_cross2(p, q, r) * _cross2(p, q, s) < 0 and
						_cross2(r, s, p) * _cross2(r, s, q) < 0 and
						min(abs(_cross2(p, q, r)), abs(_cross2(p, q, s)),
							abs(_cross2(r, s, p)), abs(_cross2(r, s, q))) > orient_tol):
					crossing.append((edge, inc))
			if not crossing:
				raise ValueError("constraint edge could not be recovered without crossing another edge")
			flipped = False
			for (u, v), inc in sorted(crossing):
				if tuple(sorted((u, v))) in protected:
					continue
				f0, x = inc[0]; f1, y = inc[1]
				if (x == y or abs(_cross2(points[x], points[y], points[u])) <= orient_tol or
						abs(_cross2(points[x], points[y], points[v])) <= orient_tol):
					continue
				if _cross2(points[x], points[y], points[u]) * _cross2(points[x], points[y], points[v]) >= 0:
					continue
				new_edge = tuple(sorted((x, y)))
				if new_edge in edges:
					continue
				faces[f0] = (x, y, u)
				faces[f1] = (y, x, v)
				flipped = True
				break
			if not flipped:
				raise ValueError("constraint edge recovery reached a numerically ambiguous cavity")
		else:
			raise ValueError("constraint edge recovery exceeded its bounded iteration limit")
		protected.add(tuple(sorted(target)))
		if not any(tuple(sorted((face[i], face[(i + 1) % 3]))) == tuple(sorted(target))
				for face in faces for i in range(3)):
			raise ValueError("constraint recovery did not preserve a previously recovered edge")
	return faces


def split_mesh_faces(mesh, constraints, *, tolerance=None):
	"""Subdivide source faces along explicit noncrossing local segments.

	The default endpoint/planarity tolerance is ``1e-9 * mesh extent`` (with a
	float64 tiny-value floor).
	The operation preserves source coordinates and uses float64 local predicates;
	output Mesh coordinates retain the host float32 storage contract. Interior
	triangulation uses SciPy Delaunay with deterministic segment edge recovery.
	"""
	if not isinstance(mesh, Mesh) or type(mesh) is not Mesh:
		raise TypeError("mesh must be a base dpVision Mesh")
	vertices, polygons = _validate_input_geometry(mesh)
	vertices = np.asarray(vertices, dtype=np.float64)
	_validate_attributes(mesh)
	if np.asarray(mesh.m_tcoords).size or np.asarray(mesh.m_tindices).size:
		raise ValueError("textured meshes are unsupported by local face splitting")
	if getattr(mesh,"texture",None) is not None or any(
		getattr(material,"dTexImage",None) is not None or
		getattr(material,"dTexture",None) is not None
		for material in mesh.materials.values()):
		raise ValueError("textured material resources are unsupported by local face splitting")
	faces = np.asarray(mesh.getTriangles(), dtype=np.int64)
	if not np.all(np.isfinite(vertices)):
		raise ValueError("mesh vertices must be finite")
	extent = float(np.linalg.norm(np.ptp(vertices, axis=0))) if len(vertices) else 0.0
	if tolerance is None:
		tol = max(extent, np.finfo(np.float64).tiny) * 1e-9
	else:
		if isinstance(tolerance, bool) or not isinstance(tolerance, Real):
			raise TypeError("tolerance must be a finite positive real number")
		tol = float(tolerance)
		if not np.isfinite(tol) or tol <= 0:
			raise ValueError("tolerance must be finite and positive")
	started = perf_counter()
	phase_started=perf_counter()
	source_topology=analyze_topology(mesh)
	triangle_to_polygon = _triangle_polygon_ids(mesh, len(faces))
	phase_seconds={"source_topology_index":perf_counter()-phase_started}
	phase_started=perf_counter()
	parsed = []
	caller_endpoint_positions=[]
	parsed_endpoint_identities=[]
	identity_coordinates={}
	endpoint_adjustments=[]
	for item in constraints:
		if not isinstance(item, FaceConstraint):
			item = FaceConstraint(*item)
		if isinstance(item.triangle_id, bool) or not isinstance(item.triangle_id, (int, np.integer)) or not 0 <= item.triangle_id < len(faces):
			raise ValueError("constraint triangle_id is outside the derived triangle array")
		p, q = _point(item.start, "constraint start"), _point(item.end, "constraint end")
		start_identity, end_identity = item.start_identity, item.end_identity
		_validate_endpoint_identity(start_identity)
		_validate_endpoint_identity(end_identity)
		if np.linalg.norm(p-q) <= tol:
			raise ValueError("zero-length constraint is unsupported")
		parsed.append((int(item.triangle_id), p, q, item.identity))
		caller_endpoint_positions.append((p.copy(),q.copy()))
		parsed_endpoint_identities.append((start_identity,end_identity))
		for identity, point in ((start_identity,p),(end_identity,q)):
			if identity is not None:
				identity_coordinates.setdefault(identity,[]).append(point.copy())
	if not parsed:
		raise ValueError("at least one face constraint is required")
	identity_points=_canonical_identity_points(identity_coordinates,tol)
	identity_features={}
	# Topological source edge parameters globally share inserted vertices.
	edge_parameters = {}
	edge_parameter_sources={}
	local = {}
	# Existing high-incidence edges are preserved and validated by provenance
	# after assembly; they are not a reason to reject a constrained triangle.
	for constraint_index,(ti, p, q, ident) in enumerate(parsed):
		tri = faces[ti]; xyz = vertices[tri]
		e1, e2 = xyz[1]-xyz[0], xyz[2]-xyz[0]
		n = np.cross(e1, e2); nlen = np.linalg.norm(n)
		if nlen <= np.finfo(float).eps * np.linalg.norm(e1)*np.linalg.norm(e2) * 16:
			raise ValueError(f"affected derived triangle {ti} is degenerate")
		minimum_altitude=nlen/max(np.linalg.norm(e1),np.linalg.norm(e2),np.linalg.norm(xyz[2]-xyz[1]))
		if tol>=minimum_altitude*0.25:
			raise ValueError(f"affected derived triangle {ti} is numerically unresolved at the selected tolerance")
		n /= nlen
		for endpoint_index,pt in enumerate((p, q)):
			caller_point=pt.copy()
			endpoint_identity=parsed_endpoint_identities[constraint_index][endpoint_index]
			if endpoint_identity is not None:
				pt[:] = identity_points[endpoint_identity]
			original=pt.copy()
			plane_distance=float(np.dot(pt-xyz[0], n))
			if abs(plane_distance) > tol:
				raise ValueError("constraint endpoint lies outside its source triangle plane")
			pt -= plane_distance*n
			bary = np.linalg.lstsq(np.column_stack((e1, e2)), pt-xyz[0], rcond=None)[0]
			weights = np.array([1-bary.sum(), bary[0], bary[1]])
			opposite_lengths=np.asarray([np.linalg.norm(xyz[(i+1)%3]-xyz[(i+2)%3]) for i in range(3)])
			signed_distances=weights*nlen/opposite_lengths
			if np.min(signed_distances) < -tol:
				raise ValueError("constraint endpoint lies outside its source triangle")
			if np.min(np.abs(signed_distances)) <= tol:
				weights[np.abs(signed_distances) <= tol] = 0
				if not np.isfinite(weights.sum()) or weights.sum() <= 0:
					raise ValueError("endpoint has an unresolved barycentric association")
				weights /= weights.sum(); pt[:] = weights @ xyz
			# edge opposite zero barycentric component
			zeros = np.flatnonzero(weights == 0)
			if len(zeros) == 1:
				ids = [int(tri[k]) for k in range(3) if k != zeros[0]]
				a, b = sorted(ids)
				# When the caller's point itself lies on the edge within the
				# association tolerance, use it for a stable shared parameter.
				# Otherwise retain the existing plane-projected point.
				edge_vector=vertices[b]-vertices[a]
				edge_length2=float(np.dot(edge_vector,edge_vector))
				caller_t=float(np.dot(original-vertices[a],edge_vector)/edge_length2)
				caller_projection=vertices[a]+caller_t*edge_vector
				base=original if np.linalg.norm(original-caller_projection)<=tol else pt
				t = float(np.dot(base-vertices[a], edge_vector)/edge_length2)
				if tol / max(np.linalg.norm(vertices[b]-vertices[a]), 1e-300) < t < 1-tol/max(np.linalg.norm(vertices[b]-vertices[a]), 1e-300):
					if base is original:
						pt[:] = vertices[a] + t*edge_vector
					edge=(a,b);edge_parameters.setdefault(edge, set()).add(t)
					sources=edge_parameter_sources.setdefault(edge,{}).setdefault(t,[])
					for _,_,previous_identity in sources:
						if (endpoint_identity is not None and previous_identity is not None
								and endpoint_identity!=previous_identity):
							raise ValueError("distinct endpoint identities resolve to one source-edge insertion")
					sources.append((constraint_index,endpoint_index,endpoint_identity))
			elif np.count_nonzero(weights) == 1:
				pt[:] = xyz[np.argmax(weights)]
			if endpoint_identity is not None:
				if len(zeros)==1:
					feature=("edge",tuple(sorted(ids)))
				elif np.count_nonzero(weights)==1:
					feature=("vertex",int(tri[int(np.argmax(weights))]))
				else:
					feature=("triangle",ti)
				previous=identity_features.setdefault(endpoint_identity,feature)
				if previous!=feature:
					raise ValueError(f"endpoint identity {endpoint_identity!r} has incompatible source-feature associations")
			adjustment=float(np.linalg.norm(pt-caller_point))
			if adjustment>0:
				if adjustment>tol:raise ValueError("endpoint association adjustment exceeded distance tolerance")
				endpoint_adjustments.append((constraint_index,endpoint_index,adjustment))
		local.setdefault(ti, []).append((p.copy(), q.copy(), ident, constraint_index,
			parsed_endpoint_identities[constraint_index]))
	for ti,items in local.items():
		endpoints=[(point,identity) for p,q,_,_,identities in items
			for point,identity in zip((p,q),identities)]
		for i,(point,identity) in enumerate(endpoints):
			for other,other_identity in endpoints[i+1:]:
				distance=float(np.linalg.norm(point-other))
				if (distance==0 and identity is not None and other_identity is not None
						and identity!=other_identity):
					raise ValueError("distinct endpoint identities refer to the same source-triangle coordinate")
				if 0<distance<=tol:
					if identity is None or identity!=other_identity:
						raise ValueError("numerically ambiguous constraint endpoint associations")
		for i,(p,q,_,_,_) in enumerate(items):
			u=q-p;length=float(np.linalg.norm(u));unit=u/length
			for r,s,_,_,_ in items[i+1:]:
				if (np.array_equal(p,r) and np.array_equal(q,s)) or (np.array_equal(p,s) and np.array_equal(q,r)):
					continue
				v=s-r
				if np.linalg.norm(np.cross(u,v))<=tol*max(length,float(np.linalg.norm(v)),tol) and np.linalg.norm(np.cross(u,r-p))<=tol*length:
					lo=max(0.,min(float(np.dot(r-p,unit)),float(np.dot(s-p,unit))))
					hi=min(length,max(float(np.dot(r-p,unit)),float(np.dot(s-p,unit))))
					if hi-lo>tol:
						raise ValueError("partially overlapping collinear constraints require reconciliation")
	phase_seconds["constraint_association"] = perf_counter()-phase_started
	phase_started=perf_counter()
	# Append edge points once in edge-id/parameter order; per-face points are
	# reconstructed from barycentric endpoint coordinates in a stable canonical order.
	out_vertices = [np.array(v, dtype=np.float64) for v in vertices]
	provenance = [("source_vertex", i) for i in range(len(vertices))]
	edge_ids = {}
	for edge in sorted(edge_parameters):
		edge_ids[edge] = []
		ordered=sorted(edge_parameters[edge]); edge_length=float(np.linalg.norm(vertices[edge[1]]-vertices[edge[0]]))
		merged=[];groups=[]
		for value in ordered:
			if merged and (value-groups[-1][0])*edge_length<=32*np.finfo(float).eps*edge_length:
				current_identities={identity for _,_,identity in edge_parameter_sources[edge].get(value,()) if identity is not None}
				previous_identities={identity for grouped_value in groups[-1]
					for _,_,identity in edge_parameter_sources[edge].get(grouped_value,()) if identity is not None}
				if current_identities and previous_identities and current_identities!=previous_identities:
					raise ValueError("distinct endpoint identities resolve to numerically coincident source-edge insertions")
				groups[-1].append(value);merged[-1]=float(np.mean(groups[-1]))
			elif merged and (value-merged[-1])*edge_length<=tol:
				raise ValueError(f"numerically ambiguous insertion points on source edge {edge}")
			else:merged.append(value);groups.append([value])
		for representative,group in zip(merged,groups):
			for value in group:
				movement=abs(value-representative)*edge_length
				for ci,ei,_ in edge_parameter_sources[edge].get(value,()):
					if movement:endpoint_adjustments.append((ci,ei,movement))
		ordered=merged
		for t in ordered:
			vid = len(out_vertices); out_vertices.append(vertices[edge[0]] + t*(vertices[edge[1]]-vertices[edge[0]]))
			edge_ids[edge].append((t,vid)); provenance.append(("source_edge", edge, t))
	point_ids = {}
	def add_local_point(ti, pt):
		tri=faces[ti]; xyz=vertices[tri]; e1=xyz[1]-xyz[0]; e2=xyz[2]-xyz[0]
		w2=np.linalg.lstsq(np.column_stack((e1,e2)),pt-xyz[0],rcond=None)[0]; w=np.array([1-w2.sum(),w2[0],w2[1]])
		norm=np.linalg.norm(np.cross(e1,e2));opposite_lengths=np.asarray([np.linalg.norm(xyz[(i+1)%3]-xyz[(i+2)%3]) for i in range(3)])
		signed_distances=w*norm/opposite_lengths
		if np.min(signed_distances) <= tol:
			z=int(np.argmin(np.abs(signed_distances)))
			if signed_distances[z] <= tol:
				ids=[int(tri[k]) for k in range(3) if k!=z]; a,b=sorted(ids); t=float(np.dot(pt-vertices[a],vertices[b]-vertices[a])/np.dot(vertices[b]-vertices[a],vertices[b]-vertices[a]))
				if t <= tol/max(np.linalg.norm(vertices[b]-vertices[a]),1e-300): return a
				if t >= 1-tol/max(np.linalg.norm(vertices[b]-vertices[a]),1e-300): return b
				return min(edge_ids[(a,b)],key=lambda item:abs(item[0]-t))[1]
		key=(ti,tuple(float(value) for value in pt))
		if key not in point_ids:
			point_ids[key]=len(out_vertices); out_vertices.append(w@xyz); provenance.append(("source_triangle",ti,tuple(map(float,w))))
		return point_ids[key]
	# Propagated edge points are inserted in all incident derived triangles.
	tri_inputs={}
	for ti, tri in enumerate(faces):
		ids=[int(x) for x in tri]
		for j in range(3):
			a,b=sorted((ids[j],ids[(j+1)%3]))
			for _,vid in edge_ids.get((a,b),()): ids.append(vid)
		tri_inputs[ti]=ids
	phase_seconds["edge_vertex_allocation_and_propagation"] = perf_counter()-phase_started
	phase_started=perf_counter()
	for ti, items in local.items():
		for p,q,_,_,_ in items:
			tri_inputs[ti].extend((add_local_point(ti,p),add_local_point(ti,q)))
	# Avoid duplicate point IDs while preserving deterministic insertion order.
	triangles_out=[]; tri_prov=[]; constraint_chains=[]; affected_triangles=set()
	for ti, ids in tri_inputs.items():
		ids=list(dict.fromkeys(ids)); explicit=local.get(ti,[])
		if not explicit and len(ids)==3:
			triangles_out.append(tuple(ids)); tri_prov.append(ti); continue
		if explicit and len(ids)==3 and all(any(
			{int(faces[ti,i]),int(faces[ti,(i+1)%3])}=={add_local_point(ti,p),add_local_point(ti,q)}
			for i in range(3)) for p,q,_,_,_ in explicit):
			for p,q,ident,constraint_index,_ in explicit:
				constraint_chains.append((ti,ident,(add_local_point(ti,p),add_local_point(ti,q)),constraint_index))
			triangles_out.append(tuple(ids));tri_prov.append(ti);continue
		a,b,c=map(int,faces[ti]); xyz=vertices[[a,b,c]]; normal=np.cross(xyz[1]-xyz[0],xyz[2]-xyz[0]); normal/=np.linalg.norm(normal)
		axis=xyz[1]-xyz[0]; axis/=np.linalg.norm(axis); ay=np.cross(normal,axis); origin=xyz[0]
		basis=np.column_stack((axis,ay))
		uv=_local_uv_from_provenance(vertices,faces,ti,ids,provenance,
			out_vertices,origin,basis)
		index={vid:i for i,vid in enumerate(ids)}; required=[]; boundary_required=set(); boundary_points={}
		# Include each subdivided source boundary as a sequence of constrained edges.
		for j in range(3):
			u,v=int(faces[ti,j]),int(faces[ti,(j+1)%3]); d=vertices[v]-vertices[u]; den=float(np.dot(d,d)); row=[(0.,u),(1.,v)]
			source_edge=tuple(sorted((u,v)))
			members={index[u],index[v]}
			for local_index,global_vertex in enumerate(ids):
				vertex_provenance=provenance[global_vertex]
				if vertex_provenance[0]=="source_edge" and vertex_provenance[1]==source_edge:
					members.add(local_index)
			boundary_points[source_edge]=members
			for a0,b0 in zip(faces[ti],np.roll(faces[ti],-1)):
				a0,b0=int(a0),int(b0)
				if {u,v}!={a0,b0}: continue
				for t0,vid in edge_ids.get(tuple(sorted((u,v))),()): row.append((t0 if u<v else 1-t0,vid))
			row.sort()
			for x,y in zip(row,row[1:]):
				edge=(index[x[1]],index[y[1]])
				required.append(edge);boundary_required.add(tuple(sorted(edge)))
		seen_segments=set()
		for p,q,ident,constraint_index,_ in explicit:
			i0=add_local_point(ti,p); i1=add_local_point(ti,q); ix=index[i0]; iy=index[i1]
			if np.linalg.norm(uv[ix]-uv[iy])<=tol: raise ValueError("constraint endpoints are numerically ambiguous")
				# Pairwise validation is done in this triangle's projected frame below.
			constraint_chains.append((ti,ident,(i0,i1),constraint_index))
		segments=[]
		for p,q,_,_,_ in explicit:
			pair=(index[add_local_point(ti,p)],index[add_local_point(ti,q)])
			if tuple(sorted(pair)) not in {tuple(sorted(x)) for x in segments}: segments.append(pair)
		for i,(u0,v0) in enumerate(segments):
			for u1,v1 in segments[i+1:]:
				a0,b0=uv[u0],uv[v0];a1,b1=uv[u1],uv[v1]
				c1=_cross2(a0,b0,a1);c2=_cross2(a0,b0,b1);c3=_cross2(a1,b1,a0);c4=_cross2(a1,b1,b0)
				area_tol=tol*max(float(np.linalg.norm(b0-a0)),float(np.linalg.norm(b1-a1)),tol)
				if abs(c1)<=area_tol and abs(c2)<=area_tol:
					direction=b0-a0; length=float(np.linalg.norm(direction)); unit=direction/length
					lo=max(0.,min(float(np.dot(a1-a0,unit)),float(np.dot(b1-a0,unit))))
					hi=min(length,max(float(np.dot(a1-a0,unit)),float(np.dot(b1-a0,unit))))
					if hi-lo>tol:
						raise ValueError("partially overlapping collinear constraints require reconciliation")
				elif (((c1>area_tol and c2 < -area_tol) or (c1 < -area_tol and c2>area_tol)) and
						((c3>area_tol and c4 < -area_tol) or (c3 < -area_tol and c4>area_tol))):
					raise ValueError("unresolved crossing constraints are unsupported")
				else:
					for point,orientation,start,end in ((a1,c1,a0,b0),(b1,c2,a0,b0),(a0,c3,a1,b1),(b0,c4,a1,b1)):
						direction=end-start;projection=float(np.dot(point-start,direction));length2=float(np.dot(direction,direction))
						if abs(orientation)<=area_tol and tol*tol<projection<length2-tol*tol:
							raise ValueError("constraint endpoint lies inside another constraint; split arrangement is unsupported")
		for u,v in segments:
			d=uv[v]-uv[u];den=float(np.dot(d,d));pieces=[]
			for candidate,point in enumerate(uv):
				t=float(np.dot(point-uv[u],d)/den)
				if -tol/np.sqrt(den)<=t<=1+tol/np.sqrt(den) and np.linalg.norm(point-(uv[u]+t*d))<=tol:
					pieces.append((min(1.,max(0.,t)),candidate))
			pieces=sorted(set(pieces))
			required.extend((left[1],right[1]) for left,right in zip(pieces,pieces[1:]) if left[1]!=right[1])
		try: delaunay=Delaunay(uv)
		except QhullError as exc: raise ValueError(f"local constrained triangulation failed: {exc}") from exc
		if len(delaunay.simplices)==0: raise ValueError("local triangulation produced no triangles")
		local_tris=_recover_constraints(uv,delaunay.simplices,required)
		local_tris,roundoff_candidates,correction_reason=_remove_roundoff_boundary_slivers(
			uv,local_tris,boundary_points,required,boundary_required)
		recovered_edges={tuple(sorted(edge)) for face in local_tris for edge in
			((face[0],face[1]),(face[1],face[2]),(face[2],face[0]))}
		missing_required=sorted({tuple(sorted(edge)) for edge in required}-recovered_edges)
		if missing_required:
			detail=_local_triangulation_topology_error(
				ti,len(ids),local_tris,boundary_required,roundoff_candidates,correction_reason)
			raise ValueError(f"{detail}; missing required edges {missing_required}")
		used={vertex for face in local_tris for vertex in face}
		if used != set(range(len(ids))):
			detail=_local_triangulation_topology_error(
				ti,len(ids),local_tris,boundary_required,roundoff_candidates,correction_reason)
			raise ValueError(f"{detail}; omitted input points {sorted(set(range(len(ids)))-used)}")
		incidence=_edge_incidence(local_tris)
		actual_boundary={edge for edge,count in incidence.items() if count==1}
		if any(count>2 for count in incidence.values()) or actual_boundary!=boundary_required:
			raise ValueError(_local_triangulation_topology_error(
				ti,len(ids),local_tris,boundary_required,roundoff_candidates,correction_reason))
		triangle_coords=[uv[list(face)] for face in local_tris]
		overlap_tol=64*np.finfo(float).eps*max(float(np.ptp(uv,axis=0).max()),tol)**2
		for i,left in enumerate(triangle_coords):
			for right in triangle_coords[i+1:]:
				if (any(_strictly_inside(point,right,overlap_tol) for point in left) or
						any(_strictly_inside(point,left,overlap_tol) for point in right) or
						any(_proper_edges_cross(left[a],left[(a+1)%3],right[b],right[(b+1)%3],overlap_tol) for a in range(3) for b in range(3))):
					raise ValueError("local triangulation contains overlapping triangle interiors")
		local_area=0.0
		for f in local_tris:
			xy=uv[list(f)]; ar=_cross2(xy[0],xy[1],xy[2])
			if abs(ar)<=max(64*np.finfo(float).eps*np.ptp(uv,axis=0).max()**2,tol*tol*1e-6): raise ValueError("local triangulation contains a degenerate triangle")
			if ar<0: f=(f[0],f[2],f[1])
			center=xy.mean(axis=0)
			containment_tol=tol*max(float(np.ptp(uv,axis=0).max()),tol)
			source_uv=uv[[index[a],index[b],index[c]]]
			if min(_cross2(source_uv[0],source_uv[1],center),_cross2(source_uv[1],source_uv[2],center),_cross2(source_uv[2],source_uv[0],center)) < -containment_tol:
				raise ValueError("local triangulation produced a triangle outside its source face")
			local_area += abs(_cross2(*xy))/2
			triangles_out.append(tuple(ids[k] for k in f)); tri_prov.append(ti)
		source_area=abs(_cross2(uv[index[int(faces[ti,0])]],uv[index[int(faces[ti,1])]],uv[index[int(faces[ti,2])]]))/2
		if abs(local_area-source_area)>max(tol*np.sqrt(source_area)*4,source_area*1e-7):
			raise ValueError("local triangulation does not conserve source triangle area")
		affected_triangles.add(ti)
	phase_seconds["local_triangulation"] = perf_counter()-phase_started
	phase_started=perf_counter()
	# Convert derived source triangles to output polygons. Affected quads become
	# triangles on the fixed derived fan; unaffected source polygons are retained.
	source_triangles_by_polygon={pid:[] for pid in range(len(polygons))}
	for source_ti, polygon_id in enumerate(triangle_to_polygon):
		source_triangles_by_polygon[int(polygon_id)].append(source_ti)
	poly_triangles={pid:[] for pid in range(len(polygons))}
	for face,ti in zip(triangles_out,tri_prov): poly_triangles[int(triangle_to_polygon[ti])].append((face,ti))
	affected_polys=set(map(int,triangle_to_polygon[list(affected_triangles)])) if affected_triangles else set()
	output_polys=[]; out_poly_prov=[]; out_tri_prov=[]; polygon_map=[() for _ in polygons]
	for pid,poly in enumerate(polygons):
		if pid not in affected_polys:
			polygon_map[pid]=(len(output_polys),); output_polys.append(tuple(map(int,poly))); out_poly_prov.append(pid)
			out_tri_prov.extend(source_triangles_by_polygon[pid])
		else:
			start_index=len(output_polys)
			for face, source_ti in poly_triangles[pid]:
				output_polys.append(face); out_poly_prov.append(pid); out_tri_prov.append(source_ti)
			polygon_map[pid]=tuple(range(start_index,len(output_polys)))
	output= _copy_mesh_shell(mesh)
	output.m_vertices=np.asarray(out_vertices,dtype=np.float32)
	if not np.all(np.isfinite(output.m_vertices)):
		raise ValueError("output storage precision produced nonfinite coordinates")
	output.setPolygons(output_polys)
	# setPolygons resets derived attributes; rebuild aligned standard attributes.
	if np.asarray(mesh.m_vcolors).size:
		vc=list(mesh.m_vcolors)
		for prov in provenance[len(vertices):]:
			if prov[0]=="source_edge":
				a,b=prov[1];t=prov[2];vc.append((1-t)*mesh.m_vcolors[a]+t*mesh.m_vcolors[b])
			else:
				ti=prov[1];w=prov[2];vc.append(np.asarray(w)@mesh.m_vcolors[faces[ti]])
		output.m_vcolors=np.asarray(vc,dtype=mesh.m_vcolors.dtype)
	if np.asarray(mesh.m_vnormals).size:
		nv=list(mesh.m_vnormals.astype(np.float64))
		for prov in provenance[len(vertices):]:
			if prov[0]=="source_edge":
				a,b=prov[1];t=prov[2];v=(1-t)*mesh.m_vnormals[a]+t*mesh.m_vnormals[b]
			else:
				ti=prov[1];v=np.asarray(prov[2])@mesh.m_vnormals[faces[ti]]
			norm=np.linalg.norm(v);nv.append(v/norm if norm else v)
		output.m_vnormals=np.asarray(nv,dtype=mesh.m_vnormals.dtype)
	# Face attributes are mapped from source derived triangles to output triangles.
	output_tri=np.asarray(output.getTriangles(),dtype=np.int64)
	# Group once by source derived triangle. Area validation and edge-chain
	# recovery both need these local faces; rescanning all outputs per source
	# triangle made stored-area validation O(A * T_out).
	triangles_by_source={}
	for face, source_ti in zip(output_tri,out_tri_prov):
		triangles_by_source.setdefault(source_ti,[]).append(face)
	stored=np.asarray(output.m_vertices,dtype=np.float64)
	max_storage_displacement=0.0;max_storage_bound=0.0
	for vid in range(len(vertices),len(out_vertices)):
		intended=np.asarray(out_vertices[vid],dtype=np.float64)
		displacement=float(np.linalg.norm(stored[vid]-intended));bound=_float32_rounding_bound(intended)
		max_storage_displacement=max(max_storage_displacement,displacement);max_storage_bound=max(max_storage_bound,bound)
		if displacement>bound:
			raise ValueError(f"output storage displacement for inserted vertex {vid} exceeds its float32 rounding bound")
		prov=provenance[vid]
		if prov[0]=="source_edge":
			a,b=prov[1];edge=vertices[b]-vertices[a];den=float(np.dot(edge,edge))
			t=float(np.dot(stored[vid]-vertices[a],edge)/den);closest=vertices[a]+np.clip(t,0,1)*edge
			if t < -bound/np.sqrt(den) or t > 1+bound/np.sqrt(den) or np.linalg.norm(stored[vid]-closest)>bound:
				raise ValueError(f"stored edge-provenance vertex {vid} left its source edge")
		else:
			ti=prov[1];tri=vertices[faces[ti]];normal=np.cross(tri[1]-tri[0],tri[2]-tri[0]);normal/=np.linalg.norm(normal)
			plane_distance=abs(float(np.dot(stored[vid]-tri[0],normal)))
			w2=np.linalg.lstsq(np.column_stack((tri[1]-tri[0],tri[2]-tri[0])),stored[vid]-tri[0],rcond=None)[0]
			weights=np.array((1-w2.sum(),w2[0],w2[1]));edge_lengths=np.asarray([np.linalg.norm(tri[(i+1)%3]-tri[(i+2)%3]) for i in range(3)])
			signed=weights*np.linalg.norm(np.cross(tri[1]-tri[0],tri[2]-tri[0]))/edge_lengths
			predicate_bound=_predicate_rounding_bound(tri,stored[vid])
			if plane_distance>bound+predicate_bound or np.min(signed)<-(bound+predicate_bound):
				raise ValueError(f"stored triangle-provenance vertex {vid} left its source triangle")
	for ti in affected_triangles:
		tri=vertices[faces[ti]];normal=np.cross(tri[1]-tri[0],tri[2]-tri[0]);normal/=np.linalg.norm(normal)
		edge_lengths=np.asarray([np.linalg.norm(tri[(i+1)%3]-tri[(i+2)%3]) for i in range(3)])
		for vid in tri_inputs[ti]:
			if vid<len(vertices):continue
			point=stored[vid];bound=_float32_rounding_bound(out_vertices[vid])
			w2=np.linalg.lstsq(np.column_stack((tri[1]-tri[0],tri[2]-tri[0])),point-tri[0],rcond=None)[0]
			weights=np.asarray((1-w2.sum(),w2[0],w2[1]))
			signed=weights*np.linalg.norm(np.cross(tri[1]-tri[0],tri[2]-tri[0]))/edge_lengths
			predicate_bound=_predicate_rounding_bound(tri,point)
			if (abs(float(np.dot(point-tri[0],normal)))>bound+predicate_bound
					or np.min(signed)<-(bound+predicate_bound)):
				raise ValueError(f"stored propagated vertex {vid} left affected derived triangle {ti}")
	# Only vertices that coexist in an affected derived triangle can represent a
	# new local collapse. Coincident IDs in independent components remain distinct.
	for ti in affected_triangles:
		ids=tri_inputs[ti]
		for i,left in enumerate(ids):
			for right in ids[i+1:]:
				if left!=right and not np.array_equal(out_vertices[left],out_vertices[right]) and np.array_equal(stored[left],stored[right]):
					raise ValueError(f"output storage precision collapsed distinct vertices {left} and {right} in derived triangle {ti}")
	local_stored_area={}
	for face, source_ti in zip(output_tri, out_tri_prov):
		if source_ti not in affected_triangles:
			continue
		tri=vertices[faces[source_ti]]
		normal=np.cross(tri[1]-tri[0],tri[2]-tri[0]);normal/=np.linalg.norm(normal)
		stored_tri=stored[face]
		cross=np.cross(stored_tri[1]-stored_tri[0],stored_tri[2]-stored_tri[0])
		area=float(np.linalg.norm(cross)/2)
		local_scale=max(float(np.linalg.norm(stored_tri[1]-stored_tri[0])),float(np.linalg.norm(stored_tri[2]-stored_tri[0])),float(np.linalg.norm(stored_tri[2]-stored_tri[1])))
		if area <= 64*np.finfo(np.float64).eps*local_scale*local_scale or any(np.array_equal(stored_tri[i],stored_tri[(i+1)%3]) for i in range(3)):
			raise ValueError("output storage precision collapsed or numerically degenerated a local triangle")
		if float(np.dot(cross,normal)) <= 0:
			raise ValueError("output storage precision inverted a triangle")
		local_stored_area[source_ti]=local_stored_area.get(source_ti,0.0)+area
	for source_ti in affected_triangles:
		tri=vertices[faces[source_ti]]
		expected=float(np.linalg.norm(np.cross(tri[1]-tri[0],tri[2]-tri[0]))/2)
		actual=local_stored_area.get(source_ti,0.0)
		local_bound=0.0
		for face in triangles_by_source.get(source_ti,()):
			raw=np.asarray([out_vertices[int(vid)] for vid in face],dtype=np.float64);rounding=[_float32_rounding_bound(point) for point in raw]
			d01=float(np.linalg.norm(raw[1]-raw[0]));d02=float(np.linalg.norm(raw[2]-raw[0]))
			e01=rounding[0]+rounding[1];e02=rounding[0]+rounding[2]
			local_bound+=(d01*e02+d02*e01+e01*e02)/2
		if abs(actual-expected)>local_bound+64*np.finfo(float).eps*expected:
			raise ValueError("output storage precision changed local source-face area beyond tolerance")
	chains=[]
	local_output_edges={ti:{tuple(sorted((int(face[i]),int(face[(i+1)%3])))) for face in rows for i in range(3)} for ti,rows in triangles_by_source.items()}
	for ti,ident,(start_id,end_id),constraint_index in constraint_chains:
		start=np.asarray(out_vertices[start_id],dtype=np.float64);end=np.asarray(out_vertices[end_id],dtype=np.float64);d=end-start;den=float(np.dot(d,d))
		candidates=[]
		local_vertex_ids={int(vertex_id) for face in triangles_by_source.get(ti,()) for vertex_id in face}
		for vid in sorted(local_vertex_ids):
			point=out_vertices[vid]
			t=float(np.dot(point-start,d)/den)
			if -tol/np.sqrt(den)<=t<=1+tol/np.sqrt(den) and np.linalg.norm(point-(start+t*d))<=tol:
				candidates.append((t,vid))
		candidates.sort();path=tuple(v for _,v in candidates)
		if len(path)<2 or path[0]!=start_id or path[-1]!=end_id or any(tuple(sorted(pair)) not in local_output_edges.get(ti,set()) for pair in zip(path,path[1:])):
			raise RuntimeError("output triangulation failed to preserve a required constraint edge chain")
		caller_start,caller_end=caller_endpoint_positions[constraint_index]
		start_error=float(np.linalg.norm(stored[start_id]-caller_start));end_error=float(np.linalg.norm(stored[end_id]-caller_end))
		if (start_error>tol+_float32_rounding_bound(start) or
				end_error>tol+_float32_rounding_bound(end)):
			raise ValueError(f"stored constraint-chain endpoint exceeds caller tolerance plus float32 rounding bound ({start_error:g}, {end_error:g})")
		for _,vid in candidates:
			point=stored[vid];parameter=float(np.dot(point-start,d)/den);closest=start+np.clip(parameter,0.0,1.0)*d
			allowed=tol+_float32_rounding_bound(point)
			if parameter < -allowed/np.sqrt(den) or parameter > 1+allowed/np.sqrt(den) or np.linalg.norm(point-closest)>allowed:
				raise ValueError("stored constraint-chain vertex left its associated geometric segment beyond caller tolerance plus float32 rounding")
		chains.append((ti,ident,path))
	if np.asarray(mesh.m_fcolors).size or np.asarray(mesh.m_fnormals).size:
		indices=[]
		for ti in out_tri_prov:
			indices.append(ti)
		output.m_fcolors=np.asarray(mesh.m_fcolors)[indices].copy() if np.asarray(mesh.m_fcolors).size else np.empty((0,4),dtype=np.ubyte)
		output.m_fnormals=np.asarray(mesh.m_fnormals)[indices].copy() if np.asarray(mesh.m_fnormals).size else np.empty((0,3),dtype=np.float32)
	output._invalidate_render_cache();output.invalidate_bb()
	output_topology=analyze_topology(output)
	output_polygon_provenance=tuple(out_poly_prov)
	# Match every source-derived edge to its output chain and verify incident
	# source-face provenance. This permits preserved nonmanifold sheets while
	# requiring every new internal edge to have exactly two incident triangles.
	source_edge_faces={}
	for source_ti, face in enumerate(faces):
		for i in range(3):
			a,b=int(face[i]),int(face[(i+1)%3]);edge=tuple(sorted((a,b)))
			direction=1 if (a,b)==edge else -1
			source_edge_faces.setdefault(edge,{})[source_ti]=direction
	output_edge_faces={}
	for face, source_ti in zip(output_tri, out_tri_prov):
		for i in range(3):
			a,b=int(face[i]),int(face[(i+1)%3]);edge=tuple(sorted((a,b)))
			direction=1 if (a,b)==edge else -1
			output_edge_faces.setdefault(edge,[]).append((int(source_ti),direction))
	expected_output_edges={}
	for source_edge, incident_faces in source_edge_faces.items():
		chain=[source_edge[0]]
		chain.extend(vid for _,vid in edge_ids.get(source_edge,()))
		chain.append(source_edge[1])
		for segment in zip(chain,chain[1:]):
			key=tuple(sorted(map(int,segment)))
			if key in expected_output_edges:
				raise ValueError(f"source edge chains overlap ambiguously at output edge {key}")
			expected_output_edges[key]=dict(incident_faces)
	for edge, expected_faces in expected_output_edges.items():
		actual=output_edge_faces.pop(edge,())
		actual_by_face={source_ti:direction for source_ti,direction in actual}
		if len(actual_by_face)!=len(actual) or set(actual_by_face)!=set(expected_faces):
			raise ValueError(f"source edge chain {edge} changed incident source triangles: expected {expected_faces}, got {actual}")
		if expected_faces:
			relative=[actual_by_face[ti]*expected_faces[ti] for ti in expected_faces]
			if any(value!=relative[0] for value in relative):
				raise ValueError(f"source edge chain {edge} changed incident winding relationships")
	_validate_new_internal_edges(output_edge_faces)
	_validate_component_membership(source_topology.components,
		output_topology.components,out_poly_prov)
	if len(output_topology.components)!=len(source_topology.components):
		raise ValueError("local subdivision changed the source connected-component count")
	if not source_topology.boundary_edges and output_topology.boundary_edges:
		raise ValueError("subdivision introduced boundary edges in a closed source mesh")
	area_before=sum(np.linalg.norm(np.cross(vertices[f[1]]-vertices[f[0]],vertices[f[2]]-vertices[f[0]]))/2 for f in faces)
	area_after=sum(np.linalg.norm(np.cross(output.m_vertices[f[1]]-output.m_vertices[f[0]],output.m_vertices[f[2]]-output.m_vertices[f[0]]))/2 for f in output_tri)
	area_error=abs(float(area_after-area_before))
	coordinate_scale=max(float(np.max(np.abs(vertices))) if vertices.size else 0.0,extent,np.finfo(float).tiny)
	area_tolerance=max(tol*max(extent,tol),32*np.finfo(np.float32).eps*max(float(area_before),coordinate_scale*extent,np.finfo(float).tiny))
	if area_error>area_tolerance:
		raise ValueError(f"assembled result does not preserve source surface area within tolerance ({area_error:g} > {area_tolerance:g})")
	diagnostics=("endpoint coordinates within tolerance were associated to their source triangle",
		*(f"constraint {ci} endpoint {ei} adjusted by {distance:.17g}" for ci,ei,distance in endpoint_adjustments),
		f"topology components {len(source_topology.components)} -> {len(output_topology.components)}",
		f"boundary edges {len(source_topology.boundary_edges)} -> {len(output_topology.boundary_edges)}",
		f"area change {float(area_after-area_before):.17g} (validation tolerance {area_tolerance:.17g})",
		f"maximum inserted-vertex float32 displacement {max_storage_displacement:.17g} (maximum one-ULP bound {max_storage_bound:.17g})")
	unique_count=sum(len({tuple(sorted((tuple(p),tuple(q)))) for p,q,_,_,_ in items}) for items in local.values())
	phase_seconds["output_assembly_and_validation"] = perf_counter()-phase_started
	report=FaceSplitReport(len(parsed),unique_count,tuple(sorted(affected_polys)),len(out_vertices)-len(vertices),len(output_tri),tuple(chains),tuple(provenance),tuple(out_poly_prov),tuple(out_tri_prov),area_after-area_before,tol,diagnostics,perf_counter()-started,tuple(phase_seconds.items()))
	return FaceSplitResult(output,tuple(polygon_map),tuple(out_poly_prov),report)
