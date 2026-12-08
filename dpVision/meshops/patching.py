"""Explicit, detached local triangle patch proposal and validation."""

from dataclasses import dataclass
from hashlib import sha256
from numbers import Integral

import numpy as np

from dpVision.mesh import Mesh
from .operations import _validate_input_mesh
from .topology import analyze_topology


@dataclass(frozen=True)
class PatchDiagnostic:
	"""Machine-readable patch finding with a readable explanation."""

	code: str
	message: str


@dataclass(frozen=True)
class BoundaryPatchProposal:
	"""Immutable proposed triangle connectivity tied to a source snapshot."""

	triangles: tuple
	vertex_ids: tuple
	boundary_edges: tuple
	description: str
	diagnostics: tuple
	source_signature: str
	allow_component_merge: bool = False
	bridge_chain_a: tuple = ()
	bridge_chain_b: tuple = ()


@dataclass(frozen=True)
class PatchValidation:
	"""Validation outcome and interpretable geometric measurements."""

	status: str
	valid: bool
	diagnostics: tuple
	quality: tuple


@dataclass(frozen=True)
class MeshPatchResult:
	"""Detached patch and integrated mesh produced from a validated proposal."""

	patch: Mesh
	combined: Mesh
	triangles: tuple


def _signature(mesh):
	hash_value = sha256()
	hash_value.update(b"polygon-mode" if mesh.hasPolygonTopology() else b"triangle-mode")
	for array in (mesh.m_vertices, mesh.getPolygons(), mesh.m_vcolors,
			mesh.m_vnormals, mesh.m_fcolors, mesh.m_fnormals,
			mesh.m_tcoords, mesh.m_tindices):
		rows = array if isinstance(array, tuple) else (array,)
		hash_value.update(b"tuple" if isinstance(array, tuple) else b"array")
		for row in rows:
			value = np.ascontiguousarray(row)
			hash_value.update(str(value.dtype).encode())
			hash_value.update(np.asarray(value.shape, dtype=np.int64).tobytes())
			hash_value.update(value.tobytes())
	return hash_value.hexdigest()


def _source_id(value):
	if isinstance(value, bool) or not isinstance(value, Integral):
		raise TypeError("vertex IDs must be integers")
	return int(value)


def propose_boundary_patch(mesh, *, vertices=None, edges=None, triangles=None,
		description=None, allow_component_merge=False):
	"""Propose explicit triangles using existing source boundary vertices.

	Pass ``triangles`` as ordered triples, or ``edges`` as two consecutive
	oriented boundary edges; the latter proposes one corner-closing triangle.
	No geometry is changed and no automatic search is performed.
	"""
	if type(mesh) is not Mesh:
		raise TypeError("mesh must be a base dpVision Mesh")
	if not isinstance(allow_component_merge, (bool, np.bool_)):
		raise TypeError("allow_component_merge must be bool")
	if description is not None and not isinstance(description, str):
		raise TypeError("description must be a string")
	_validate_input_mesh(mesh)
	topology = analyze_topology(mesh)
	boundary = set(topology.boundary_edges)
	diagnostics = []
	faces = []
	if triangles is not None and edges is not None:
		diagnostics.append(PatchDiagnostic("INVALID_SELECTION", "specify triangles or edges, not both"))
	if (triangles is not None or edges is not None) and vertices is not None:
		diagnostics.append(PatchDiagnostic("INVALID_SELECTION", "specify one selection form only"))
	elif edges is not None:
		try:
			pairs = tuple(tuple(_source_id(v) for v in edge) for edge in edges)
		except (TypeError, ValueError, OverflowError):
			pairs = ()
		if len(pairs) != 2 or any(len(edge) != 2 for edge in pairs):
			diagnostics.append(PatchDiagnostic("INVALID_SELECTION", "corner selection requires two oriented edges"))
		elif pairs[0][1] != pairs[1][0] or len(set(pairs[0] + pairs[1])) != 3:
			diagnostics.append(PatchDiagnostic("INVALID_SELECTION", "selected edges must be consecutive and distinct"))
		else:
			faces = [(pairs[0][1], pairs[0][0], pairs[1][1])]
			vertices = faces[0]
			for edge in pairs:
				if tuple(sorted(edge)) not in boundary:
					diagnostics.append(PatchDiagnostic("INVALID_BOUNDARY", f"edge {edge} is not a source boundary edge"))
	else:
		try:
			if triangles is not None:
				raw = tuple(triangles)
				if len(raw) == 3 and all(isinstance(v, Integral) and not isinstance(v, bool) for v in raw):
					faces = [tuple(_source_id(v) for v in raw)]
				else:
					faces = [tuple(_source_id(v) for v in face) for face in raw]
			else:
				faces = ([tuple(_source_id(v) for v in vertices)] if vertices is not None else
					[])
		except (TypeError, ValueError, OverflowError):
			faces = []
		if not faces or any(len(face) != 3 for face in faces):
			diagnostics.append(PatchDiagnostic("INVALID_SELECTION", "each proposed face must contain three vertex IDs"))
	if vertices is not None:
		try:
			selected = tuple(_source_id(v) for v in vertices)
		except (TypeError, ValueError, OverflowError):
			selected = ()
		if any(v < 0 or v >= len(mesh.m_vertices) for v in selected):
			diagnostics.append(PatchDiagnostic("INVALID_SELECTION", "selection contains an invalid vertex ID"))
	for face in faces:
		if len(set(face)) != 3 or any(v < 0 or v >= len(mesh.m_vertices) for v in face):
			diagnostics.append(PatchDiagnostic("INVALID_SELECTION", f"triangle {face} has repeated or invalid vertex IDs"))
	selected_edges = tuple(sorted({tuple(sorted((a, b))) for face in faces
		for a, b in zip(face, face[1:] + face[:1]) if tuple(sorted((a, b))) in boundary}))
	if faces and not selected_edges:
		diagnostics.append(PatchDiagnostic("INVALID_BOUNDARY",
			"proposed triangles must attach to at least one source boundary edge"))
	return BoundaryPatchProposal(tuple(faces), tuple(sorted({v for f in faces for v in f})),
		selected_edges, description or ("close selected boundary corner" if edges is not None else "add explicit boundary triangle"),
		tuple(diagnostics), _signature(mesh), bool(allow_component_merge))


def _bridge_chain(mesh, values, boundary, orientations, name):
	"""Validate and orient an open chain against source polygon winding."""
	try:
		chain = tuple(_source_id(value) for value in values)
	except (TypeError, ValueError, OverflowError):
		return (), (), PatchDiagnostic("INVALID_CHAIN", f"{name} must be an ordered sequence of integer vertex IDs")
	if len(chain) < 2 or len(set(chain)) != len(chain):
		return (), (), PatchDiagnostic("INVALID_CHAIN", f"{name} must contain at least two distinct vertices with no repeats")
	if any(vertex < 0 or vertex >= len(mesh.m_vertices) for vertex in chain):
		return (), (), PatchDiagnostic("INVALID_CHAIN", f"{name} contains an out-of-range vertex ID")
	edges = tuple(tuple(sorted(pair)) for pair in zip(chain, chain[1:]))
	if any(edge not in boundary for edge in edges):
		return (), (), PatchDiagnostic("INVALID_BOUNDARY", f"every consecutive pair in {name} must be a source boundary edge")
	oriented = []
	for (a, b), edge in zip(zip(chain, chain[1:]), edges):
		direction = orientations.get(edge)
		if direction not in (-1, 1):
			return (), (), PatchDiagnostic("INVALID_ORIENTATION", f"source winding for boundary edge {edge} is ambiguous")
		oriented.append(direction if (a, b) == edge else -direction)
	if any(value != oriented[0] for value in oriented):
		return (), (), PatchDiagnostic("INVALID_ORIENTATION", f"{name} does not follow a consistent source boundary winding")
	# The A side is traversed forward by strip faces; the B side is traversed
	# backward. Opposite boundary incidence therefore fixes each chain direction.
	want_source_direction = -1 if name == "chain_a" else 1
	if oriented[0] != want_source_direction:
		chain = tuple(reversed(chain))
	return chain, edges, None


def _bridge_triangle_cost(vertices, triangle):
	"""Return a length-plus-shape score; degenerate steps are not candidates."""
	p = vertices[list(triangle)]
	sides = [float(np.linalg.norm(p[(index + 1) % 3] - p[index])) for index in range(3)]
	area2 = float(np.linalg.norm(np.cross(p[1] - p[0], p[2] - p[0])))
	if not np.isfinite(area2) or area2 <= 0 or min(sides) <= 0:
		return float("inf")
	# 1 for an equilateral triangle, increasing as shape quality deteriorates.
	shape = sum(side * side for side in sides) / (2.0 * np.sqrt(3.0) * area2)
	return (sum(sides) / 3.0) * (1.0 + shape - 1.0)


def propose_boundary_bridge(mesh, chain_a, chain_b, *, anchors=None,
		options=None, allow_component_merge=False):
	"""Propose a local triangle strip between two explicit open boundary chains.

	Chains are ordered source vertex IDs. Their direction is normalized using
	source polygon edge winding; no source geometry or connectivity is changed.
	A deterministic dynamic program minimizes summed triangle length/shape cost
	without adding vertices. ``anchors`` and ``options`` are reserved and must be
	``None`` in this initial contract.
	"""
	if type(mesh) is not Mesh:
		raise TypeError("mesh must be a base dpVision Mesh")
	if not isinstance(allow_component_merge, (bool, np.bool_)):
		raise TypeError("allow_component_merge must be bool")
	if anchors is not None:
		raise ValueError("anchors are not supported; chain endpoint pairing follows source boundary winding")
	if options is not None:
		raise ValueError("options are not supported in this version")
	_validate_input_mesh(mesh)
	topology = analyze_topology(mesh)
	boundary = set(topology.boundary_edges)
	orientations = {edge: directions[0] if len(directions) == 1 else 0
		for edge, incident, directions in zip(topology.edges, topology.edge_to_polygons, topology.edge_orientations)
		if len(incident) == 1}
	diagnostics = []
	a, a_edges, error = _bridge_chain(mesh, chain_a, boundary, orientations, "chain_a")
	if error:
		diagnostics.append(error)
	b, b_edges, error = _bridge_chain(mesh, chain_b, boundary, orientations, "chain_b")
	if error:
		diagnostics.append(error)
	if a and b and set(a) & set(b):
		diagnostics.append(PatchDiagnostic("SHARED_CHAIN_VERTEX", "the two boundary chains must be vertex-disjoint"))
	faces = []
	if not diagnostics:
		positions = np.asarray(mesh.m_vertices, dtype=np.float64)
		m, n = len(a) - 1, len(b) - 1
		cost = np.full((m + 1, n + 1), np.inf)
		previous = {}
		cost[0, 0] = 0.0
		for i in range(m + 1):
			for j in range(n + 1):
				if i < m:
					triangle = (a[i], a[i + 1], b[j])
					candidate = cost[i, j] + _bridge_triangle_cost(positions, triangle)
					if candidate < cost[i + 1, j] - 1e-12:
						cost[i + 1, j] = candidate
						previous[(i + 1, j)] = ((i, j), triangle)
				if j < n:
					triangle = (a[i], b[j + 1], b[j])
					candidate = cost[i, j] + _bridge_triangle_cost(positions, triangle)
					if candidate < cost[i, j + 1] - 1e-12:
						cost[i, j + 1] = candidate
						previous[(i, j + 1)] = ((i, j), triangle)
		if not np.isfinite(cost[m, n]):
			diagnostics.append(PatchDiagnostic("NO_NONDEGENERATE_STRIP", "no nondegenerate monotone strip connects the selected chains"))
		else:
			state = (m, n)
			while state != (0, 0):
				state, triangle = previous[state]
				faces.append(triangle)
			faces.reverse()
	selected_edges = tuple(sorted(set(a_edges + b_edges)))
	return BoundaryPatchProposal(tuple(faces), tuple(sorted(set(a + b))),
		selected_edges, "bridge explicit boundary chains", tuple(diagnostics),
		_signature(mesh), bool(allow_component_merge), tuple(a), tuple(b))


def _triangles_intersect_beyond_contact(ids_a, ids_b, vertices, tolerance):
	"""Test triangle intersection except at an explicitly shared simplex.

	A shared source vertex permits contact only at that coordinate. A shared
	edge permits contact only along that segment; coplanar triangles on the same
	side of the edge overlap and are rejected. This bounded float64 test handles
	ordinary transverse and coplanar cases, not arbitrary ill-conditioned input.
	"""
	ids_a, ids_b = tuple(ids_a), tuple(ids_b)
	a, b = vertices[list(ids_a)], vertices[list(ids_b)]
	normal_a = np.cross(a[1]-a[0], a[2]-a[0])
	normal_b = np.cross(b[1]-b[0], b[2]-b[0])
	length_a, length_b = np.linalg.norm(normal_a), np.linalg.norm(normal_b)
	if length_a == 0 or length_b == 0:
		return False
	normal_a /= length_a
	normal_b /= length_b
	shared = set(ids_a) & set(ids_b)
	shared_edges = {tuple(sorted(edge)) for edge in zip(ids_a, ids_a[1:]+ids_a[:1])} & {
		tuple(sorted(edge)) for edge in zip(ids_b, ids_b[1:]+ids_b[:1])}
	coplanar = (np.linalg.norm(np.cross(normal_a, normal_b)) <= 1e-10
		and np.max(np.abs((b-a[0]) @ normal_a)) <= tolerance
		and np.max(np.abs((a-b[0]) @ normal_b)) <= tolerance)

	if coplanar:
		axis = int(np.argmax(np.abs(normal_a)))
		pa, pb = np.delete(a, axis, axis=1), np.delete(b, axis, axis=1)
		area_tolerance = tolerance * max(float(np.ptp(vertices, axis=0).max()), 1.0)
		def orient(p, q, r):
			return (q[0]-p[0])*(r[1]-p[1])-(q[1]-p[1])*(r[0]-p[0])
		if shared_edges:
			if len(shared_edges) != 1:
				return True
			edge = next(iter(shared_edges))
			third_a = next(i for i in ids_a if i not in edge)
			third_b = next(i for i in ids_b if i not in edge)
			line = np.delete(vertices[list(edge)], axis, axis=1)
			side_a = orient(line[0], line[1], np.delete(vertices[third_a], axis))
			side_b = orient(line[0], line[1], np.delete(vertices[third_b], axis))
			return side_a * side_b > area_tolerance * area_tolerance

		allowed_points = [vertices[i][np.arange(3) != axis] for i in shared]
		def point_allowed(point):
			return any(np.linalg.norm(point-q) <= tolerance for q in allowed_points)
		def strictly_inside(point, triangle):
			values = [orient(triangle[i], triangle[(i+1)%3], point) for i in range(3)]
			return min(values) > area_tolerance or max(values) < -area_tolerance
		if any(strictly_inside(point, pa) for point in pb):
			return True
		if any(strictly_inside(point, pb) for point in pa):
			return True
		for i in range(3):
			p, q = pa[i], pa[(i+1)%3]
			r = q-p
			for j in range(3):
				u, v = pb[j], pb[(j+1)%3]
				s = v-u
				denom = r[0]*s[1]-r[1]*s[0]
				delta = u-p
				if abs(denom) > area_tolerance:
					t = (delta[0]*s[1]-delta[1]*s[0])/denom
					w = (delta[0]*r[1]-delta[1]*r[0])/denom
					if -1e-12 <= t <= 1+1e-12 and -1e-12 <= w <= 1+1e-12:
						if not point_allowed(p+t*r):
							return True
				elif abs(delta[0]*r[1]-delta[1]*r[0]) <= area_tolerance:
					axis_2d = int(np.argmax(np.abs(r)))
					if abs(r[axis_2d]) <= tolerance:
						continue
					lo = max(min(p[axis_2d], q[axis_2d]), min(u[axis_2d], v[axis_2d]))
					hi = min(max(p[axis_2d], q[axis_2d]), max(u[axis_2d], v[axis_2d]))
					if hi-lo > tolerance:
						return True
					if hi >= lo-tolerance:
						point = p + ((lo+hi)/2-p[axis_2d])/r[axis_2d]*r
						if not point_allowed(point):
							return True
		return False

	def point_in_triangle(point, triangle, normal):
		if abs(np.dot(point-triangle[0], normal)) > tolerance:
			return False
		v0, v1, v2 = triangle[1]-triangle[0], triangle[2]-triangle[0], point-triangle[0]
		d00, d01, d11 = np.dot(v0,v0), np.dot(v0,v1), np.dot(v1,v1)
		d20, d21 = np.dot(v2,v0), np.dot(v2,v1)
		denominator = d00*d11-d01*d01
		if denominator == 0:
			return False
		v = (d11*d20-d01*d21)/denominator
		w = (d00*d21-d01*d20)/denominator
		epsilon = 1e-10
		return v >= -epsilon and w >= -epsilon and v+w <= 1+epsilon

	intersections = []
	for segment, triangle, normal in ((a,b,normal_b),(b,a,normal_a)):
		for start, end in zip(segment, np.roll(segment,-1,axis=0)):
			d0 = float(np.dot(start-triangle[0], normal))
			d1 = float(np.dot(end-triangle[0], normal))
			if abs(d0) <= tolerance and abs(d1) <= tolerance:
				for point in (start,end):
					if point_in_triangle(point, triangle, normal): intersections.append(point)
				continue
			if (d0 > tolerance and d1 > tolerance) or (d0 < -tolerance and d1 < -tolerance):
				continue
			denominator = d0-d1
			if abs(denominator) <= np.finfo(float).eps:
				continue
			t = d0/denominator
			if -1e-12 <= t <= 1+1e-12:
				point = start+t*(end-start)
				if point_in_triangle(point, triangle, normal): intersections.append(point)
	if not intersections:
		return False
	if len(shared_edges) == 1:
		edge = next(iter(shared_edges)); p0,p1=vertices[list(edge)]; direction=p1-p0
		denom=np.dot(direction,direction)
		return any(np.linalg.norm(point-(p0+np.clip(np.dot(point-p0,direction)/denom,0,1)*direction)) > tolerance
			for point in intersections)
	if shared:
		contact = [vertices[i] for i in shared]
		return any(min(np.linalg.norm(point-q) for q in contact) > tolerance for point in intersections)
	return True


def validate_boundary_patch(mesh, proposal):
	"""Validate topology and bounded geometric intersections without mutation.

	The intersection check covers triangle/triangle intersections against the
	mesh's derived triangle surface; extreme scale and near-coplanar precision
	remain numerical limits. Quality values are reported without global cutoffs.
	"""
	if not isinstance(proposal, BoundaryPatchProposal):
		raise TypeError("proposal must be a BoundaryPatchProposal")
	_validate_input_mesh(mesh)
	findings = list(proposal.diagnostics)
	if proposal.source_signature != _signature(mesh):
		findings.append(PatchDiagnostic("STALE_PROPOSAL", "source mesh differs from the proposal snapshot"))
	verts = np.asarray(mesh.m_vertices, dtype=np.float64)
	triangles = [tuple(map(int, t)) for t in proposal.triangles]
	if any(d.code == "INVALID_SELECTION" for d in findings):
		return PatchValidation("invalid", False, tuple(findings), ())
	if not triangles:
		findings.append(PatchDiagnostic("INVALID_SELECTION", "proposal contains no triangles"))
	patch_edges = {}
	areas, lengths, angles = [], [], []
	for tri in triangles:
		if len(set(tri)) != 3 or any(i < 0 or i >= len(verts) for i in tri):
			findings.append(PatchDiagnostic("INVALID_SELECTION", f"invalid triangle references: {tri}")); continue
		p = verts[list(tri)]; sides = [np.linalg.norm(p[(i+1)%3]-p[i]) for i in range(3)]
		area2 = np.linalg.norm(np.cross(p[1]-p[0],p[2]-p[0]))
		if not np.isfinite(area2) or area2 <= 0:
			findings.append(PatchDiagnostic("DEGENERATE_TRIANGLE", f"triangle {tri} has zero or invalid area")); continue
		areas.append(area2/2); lengths.extend(sides)
		for i in range(3):
			cosine = np.clip((sides[i-1]**2+sides[i]**2-sides[(i+1)%3]**2)/(2*sides[i-1]*sides[i]),-1,1)
			angles.append(float(np.degrees(np.arccos(cosine))))
		for a,b in zip(tri,tri[1:]+tri[:1]): patch_edges.setdefault(tuple(sorted((a,b))),[]).append((a,b))
	topo = analyze_topology(mesh)
	incidence = {e:(polys,dirs) for e,polys,dirs in zip(topo.edges,topo.edge_to_polygons,topo.edge_orientations)}
	for edge, uses in patch_edges.items():
		old = incidence.get(edge)
		if old and len(old[0]) + len(uses) > 2:
			findings.append(PatchDiagnostic("NON_MANIFOLD_EDGE", f"edge {edge} would have more than two incident faces"))
		elif old and len(old[0]) == 1:
			direction = old[1][0]
			patch_directions = [1 if ordered == edge else -1 for ordered in uses]
			if direction == 0 or len(patch_directions) != 1 or direction == patch_directions[0]:
				findings.append(PatchDiagnostic("INVALID_WINDING", f"patch traverses boundary edge {edge} in the source direction"))
		elif len(uses) > 2:
			findings.append(PatchDiagnostic("NON_MANIFOLD_EDGE", f"patch edge {edge} has more than two uses"))
		elif len(uses) == 2 and uses[0] == uses[1][::-1]:
			pass
		elif len(uses) == 2:
			findings.append(PatchDiagnostic("INVALID_WINDING", f"patch faces use internal edge {edge} in the same direction"))
	for tri in triangles:
		key = tuple(sorted(tri))
		if any(tuple(sorted(row)) == key for row in mesh.getPolygons()) or sum(tuple(sorted(t)) == key for t in triangles)>1:
			findings.append(PatchDiagnostic("DUPLICATE_FACE", f"triangle {tri} duplicates an existing or proposed face"))
	# Appended face links must remain a path or cycle at affected vertices.
	all_faces = [tuple(map(int,row)) for row in mesh.getPolygons()] + triangles
	vertex_components = {}
	for component_id, component in enumerate(topo.components):
		for polygon_id in component:
			for vertex in mesh.getPolygons()[polygon_id]:
				vertex_components.setdefault(int(vertex), set()).add(component_id)
	for tri in triangles:
		components = set().union(*(vertex_components.get(vertex, set()) for vertex in tri))
		if len(components) > 1 and not proposal.allow_component_merge:
			findings.append(PatchDiagnostic("UNINTENDED_COMPONENT_MERGE",
				"patch connects separate source components; set allow_component_merge=True to make this explicit"))
	for vertex in proposal.vertex_ids:
		link = {}
		for face in all_faces:
			if vertex in face:
				i=face.index(vertex); a,b=face[i-1],face[(i+1)%len(face)]
				link.setdefault(a,set()).add(b); link.setdefault(b,set()).add(a)
		if link:
			degrees = [len(neighbors) for neighbors in link.values()]
			seen = set(); stack = [next(iter(link))]
			while stack:
				current = stack.pop()
				if current in seen: continue
				seen.add(current); stack.extend(link[current] - seen)
			if (any(degree > 2 or degree == 0 for degree in degrees)
					or sum(degree == 1 for degree in degrees) not in (0, 2)
					or len(seen) != len(link)):
				findings.append(PatchDiagnostic("INVALID_VERTEX_LINK",
					f"vertex {vertex} has a branched or disconnected link"))
	# Permit only the exact common source point/edge, not all contact around it.
	derived = np.asarray(mesh.getTriangles(), dtype=np.int64)
	for tri in triangles:
		for source in derived:
			source = tuple(map(int,source))
			if _triangles_intersect_beyond_contact(tri, source, verts,
					max(np.ptp(verts,axis=0).max(),1.0)*1e-10):
				findings.append(PatchDiagnostic("SELF_INTERSECTION",
					f"proposed triangle {tri} intersects source triangle {source}")); break
	for index, left in enumerate(triangles):
		for right in triangles[index+1:]:
			if _triangles_intersect_beyond_contact(left, right, verts,
					max(np.ptp(verts,axis=0).max(),1.0)*1e-10):
				findings.append(PatchDiagnostic("SELF_INTERSECTION",
					f"proposed triangles {left} and {right} intersect beyond shared connectivity"))
	if any(np.asarray(getattr(mesh,name)).size for name in ("m_fcolors","m_fnormals","m_tcoords","m_tindices")):
		findings.append(PatchDiagnostic("UNSUPPORTED_ATTRIBUTES", "populated face attributes or texture layouts cannot be mapped to new faces"))
	codes={d.code for d in findings}
	status="invalid" if codes-{"UNSUPPORTED_ATTRIBUTES"} else "unsupported" if codes else "valid"
	quality=( ("new_edge_lengths",tuple(float(x) for x in lengths)),
		("triangle_areas",tuple(float(x) for x in areas)),
		("minimum_angle_degrees",min(angles) if angles else None),
		("aspect_ratio",max(lengths)/min(lengths) if lengths and min(lengths)>0 else None))
	if proposal.bridge_chain_a and proposal.bridge_chain_b:
		a_ids, b_ids = set(proposal.bridge_chain_a), set(proposal.bridge_chain_b)
		cross_edges = {edge for edge in patch_edges
			if (edge[0] in a_ids and edge[1] in b_ids)
			or (edge[1] in a_ids and edge[0] in b_ids)}
		quality += (("bridge_triangle_count", len(triangles)),
			("cross_chain_connections", tuple((edge, float(np.linalg.norm(verts[edge[0]]-verts[edge[1]])))
				for edge in sorted(cross_edges))),
			("bridge_area", float(sum(areas))))
	return PatchValidation(status,status.startswith("valid"),tuple(findings),quality)


def apply_boundary_patch(mesh, proposal, validation=None):
	"""Apply a currently valid proposal to a detached Mesh copy."""
	result = validate_boundary_patch(mesh, proposal)
	if not result.valid:
		raise ValueError("patch is not valid: " + "; ".join(d.message for d in result.diagnostics))
	if proposal.source_signature != _signature(mesh):
		raise ValueError("proposal is stale for the current source mesh")
	patch=mesh.deep_copy(); combined=mesh.deep_copy()
	if patch.hasPolygonTopology(): patch.setPolygons([list(t) for t in proposal.triangles])
	else: patch.m_faces=np.asarray(proposal.triangles,dtype=np.asarray(mesh.m_faces).dtype)
	patch.m_vcolors=np.array(mesh.m_vcolors,copy=True); patch.m_vnormals=np.array(mesh.m_vnormals,copy=True)
	polys=[list(row) for row in mesh.getPolygons()]
	polys.extend([list(t) for t in proposal.triangles])
	if combined.hasPolygonTopology(): combined.setPolygons(polys)
	else: combined.m_faces=np.asarray(polys,dtype=np.asarray(mesh.m_faces).dtype)
	combined.m_vcolors=np.array(mesh.m_vcolors,copy=True); combined.m_vnormals=np.array(mesh.m_vnormals,copy=True)
	combined._invalidate_render_cache(); combined.invalidate_bb()
	return MeshPatchResult(patch,combined,proposal.triangles)
