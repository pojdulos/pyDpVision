import numpy as np

from dpVision.mesh import Mesh
from dpVision.meshops import intersect_meshes
from dpVision.meshops.mesh_mesh_intersection import (
	MeshIntersectionSegment, _barycentric, _find_partial_overlaps, _pair_intersection,
	_prepare_mesh,
)


def tri(points):
	return Mesh.create(points, [[0, 1, 2]])


def test_transverse_segment_has_analytic_geometry_and_barycentrics():
	a = tri([[0, 0, 0], [1, 0, 0], [0, 1, 0]])
	b = tri([[.25, -1, -1], [.25, 1, 1], [.25, 1, -1]])
	r = intersect_meshes(a, b)
	assert [c.kind for c in r.contacts] == ["segment"]
	assert np.allclose(sorted(r.points[:, 1]), [0, .75])
	assert np.allclose(r.points[:, 0], .25)
	assert r.segments[0].triangle_pairs == ((0, 0),)
	for p, ba, bb in zip(r.points, r.segments[0].barycentric_a, r.segments[0].barycentric_b):
		assert np.linalg.norm(np.asarray(ba) @ a.m_vertices - p) <= r.tolerance
		assert np.linalg.norm(np.asarray(bb) @ b.m_vertices - p) <= r.tolerance


def test_disjoint_and_candidate_sweep():
	a = Mesh.create([[0, 0, 0], [1, 0, 0], [0, 1, 0]], [[0, 1, 2]])
	b = Mesh.create([[0, 0, 2], [1, 0, 2], [0, 1, 2]], [[0, 1, 2]])
	r = intersect_meshes(a, b)
	assert not r.contacts and r.statistics.theoretical_pair_count == 1
	assert r.statistics.broad_phase_candidate_count == 0


def test_coplanar_overlap_and_disjoint_with_overlapping_bounds():
	a = tri([[0, 0, 0], [2, 0, 0], [0, 2, 0]])
	b = tri([[.25, .25, 0], [1, .25, 0], [.25, 1, 0]])
	r = intersect_meshes(a, b)
	assert r.contacts[0].kind == "coplanar_area" and r.contacts[0].area > 0
	assert not r.segments
	c = tri([[1.5, 1.5, 0], [2, 1.5, 0], [1.5, 2, 0]])
	assert not intersect_meshes(a, c).contacts


def test_coplanar_point_edge_and_coincident_triangle_classes():
	a = tri([[0, 0, 0], [1, 0, 0], [0, 1, 0]])
	point = tri([[1, 0, 0], [2, 0, 0], [1, -1, 0]])
	edge = tri([[0, 0, 0], [1, 0, 0], [.5, -1, 0]])
	assert intersect_meshes(a, point).contacts[0].kind == "coplanar_point"
	assert intersect_meshes(a, edge).contacts[0].kind == "coplanar_edge"
	assert intersect_meshes(a, tri([[0, 0, 0], [1, 0, 0], [0, 1, 0]])).contacts[0].kind == "coplanar_area"


def test_coplanar_clipping_does_not_expand_nearby_disjoint_triangles():
	tolerance = 1e-3
	gap = 1e-4
	a = tri([[0, 0, 0], [1, 0, 0], [0, 1, 0]])
	b = tri([[1 + gap, 0, 0], [2 + gap, 0, 0], [1 + gap, 1, 0]])
	# For the old tolerance-shifted vertical clip edge, sides -1-gap and
	# -gap straddled the expanded classification boundary, while interpolation
	# against the unshifted edge produced this out-of-segment fraction.
	old_fraction = (-1.0 - gap) / (-1.0)
	assert old_fraction > 1.0
	result_ab = intersect_meshes(a, b, tolerance=tolerance)
	result_ba = intersect_meshes(b, a, tolerance=tolerance)
	assert not result_ab.contacts
	assert not result_ba.contacts
	assert result_ab.points.shape == result_ba.points.shape == (0, 3)

	contained = tri([[.2, .2, 0], [.6, .2, 0], [.2, .6, 0]])
	overlap_ab = intersect_meshes(a, contained)
	overlap_ba = intersect_meshes(contained, a)
	assert overlap_ab.contacts[0].kind == overlap_ba.contacts[0].kind == "coplanar_area"
	assert np.isclose(overlap_ab.contacts[0].area, overlap_ba.contacts[0].area,
		rtol=0.0, atol=1e-14)
	for point in overlap_ab.points:
		assert np.min(_barycentric(point, a.m_vertices)) >= -1e-12
		assert np.min(_barycentric(point, contained.m_vertices)) >= -1e-12


def test_near_coplanar_tolerance_contact_is_marked_ambiguous():
	a = tri([[0, 0, 0], [1, 0, 0], [0, 1, 0]])
	b = tri([[0, 0, 5e-7], [1, 0, 5e-7], [0, 1, 5e-7]])
	result = intersect_meshes(a, b, tolerance=1e-6)
	assert result.contacts[0].kind == "coplanar_area"
	assert result.ambiguous_pairs == ((0, 0),)
	expected_plane_gap = float(b.m_vertices[0, 2])
	for point in result.points:
		assert point[2] == 0.0
		assert abs(point[2] - b.m_vertices[0, 2]) == expected_plane_gap


def test_non_coplanar_edge_contact_and_parallel_separation():
	a = tri([[0, 0, 0], [1, 0, 0], [0, 1, 0]])
	b = tri([[0, 0, 0], [1, 0, 0], [.5, 0, 1]])
	assert intersect_meshes(a, b).contacts[0].kind == "segment"
	c = tri([[0, 0, 1e-5], [1, 0, 1e-5], [0, 1, 1e-5]])
	result = intersect_meshes(a, c, tolerance=1e-8)
	assert not result.contacts and result.ambiguous_pairs == ()


def test_near_parallel_and_near_coplanar_predicates():
	a = tri([[0,0,0],[1,0,0],[0,1,0]])
	near_parallel = tri([[0,0,-1e-9],[1,0,1e-9],[0,1,1e-9]])
	r = intersect_meshes(a,near_parallel,tolerance=1e-12)
	assert r.contacts and any(c.kind in ("segment","point") for c in r.contacts)
	near_coplanar = tri([[0,0,5e-13],[1,0,5e-13],[0,1,5e-13]])
	assert intersect_meshes(a,near_coplanar,tolerance=1e-12).contacts[0].kind == "coplanar_area"


def test_topologically_distinct_nearby_curves_do_not_weld():
	a = Mesh.create(
		[[0,0,0],[1,0,0],[0,1,0],[0,0,1e-5],[1,0,1e-5],[0,1,1e-5]],
		[[0,1,2],[3,4,5]])
	b = tri([[.25,-1,-1],[.25,1,1],[.25,1,-1]])
	r = intersect_meshes(a,b,tolerance=1e-8)
	assert len(r.segments) == 2
	assert len(r.graph.components) == 2
	assert all(not c.closed for c in r.contours)


def test_point_contact_transform_polygon_mapping_and_immutability():
	a = tri([[0, 0, 0], [1, 0, 0], [0, 1, 0]])
	b = tri([[1, 0, 0], [2, 0, 1], [2, -1, 1]])
	before = a.m_vertices.copy()
	r = intersect_meshes(a, b)
	assert any(c.kind == "point" for c in r.contacts)
	assert len(r.point_contacts) == 1
	assert np.array_equal(a.m_vertices, before)


def test_quad_derived_triangle_provenance_and_explicit_transform():
	a = Mesh.createFromPolygons([[0, 0, 0], [1, 0, 0], [1, 1, 0], [0, 1, 0]], [[0, 1, 2, 3]])
	b = tri([[.5, -1, -1], [.5, 2, 1], [.5, 2, -1]])
	m = np.eye(4); m[0, 3] = .25
	r = intersect_meshes(a, b, transform_a=m)
	assert r.contacts
	assert all(c.polygon_id_a == 0 for c in r.contacts)
	assert {c.triangle_id_a for c in r.contacts} <= {0, 1}
	assert np.allclose(r.points[:, 0], .5)


def test_mixed_triangle_quad_and_branched_graph():
	a = Mesh.createFromPolygons(
		[[-1,-1,0],[1,-1,0],[1,1,0],[-1,1,0],[2,0,0]],
		[[0,1,2,3],[1,4,2]])
	b = tri([[0,0,-1],[0,0,1],[3,0,0]])
	assert intersect_meshes(a,b).contacts
	# Three source triangles meet at one source vertex and cut the same plane.
	branch = Mesh.create([[0,0,0],[-1,0,-1],[1,0,2],[0,-1,-1],[0,1,2],[-1,-1,-1],[1,1,2]],
		[[0,1,2],[0,3,4],[0,5,6]])
	plane = tri([[-3,-3,0],[3,-3,0],[0,3,0]])
	r = intersect_meshes(branch,plane)
	assert any(d > 2 for d in r.graph.degrees)
	assert r.graph.branch_vertices


def test_degenerate_triangle_is_reported_and_skipped():
	a = Mesh.create([[0, 0, 0], [1, 0, 0], [2, 0, 0]], [[0, 1, 2]])
	b = tri([[0, 0, -1], [0, 0, 1], [1, 0, 0]])
	r = intersect_meshes(a, b)
	assert r.degenerate_triangle_ids_a == (0,)
	assert not r.contacts


def test_swap_preserves_geometry_and_swaps_provenance():
	a = tri([[0, 0, 0], [1, 0, 0], [0, 1, 0]])
	b = tri([[.25, -1, -1], [.25, 1, 1], [.25, 1, -1]])
	x, y = intersect_meshes(a, b), intersect_meshes(b, a)
	assert np.allclose(x.points, y.points)
	assert (x.contacts[0].triangle_id_a, x.contacts[0].triangle_id_b) == (0, 0)
	assert y.contacts[0].kind == x.contacts[0].kind
	assert x.graph.components == y.graph.components
	assert len(x.contours) == 1 and not x.contours[0].closed
	assert intersect_meshes(a, b).points.tobytes() == x.points.tobytes()


def test_empty_inputs_and_nearby_disjoint_components():
	empty = Mesh()
	a = tri([[0, 0, 0], [1, 0, 0], [0, 1, 0]])
	assert not intersect_meshes(empty, a).contacts
	b = tri([[0, 0, 1e-5], [1, 0, 1e-5], [0, 1, 1e-5]])
	assert not intersect_meshes(a, b, tolerance=1e-8).contacts


def test_candidate_sweep_matches_exhaustive_aabb_reference():
	rng = np.random.default_rng(2411)
	a = rng.normal(size=(20,3,3)); b = rng.normal(loc=.4,size=(17,3,3)); tol=1e-10
	from dpVision.meshops.mesh_mesh_intersection import _broad_phase
	actual = set(_broad_phase(a,b,tol))
	expected = set()
	for i, x in enumerate(a):
		for j, y in enumerate(b):
			if np.all(x.max(0)+tol >= y.min(0)-tol) and np.all(y.max(0)+tol >= x.min(0)-tol):
				expected.add((i,j))
	assert actual == expected


def test_accelerated_contacts_match_exhaustive_narrow_phase_reference():
	rng = np.random.default_rng(2412)
	for _ in range(8):
		vertices_a = rng.normal(size=(18, 3))
		vertices_b = rng.normal(loc=.15, size=(21, 3))
		faces_a = np.arange(18).reshape(-1, 3)
		faces_b = np.arange(21).reshape(-1, 3)
		a, b = Mesh.create(vertices_a, faces_a), Mesh.create(vertices_b, faces_b)
		result = intersect_meshes(a, b, tolerance=1e-10)
		_, _, triangles_a, _, _ = _prepare_mesh(a, None, "a")
		_, _, triangles_b, _, _ = _prepare_mesh(b, None, "b")
		expected = {}
		for triangle_id_a, triangle_a in enumerate(triangles_a):
			for triangle_id_b, triangle_b in enumerate(triangles_b):
				kind, points, area, _ = _pair_intersection(
					triangle_a, triangle_b, result.tolerance, result.angular_tolerance)
				if kind not in ("none", "degenerate"):
					expected[(triangle_id_a, triangle_id_b)] = (kind, points, area)
		actual = {
			(contact.triangle_id_a, contact.triangle_id_b):
				(contact.kind, contact.point_ids, contact.area)
			for contact in result.contacts
		}
		assert set(actual) == set(expected)
		for pair, (kind, points, area) in expected.items():
			assert actual[pair][0] == kind
			assert np.isclose(actual[pair][2], area, rtol=1e-8, atol=1e-12)
			actual_points = result.points[list(actual[pair][1])]
			assert len(actual_points) == len(points)
			for point in points:
				assert np.min(np.linalg.norm(actual_points - point, axis=1)) <= 1e-8


def test_uniform_scale_translation_and_tolerance_band_reconstruction():
	base_a = np.array([[0.,0,0],[1,0,0],[0,1,0]])
	base_b = np.array([[.25,-1,-1],[.25,1,1],[.25,1,-1]])
	base_points = None
	for scale in (1e-4, 1., 1e4):
		a, b = tri(base_a * scale), tri(base_b * scale)
		r = intersect_meshes(a,b,tolerance=1e-12*scale)
		assert [c.kind for c in r.contacts] == ["segment"]
		if base_points is None:
			base_points = r.points / scale
		else:
			assert np.allclose(r.points / scale,base_points,atol=2e-7)

	a, b = tri(base_a), tri(base_a + [0,0,5e-9])
	r = intersect_meshes(a,b,tolerance=1e-8)
	assert r.contacts[0].kind == "coplanar_area"
	for contact in r.contacts:
		for point_id, (bary_a,bary_b) in zip(contact.point_ids,contact.endpoint_barycentrics):
			p=r.points[point_id]
			assert np.linalg.norm(np.asarray(bary_a) @ a.m_vertices-p) <= r.tolerance
			assert np.linalg.norm(np.asarray(bary_b) @ b.m_vertices-p) <= r.tolerance

	matrix=np.eye(4);matrix[:3,3]=[1e8,-2e8,3e8]
	r = intersect_meshes(tri(base_a),tri(base_b),transform_a=matrix,transform_b=matrix,tolerance=1e-6)
	assert len(r.segments)==1 and np.allclose(r.points[:,0],1e8+.25,atol=2e-8)


def test_different_triangle_sizes_and_thin_triangle_contact():
	vertices_a=np.array([
		[0,0,0],[1e-3,0,0],[0,1e-3,0],
		[10,0,0],[1010,0,0],[10,1000,0],
	],dtype=float)
	a=Mesh.create(vertices_a,[[0,1,2],[3,4,5]])
	vertices_b=np.array([
		[2.5e-4,-1e-3,-1e-3],[2.5e-4,1e-3,1e-3],[2.5e-4,1e-3,-1e-3],
		[260,-1,-1],[260,1,1],[260,1,-1],
	])
	b=Mesh.create(vertices_b,[[0,1,2],[3,4,5]])
	r=intersect_meshes(a,b,tolerance=1e-10)
	assert {(c.triangle_id_a,c.triangle_id_b) for c in r.contacts} == {(0,0),(1,1)}
	thin=tri([[0,0,0],[1,0,0],[.5,1e-8,0]])
	cut=tri([[.5,-1,-1],[.5,1,1],[.5,1,-1]])
	assert intersect_meshes(thin,cut,tolerance=1e-12).contacts


def _cube_mesh(offset=(0,0,0)):
	vertices=np.array([[-1,-1,-1],[1,-1,-1],[1,1,-1],[-1,1,-1],
		[-1,-1,1],[1,-1,1],[1,1,1],[-1,1,1]],dtype=float)+offset
	return Mesh.createFromPolygons(vertices,[[0,3,2,1],[4,5,6,7],[0,1,5,4],
		[1,2,6,5],[2,3,7,6],[3,0,4,7]])


def test_cube_section_and_disconnected_components_have_known_contours():
	plane=Mesh.createFromPolygons([[-5,-5,0],[5,-5,0],[5,5,0],[-5,5,0]],[[0,1,2,3]])
	cube=_cube_mesh()
	r=intersect_meshes(cube,plane)
	assert len(r.contours)==1 and r.contours[0].closed
	assert np.allclose(np.abs(r.contours[0].points[:,:2]).max(axis=0),[1,1])
	assert np.allclose(r.contours[0].points[:,2],0)
	assert np.isclose(r.contours[0].length,8)
	assert len(r.graph.components)==1 and set(r.graph.degrees)=={2}

	left,right=_cube_mesh((-3,0,0)),_cube_mesh((3,0,0))
	vertices=np.vstack((left.m_vertices,right.m_vertices))
	polygons=[np.asarray(face)+offset for offset,mesh in ((0,left),(8,right)) for face in mesh.getPolygons()]
	separated=Mesh.createFromPolygons(vertices,polygons)
	multiple=intersect_meshes(separated,plane)
	assert len(multiple.contours)==2 and all(c.closed for c in multiple.contours)
	assert np.allclose([c.length for c in multiple.contours],[8,8])
	assert len(multiple.graph.components)==2


def test_barycentrics_are_pair_specific_after_transform_and_duplicate_pairs():
	a=Mesh.create([[0,0,0],[1,0,0],[.5,1,0],[.5,-1,0]],[[0,1,2],[1,0,3]])
	b=Mesh.create([[0,0,0],[1,0,0],[.5,0,1],[.5,0,-1]],[[0,1,2],[1,0,3]])
	transform=np.eye(4);transform[:3,3]=[4,-3,8]
	r=intersect_meshes(a,b,transform_a=transform,transform_b=transform)
	assert len(r.contacts)==4 and len(r.segments)==1
	assert len(r.segments[0].triangle_pairs)==4
	faces_a=a.getTriangles();faces_b=b.getTriangles()
	va=np.asarray(a.m_vertices,dtype=np.float64)@transform[:3,:3].T+transform[:3,3]
	vb=np.asarray(b.m_vertices,dtype=np.float64)@transform[:3,:3].T+transform[:3,3]
	for segment in r.segments:
		for pair,bary_a0,bary_b0,bary_a1,bary_b1 in segment.pair_barycentrics:
			for vertex_id,bary_a,bary_b in zip(segment.vertex_ids,(bary_a0,bary_a1),(bary_b0,bary_b1)):
				point=r.points[vertex_id]
				assert np.linalg.norm(np.asarray(bary_a)@va[faces_a[pair[0]]]-point) <= r.tolerance
				assert np.linalg.norm(np.asarray(bary_b)@vb[faces_b[pair[1]]]-point) <= r.tolerance


def test_dominant_projection_barycentrics_handle_elongated_triangles():
	triangle = np.asarray([
		[0.0, 0.0, 0.0],
		[1e8, 0.0, 0.0],
		[1e8, 1e-4, 0.0],
	])
	point = np.asarray([5e7, 2.5e-5, 0.0])
	barycentric = _barycentric(point, triangle)
	assert np.all(np.isfinite(barycentric))
	assert np.linalg.norm(np.asarray(barycentric) @ triangle - point) == 0.0

	mesh_a = tri(triangle)
	mesh_b = tri([
		[5e7, -1.0, -1.0],
		[5e7, 1e-4, 1.0],
		[5e7, 1e-4, -1.0],
	])
	result = intersect_meshes(mesh_a, mesh_b, tolerance=1e-8)
	assert result.contacts and result.segments
	for segment in result.segments:
		for pair, bary_a0, bary_b0, bary_a1, bary_b1 in segment.pair_barycentrics:
			for vertex_id, bary_a in zip(segment.vertex_ids, (bary_a0, bary_a1)):
				reconstructed = np.asarray(bary_a) @ mesh_a.m_vertices[
					mesh_a.getTriangles()[pair[0]]]
				assert np.linalg.norm(reconstructed - result.points[vertex_id]) <= result.tolerance


def test_overlapping_raw_segments_are_reported_unresolved():
	segments=(
		MeshIntersectionSegment((0,1),((0,0),),((0,0),),(0,0),((1,0,0),(0,1,0)),((1,0,0),(0,1,0)),()),
		MeshIntersectionSegment((2,3),((1,1),),((0,0),),(1,1),((1,0,0),(0,1,0)),((1,0,0),(0,1,0)),()),
	)
	points=np.array([[0,0,0],[2,0,0],[1,0,0],[3,0,0]],dtype=float)
	assert _find_partial_overlaps(segments,points,1e-10)==((0,1,1.0,"partial_collinear_overlap"),)
