import numpy as np

from dpVision.mesh import Mesh
from dpVision.meshops import (
	apply_boundary_patch, propose_boundary_patch, validate_boundary_patch,
)


def mesh(vertices, faces):
	return Mesh.createFromPolygons(np.asarray(vertices, dtype=np.float32), faces)


def test_explicit_triangle_is_read_only_and_applies_detached():
	source = mesh([[0,0,0],[1,0,0],[0,1,0],[0,0,1]], [[0,1,2]])
	before = np.array(source.m_vertices, copy=True)
	proposal = propose_boundary_patch(source, vertices=(1,0,3))
	assert proposal.triangles == ((1,0,3),)
	assert validate_boundary_patch(source, proposal).valid
	result = apply_boundary_patch(source, proposal)
	assert source.polygonCount() == 1
	assert np.array_equal(source.m_vertices, before)
	assert result.combined.polygonCount() == 2
	assert result.patch.polygonCount() == 1
	assert result.combined.parent is None


def test_nonplanar_corner_works_without_plane_assumption():
	source = mesh([[0,0,0],[1,0,0],[0,1,0],[0,0,1]],
		[[0,1,3],[1,2,3],[2,0,3]])
	proposal = propose_boundary_patch(source, edges=((0,1),(1,2)))
	assert proposal.triangles == ((1,0,2),)
	assert validate_boundary_patch(source, proposal).valid


def test_planar_corner_and_component_merge_intent():
	source = mesh([[0,0,0],[1,1,0],[2,0,0],[2,2,0],[0,2,0]],
		[[0,1,4],[1,3,4],[1,2,3]])
	proposal = propose_boundary_patch(source, edges=((0,1),(1,2)))
	assert validate_boundary_patch(source, proposal).valid
	separate = mesh([[0,0,0],[1,0,0],[0,1,0],
		[3,2,0],[4,2,0],[3,3,0]], [[0,1,2],[3,4,5]])
	merge = propose_boundary_patch(separate, vertices=(1,0,3))
	assert "UNINTENDED_COMPONENT_MERGE" in {
		d.code for d in validate_boundary_patch(separate, merge).diagnostics}
	merge = propose_boundary_patch(separate, vertices=(1,0,3), allow_component_merge=True)
	assert "UNINTENDED_COMPONENT_MERGE" not in {
		d.code for d in validate_boundary_patch(separate, merge).diagnostics}


def test_closing_small_hole_is_valid():
	source = mesh([[0,0,0],[1,0,0],[0,1,0],[0,0,1]],
		[[0,1,3],[1,2,3],[2,0,3]])
	proposal = propose_boundary_patch(source, vertices=(1,0,2))
	assert validate_boundary_patch(source, proposal).valid
	assert apply_boundary_patch(source, proposal).combined.polygonCount() == 4


def test_invalid_winding_and_nonmanifold_edge_are_diagnosed():
	source = mesh([[0,0,0],[1,0,0],[0,1,0],[0,0,1]], [[0,1,2]])
	wrong = propose_boundary_patch(source, vertices=(0,1,3))
	assert "INVALID_WINDING" in {d.code for d in validate_boundary_patch(source, wrong).diagnostics}
	three = mesh([[0,0,0],[1,0,0],[0,1,0],[0,-1,0],[0,0,1]],
		[[0,1,2],[1,0,3]])
	proposal = propose_boundary_patch(three, vertices=(1,0,4))
	assert "NON_MANIFOLD_EDGE" in {d.code for d in validate_boundary_patch(three, proposal).diagnostics}


def test_duplicate_face_intersection_and_bad_selection_are_reported():
	source = mesh([[0,0,0],[1,0,0],[0,1,0],[0,0,1]], [[0,1,2]])
	duplicate = propose_boundary_patch(source, vertices=(0,1,2))
	assert "DUPLICATE_FACE" in {d.code for d in validate_boundary_patch(source, duplicate).diagnostics}
	bad = propose_boundary_patch(source, vertices=(0,1,20))
	assert not validate_boundary_patch(source, bad).valid
	assert "INVALID_SELECTION" in {d.code for d in bad.diagnostics}


def test_intersecting_candidate_and_poor_quality_are_measured():
	source = mesh([[0,0,0],[1,0,0],[0,1,0], [0.3,0.3,-1],[0.3,0.3,1],[0.8,0.3,0]],
		[[3,4,5]])
	proposal = propose_boundary_patch(source, vertices=(0,1,2))
	assert "SELF_INTERSECTION" in {d.code for d in validate_boundary_patch(source, proposal).diagnostics}
	poor = mesh([[0,0,0],[10,0,0],[0,1,0],[0.01,-0.001,0]], [[0,1,2]])
	q = validate_boundary_patch(poor, propose_boundary_patch(poor, vertices=(1,0,3)))
	assert q.valid
	assert dict(q.quality)["minimum_angle_degrees"] < 1


def test_coplanar_shared_edge_overlap_rejected_and_contact_allowed():
	# Vertex 3 lies inside the source face, so the shared edge is not the only contact.
	overlap_mesh = mesh([[0,0,0],[1,0,0],[0,1,0],[0.2,0.2,0]], [[0,1,2]])
	overlap = propose_boundary_patch(overlap_mesh, vertices=(0,1,3))
	assert "SELF_INTERSECTION" in {
		item.code for item in validate_boundary_patch(overlap_mesh, overlap).diagnostics}
	outside = mesh([[0,0,0],[1,0,0],[0,1,0],[0.5,-1,0]], [[0,1,2]])
	contact = propose_boundary_patch(outside, vertices=(1,0,3))
	assert validate_boundary_patch(outside, contact).valid


def test_shared_vertex_does_not_hide_coplanar_or_transverse_intersection():
	cases = (
		(
			[[0,0,0],[2,0,0],[0,2,0], [1,0,0],[0,1,0],[1,1,0]],
			[[0,1,2],[3,5,4]],
		),
		(
			[[0,0,0],[2,0,0],[0,2,0], [1,0,-1],[1,2,1],[2,2,0]],
			[[0,1,2],[3,5,4]],
		),
	)
	for vertices, faces in cases:
		source = mesh(vertices, faces)
		proposal = propose_boundary_patch(source, triangles=(0,3,4), allow_component_merge=True)
		result = validate_boundary_patch(source, proposal)
		assert "SELF_INTERSECTION" in {item.code for item in result.diagnostics}


def test_proposed_triangles_are_checked_against_each_other():
	source = mesh(
		[[-1,0,0],[1,0,0],[0,-1,0],[0,1,0],
		 [0,-1,-1],[0,1,-1],[0,0,1],[1,0,-1]],
		[[0,1,2],[4,7,5]],
	)
	proposal = propose_boundary_patch(source, triangles=((1,0,3),(4,5,6)))
	result = validate_boundary_patch(source, proposal)
	assert any(item.code == "SELF_INTERSECTION" and
		"proposed triangles" in item.message for item in result.diagnostics)


def test_face_indexed_attributes_are_explicitly_unsupported():
	source = mesh([[0,0,0],[1,0,0],[0,1,0],[0,0,1]], [[0,1,2]])
	source.m_fcolors = np.zeros((1,4), dtype=np.uint8)
	proposal = propose_boundary_patch(source, vertices=(1,0,3))
	result = validate_boundary_patch(source,proposal)
	assert result.status == "unsupported"
	assert "UNSUPPORTED_ATTRIBUTES" in {d.code for d in result.diagnostics}


def test_two_sequential_operations_compose():
	source = mesh([[0,0,0],[1,0,0],[0,1,0],[0,0,1],
		[3,0,0],[4,0,0],[3,1,0],[3,0,1]], [[0,1,2],[4,5,6]])
	p1 = propose_boundary_patch(source, vertices=(1,0,3))
	r1 = apply_boundary_patch(source,p1)
	p2 = propose_boundary_patch(r1.combined, vertices=(5,4,7))
	r2 = apply_boundary_patch(r1.combined,p2)
	assert r2.combined.polygonCount() == 4
	assert source.polygonCount() == 2
