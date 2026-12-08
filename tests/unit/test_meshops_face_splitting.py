import numpy as np
import pytest
from scipy.spatial import Delaunay

from dpVision.mesh import Mesh
from dpVision.meshops import FaceConstraint, analyze_topology, intersect_meshes, split_mesh_faces
from dpVision.meshops.face_splitting import (
	_local_triangulation_topology_error, _local_uv_from_provenance,
	_predicate_rounding_bound, _recover_constraints,
	_remove_roundoff_boundary_slivers, _validate_component_membership,
	_validate_new_internal_edges,
)


def triangle():
	return Mesh.createFromPolygons(
		np.asarray(((0, 0, 0), (1, 0, 0), (0, 1, 0)), dtype=np.float32),
		((0, 1, 2),))


def area(mesh):
	f = mesh.getTriangles().astype(int); v = mesh.m_vertices.astype(float)
	return float(np.linalg.norm(np.cross(v[f[:, 1]]-v[f[:, 0]], v[f[:, 2]]-v[f[:, 0]]), axis=1).sum()/2)


@pytest.mark.parametrize("start,end", [
	((.2, 0, 0), (.6, .4, 0)),
	((0, 0, 0), (.25, .25, 0)),
	((.5, 0, 0), (.25, .25, 0)),
	((.2, .2, 0), (.6, .1, 0)),
])
def test_local_constraint_is_recovered_and_area_preserved(start, end):
	m = triangle(); before = m.m_vertices.copy()
	r = split_mesh_faces(m, [FaceConstraint(0, start, end)])
	assert len(r.mesh.getTriangles()) > 1
	assert abs(area(r.mesh)-.5) < 2e-7
	assert np.array_equal(m.m_vertices, before)
	assert r.report.affected_source_polygons == (0,)
	assert r.report.output_triangle_provenance


CAPTURED_BOUNDARY_UV=np.asarray((
	(0.0,0.0),
	(1.9244498284784244,6.0127692552030577e-17),
	(1.0423680108733753,2.1407063317760273),
	(1.0691429778097117,2.0757267118476554),
	(1.0133102293825329,2.0810305011903378),
),dtype=np.float64)
CAPTURED_BOUNDARY_TRIANGLES=[(1,3,0),(4,2,0),(3,4,0),(4,3,2)]
CAPTURED_BOUNDARY_EDGES={(0,1),(1,3),(2,3),(2,4),(0,4)}
CAPTURED_REQUIRED_EDGES=[(0,1),(1,3),(3,2),(2,4),(4,0),(4,3)]


@pytest.mark.parametrize("offset",[0.0,1e-14,-1e-14])
def test_captured_boundary_roundoff_sliver_is_removed_by_provenance(offset):
	points=CAPTURED_BOUNDARY_UV.copy();points[4,1]+=offset
	triangles,removed,reason=_remove_roundoff_boundary_slivers(
		points,CAPTURED_BOUNDARY_TRIANGLES,{(0,2):{0,2,4}},
		CAPTURED_REQUIRED_EDGES,CAPTURED_BOUNDARY_EDGES)
	assert reason is None
	assert [tuple(face) for face in triangles]==[
		(1,3,0),(3,4,0),(4,3,2)]
	assert len(removed)==1 and removed[0][1]==(4,2,0)
	assert removed[0][2]==(0,2)


def test_captured_boundary_sliver_removal_retains_small_valid_interior_triangle():
	triangles,removed,reason=_remove_roundoff_boundary_slivers(
		CAPTURED_BOUNDARY_UV,CAPTURED_BOUNDARY_TRIANGLES,
		{(0,2):{0,2,4}},CAPTURED_REQUIRED_EDGES,CAPTURED_BOUNDARY_EDGES)
	assert reason is None and len(removed)==1
	assert (4,3,2) in triangles
	assert abs(_triangle_area_2d(CAPTURED_BOUNDARY_UV[[4,3,2]])-0.0017429909940334326)<1e-12


def test_roundoff_boundary_sliver_is_not_removed_if_required_edge_would_be_lost():
	required=CAPTURED_REQUIRED_EDGES+[(0,2)]
	triangles,removed,reason=_remove_roundoff_boundary_slivers(
		CAPTURED_BOUNDARY_UV,CAPTURED_BOUNDARY_TRIANGLES,
		{(0,2):{0,2,4}},required,CAPTURED_BOUNDARY_EDGES)
	assert [tuple(face) for face in triangles]==CAPTURED_BOUNDARY_TRIANGLES
	assert removed and reason=="candidate removal loses a required edge"


def test_roundoff_boundary_sliver_is_not_removed_if_it_omits_a_required_point():
	proposal_boundary={(0,1),(1,3),(0,3)}
	triangles,removed,reason=_remove_roundoff_boundary_slivers(
		CAPTURED_BOUNDARY_UV,CAPTURED_BOUNDARY_TRIANGLES[:2],
		{(0,2):{0,2,4}},[(0,1),(1,3)],proposal_boundary)
	assert [tuple(face) for face in triangles]==CAPTURED_BOUNDARY_TRIANGLES[:2]
	assert removed and reason=="candidate removal omits a required point"


CAPTURED_BOUNDARY_XYZ=np.asarray((
	(78.4472427368164,-139.12681579589844,-39.259639739990234),
	(77.43063354492188,-138.8365020751953,-40.86766052246094),
	(79.63957214355469,-138.17930603027344,-41.089866638183594),
	(79.57252138163855,-138.19925474934038,-41.083121729397604),
	(79.60633393305254,-138.20571947681321,-41.03884594997022),
),dtype=np.float64)


@pytest.mark.parametrize("face_order",[(0,1,2),(2,1,0)])
def test_captured_real_mesh_boundary_triangulation_regression(face_order):
	vertices=CAPTURED_BOUNDARY_XYZ[:3]
	mesh=Mesh.createFromPolygons(vertices.astype(np.float32),(face_order,))
	result=split_mesh_faces(mesh,[FaceConstraint(
		0,CAPTURED_BOUNDARY_XYZ[4],CAPTURED_BOUNDARY_XYZ[3],
		"captured-boundary", "captured-end-4", "captured-end-3")],
		tolerance=5.007901603344122e-07)
	assert len(result.mesh.getTriangles())==3
	assert abs(area(result.mesh)-area(mesh))<2e-6
	assert all(entry[0]!="source_triangle" for entry in result.report.vertex_provenance)
	output_areas=[_triangle_area_3d(result.mesh.m_vertices[face])
		for face in result.mesh.getTriangles()]
	assert min(output_areas)>0.0017
	assert abs(min(output_areas)-0.0017429909940334326)<2e-5


def test_multiple_insertions_on_multiple_source_edges_triangulate_without_slivers():
	mesh=triangle()
	constraints=[
		FaceConstraint(0,(.2,0,0),(.2,.2,0),"edge-ab-1"),
		FaceConstraint(0,(.6,0,0),(.6,.3,0),"edge-ab-2"),
		FaceConstraint(0,(0,.4,0),(.4,.6,0),"edge-ac-bc"),
	]
	result=split_mesh_faces(mesh,constraints)
	parameters=[entry[2] for entry in result.report.vertex_provenance
		if entry[0]=="source_edge" and entry[1]==(0,1)]
	assert len(parameters)==2
	assert len(result.report.constraint_edge_chains)==len(constraints)
	assert abs(area(result.mesh)-area(mesh))<2e-7
	assert len(analyze_topology(result.mesh).components)==1


CAPTURED_SECOND_UV=np.asarray((
	(0.0,0.0),
	(8.7496227657348227e-02,-4.0753402070364559e-18),
	(-2.8287010918202860e-01,2.5095404183454580e-02),
	(2.8543520571412042e-02,-6.8478984181620024e-16),
	(2.0497883040626587e-02,4.5396958917068801e-03),
),dtype=np.float64)
CAPTURED_SECOND_XYZ=np.asarray((
	(66.60830688476562,-159.8166961669922,6.676994800567627),
	(66.59967803955078,-159.78677368164062,6.59522819519043),
	(66.6292953491211,-159.89102172851562,6.950272083282471),
	(66.60549193345295,-159.80693468242254,6.650320430196157),
	(66.60503573682463,-159.80563189275603,6.659454747126673),
),dtype=np.float64)
CAPTURED_SECOND_TRIANGLES=[(4,1,2),(0,4,2),(4,3,1),(3,4,0)]
CAPTURED_SECOND_BOUNDARY={(0,3),(1,3),(1,4),(2,4),(0,2)}
CAPTURED_SECOND_REQUIRED=[(0,3),(3,1),(1,4),(4,2),(2,0),(4,3)]


def _captured_second_provenance():
	vertices=CAPTURED_SECOND_XYZ[:3].astype(np.float32).astype(np.float64)
	parameters=[]
	for point,edge in ((CAPTURED_SECOND_XYZ[3],(0,1)),
			(CAPTURED_SECOND_XYZ[4],(1,2))):
		a,b=edge;direction=vertices[b]-vertices[a]
		parameters.append(float(np.dot(point-vertices[a],direction)/np.dot(direction,direction)))
	output=[*vertices,CAPTURED_SECOND_XYZ[3].copy(),CAPTURED_SECOND_XYZ[4].copy()]
	provenance=[("source_vertex",i) for i in range(3)]
	provenance.extend((
		("source_edge",(0,1),parameters[0]),
		("source_edge",(1,2),parameters[1]),
	))
	e1=vertices[1]-vertices[0];e2=vertices[2]-vertices[0]
	normal=np.cross(e1,e2);normal/=np.linalg.norm(normal)
	axis=e1/np.linalg.norm(e1);ay=np.cross(normal,axis)
	return vertices,np.asarray(output),provenance,vertices[0],np.column_stack((axis,ay))


def test_captured_second_fixture_provenance_uv_removes_roundoff_sliver():
	vertices,output,provenance,origin,basis=_captured_second_provenance()
	uv=_local_uv_from_provenance(vertices,np.asarray(((0,1,2),)),0,
		range(5),provenance,output,origin,basis)
	assert np.allclose(uv,CAPTURED_SECOND_UV,rtol=0,atol=2e-14)
	triangles=Delaunay(uv).simplices
	recovered=_recover_constraints(uv,triangles,CAPTURED_SECOND_REQUIRED)
	boundary_points={(0,1):{0,1,3},(1,2):{1,2,4},(0,2):{0,2}}
	clean,removed,reason=_remove_roundoff_boundary_slivers(
		uv,recovered,boundary_points,CAPTURED_SECOND_REQUIRED,CAPTURED_SECOND_BOUNDARY)
	assert reason is None and not removed
	assert len(clean)==3


def test_captured_second_old_uv_triangulation_is_a_deterministic_rejection_fixture():
	boundary_points={(0,1):{0,1,3},(1,2):{1,2,4},(0,2):{0,2}}
	old_sliver_area=2*_triangle_area_2d(CAPTURED_SECOND_UV[[4,1,2]])
	old_area_bound=64*np.finfo(float).eps*np.ptp(CAPTURED_SECOND_UV,axis=0).max()**2
	assert old_sliver_area/old_area_bound==pytest.approx(1.4164061253274445)
	unchanged,removed,reason=_remove_roundoff_boundary_slivers(
		CAPTURED_SECOND_UV,CAPTURED_SECOND_TRIANGLES,boundary_points,
		CAPTURED_SECOND_REQUIRED,CAPTURED_SECOND_BOUNDARY)
	assert unchanged==CAPTURED_SECOND_TRIANGLES
	assert not removed and reason is None
	message=_local_triangulation_topology_error(202027,5,unchanged,CAPTURED_SECOND_BOUNDARY)
	assert "missing [(1, 4), (2, 4)]" in message
	assert "unexpected [(1, 2)]" in message


@pytest.mark.parametrize("face_order",[(0,1,2),(1,0,2),(2,1,0)])
def test_captured_second_real_mesh_boundary_triangulation_regression(face_order):
	mesh=Mesh.createFromPolygons(CAPTURED_SECOND_XYZ[:3].astype(np.float32),(face_order,))
	result=split_mesh_faces(mesh,[FaceConstraint(
		0,CAPTURED_SECOND_XYZ[3],CAPTURED_SECOND_XYZ[4],"captured-second",
		"captured-second-3","captured-second-4")],
		tolerance=5.007901603344122e-07)
	assert len(result.mesh.getTriangles())==3
	assert abs(area(result.mesh)-area(mesh))<2e-6
	assert len(result.report.constraint_edge_chains)==1


def test_provenance_uv_rejects_xyz_that_disagrees_with_recorded_source_edge():
	vertices,output,provenance,origin,basis=_captured_second_provenance()
	output[3]=output[3]+np.asarray((1e-8,0,0))
	with pytest.raises(ValueError,match="disagrees with its source provenance in XYZ"):
		_local_uv_from_provenance(vertices,np.asarray(((0,1,2),)),0,
			range(5),provenance,output,origin,basis)


def test_provenance_uv_handles_mixed_boundary_and_interior_constraints():
	result=split_mesh_faces(triangle(),[
		FaceConstraint(0,(.3,0,0),(.3,.2,0),"boundary-interior"),
		FaceConstraint(0,(.55,.18,0),(.68,.22,0),"interior-interior")])
	assert any(entry[0]=="source_triangle" for entry in result.report.vertex_provenance)
	assert len(result.report.constraint_edge_chains)==2
	assert abs(area(result.mesh)-.5)<2e-7


def test_boundary_failure_diagnostic_reports_triangle_boundary_and_overconnected_edges():
	message=_local_triangulation_topology_error(
		405,5,CAPTURED_BOUNDARY_TRIANGLES,CAPTURED_BOUNDARY_EDGES)
	assert "source derived triangle 405" in message
	assert "local point count 5" in message
	assert "missing [(0, 4), (2, 4)]" in message
	assert "unexpected [(0, 2)]" in message
	assert "overconnected []" in message


def _triangle_area_2d(points):
	a=points[1]-points[0];b=points[2]-points[0]
	return abs(float(a[0]*b[1]-a[1]*b[0]))/2


def _triangle_area_3d(points):
	return float(np.linalg.norm(np.cross(points[1]-points[0],points[2]-points[0])))/2


def test_duplicate_reversed_constraint_is_deduplicated():
	r = split_mesh_faces(triangle(), [
		FaceConstraint(0, (.2, .2, 0), (.6, .2, 0), "a"),
		FaceConstraint(0, (.6, .2, 0), (.2, .2, 0), "b")])
	assert r.report.input_constraint_count == 2
	assert r.report.unique_constraint_count == 1
	assert len(r.report.constraint_edge_chains) == 2
	assert r.report.constraint_edge_chains[0][2] == tuple(reversed(r.report.constraint_edge_chains[1][2]))


def test_float64_endpoint_arrays_are_not_mutated_and_projection_is_reported():
	m=triangle()
	start=np.asarray((.3,.3,2e-10),dtype=np.float64);end=np.asarray((.6,.1,0),dtype=np.float64)
	before_start=start.copy();before_end=end.copy()
	r=split_mesh_faces(m,[FaceConstraint(0,start,end)])
	assert np.array_equal(start,before_start) and np.array_equal(end,before_end)
	assert any("adjusted by" in item for item in r.report.diagnostics)


def test_endpoint_near_triangle_corner_uses_physical_distance_association():
	r=split_mesh_faces(triangle(),[FaceConstraint(0,(5e-10,5e-10,0),(.3,.2,0))])
	assert any("endpoint 0 adjusted" in item for item in r.report.diagnostics)


def test_complete_mesh_arrays_and_polygon_connectivity_remain_unchanged():
	m=triangle();m.m_vcolors=np.asarray(((0,0,0,255),(80,0,0,255),(0,80,0,255)),dtype=np.uint8)
	m.m_vnormals=np.asarray(((0,0,1),(0,1,1),(1,0,1)),dtype=np.float32)
	m.m_fcolors=np.asarray(((4,5,6,255),),dtype=np.uint8)
	snapshot={name:np.asarray(getattr(m,name)).copy() for name in ("m_vertices","m_vcolors","m_vnormals","m_fcolors","m_fnormals","m_tcoords","m_tindices")}
	polygons=tuple(np.asarray(p).copy() for p in m.getPolygons())
	split_mesh_faces(m,[FaceConstraint(0,(.2,.2,0),(.6,.1,0))])
	for name,value in snapshot.items():assert np.array_equal(getattr(m,name),value)
	assert all(np.array_equal(a,b) for a,b in zip(m.getPolygons(),polygons))


def test_float32_storage_collapse_is_rejected_at_large_offset():
	offset=1e8
	m=Mesh.createFromPolygons(np.asarray(((offset,0,0),(offset+16,0,0),(offset,16,0)),dtype=np.float32),((0,1,2),))
	with pytest.raises(ValueError,match="storage precision"):
		split_mesh_faces(m,[FaceConstraint(0,(offset+2,2,0),(offset+2.0001,4,0))],tolerance=1e-8)


def test_preexisting_coincident_independent_component_is_preserved():
	vertices=np.asarray(((0,0,0),(1,0,0),(0,1,0),(0,0,0),(1,0,0),(0,1,0)),dtype=np.float32)
	m=Mesh.createFromPolygons(vertices,((0,1,2),(3,4,5)))
	r=split_mesh_faces(m,[FaceConstraint(0,(.2,.2,0),(.6,.1,0))])
	assert len(r.mesh.m_vertices)>=6
	assert np.array_equal(r.mesh.m_vertices[0],r.mesh.m_vertices[3])
	assert np.array_equal(r.mesh.m_vertices[1],r.mesh.m_vertices[4])
	assert np.array_equal(r.mesh.m_vertices[2],r.mesh.m_vertices[5])
	assert len(analyze_topology(r.mesh).components)==2


def test_unaffected_small_triangle_survives_large_distant_component():
	vertices=np.asarray(((0,0,0),(1,0,0),(0,1,0),(1e6,0,0),(1e6+.125,0,0),(1e6,.125,0)),dtype=np.float32)
	m=Mesh.createFromPolygons(vertices,((0,1,2),(3,4,5)))
	r=split_mesh_faces(m,[FaceConstraint(0,(.2,.2,0),(.6,.1,0))])
	assert np.array_equal(r.mesh.getPolygons()[-1],m.getPolygons()[-1])
	assert np.array_equal(r.mesh.m_vertices[3:6],m.m_vertices[3:6])


@pytest.mark.parametrize("scale",[1e-12,1.0,1e12])
def test_edge_recovery_flip_orientation_threshold_scales_with_local_geometry(scale):
	points=scale*np.asarray(((0,0),(1,0),(1,1),(0,1)),dtype=np.float64)
	initial=np.asarray(((0,1,2),(0,2,3)),dtype=np.int64)
	result=_recover_constraints(points,initial,[(1,3)])
	edges={tuple(sorted((face[i],face[(i+1)%3]))) for face in result for i in range(3)}
	assert (1,3) in edges


def test_roundoff_edge_parameter_coalescence_does_not_merge_small_distinct_points():
	scale=1e-8
	m=Mesh.createFromPolygons(np.asarray(((0,0,0),(scale,0,0),(0,scale,0),(scale,-scale,0)),dtype=np.float32),((0,1,2),(1,0,3)))
	t0=.4;t1=.400001
	r=split_mesh_faces(m,[
		FaceConstraint(0,(t0*scale,0,0),(.2*scale,.2*scale,0)),
		FaceConstraint(1,(t1*scale,0,0),(.2*scale,-.2*scale,0))],tolerance=scale*1e-12)
	parameters=[item[2] for item in r.report.vertex_provenance if item[0]=="source_edge" and item[1]==(0,1)]
	assert len(parameters)==2 and abs(parameters[1]-parameters[0])>1e-7


def test_closed_interior_loop_is_recovered_as_oriented_chains():
	m=triangle();points=[(.30+.12*np.cos(a),.30+.12*np.sin(a),0) for a in np.linspace(0,2*np.pi,7)[:-1]]
	constraints=[FaceConstraint(0,points[i],points[(i+1)%len(points)],f"loop-{i}") for i in range(len(points))]
	r=split_mesh_faces(m,constraints)
	assert len(r.report.constraint_edge_chains)==len(constraints)
	assert all(len(record[2])>=2 and record[2][0]!=record[2][-1] for record in r.report.constraint_edge_chains)
	assert abs(area(r.mesh)-area(m))<2e-7


@pytest.mark.parametrize("start,end", [
	((1.1, 0, 0), (.5, .1, 0)),
	((.2, .2, .01), (.6, .1, 0)),
	((.2, .2, 0), (.2, .2, 0)),
])
def test_invalid_constraints_are_rejected(start, end):
	with pytest.raises(ValueError):
		split_mesh_faces(triangle(), [FaceConstraint(0, start, end)])


def test_crossing_segments_are_rejected():
	with pytest.raises(ValueError, match="crossing"):
		split_mesh_faces(triangle(), [
			FaceConstraint(0, (.1, .1, 0), (.7, .1, 0)),
			FaceConstraint(0, (.2, .05, 0), (.2, .6, 0))])


def test_quad_is_represented_by_derived_triangles_when_affected():
	m = Mesh.createFromPolygons(
		np.asarray(((0, 0, 0), (1, 0, 0), (1, 1, 0), (0, 1, 0)), dtype=np.float32),
		((0, 1, 2, 3),))
	r = split_mesh_faces(m, [FaceConstraint(0, (.2, .2, 0), (.8, .2, 0))])
	assert all(len(p) == 3 for p in r.mesh.getPolygons())
	assert set(r.report.output_triangle_provenance) == {0, 1}
	assert r.polygon_old_to_new[0] == tuple(range(len(r.mesh.getPolygons())))


def test_shared_edge_insertion_propagates_to_unconstrained_neighbor():
	m = Mesh.createFromPolygons(
		np.asarray(((0, 0, 0), (1, 0, 0), (0, 1, 0), (1, 1, 0)), dtype=np.float32),
		((0, 1, 2), (1, 3, 2)))
	r = split_mesh_faces(m, [FaceConstraint(0, (.5, .5, 0), (.2, .2, 0))])
	assert set(r.report.affected_source_polygons) == {0, 1}
	assert abs(area(r.mesh)-1.) < 3e-7
	assert r.mesh.polygonCount() > 2


def test_multiple_explicit_insertions_on_shared_edge_match_both_incident_faces():
	m=Mesh.createFromPolygons(
		np.asarray(((0,0,0),(1,0,0),(0,1,0),(1,1,0)),dtype=np.float32),
		((0,1,2),(1,3,2)))
	r=split_mesh_faces(m,[
		FaceConstraint(0,(.75,.25,0),(.25,.75,0),"face-a"),
		FaceConstraint(1,(.25,.75,0),(.75,.25,0),"face-b")])
	chains=r.report.constraint_edge_chains
	assert [record[0] for record in chains]==[0,1]
	assert chains[0][2]==tuple(reversed(chains[1][2]))
	assert len(chains[0][2])==2
	assert r.report.inserted_vertex_count==2


def test_existing_edge_constraint_adds_no_vertices():
	m=triangle();r = split_mesh_faces(m, [FaceConstraint(0, (0, 0, 0), (1, 0, 0))])
	assert r.report.inserted_vertex_count == 0
	assert np.array_equal(r.mesh.getPolygons()[0],m.getPolygons()[0])
	assert (0, 1) in r.report.constraint_edge_chains[0][2] or r.report.constraint_edge_chains[0][2] == (0, 1)


def test_disconnected_and_shared_endpoint_constraints_are_supported():
	mesh=triangle()
	r=split_mesh_faces(mesh,[
		FaceConstraint(0,(.1,.1,0),(.55,.1,0)),
		FaceConstraint(0,(.1,.35,0),(.45,.35,0))])
	assert r.report.unique_constraint_count==2
	r=split_mesh_faces(mesh,[
		FaceConstraint(0,(.2,0,0),(.3,.3,0)),
		FaceConstraint(0,(.7,0,0),(.3,.3,0))])
	assert r.report.unique_constraint_count==2
	assert abs(area(r.mesh)-.5)<2e-7


def test_vertex_and_face_attributes_are_preserved_or_rejected_explicitly():
	m=triangle();m.m_vcolors=np.asarray(((0,0,0,255),(100,0,0,255),(0,100,0,255)),dtype=np.uint8)
	m.m_fcolors=np.asarray(((10,20,30,255),),dtype=np.uint8)
	r=split_mesh_faces(m,[FaceConstraint(0,(.2,.2,0),(.6,.2,0))])
	assert len(r.mesh.m_vcolors)==len(r.mesh.m_vertices)
	generated=r.report.vertex_provenance.index(next(p for p in r.report.vertex_provenance if p[0]=="source_triangle"))
	weights=np.asarray(r.report.vertex_provenance[generated][2])
	assert np.allclose(r.mesh.m_vcolors[generated],weights@np.asarray(m.m_vcolors[:3],dtype=float))
	assert len(r.mesh.m_fcolors)==len(r.mesh.getTriangles())
	m.m_tcoords=np.asarray(((0,0),(1,0),(0,1)),dtype=np.float32);m.m_tindices=np.asarray(((0,1,2),),dtype=np.uint32)
	with pytest.raises(ValueError,match="textured"):
		split_mesh_faces(m,[FaceConstraint(0,(.2,.2,0),(.6,.2,0))])
	m=triangle();m.texture=object()
	with pytest.raises(ValueError,match="textured"):
		split_mesh_faces(m,[FaceConstraint(0,(.2,.2,0),(.6,.2,0))])


def test_close_scales_use_explicit_distance_tolerance():
	scale=1e-8
	m=Mesh.createFromPolygons(np.asarray(((0,0,0),(scale,0,0),(0,scale,0)),dtype=np.float32),((0,1,2),))
	r=split_mesh_faces(m,[FaceConstraint(0,(.2*scale,.2*scale,0),(.6*scale,.1*scale,0))],tolerance=scale*1e-10)
	assert abs(area(r.mesh)-scale*scale/2)<scale*scale*1e-6


def test_many_affected_faces_keep_source_local_storage_area_validation():
	vertices=[];faces=[];constraints=[]
	for triangle_id in range(12):
		x=float(triangle_id*2);base=len(vertices)
		vertices.extend(((x,0,0),(x+1,0,0),(x,1,0)))
		faces.append((base,base+1,base+2))
		constraints.append(FaceConstraint(
			triangle_id,(x+.2,.2,0),(x+.6,.1,0)))
	mesh=Mesh.createFromPolygons(vertices,faces)
	result=split_mesh_faces(mesh,constraints)
	assert set(result.report.affected_source_polygons)==set(range(12))
	assert result.report.output_triangle_count>len(faces)
	assert area(result.mesh)==pytest.approx(area(mesh),rel=2e-7)


def test_desktop_b2_constraints_split_source_shared_edge_in_adjacent_triangles():
	from dpVision.meshops.mesh_cutting import _constraints
	from dpVision.meshops import intersect_meshes
	a=Mesh.create([[-2,-2,0],[2,-2,0],[2,2,0],[-2,2,0]],[[0,1,2],[0,2,3]])
	b=Mesh.create([[0,-3,-2],[0,4,-2],[0,4,2],[0,-3,2]],[[0,1,2],[0,2,3]])
	intersection=intersect_meshes(a,b)
	result=split_mesh_faces(a,_constraints(a,"a",intersection))
	assert result.report.inserted_vertex_count>0
	assert any(row[0]=="source_edge" for row in result.report.vertex_provenance)
	assert area(result.mesh)==pytest.approx(area(a),rel=2e-7)
	assert all(len(poly)==3 for poly in result.mesh.getPolygons())


def test_float64_predicate_roundoff_is_bounded_separately_from_storage_rounding():
	tri=np.asarray([[-2,-2,0],[2,-2,0],[2,2,0]],dtype=np.float64)
	point=np.asarray([0,0,0],dtype=np.float64)
	w2=np.linalg.lstsq(np.column_stack((tri[1]-tri[0],tri[2]-tri[0])),point-tri[0],rcond=None)[0]
	weights=np.asarray([1-w2.sum(),w2[0],w2[1]])
	lengths=np.asarray([np.linalg.norm(tri[(i+1)%3]-tri[(i+2)%3]) for i in range(3)])
	signed=weights*np.linalg.norm(np.cross(tri[1]-tri[0],tri[2]-tri[0]))/lengths
	assert np.min(signed)<0
	assert abs(float(np.dot(point-tri[0],[0,0,1])))==0
	assert np.min(signed)>=-_predicate_rounding_bound(tri,point)
	outside=point+np.asarray([0,1e-8,0])
	w2=np.linalg.lstsq(np.column_stack((tri[1]-tri[0],tri[2]-tri[0])),outside-tri[0],rcond=None)[0]
	weights=np.asarray([1-w2.sum(),w2[0],w2[1]])
	signed=weights*np.linalg.norm(np.cross(tri[1]-tri[0],tri[2]-tri[0]))/lengths
	assert np.min(signed)<-_predicate_rounding_bound(tri,outside)


def test_closed_tetrahedron_split_keeps_closed_boundary():
	m=Mesh.createFromPolygons(
		np.asarray(((0,0,0),(1,0,0),(0,1,0),(0,0,1)),dtype=np.float32),
		((0,2,1),(0,1,3),(1,2,3),(2,0,3)))
	r=split_mesh_faces(m,[FaceConstraint(0,(.2,.2,0),(.4,.4,0))])
	from dpVision.meshops import analyze_topology
	assert not analyze_topology(r.mesh).boundary_edges


def test_partial_overlapping_constraints_are_rejected():
	with pytest.raises(ValueError,match="overlapping"):
		split_mesh_faces(triangle(),[
			FaceConstraint(0,(.1,.2,0),(.7,.2,0)),
			FaceConstraint(0,(.3,.2,0),(.8,.2,0))])


def radial_nonmanifold_mesh(multiplicity, reversed_faces=()):
	vertices=[(0,0,0),(1,0,0)]
	faces=[]
	for i in range(multiplicity):
		angle=2*np.pi*i/multiplicity
		vertices.append((.4,np.cos(angle),np.sin(angle)))
		face=(0,1,i+2)
		faces.append(tuple(reversed(face)) if i in reversed_faces else face)
	return Mesh.createFromPolygons(np.asarray(vertices,dtype=np.float32),faces)


@pytest.mark.parametrize("multiplicity",[3,4,7])
@pytest.mark.parametrize("constrained_faces",[(0,),(0,1,2)])
def test_nonmanifold_edge_subdivision_preserves_incidence_and_propagates(multiplicity,constrained_faces):
	mesh=radial_nonmanifold_mesh(multiplicity,reversed_faces=(1,))
	constraints=[FaceConstraint(ti,(.3585348914231299,0,0),
		(.5*np.asarray((.3585348914231299,0,0))+.5*mesh.m_vertices[
		next(int(vertex) for vertex in mesh.getTriangles()[ti] if int(vertex)>=2)]))
		for ti in constrained_faces]
	result=split_mesh_faces(mesh,constraints)
	inserted=[i for i,provenance in enumerate(result.report.vertex_provenance)
		if provenance[0]=="source_edge" and provenance[1]==(0,1)]
	assert len(inserted)==1
	assert np.allclose(result.mesh.m_vertices[inserted[0]],(.3585348914231299,0,0),atol=1e-7)
	triangles=result.mesh.getTriangles().astype(int)
	for a,b in zip((0,*inserted),( *inserted,1)):
		incident=[int(source_ti) for face,source_ti in zip(triangles,result.report.output_triangle_provenance)
			if any(set((int(face[i]),int(face[(i+1)%3])))=={a,b} for i in range(3))]
		assert sorted(incident)==list(range(multiplicity))
	assert len(analyze_topology(result.mesh).non_manifold_edges)==2
	assert len(result.report.output_triangle_provenance)>multiplicity
	assert area(result.mesh)==pytest.approx(area(mesh),abs=3e-7)


def test_multiple_nonmanifold_edge_insertions_have_one_ordered_shared_chain():
	mesh=radial_nonmanifold_mesh(4,reversed_faces=(1,3))
	result=split_mesh_faces(mesh,[
		FaceConstraint(0,(.25,0,0),(.5*np.asarray((.25,0,0))+.5*mesh.m_vertices[2])),
		FaceConstraint(2,(.75,0,0),(.5*np.asarray((.75,0,0))+.5*mesh.m_vertices[4])),
	])
	chain=[(entry[2],vertex_id) for vertex_id,entry in enumerate(result.report.vertex_provenance)
		if entry[0]=="source_edge" and entry[1]==(0,1)]
	assert [parameter for parameter,_ in chain]==pytest.approx([.25,.75])
	assert len(set(vertex_id for _,vertex_id in chain))==2
	triangles=result.mesh.getTriangles().astype(int)
	ordered=[0,*[vertex_id for _,vertex_id in chain],1]
	for a,b in zip(ordered,ordered[1:]):
		incident=[source_ti for face,source_ti in zip(triangles,result.report.output_triangle_provenance)
			if any(set((int(face[i]),int(face[(i+1)%3])))=={a,b} for i in range(3))]
		assert sorted(incident)==[0,1,2,3]


def test_constraint_on_existing_nonmanifold_edge_propagates_to_unconstrained_faces():
	mesh=radial_nonmanifold_mesh(4)
	result=split_mesh_faces(mesh,[FaceConstraint(0,(.4,0,0),(.4,.2,0))])
	assert result.report.affected_source_polygons==tuple(range(4))
	assert sorted(result.report.output_triangle_provenance).count(1)>1
	assert sorted(result.report.output_triangle_provenance).count(2)>1
	assert sorted(result.report.output_triangle_provenance).count(3)>1


def test_unrelated_nonmanifold_component_is_unchanged_by_local_subdivision():
	mesh=Mesh.createFromPolygons(
		np.asarray(((0,0,0),(1,0,0),(0,1,0),(2,0,0),(3,0,0),(2.5,1,0),(2.5,-1,0),(2.5,0,1)),dtype=np.float32),
		((0,1,2),(3,4,5),(4,3,6),(3,4,7)))
	result=split_mesh_faces(mesh,[FaceConstraint(0,(.2,.2,0),(.6,.1,0))])
	assert (3,4) in analyze_topology(result.mesh).non_manifold_edges
	assert result.report.output_polygon_provenance[-3:]==(1,2,3)


def test_missing_output_sheet_is_rejected_by_source_edge_chain_validation(monkeypatch):
	vertices=((0,0,0),(1,0,0),(0,1,0),(2,0,0),(3,0,0),(2.4,1,0),(2.4,-1,0),(2.4,0,1))
	mesh=Mesh.createFromPolygons(np.asarray(vertices,dtype=np.float32),
		((0,1,2),(3,4,5),(4,3,6),(3,4,7)))
	original_set_polygons=Mesh.setPolygons
	def omit_final_polygon(self, polygons):
		original_set_polygons(self, polygons[:-1])
	monkeypatch.setattr(Mesh,"setPolygons",omit_final_polygon)
	with pytest.raises(ValueError,match="source edge chain .* changed incident source triangles"):
		split_mesh_faces(mesh,[FaceConstraint(0,(.2,.2,0),(.6,.1,0))])


def test_generated_internal_edge_requires_same_source_and_opposite_directions():
	_validate_new_internal_edges({(1,2):[(4,1),(4,-1)]})
	with pytest.raises(ValueError,match="new internal output edge"):
		_validate_new_internal_edges({(1,2):[(4,1),(5,-1)]})
	with pytest.raises(ValueError,match="new internal output edge"):
		_validate_new_internal_edges({(1,2):[(4,1),(4,1)]})


def test_component_validation_rejects_joined_or_split_source_membership():
	with pytest.raises(ValueError,match="joins distinct source components"):
		_validate_component_membership(((0,1),(2,3)),((0,1,2,3),),(0,1,2,3))
	with pytest.raises(ValueError,match="does not preserve its source component membership"):
		_validate_component_membership(((0,1),(2,3)),((0,),(1,),(2,3)),(0,1,2,3))


def test_affected_quad_derived_diagonal_is_shared():
	m=Mesh.createFromPolygons(
		np.asarray(((0,0,0),(1,0,0),(1,1,0),(0,1,0)),dtype=np.float32),((0,1,2,3),))
	r=split_mesh_faces(m,[FaceConstraint(0,(.2,.2,0),(.8,.8,0))])
	assert abs(area(r.mesh)-1.)<3e-7
	assert all(len(row)==3 for row in r.mesh.getPolygons())


def test_unaffected_polygon_type_and_provenance_are_preserved():
	m=Mesh.createFromPolygons(
		np.asarray(((0,0,0),(1,0,0),(1,1,0),(0,1,0),(2,0,0),(2,1,0)),dtype=np.float32),
		((0,1,2,3),(1,4,5)))
	r=split_mesh_faces(m,[FaceConstraint(0,(.2,.2,0),(.8,.2,0))])
	assert tuple(map(len,r.mesh.getPolygons()))[-1]==3
	assert r.mesh.getPolygons()[-1].tolist()==[1,4,5]
	assert r.report.output_polygon_provenance[-1]==1


def test_results_are_deterministic_and_constraint_chains_are_output_edges():
	m=triangle();c=[FaceConstraint(0,(.2,.2,0),(.6,.2,0))]
	a=split_mesh_faces(m,c);b=split_mesh_faces(m,c)
	assert np.array_equal(a.mesh.m_vertices,b.mesh.m_vertices)
	assert np.array_equal(a.mesh.getTriangles(),b.mesh.getTriangles())
	chain=a.report.constraint_edge_chains[0][2]
	assert chain[0] != chain[-1]
	edges={tuple(sorted((int(f[i]),int(f[(i+1)%3])))) for f in a.mesh.getTriangles() for i in range(3)}
	assert all(tuple(sorted(pair)) in edges for pair in zip(chain,chain[1:]))


def test_pair_specific_intersection_barycentrics_drive_subdivision():
	a=Mesh.createFromPolygons(np.asarray(((-1,-1,0),(1,-1,0),(0,1,0)),dtype=np.float32),((0,1,2),))
	b=Mesh.createFromPolygons(np.asarray(((0,-.5,-1),(0,.5,-1),(0,0,1)),dtype=np.float32),((0,1,2),))
	hit=intersect_meshes(a,b)
	assert not hit.ambiguous_pairs and not hit.ambiguous_endpoint_associations
	assert not hit.unresolved_graph_configurations and not hit.coplanar_contacts
	c=[]
	for contact in hit.contacts:
		if contact.kind=="segment":
			points=[np.asarray(pair[0])@a.m_vertices[a.getTriangles()[contact.triangle_id_a]] for pair in contact.endpoint_barycentrics]
			c.append(FaceConstraint(contact.triangle_id_a,tuple(points[0]),tuple(points[1]),
				start_identity=contact.point_ids[0],end_identity=contact.point_ids[1]))
	assert c
	r=split_mesh_faces(a,c)
	assert r.report.unique_constraint_count==1
	assert abs(area(r.mesh)-area(a))<2e-7


def test_intersection_graph_endpoint_ids_drive_pair_specific_subdivision():
	a=Mesh.create([[0,0,0],[1,0,0],[.5,1,0],[.5,-1,0]],[[0,1,2],[1,0,3]])
	b=Mesh.create([[0,0,0],[1,0,0],[.5,0,1],[.5,0,-1]],[[0,1,2],[1,0,3]])
	hit=intersect_meshes(a,b)
	assert len(hit.segments)==1 and len(hit.segments[0].pair_barycentrics)==4
	constraints_a=[];constraints_b=[]
	for segment in hit.segments:
		for pair,bary_a0,bary_b0,bary_a1,bary_b1 in segment.pair_barycentrics:
			ta,tb=pair
			start_a,end_a=bary_a0@a.m_vertices[a.getTriangles()[ta]],bary_a1@a.m_vertices[a.getTriangles()[ta]]
			start_b,end_b=bary_b0@b.m_vertices[b.getTriangles()[tb]],bary_b1@b.m_vertices[b.getTriangles()[tb]]
			start_id,end_id=segment.vertex_ids
			constraints_a.append(FaceConstraint(ta,start_a,end_a,(segment.vertex_ids,pair),start_id,end_id))
			constraints_b.append(FaceConstraint(tb,start_b,end_b,(segment.vertex_ids,pair),start_id,end_id))
	result_a=split_mesh_faces(a,constraints_a)
	result_b=split_mesh_faces(b,constraints_b)
	assert result_a.report.input_constraint_count==4
	assert result_b.report.input_constraint_count==4
	assert result_a.report.inserted_vertex_count==0
	assert result_b.report.inserted_vertex_count==0


def test_endpoint_identity_canonicalizes_roundoff_references_within_triangle():
	mesh=triangle()
	shared=np.asarray((.2,.2,0),dtype=np.float64)
	perturbed=shared+np.asarray((4e-14,-3e-14,0))
	constraints=[
		FaceConstraint(0,shared,(.65,.1,0),"left",41,None),
		FaceConstraint(0,perturbed,(.1,.65,0),"up",41,None),
	]
	result=split_mesh_faces(mesh,constraints)
	identity_points=[entry for entry in result.report.vertex_provenance
		if entry[0]=="source_triangle" and np.allclose(entry[2],(.6,.2,.2),atol=1e-12)]
	assert len(identity_points)==1


def test_roundoff_shared_endpoint_without_identity_remains_ambiguous():
	shared=np.asarray((.2,.2,0),dtype=np.float64)
	perturbed=shared+np.asarray((4e-14,-3e-14,0))
	with pytest.raises(ValueError,match="ambiguous constraint endpoint"):
		split_mesh_faces(triangle(),[
			FaceConstraint(0,shared,(.65,.1,0)),
			FaceConstraint(0,perturbed,(.1,.65,0)),
		])


def test_distinct_endpoint_identities_do_not_merge_nearby_points():
	shared=np.asarray((.2,.2,0),dtype=np.float64)
	perturbed=shared+np.asarray((4e-14,-3e-14,0))
	with pytest.raises(ValueError,match="ambiguous constraint endpoint"):
		split_mesh_faces(triangle(),[
			FaceConstraint(0,shared,(.65,.1,0),start_identity="vertex-a"),
			FaceConstraint(0,perturbed,(.1,.65,0),start_identity="vertex-b"),
		])


def test_distinct_endpoint_identities_at_exact_same_coordinate_are_rejected():
	point=(.2,.2,0)
	with pytest.raises(ValueError,match="distinct endpoint identities"):
		split_mesh_faces(triangle(),[
			FaceConstraint(0,point,(.65,.1,0),start_identity="left"),
			FaceConstraint(0,point,(.1,.65,0),start_identity="right"),
		])


def test_same_endpoint_identity_rejects_inconsistent_coordinates():
	with pytest.raises(ValueError,match="inconsistent coordinates"):
		split_mesh_faces(triangle(),[
			FaceConstraint(0,(.2,.2,0),(.65,.1,0),start_identity=7),
			FaceConstraint(0,(.2+2e-6,.2,0),(.1,.65,0),start_identity=7),
		],tolerance=1e-6)


def test_same_endpoint_identity_rejects_distinct_coincident_source_features():
	mesh=Mesh.createFromPolygons(
		np.asarray(((0,0,0),(1,0,0),(0,1,0),(0,0,0),(1,0,0),(0,1,0)),dtype=np.float32),
		((0,1,2),(3,4,5)))
	with pytest.raises(ValueError,match="incompatible source-feature associations"):
		split_mesh_faces(mesh,[
			FaceConstraint(0,(.2,.2,0),(.65,.1,0),start_identity="same"),
			FaceConstraint(1,(.2,.2,0),(.1,.65,0),start_identity="same"),
		])


def test_four_face_nonmanifold_identity_shares_roundoff_perturbed_edge_point():
	mesh=radial_nonmanifold_mesh(4,reversed_faces=(1,3))
	constraints=[]
	for ti in range(4):
		third=next(int(v) for v in mesh.getTriangles()[ti] if int(v)>=2)
		perturb=np.asarray((0,(ti-1.5)*1e-14,0))
		point=np.asarray((.3585348914231299,0,0))+perturb
		interior=.5*np.asarray((.3585348914231299,0,0))+.5*mesh.m_vertices[third]
		constraints.append(FaceConstraint(ti,point,interior,ti,900,1000+ti))
	result=split_mesh_faces(mesh,constraints)
	shared=[(vertex_id,entry) for vertex_id,entry in enumerate(result.report.vertex_provenance)
		if entry[0]=="source_edge" and entry[1]==(0,1)]
	assert len(shared)==1
	assert shared[0][1][2]==pytest.approx(.3585348914231299,abs=1e-14)
	for a,b in ((0,shared[0][0]),(shared[0][0],1)):
		incident=[source_id for face,source_id in zip(result.mesh.getTriangles(),result.report.output_triangle_provenance)
			if any(set((int(face[i]),int(face[(i+1)%3])))=={a,b} for i in range(3))]
		assert sorted(incident)==[0,1,2,3]


def test_distinct_endpoint_identities_on_incident_faces_do_not_share_edge_vertex():
	mesh=radial_nonmanifold_mesh(3)
	third0=mesh.m_vertices[2]
	third1=mesh.m_vertices[3]
	with pytest.raises(ValueError,match="distinct endpoint identities resolve"):
		split_mesh_faces(mesh,[
			FaceConstraint(0,(.35,0,0),.5*np.asarray((.35,0,0))+.5*third0,start_identity="graph-a"),
			FaceConstraint(1,(.35+4e-15,0,0),.5*np.asarray((.35,0,0))+.5*third1,start_identity="graph-b"),
		])


def test_endpoint_identity_on_non_axis_edge_with_offset_and_reordered_constraints():
	base=np.asarray((10.,-20.,40.))
	direction=np.asarray((3.,4.,1.));direction/=np.linalg.norm(direction)
	u=np.asarray((-4.,3.,0.));u/=np.linalg.norm(u)
	v=np.cross(direction,u)
	vertices=[base,base+5*direction]
	faces=[]
	for angle in range(4):
		phase=angle*np.pi/2
		vertices.append(base+2*direction+np.cos(phase)*u+np.sin(phase)*v)
		faces.append((0,1,angle+2))
	mesh=Mesh.createFromPolygons(np.asarray(vertices,dtype=np.float32),faces)
	a,b=mesh.m_vertices[:2].astype(np.float64)
	point=a+.37*(b-a)
	constraints=[]
	for ti in (0,1,2,3):
		third=mesh.m_vertices[ti+2].astype(np.float64)
		perturb=np.asarray((ti*1e-14,-ti*2e-14,ti*3e-14))
		constraints.append(FaceConstraint(ti,point+perturb,.5*point+.5*third,ti,500,600+ti))
	forward=split_mesh_faces(mesh,constraints)
	reverse=split_mesh_faces(mesh,list(reversed(constraints)))
	forward_points=sorted(tuple(np.round(row,10)) for row in forward.mesh.m_vertices[len(mesh.m_vertices):])
	reverse_points=sorted(tuple(np.round(row,10)) for row in reverse.mesh.m_vertices[len(mesh.m_vertices):])
	assert forward_points==reverse_points
	assert np.allclose(area(forward.mesh),area(mesh),rtol=2e-6)
