import copy
import pickle

import numpy as np
import pytest

from dpVision.volumeGeometry import (
	GeometryError, GeometryKind, RegularGridGeometry, SliceGeometry, SliceStackGeometry,
	UnsupportedGeometryError, classify_slice_stack,
	compose_intrinsic_affine, grids_congruent,
)


def test_regular_affine_landmarks_metric_gradient_and_reflection():
	a = np.array([[.7, .18, .24], [0., 1.3, -.16], [0., 0., -2.4]])
	o = np.array([120000.25, -89000.5, 72000.75])
	g = RegularGridGeometry((8, 6, 5), o, a)
	i = np.array([[4., 3., 7.]])
	assert np.allclose(g.index_to_local(i), o + a @ i[0], rtol=0., atol=1e-10)
	assert np.allclose(g.local_to_index(g.index_to_local(i)), i, rtol=0., atol=1e-10)
	assert np.linalg.det(a) < 0
	assert np.allclose(g.metric, a.T @ a, rtol=0., atol=1e-14)
	grad = np.array([[1., 2., 3.]])
	assert np.allclose(g.transform_gradient(grad), grad @ np.linalg.inv(a), rtol=0., atol=1e-14)
	assert g.cell_volume == pytest.approx(abs(np.linalg.det(a)))
	assert g.perpendicular_slice_separation == pytest.approx(abs(a[:, 2] @ g.slice_normal))


def test_rotation_orthogonal_classification_and_cell_domains():
	theta = .61
	r = np.array([[np.cos(theta), -np.sin(theta), 0.], [np.sin(theta), np.cos(theta), 0.], [0., 0., 1.]])
	g = RegularGridGeometry((2, 3, 4), np.zeros(3), r @ np.diag([.7, 1.3, 2.4]))
	assert g.kind is GeometryKind.G1
	assert g.sample_corners.shape == (8, 3)
	assert g.cell_corners.shape == (8, 3)
	assert np.allclose(g.sample_bounds[:, 2], [0., 2.4], rtol=0., atol=1e-14)
	assert np.allclose(g.cell_bounds[:, 2], [-1.2, 3.6], rtol=0., atol=1e-14)


def test_acquisition_thickness_is_independent_of_layer_step_and_empty_bounds():
	g = RegularGridGeometry((2, 2, 2), np.zeros(3), np.diag([1., 1., 3.]), 1.1)
	assert g.acquisition_slice_thickness_mm.tolist() == [1.1, 1.1]
	assert g.acquisition_bounds[1, 2] == pytest.approx(3.55)
	empty = RegularGridGeometry((0, 3, 4), np.zeros(3), np.eye(3))
	assert empty.sample_bounds is None and empty.cell_bounds is None
	assert empty.acquisition_bounds is None


def test_single_slice_and_slice_inverse_rejects_off_plane():
	g = RegularGridGeometry((1, 3, 4), [2., 3., 4.], np.diag([.5, 2., 3.]))
	s = g.slice_geometry(0)
	p = s.slice_index_to_local(np.array([[2., 1.]]))
	assert np.allclose(s.local_to_slice_index(p), [[2., 1.]])
	with pytest.raises(GeometryError, match="off the slice plane"):
		s.local_to_slice_index(p + [0., 0., .1])


@pytest.mark.parametrize("matrix", [np.zeros((3, 3)), np.diag([1., 1., 1e-14]), np.full((3, 3), np.nan)])
def test_invalid_regular_affines_rejected(matrix):
	with pytest.raises(GeometryError):
		RegularGridGeometry((2, 2, 2), np.zeros(3), matrix)


def test_inputs_are_copied_and_public_arrays_cannot_be_made_writeable():
	o = np.array([1., 2., 3.]); a = np.eye(3)
	g = RegularGridGeometry((2, 2, 2), o, a)
	o[0] = 100.; a[0, 0] = 100.
	assert g.origin_xyz[0] == 1. and g.matrix_xyz[0, 0] == 1.
	with pytest.raises(ValueError):
		g.matrix_xyz.setflags(write=True)
	view = g.matrix_xyz
	view.shape = (9,)
	view.dtype = np.uint8
	assert g.matrix_xyz.shape == (3, 3) and g.matrix_xyz.dtype == np.float64
	assert copy.copy(g) is g and copy.deepcopy(g) is g


def test_all_persisted_array_views_cannot_mutate_internal_ndarray_metadata():
	regular = RegularGridGeometry((2,2,2), [1.,2.,3.], np.eye(3), [1.,2.])
	stack = SliceStackGeometry((2,2,2), [[0.,0.,0.],[0.,0.,1.]], [1.,0.,0.], [0.,1.,0.], [1.,2.])
	slice_value = stack.slice_geometry(0)
	for geometry, field in ((regular,"origin_xyz"),(regular,"matrix_xyz"),
			(regular,"acquisition_slice_thickness_mm"),(stack,"origins_xyz"),
			(stack,"step_x_xyz"),(stack,"step_y_xyz"),(stack,"acquisition_slice_thickness_mm"),
			(slice_value,"origin_xyz"),(slice_value,"step_x_xyz"),(slice_value,"step_y_xyz")):
		view = getattr(geometry, field)
		original_shape = view.shape
		if view.size:
			view.shape = (view.size,)
			view.dtype = np.uint8
			assert getattr(geometry, field).shape == original_shape
			assert getattr(geometry, field).dtype == np.float64
			if isinstance(view.base, np.ndarray):
				view.base.shape = (view.base.size,)
				assert getattr(geometry, field).shape == original_shape
		assert copy.deepcopy(geometry) is geometry


def _stack(z, *, sx=None):
	z = np.asarray(z, dtype=float)
	return SliceStackGeometry((len(z), 3, 4), np.column_stack((np.zeros(len(z)), np.zeros(len(z)), z)),
		np.tile([1., 0., 0.], (len(z), 1)) if sx is None else sx,
		np.tile([0., 1., 0.], (len(z), 1)))


def test_classifier_fits_all_layers_and_preserves_candidate_and_source():
	regular = classify_slice_stack(_stack([0., 1., 2., 3.]))
	assert regular.kind is GeometryKind.G1 and regular.candidate is not None
	assert regular.orthogonality_tolerance == pytest.approx(1e-10)
	assert regular.relative_singular_value_tolerance == pytest.approx(1e-12)
	assert regular.candidate.provenance.value == "inferred"
	assert classify_slice_stack(_stack([0., 1., 2., 4., 5.])).kind is GeometryKind.G3
	interior = classify_slice_stack(_stack([0., 1., 2.2, 3.]))
	assert interior.kind is GeometryKind.G3
	assert interior.max_position_residual_mm > 0


@pytest.mark.parametrize("z", [[0., 1., 1., 2.], [0., 2., 1., 3.]])
def test_duplicate_and_nonmonotonic_positions_are_ambiguous(z):
	assert classify_slice_stack(_stack(z)).kind is GeometryKind.AMBIGUOUS


def test_classifier_detects_inplane_change_and_single_incomplete():
	sx = np.tile([1., 0., 0.], (3, 1)); sx[-1] = [1.01, 0., 0.]
	assert classify_slice_stack(_stack([0., 1., 2.], sx=sx)).kind is GeometryKind.G4
	assert classify_slice_stack(_stack([0.])).kind is GeometryKind.INCOMPLETE
	assert classify_slice_stack(None).kind is GeometryKind.UNKNOWN


@pytest.mark.parametrize("zstep", [1., -1.])
def test_classifier_accepts_descending_stack_and_sheared_regular_grid(zstep):
	stack = _stack(np.arange(4.) * zstep)
	result = classify_slice_stack(stack)
	assert result.kind is GeometryKind.G1
	assert result.candidate.matrix_xyz[2, 2] == pytest.approx(zstep)
	for shear in (.25, -.25):
		regular = RegularGridGeometry((3,4,5), np.zeros(3), np.array([[1.,0.,shear],[0.,2.,0.],[0.,0.,3.]]))
		assert regular.kind is GeometryKind.G2
	# A tilted slice step is classified from the full stack as G2.
	origins = np.column_stack((np.arange(4.)*.25, np.zeros(4), np.arange(4.)*2.))
	sheared_stack = SliceStackGeometry((4,3,4), origins,
		np.tile([1.,0.,0.],(4,1)), np.tile([0.,1.,0.],(4,1)))
	assert classify_slice_stack(sheared_stack).kind is GeometryKind.G2


def test_interior_rotation_and_position_outlier_are_not_hidden_by_matching_endpoints():
	origins = np.column_stack((np.zeros(5), np.zeros(5), np.arange(5.)))
	sx = np.tile([1.,0.,0.], (5,1)); sy = np.tile([0.,1.,0.], (5,1))
	theta = .02
	sx[2] = [np.cos(theta), np.sin(theta), 0.]
	sy[2] = [-np.sin(theta), np.cos(theta), 0.]
	origins[2,0] = .2
	stack = SliceStackGeometry((5,3,4), origins, sx, sy)
	result = classify_slice_stack(stack)
	assert result.kind is GeometryKind.G4
	assert result.max_fitted_sample_corner_displacement_mm is not None
	assert result.max_fitted_sample_corner_displacement_mm > result.max_position_residual_mm
	assert np.array_equal(stack.origins_xyz[[0,-1]], origins[[0,-1]])


@pytest.mark.parametrize("directions", [
	([[1.,0.,0.],[np.cos(.2),0.,np.sin(.2)],[1.,0.,0.]], [[0.,1.,0.],[0.,1.,0.],[0.,1.,0.]]),
	([[1.,0.,0.],[-1.,0.,0.],[1.,0.,0.]], [[0.,1.,0.],[0.,1.,0.],[0.,1.,0.]]),
])
def test_g4_variable_or_opposing_normals_do_not_require_common_monotonic_axis(directions):
	sx, sy = (np.asarray(v) for v in directions)
	origins = np.array([[0.,0.,0.],[2.,1.,1.],[4.,2.,.5]])
	stack = SliceStackGeometry((3,3,4), origins, sx, sy)
	result = classify_slice_stack(stack)
	assert result.kind is GeometryKind.G4
	assert np.array_equal(stack.origins_xyz, origins)
	assert result.max_position_residual_mm is not None


def test_opposing_normals_with_degenerate_average_remain_valid_g4():
	stack = SliceStackGeometry((2,2,2),[[0.,0.,0.],[0.,0.,0.]],
		[[1.,0.,0.],[-1.,0.,0.]],[[0.,1.,0.],[0.,1.,0.]])
	normals = np.cross(stack.step_x_xyz,stack.step_y_xyz)
	assert np.linalg.norm(normals.mean(axis=0)) == 0.
	assert classify_slice_stack(stack).kind is GeometryKind.G4


def test_varying_inplane_sampling_is_g4_before_nonmonotonic_order_check():
	origins = np.array([[0.,0.,0.],[0.,0.,2.],[0.,0.,1.]])
	sx = np.tile([1.,0.,0.],(3,1)); sx[1,0] = 2.
	stack = SliceStackGeometry((3,2,2),origins,sx,np.tile([0.,1.,0.],(3,1)))
	assert classify_slice_stack(stack).kind is GeometryKind.G4


def test_stack_ownership_bounds_and_unsupported_cell_model():
	z = np.array([0., 2.]); stack = _stack(z)
	z[:] = 99.
	assert stack.origins_xyz[:, 2].tolist() == [0., 2.]
	assert stack.sample_bounds[1, 2] == 2.
	with pytest.raises(UnsupportedGeometryError):
		_ = stack.cell_bounds


@pytest.mark.parametrize("shape", [(0,3,4),(2,0,4),(2,3,0)])
def test_empty_slice_stack_has_no_sample_or_acquisition_bounds(shape):
	n = shape[0]
	stack = SliceStackGeometry(shape, np.zeros((n,3)), [1.,0.,0.], [0.,1.,0.], np.ones(n))
	assert stack.sample_corners.shape == (0,3)
	assert stack.sample_bounds is None
	assert stack.acquisition_bounds is None


@pytest.mark.parametrize("shape", [(0,3,4),(2,0,4),(2,3,0)])
def test_regular_acquisition_bounds_follow_zyx_shape(shape):
	g = RegularGridGeometry(shape, np.zeros(3), np.array([[1.,.2,.3],[0.,2.,.4],[0.,0.,3.]]), 1.)
	assert g.acquisition_bounds is None
	if shape[0] > 0:
		assert g.slice_geometry(0).shape_yx == shape[1:]




@pytest.mark.parametrize("shape,sx,sy", [
	((2,3,1), [[1.,0.,0.],[2.,0.,0.]], [[0.,1.,0.],[0.,1.,0.]]),
	((2,1,3), [[1.,0.,0.],[1.,0.,0.]], [[0.,1.,0.],[0.,2.,0.]]),
])
def test_singleton_inplane_dimensions_still_validate_step_geometry(shape,sx,sy):
	origins = np.column_stack((np.zeros(2),np.zeros(2),np.arange(2.)))
	stack = SliceStackGeometry(shape, origins, sx, sy)
	assert classify_slice_stack(stack).kind is GeometryKind.G4


@pytest.mark.parametrize("shape", [(2,3,1),(2,1,3)])
def test_singleton_step_change_is_g4_even_when_sample_corners_coincide(shape):
	origins = np.column_stack((np.zeros(2),np.zeros(2),np.arange(2.)))
	sx = np.tile([1.,0.,0.],(2,1)); sy = np.tile([0.,1.,0.],(2,1))
	if shape[2] == 1: sx[1] = [2.,0.,0.]
	else: sy[1] = [0.,2.,0.]
	stack = SliceStackGeometry(shape, origins, sx, sy)
	result = classify_slice_stack(stack)
	assert result.kind is GeometryKind.G4
	assert result.max_inplane_corner_displacement_mm >= .5


@pytest.mark.parametrize("shape", [(2.0,2,2),(True,2,2),(2,2,2.0)])
def test_shape_dimensions_must_be_integer_values(shape):
	with pytest.raises(GeometryError):
		RegularGridGeometry(shape, np.zeros(3), np.eye(3))


@pytest.mark.parametrize("index", [0.0, 0.9, True])
def test_slice_indices_must_be_integers(index):
	g = RegularGridGeometry((2,2,2), np.zeros(3), np.eye(3))
	with pytest.raises(GeometryError, match="integer"):
		g.slice_geometry(index)
	stack = _stack([0.,1.])
	with pytest.raises(GeometryError, match="integer"):
		stack.slice_geometry(index)


def test_nonfinite_coordinates_and_gradient_are_rejected_consistently():
	g = RegularGridGeometry((2,2,2), np.zeros(3), np.eye(3))
	for operation, value in ((g.index_to_local,[np.nan,0.,0.]),
			(g.local_to_index,[0.,np.inf,0.]),(g.transform_gradient,[0.,0.,np.nan])):
		with pytest.raises(GeometryError, match="finite"):
			operation(value)
	s = g.slice_geometry(0)
	with pytest.raises(GeometryError, match="finite"):
		s.slice_index_to_local([np.nan,0.])
	with pytest.raises(GeometryError, match="finite"):
		s.local_to_slice_index([0.,np.inf,0.])


@pytest.mark.parametrize("tolerance", [-1.,np.nan,np.inf])
def test_tolerances_are_validated_for_unknown_and_slice_inverse(tolerance):
	with pytest.raises(GeometryError, match="tolerance"):
		classify_slice_stack(None, position_tolerance_mm=tolerance)
	with pytest.raises(GeometryError, match="tolerance"):
		classify_slice_stack(_stack([0.]), inplane_tolerance_mm=tolerance)
	s = RegularGridGeometry((1,2,2),np.zeros(3),np.eye(3)).slice_geometry(0)
	with pytest.raises(GeometryError, match="tolerance"):
		s.local_to_slice_index([0.,0.,0.], tolerance_mm=tolerance)


def test_metadata_fields_and_slice_conditioning_are_validated():
	with pytest.raises(GeometryError):
		RegularGridGeometry((1,2,2),np.zeros(3),np.eye(3),frame_of_reference=[])
	with pytest.raises(GeometryError):
		RegularGridGeometry((1,2,2),np.zeros(3),np.eye(3),coordinate_convention="")
	with pytest.raises(GeometryError):
		RegularGridGeometry((1,2,2),np.zeros(3),np.eye(3),provenance="unknown-value")
	with pytest.raises(GeometryError):
		SliceGeometry(np.zeros(3),[1.,0.,0.],[1.,1e-14,0.],(2,2))
	with pytest.raises(GeometryError):
		SliceStackGeometry((2,2,2),[[0.,0.,0.],[0.,0.,1.]],
			[1.,0.,0.],[1.,1e-14,0.])
	with pytest.raises(GeometryError):
		SliceGeometry(np.zeros(3),[1.,0.,0.],[0.,1.,0.],(2.0,2))


def test_fit_boundary_reports_combined_actual_affine_displacement():
	z = np.array([0.,1.,2.05,3.])
	probe = classify_slice_stack(_stack(z), position_tolerance_mm=1.)
	fit_residual = probe.max_position_residual_mm
	inside = classify_slice_stack(_stack(z), position_tolerance_mm=np.nextafter(fit_residual,np.inf))
	outside = classify_slice_stack(_stack(z), position_tolerance_mm=np.nextafter(fit_residual,0.))
	assert inside.kind is GeometryKind.G1
	assert outside.kind is GeometryKind.G3
	assert inside.max_fitted_sample_corner_displacement_mm >= inside.max_position_residual_mm


def test_combined_fit_displacement_accounts_for_origin_and_step_residuals():
	n = 4; shape = (n,3,5); origin = np.array([4.1e7,-8.7e7,1.2e8])
	step_z = np.array([.2,.1,1.5])
	origins = np.array([origin+k*step_z for k in range(n)])
	origins[2,0] += 1e-9
	sx = np.tile([.7,0.,0.],(n,1)); sy = np.tile([0.,1.3,0.],(n,1))
	sx[2,0] += 1e-9
	stack = SliceStackGeometry(shape,origins,sx,sy)
	result = classify_slice_stack(stack,position_tolerance_mm=1e-8,inplane_tolerance_mm=1e-8)
	assert result.kind is GeometryKind.G2 and result.candidate is not None
	actual=[]
	for k in range(n):
		for i in (0.,4.):
			for j in (0.,2.):
				delta=(origins[k]-result.candidate.origin_xyz)-k*result.candidate.matrix_xyz[:,2]
				delta+=i*(sx[k]-result.candidate.matrix_xyz[:,0])+j*(sy[k]-result.candidate.matrix_xyz[:,1])
				actual.append(np.linalg.norm(delta))
	assert result.max_fitted_sample_corner_displacement_mm == pytest.approx(max(actual),rel=0.,abs=1e-14)
	assert result.max_fitted_sample_corner_displacement_mm > max(result.max_position_residual_mm,result.max_inplane_corner_displacement_mm)




def test_acquisition_bounds_handle_shear_and_per_slice_thickness():
	a = np.array([[1.,.5,.3],[0.,2.,.4],[0.,0.,3.]])
	g = RegularGridGeometry((2,2,3),[10.,-4.,7.],a,[1.,3.])
	bounds = g.acquisition_bounds
	normal = np.cross(a[:,0],a[:,1]); normal /= np.linalg.norm(normal)
	corners = []
	for k,t in enumerate((1.,3.)):
		for i in (-.5,2.5):
			for j in (-.5,1.5):
				for sign in (-1.,1.): corners.append(np.array([10.,-4.,7.])+k*a[:,2]+i*a[:,0]+j*a[:,1]+sign*t/2*normal)
	expected = np.stack((np.min(corners,axis=0),np.max(corners,axis=0)))
	assert np.allclose(bounds,expected,rtol=0.,atol=1e-14)
	stack = SliceStackGeometry((2,2,3),[[10.,-4.,7.],[10.3,-3.6,10.]],
		a[:,0],a[:,1],[1.,3.])
	stack_corners=[]
	for origin,t in zip(stack.origins_xyz,(1.,3.)):
		for i in (-.5,2.5):
			for j in (-.5,1.5):
				for sign in (-1.,1.): stack_corners.append(origin+i*a[:,0]+j*a[:,1]+sign*t/2*normal)
	stack_expected=np.stack((np.min(stack_corners,axis=0),np.max(stack_corners,axis=0)))
	assert np.allclose(stack.acquisition_bounds,stack_expected,rtol=0.,atol=1e-14)


















def test_composed_scene_affine_preserves_physical_ray_parameter():
	a = np.array([[.7, .2, .3], [0., 1.4, .1], [0., 0., 2.2]])
	g = RegularGridGeometry((4, 5, 6), [3., -2., 9.], a)
	h = np.array([[0., -2., 0., 5.], [1., 0., 0., 8.], [0., 0., .5, -4.], [0., 0., 0., 1.]])
	c = compose_intrinsic_affine(g, h)
	index_origin = np.array([1., 2., 3., 1.]); index_direction = np.array([.3, -.1, .2, 0.])
	scene_origin = c @ index_origin; scene_direction = c @ index_direction
	for distance in (0., .25, 2.5):
		assert np.allclose(scene_origin[:3] + distance * scene_direction[:3],
			h[:3,:3] @ g.index_to_local(index_origin[:3] + distance*index_direction[:3]) + h[:3,3])
	assert not np.isclose(np.linalg.norm(scene_direction[:3]), np.linalg.norm(index_direction[:3]))


def test_nested_scene_to_index_unit_ray_preserves_distance_and_chord_length():
	a = np.array([[.7,.2,.3],[0.,1.4,.1],[0.,0.,2.2]])
	g = RegularGridGeometry((8,9,10),[3.,-2.,9.],a)
	theta = .37
	r = np.array([[np.cos(theta),-np.sin(theta),0.],[np.sin(theta),np.cos(theta),0.],[0.,0.,1.]])
	h1 = np.eye(4); h1[:3,:3] = r @ np.diag([1.7,.6,1.2]); h1[:3,3] = [40.,-8.,3.]
	h2 = np.array([[1.,.15,0.,2.],[0.,1.,.08,-1.],[0.,0.,-1.,5.],[0.,0.,0.,1.]])
	scene = h1 @ h2
	composed = compose_intrinsic_affine(g, scene)
	unit_direction = np.array([.3,-.4,.5]); unit_direction /= np.linalg.norm(unit_direction)
	scene_origin = np.array([45.,2.,17.])
	index_origin = np.linalg.solve(composed[:3,:3], scene_origin - composed[:3,3])
	index_direction = np.linalg.solve(composed[:3,:3], unit_direction)
	assert not np.isclose(np.linalg.norm(index_direction), 1.)
	for distance in (0., .3, 2.7):
		mapped = composed[:3,:3] @ (index_origin + distance*index_direction) + composed[:3,3]
		assert np.allclose(mapped, scene_origin + distance*unit_direction, rtol=0., atol=2e-14)
	end = composed[:3,:3] @ (index_origin + 2.7*index_direction) + composed[:3,3]
	assert np.linalg.norm(end-scene_origin) == pytest.approx(2.7, rel=0., abs=2e-14)




def test_grid_congruence_uses_explicit_physical_tolerance():
	g = RegularGridGeometry((3, 4, 5), [100000., -2., 7.], np.diag([.7, 1.2, 2.]))
	shifted = RegularGridGeometry((3, 4, 5), [100000.0002, -2., 7.], np.diag([.7, 1.2, 2.]))
	assert grids_congruent(g, shifted, tolerance_mm=3e-4)
	assert not grids_congruent(g, shifted, tolerance_mm=1e-4)
	large_a = RegularGridGeometry((100,100,100),[1e12,-1e12,5e11],np.eye(3))
	large_b = RegularGridGeometry((100,100,100),[1e12,-1e12,5e11],np.eye(3)+np.diag([1e-8,0.,0.]))
	assert not grids_congruent(large_a,large_b,tolerance_mm=1e-7)


def test_quantized_fit_is_approximate_and_uses_all_layers():
	z = np.round(np.arange(20, dtype=float) * .28845, 3)
	result = classify_slice_stack(_stack(z), position_tolerance_mm=1e-3)
	assert result.kind is GeometryKind.G1
	assert result.max_position_residual_mm <= result.position_tolerance_mm
	rejected = classify_slice_stack(_stack(z), position_tolerance_mm=1e-6)
	assert rejected.kind is GeometryKind.G3


def test_slice_fit_is_translation_invariant_at_large_origins():
	z = np.arange(30, dtype=float) * .28845
	base = classify_slice_stack(_stack(z))
	origins = np.column_stack((np.full(len(z), 1.2e8), np.full(len(z), -8.7e7), z + 4.1e7))
	stack = SliceStackGeometry((len(z), 2, 2), origins,
		np.tile([1.,0.,0.], (len(z),1)), np.tile([0.,1.,0.], (len(z),1)))
	shifted = classify_slice_stack(stack)
	assert shifted.kind is GeometryKind.G1
	assert shifted.max_position_residual_mm == pytest.approx(base.max_position_residual_mm, abs=1e-8)


def test_per_slice_step_storage_is_copied_and_singular_planes_rejected():
	origins = np.array([[0.,0.,0.], [0.,0.,1.]])
	sx = np.tile([1.,0.,0.], (2,1)); sy = np.tile([0.,1.,0.], (2,1))
	stack = SliceStackGeometry((2,2,2), origins, sx, sy)
	sx[0,0] = 50.
	assert stack.step_x_xyz[0,0] == 1.
	with pytest.raises(GeometryError):
		SliceStackGeometry((1,2,2), [[0.,0.,0.]], [1.,0.,0.], [2.,0.,0.])


def test_scene_affine_rejects_noncanonical_homogeneous_last_row_exactly():
	g = RegularGridGeometry((2,2,2), [1e8,0.,0.], np.eye(3))
	h = np.eye(4)
	h[3,0] = 1e-12
	with pytest.raises(GeometryError, match="finite affine"):
		compose_intrinsic_affine(g, h)


def test_nested_canonical_scene_affines_compose_without_changing_ray_parameter():
	g = RegularGridGeometry((2,2,2), [3.,-2.,9.], np.diag([2.,3.,4.]))
	h1 = np.array([[0.,-2.,0.,7.],[1.,0.,0.,8.],[0.,0.,.5,-4.],[0.,0.,0.,1.]])
	h2 = np.array([[1.,.2,0.,3.],[0.,1.,.3,-1.],[0.,0.,-1.,2.],[0.,0.,0.,1.]])
	composed = compose_intrinsic_affine(g, h1 @ h2)
	assert np.array_equal(composed, h1 @ h2 @ g.affine_4x4)
	index_origin = np.array([1.,2.,3.,1.]); index_direction = np.array([.3,-.4,.5,0.])
	world_origin = composed @ index_origin; world_direction = composed @ index_direction
	for distance in (0., .5, 2.):
		assert np.allclose(world_origin + distance*world_direction,
			composed @ (index_origin + distance*index_direction), rtol=0., atol=1e-12)


@pytest.mark.parametrize("steps", [
	([1.,0.,0.],[0.,1e-16,0.]),
	([1.,0.,0.],[1.,1e-13,0.]),
	([1.,0.,0.],[0.,1e-12,0.]),
	([1.,0.,0.],[1.,1e-12,0.]),
])
def test_slice_geometry_rejects_ill_conditioned_inplane_svd(steps):
	with pytest.raises(GeometryError, match="relative threshold 1e-12"):
		SliceGeometry(np.zeros(3), steps[0], steps[1], (2,2))


@pytest.mark.parametrize("steps", [
	([1.,0.,0.],[0.,1e-16,0.]),
	([1.,0.,0.],[1.,1e-13,0.]),
	([1.,0.,0.],[0.,1e-12,0.]),
	([1.,0.,0.],[1.,1e-12,0.]),
])
def test_slice_stack_rejects_ill_conditioned_inplane_svd(steps):
	with pytest.raises(GeometryError, match="relative threshold 1e-12"):
		SliceStackGeometry((2,2,2),[[0.,0.,0.],[0.,0.,1.]],steps[0],steps[1])


def test_regular_and_slice_svd_threshold_is_shared():
	with pytest.raises(GeometryError, match="relative threshold 1e-12"):
		RegularGridGeometry((1,2,2),np.zeros(3),np.diag([1.,1.,1e-12]))
	admissible_steps = ([1.,0.,0.],[0.,1e-8,0.])
	s = SliceGeometry(np.zeros(3),*admissible_steps,(3,4))
	indices = np.array([[.25,1.5],[3.75,2.25]])
	assert np.allclose(s.local_to_slice_index(s.slice_index_to_local(indices)),indices,rtol=0.,atol=1e-12)
	stack = SliceStackGeometry((2,3,4),[[0.,0.,0.],[0.,0.,1.]],*admissible_steps)
	assert np.allclose(stack.slice_geometry(0).local_to_slice_index(
		stack.slice_geometry(0).slice_index_to_local(indices)),indices,rtol=0.,atol=1e-12)


def test_actual_representable_candidate_residual_controls_regular_classification():
	z0 = 1e8
	u = np.spacing(z0)
	z = z0 + np.arange(3,dtype=np.float64)
	z[1:] -= 2*u
	stack = _stack(z)
	result = classify_slice_stack(stack,position_tolerance_mm=1e-8)
	assert result.max_position_residual_mm == pytest.approx(9.9341e-9,rel=1e-3)
	assert result.max_fitted_position_residual_mm == pytest.approx(1.4901e-8,rel=1e-3)
	assert result.max_position_residual_mm <= result.position_tolerance_mm
	assert result.max_fitted_position_residual_mm > result.position_tolerance_mm
	assert result.kind is GeometryKind.G3 and result.candidate is None


def test_translated_regular_stack_reports_both_fit_residuals():
	z = 1e8 + np.arange(5,dtype=np.float64)*2.
	result = classify_slice_stack(_stack(z))
	assert result.kind is GeometryKind.G1 and result.candidate is not None
	assert result.max_position_residual_mm == 0.
	assert result.max_fitted_position_residual_mm == 0.


@pytest.mark.parametrize("factory", [
	lambda: RegularGridGeometry((2,2,2),np.zeros(3),np.eye(3)),
	lambda: SliceGeometry(np.zeros(3),[1.,0.,0.],[0.,1.,0.],(2,2)),
	lambda: SliceStackGeometry((2,2,2),[[0.,0.,0.],[0.,0.,1.]],[1.,0.,0.],[0.,1.,0.]),
])
def test_geometry_identity_equality_hashing_copy_and_pickle_contract(factory):
	first = factory(); second = factory()
	assert first == first
	assert first != second
	assert isinstance(hash(first), int)
	assert copy.copy(first) is first and copy.deepcopy(first) is first
	with pytest.raises(TypeError, match="pickle serialization"):
		pickle.dumps(first)


@pytest.mark.parametrize("shape,expected", [
	((0,2,2),GeometryKind.INCOMPLETE),
	((2,0,2),GeometryKind.G1),
	((2,2,0),GeometryKind.G1),
])
def test_zero_sized_stack_dimensions_remain_valid_and_classification_is_explicit(shape,expected):
	n = shape[0]
	stack = SliceStackGeometry(shape,np.column_stack((np.zeros(n),np.zeros(n),np.arange(n,dtype=float))),
		[1.,0.,0.],[0.,1.,0.])
	assert classify_slice_stack(stack).kind is expected
