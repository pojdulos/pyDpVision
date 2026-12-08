import builtins

import numpy as np
import pytest
from scipy.spatial.transform import Rotation

from dpVision.baseObject import BaseObject
from dpVision.pointCloud import PointCloud
from dpVision.picking import PickingContext
from dpVision.transform import Transform
from dpVision.view_transform import (
    ViewTransformSnapshot, orthographic_projection_matrix,
    perspective_frustum_matrix, project_points,
)


def snapshot(mode="orthographic", unit="mm", size=(101, 81), fb=(152, 122)):
    scale = {"nm": 1e6, "?m": 1e3, "mm": 1., "cm": .1, "m": .001}[unit]
    projection = (perspective_frustum_matrix(-scale, scale, -scale, scale, scale, 10 * scale)
                  if mode == "perspective" else
                  orthographic_projection_matrix(-5 * scale, 5 * scale, -4 * scale, 4 * scale,
                                                 scale, 10 * scale))
    return ViewTransformSnapshot(projection, np.eye(4), np.eye(4), scale, unit, mode,
                                 size, fb, (0, 0, *fb))


def projected_context(cloud, point, tolerance=5., mode="orthographic", unit="mm"):
    view = snapshot(mode, unit)
    projected = project_points(view, point)
    return view, projected, PickingContext(view, projected.screen, tolerance_pixels=tolerance)


def test_exact_off_ray_closed_boundary_and_zero_tolerance():
    cloud = PointCloud()
    cloud.m_vertices = np.array([[0., 0., -5.], [.3, 0., -5.]])
    view, projected, context = projected_context(cloud, [0, 0, -5], 5.)
    hit, = cloud.pick(context)
    assert hit.element_id == 0 and hit.screen_distance == 0.
    cloud.m_vertices = np.array([[.3, 0., -5.]])
    point_screen = project_points(view, cloud.m_vertices[0]).screen
    boundary_context = PickingContext(view, point_screen + [5., 0.], tolerance_pixels=5.)
    hit, = cloud.pick(boundary_context)
    assert hit.element_id == 0 and hit.screen_distance == pytest.approx(5.)
    assert np.hypot(*(np.asarray(hit.metadata["screen_coordinates"]) -
                      boundary_context.screen_position)) == pytest.approx(hit.screen_distance)
    assert hit.ray_parameter is None and hit.element_type == "point"
    assert cloud.pick(PickingContext(view, point_screen + [5.01, 0.], tolerance_pixels=5.)) == ()
    cloud.m_vertices = np.array([[0., 0., -5.]])
    hit, = cloud.pick(PickingContext(view, projected.screen, tolerance_pixels=0.))
    assert hit.screen_distance == 0.


def test_minimum_distance_then_depth_then_original_id_and_coincident_points():
    cloud = PointCloud()
    cloud.m_vertices = np.array([[.3, 0, -7], [-.3, 0, -3], [.3, 0, -3], [.3, 0, -3],
                                 [.1, 0, -2]])
    view = snapshot()
    query = project_points(view, [0, 0, -5]).screen
    hit, = cloud.pick(PickingContext(view, query, tolerance_pixels=4.))
    assert hit.element_id == 4
    cloud.m_vertices = np.array([[.3, 0, -7], [-.3, 0, -3], [.3, 0, -3], [.3, 0, -3]])
    hit, = cloud.pick(PickingContext(view, query, tolerance_pixels=4.))
    assert hit.element_id == 1
    cloud.m_vertices = np.repeat([[0., 0., -5.]], 3, axis=0)
    hit, = cloud.pick(PickingContext(view, query, tolerance_pixels=0.))
    assert hit.element_id == 0


def test_rejects_behind_near_far_and_xy_clip_points():
    cloud = PointCloud()
    cloud.m_vertices = np.array([[0, 0, 1], [0, 0, -.5], [0, 0, -11], [10, 0, -5]])
    view = snapshot()
    query = project_points(view, [0, 0, -5]).screen
    assert cloud.pick(PickingContext(view, query, tolerance_pixels=1e6)) == ()


@pytest.mark.parametrize("mode", ["perspective", "orthographic"])
@pytest.mark.parametrize("unit", ["nm", "?m", "mm", "cm", "m"])
def test_projection_modes_and_supported_units(mode, unit):
    cloud = PointCloud()
    cloud.m_vertices = np.array([[0., 0., -5.]])
    view, projected, context = projected_context(cloud, [0, 0, -5], 0., mode, unit)
    hit, = cloud.pick(context)
    assert np.allclose(hit.position, [0, 0, -5])
    assert np.allclose(hit.metadata["screen_coordinates"], projected.screen)


def test_fractional_dpr_nested_transform_world_position_and_metadata():
    view = snapshot()
    parent = Transform()
    parent.m_translation[:] = [4, -2, 7]
    parent.m_rotation = Rotation.from_euler("z", 25, degrees=True)
    parent.m_scale[:] = [2, .5, 3]
    parent.updateMatrix()
    child = Transform(parent=parent)
    child.m_translation[:] = [-1, 2, 0]
    child.m_scale[:] = [.5, 2, 1]
    child.updateMatrix()
    cloud = PointCloud(parent=child)
    cloud.m_vertices = np.array([[1., 2., -3.]])
    matrix = cloud.getGlobalTransformation()
    world = matrix[:3, :3] @ cloud.m_vertices[0] + matrix[:3, 3]
    projected = project_points(view, cloud.m_vertices, object_to_world=matrix)
    before = cloud.m_vertices.copy()
    hit, = cloud.pick(PickingContext(view, projected.screen[0], tolerance_pixels=0))
    assert hit.element_id == 0 and hit.position == pytest.approx(world)
    assert hit.screen_distance == pytest.approx(0)
    assert hit.metadata["screen_coordinates"] == pytest.approx(tuple(projected.screen[0]))
    assert hit.metadata["ndc_depth"] == pytest.approx(projected.depth[0])
    assert np.array_equal(cloud.m_vertices, before)


def test_empty_nonfinite_rows_malformed_arrays_and_invalid_transform():
    cloud = PointCloud()
    view = snapshot()
    assert cloud.pick(PickingContext(view, (50, 40))) == ()
    cloud.m_vertices = np.array([[np.nan, 0, -5], [0, np.inf, -5], [0, 0, -5]])
    context = PickingContext(view, project_points(view, [0, 0, -5]).screen)
    hit, = cloud.pick(context)
    assert hit.element_id == 2
    cloud.m_vertices = np.array([1., 2., 3.])
    with pytest.raises(ValueError, match="real numeric"):
        cloud.pick(context)
    cloud.m_vertices = np.array([[0., 0., -5.]])
    parent = Transform()
    parent.m_scale[0] = 0
    parent.updateMatrix()
    parent.addChild(cloud)
    with pytest.raises(ValueError, match="invertible"):
        cloud.pick(context)


def test_chunk_boundary_invariance_open3d_independence_and_base_default(monkeypatch):
    cloud = PointCloud()
    rng = np.random.default_rng(1234)
    cloud.m_vertices = np.column_stack((rng.uniform(-5, 5, 65538),
                                        rng.uniform(-4, 4, 65538),
                                        np.full(65538, -5.)))
    cloud.m_vertices[:] = [4., 3., -5.]
    cloud.m_vertices[[65535, 65536, 65537]] = [[.1, 0, -5], [-.1, 0, -5], [.2, 0, -5]]
    view = snapshot()
    query = project_points(view, [0, 0, -5]).screen
    context = PickingContext(view, query, tolerance_pixels=3.)
    original_import = builtins.__import__
    def guarded(name, *args, **kwargs):
        if name == "open3d" or name.startswith("open3d."):
            raise AssertionError("Open3D import attempted")
        return original_import(name, *args, **kwargs)
    monkeypatch.setattr(builtins, "__import__", guarded)
    hit, = cloud.pick(context)
    assert hit.element_id == 65535
    assert hit.metadata["ndc_depth"] == pytest.approx(project_points(view, cloud.m_vertices[65535]).depth)
    assert BaseObject().pick(context) == ()
