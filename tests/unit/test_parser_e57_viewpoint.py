"""E57 local acquisition origins and explicit-pose provenance."""

import json

import numpy as np

from dpVision.parsers.parserE57 import _build_objects_from_npz
from dpVision.pointCloud import PointCloud
from dpVision.sphereGrid import SphereGrid


def _write_pointcloud_npz(path, pose_present):
	pose = np.eye(4, dtype=np.float64)
	if pose_present:
		pose[:3, 3] = [2.0, 3.0, 4.0]
	meta = {
		"label": "fixture.e57",
		"labels": ["scan"],
		"scans": [{
			"type": "point_cloud",
			"has_colors": False,
			"origin": [0.0, 0.0, 0.0],
			"pose_present": pose_present,
			"pose_matrix": pose.flatten().tolist(),
		}],
	}
	np.savez(path, meta=np.array(json.dumps(meta)),
	         scan_0_vertices=np.array([[1, 2, 3]], dtype=np.float32))


def test_local_acquisition_origin_is_known_without_external_pose(tmp_path):
	path = tmp_path / "unknown-external-pose.npz"
	_write_pointcloud_npz(path, pose_present=False)
	root = _build_objects_from_npz(path)
	scan_transform = root.children()[0]
	cloud = scan_transform.children()[0]
	assert isinstance(cloud, PointCloud)
	assert cloud.e57_acquisition_origin_known is True
	assert np.array_equal(cloud.e57_acquisition_origin, [0.0, 0.0, 0.0])
	assert cloud.e57_pose_present is False
	assert np.allclose(scan_transform.toNumPy()[:3, :3], np.eye(3) * 1000.0)
	assert np.allclose(scan_transform.toNumPy()[:3, 3], 0.0)


def test_explicit_pose_is_applied_once_and_provenance_is_separate(tmp_path):
	path = tmp_path / "explicit-pose.npz"
	_write_pointcloud_npz(path, pose_present=True)
	root = _build_objects_from_npz(path)
	scan_transform = root.children()[0]
	cloud = scan_transform.children()[0]
	assert cloud.e57_pose_present is True
	assert isinstance(cloud, PointCloud)
	assert np.allclose(scan_transform.toNumPy()[:3, :3], np.eye(3) * 1000.0)
	assert np.allclose(scan_transform.toNumPy()[:3, 3], [2000.0, 3000.0, 4000.0])
	assert np.allclose(cloud.getGlobalTransformation(), scan_transform.toNumPy())
	assert np.allclose(cloud.pose_matrix[:3, 3], [2.0, 3.0, 4.0])


def test_spheregrid_local_radial_origin_remains_available(tmp_path):
	meta = {
		"label": "fixture.e57", "labels": ["scan"],
		"scans": [{
			"type": "sphere_grid", "has_intensity": False, "has_rgb": False,
			"origin": [1.0, 2.0, 3.0], "az_min": 0.0, "az_max": 360.0,
			"el_min": -90.0, "el_max": 90.0,
		}],
	}
	path = tmp_path / "sphere-grid.npz"
	np.savez(path, meta=np.array(json.dumps(meta)),
	         scan_0_range_map=np.array([[2.0]], dtype=np.float32))
	root = _build_objects_from_npz(path)
	scan_transform = root.children()[0]
	grid = scan_transform.children()[0]
	assert isinstance(grid, SphereGrid)
	assert grid.geometry_mode == SphereGrid.REGULAR_SPHERICAL
	assert np.array_equal(grid.origin, [1.0, 2.0, 3.0])
	assert np.allclose(grid.getGlobalTransformation(), scan_transform.toNumPy())
