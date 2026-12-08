"""Source polygon edge connectivity and cache lifecycle coverage."""

import copy

import numpy as np
import pytest

from dpVision.mesh import Mesh


def _quad():
	vertices = np.asarray([[0, 0, 0], [1, 0, 0], [1, 1, 0], [0, 1, 0]], dtype=np.float32)
	return Mesh.createFromPolygons(vertices, [[0, 1, 2, 3]])


def test_polygon_edge_modes_keep_legacy_gl_state():
	mesh = _quad()
	mesh.gl_renderAs = 1
	mesh.edge_display_mode = "edges"
	assert mesh.gl_renderAs == 1
	mesh.gl_renderAs = 4
	assert mesh.edge_display_mode is None  # A legacy plugin change takes precedence.
	mesh.edge_display_mode = "edges"
	assert mesh._ensure_edge_indices().reshape(-1, 2).tolist() == [[0, 1], [0, 3], [1, 2], [2, 3]]
	assert len(mesh.getPolygonEdges()) == 4
	assert mesh.is_transparent is False
	mesh.edge_display_mode = "faces_edges"
	mesh.materials[""].alpha = 0.5
	assert mesh.is_transparent is True
	mesh.edge_display_mode = "edges"
	assert mesh.is_transparent is False


def test_edge_cache_reuses_connectivity_and_invalidates_topology_and_coordinates():
	mesh = _quad()
	first = mesh._ensure_edge_indices()
	assert mesh._ensure_edge_indices() is first
	mesh.setVertexCoordinates(mesh.m_vertices + [0, 0, 1])
	assert mesh._ensure_edge_indices() is first
	mesh.notifyRenderDataChanged(geometry_changed=True, topology_changed=False)
	assert mesh._ensure_edge_indices() is first
	mesh.setPolygons([[0, 1, 2], [0, 2, 3]])
	second = mesh._ensure_edge_indices()
	assert second is not first
	assert len(second) == 10
	mesh.discardPolygonTopology()
	assert len(mesh._ensure_edge_indices()) == 10
	before_reverse = mesh._ensure_edge_indices()
	mesh.invert_normals()
	assert mesh._ensure_edge_indices() is not before_reverse


def test_notify_direct_face_edits_and_legacy_shared_edge_deduplication():
	mesh = Mesh.create([[0, 0, 0], [1, 0, 0], [1, 1, 0], [0, 1, 0]],
		[[0, 1, 2], [0, 2, 3]])
	assert len(mesh._ensure_edge_indices()) == 10
	mesh.m_faces[1] = [0, 1, 3]
	mesh.notifyRenderDataChanged()
	assert len(mesh._ensure_edge_indices()) == 10
	assert [0, 1] in mesh.getPolygonEdges().tolist()


def test_edges_use_source_indices_when_face_render_layout_duplicates_vertices():
	mesh = _quad()
	mesh.m_fcolors = np.asarray([[255, 0, 0, 255], [0, 255, 0, 255]], dtype=np.uint8)
	mesh.m_tcoords = np.asarray([[0, 0], [1, 0], [1, 1], [0, 1], [0.5, 0.5]], dtype=np.float32)
	mesh.m_tindices = np.asarray([[0, 1, 4], [4, 2, 3]], dtype=np.uint32)
	mesh.materials[""].dTexture = object()  # Force face attribute duplication in layout selection.
	assert mesh._refresh_render_layout()["needDuplication"]
	assert mesh._ensure_edge_indices().max() == 3
	assert len(mesh._ensure_edge_indices()) == 8


def test_empty_edges_and_deep_copy_keep_logical_appearance_without_gl_handles():
	empty = Mesh()
	assert empty._ensure_edge_indices().size == 0
	mesh = _quad()
	mesh.edge_display_mode = "faces_edges"
	mesh.edge_color = (0.2, 0.3, 0.4)
	mesh.edge_width = 2.0
	mesh._edge_vao = 123
	clone = copy.deepcopy(mesh)
	assert clone.edge_display_mode == "faces_edges"
	assert clone.edge_color == (0.2, 0.3, 0.4)
	assert clone.edge_width == 2.0
	assert clone._edge_vao is None


def test_wboit_routes_transparent_overlay_without_duplicate_edge_pass(monkeypatch):
	from dpVision import globals as globals_module
	mesh = _quad()
	mesh.edge_display_mode = "faces_edges"
	mesh.materials[""].alpha = 0.5
	calls = []
	monkeypatch.setattr(mesh, "render_wboit", lambda pass_idx: calls.append(("surface", pass_idx)))
	monkeypatch.setattr(mesh, "_render_polygon_edges", lambda: calls.append(("edges", None)))
	monkeypatch.setattr(globals_module.AP, "wboit_pass", 0)
	mesh.renderSelf()
	assert calls == [("surface", 0)]


def test_surface_fill_offset_is_scoped_and_restored(monkeypatch):
	import importlib
	mesh_module = importlib.import_module("dpVision.mesh")
	mesh = _quad()
	events = []
	state = {"enabled": False}
	values = {
		mesh_module.GL_POLYGON_OFFSET_FACTOR: 2.0,
		mesh_module.GL_POLYGON_OFFSET_UNITS: 3.0,
	}
	monkeypatch.setattr(mesh_module, "glIsEnabled", lambda cap: state["enabled"])
	monkeypatch.setattr(mesh_module, "glGetFloatv", lambda name: values[name])
	monkeypatch.setattr(mesh_module, "glEnable", lambda _cap: state.update(enabled=True))
	monkeypatch.setattr(mesh_module, "glDisable", lambda _cap: state.update(enabled=False))
	monkeypatch.setattr(mesh_module, "glPolygonOffset",
		lambda factor, units: events.append(("offset", factor, units)))
	monkeypatch.setattr(mesh, "renderWithShaders2", lambda: events.append(("surface",)))
	mesh._render_overlay_surface()
	assert events == [("offset", 1.0, 1.0), ("surface",), ("offset", 2.0, 3.0)]
	assert state["enabled"] is False

	state["enabled"] = True
	events.clear()
	mesh._render_overlay_surface()
	assert events == [("offset", 1.0, 1.0), ("surface",), ("offset", 2.0, 3.0)]
	assert state["enabled"] is True


@pytest.mark.parametrize("wboit_pass", [None, -1])
def test_opaque_overlay_routes_fill_bias_and_edges_once(monkeypatch, wboit_pass):
	import importlib
	from dpVision import globals as globals_module
	mesh_module = importlib.import_module("dpVision.mesh")
	mesh = _quad()
	mesh.edge_display_mode = "faces_edges"
	calls = []
	monkeypatch.setattr(mesh, "_render_overlay_surface", lambda: calls.append("surface"))
	monkeypatch.setattr(mesh, "_render_polygon_edges", lambda: calls.append("edges"))
	monkeypatch.setattr(mesh_module, "glEnable", lambda *_args: None)
	monkeypatch.setattr(mesh_module, "glDisable", lambda *_args: None)
	monkeypatch.setattr(mesh_module, "glColorMaterial", lambda *_args: None)
	monkeypatch.setattr(mesh_module, "glPolygonMode", lambda *_args: None)
	monkeypatch.setattr(globals_module.AP, "wboit_pass", wboit_pass)
	mesh.renderSelf()
	assert calls == ["surface", "edges"]


def test_faces_and_standalone_edges_do_not_use_overlay_fill_bias(monkeypatch):
	import importlib
	from dpVision import globals as globals_module
	mesh_module = importlib.import_module("dpVision.mesh")
	mesh = _quad()
	calls = []
	monkeypatch.setattr(mesh, "_render_overlay_surface", lambda: calls.append("biased"))
	monkeypatch.setattr(mesh, "renderWithShaders2", lambda: calls.append("faces"))
	monkeypatch.setattr(mesh, "_render_polygon_edges", lambda: calls.append("edges"))
	monkeypatch.setattr(mesh_module, "glEnable", lambda *_args: None)
	monkeypatch.setattr(mesh_module, "glDisable", lambda *_args: None)
	monkeypatch.setattr(mesh_module, "glColorMaterial", lambda *_args: None)
	monkeypatch.setattr(mesh_module, "glPolygonMode", lambda *_args: None)
	monkeypatch.setattr(globals_module.AP, "wboit_pass", None)
	mesh.edge_display_mode = "faces"
	mesh.renderSelf()
	assert calls == ["faces"]
	calls.clear()
	mesh.edge_display_mode = "edges"
	mesh.renderSelf()
	assert calls == ["edges"]
