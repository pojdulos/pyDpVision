# -*- coding: utf-8 -*-
"""
Created on Mon Nov 27 11:53:31 2023

@author: pojdulos
"""
from PyQt5.QtGui import *
from PyQt5 import sip
from OpenGL.GL import *
import numpy as np
import math
from PyQt5.QtGui import QOpenGLContext

from .pointCloud import PointCloud
from .shaders import load_and_compile_shader

def Face(a,b,c):
	return np.array([a, b, c], dtype=np.uint)


class Mesh(PointCloud):
	_FINGERPRINT_EXCLUSIONS = frozenset({
		"_triangle_to_polygon", "_source_triangle_count", "_source_quad_count",
		"_last_is_transparent",
		"t_vbo", "ebo", "vao", "texture", "uniform_locs", "wboit_shader",
		"wboit_uniform_locs", "_edge_program", "_edge_uniforms", "_edge_vbo",
		"_edge_ebo", "_edge_vao", "_edge_indices", "_edge_topology_key",
		"_edge_coordinate_key", "_edge_vertex_uploaded", "_edge_index_uploaded",
		"_edge_topology_revision", "_gpu_data_revision", "_gpu_uploaded",
		"_gpu_attributes", "_context_vaos", "_edge_context_vaos",
		"_mock_context_resources", "_share_group", "_share_group_is_mock_context",
		"_texture_uploaded", "_render_layout_key", "_render_layout",
		"_render_layout_refs", "_pending_texture_release", "_frame_count",
		"vBuf", "iBuf", "cBuf", "nBuf", "tBuf",
	})

	class Material:
		_FINGERPRINT_EXCLUSIONS = frozenset({"dTexture"})

		def __init__(self):
			self.ambient = [0.2, 0.2, 0.2]
			self.diffuse = [0.6, 0.6, 0.6]
			self.specular = [0.0, 0.0, 0.0]
			self.alpha = 1.0
			self.shinines = 0.0
			self.dTexFileName = ''
			self.dTexImage = None
			self.dTexture = None

		def hasTexture(self):
			image = self.dTexImage
			return (self.dTexture is not None or
				(image is not None and not image.isNull()))

	def __init__(self, parent=None):
		super( Mesh, self ).__init__( parent )
		self._faces = np.empty((0, 3), dtype=np.uint)
		self._polygon_indices = None
		self._polygon_offsets = None
		self._triangle_to_polygon = None
		self._source_triangle_count = 0
		self._source_quad_count = 0
		self.m_fcolors = np.empty((0, 4), dtype=np.ubyte)
		self.m_fnormals = np.empty((0, 3), dtype=np.float32)
		self.m_tcoords = np.empty((0, 2), dtype=np.float32)
		self.m_tindices = np.empty((0, 3), dtype=np.uint)
		self.b_renderTexture = True
		self.b_renderSmooth = True
		self.gl_renderAs = GL_TRIANGLES
		# None preserves the historical gl_renderAs-only rendering contract.
		self._edge_display_mode = None
		self._edge_mode_gl_render_as = self.gl_renderAs
		self.edge_color = (0.05, 0.05, 0.05)
		self.edge_width = 1.0
		self._edge_indices = None
		self._edge_topology_key = None
		self._edge_coordinate_key = None
		self._edge_vbo = None
		self._edge_ebo = None
		self._edge_vao = None
		self._edge_program = None
		self._edge_uniforms = {}
		self._edge_vertex_uploaded = False
		self._edge_index_uploaded = False
		self._edge_topology_revision = 0

		self.t_vbo = None
		self.texture = None
		self.ebo = None
		self.vao = None
		self.shader_program = None
		self.uniform_locs = {}  # Cache dla uniform locations
		self.wboit_shader = None
		self.wboit_uniform_locs = {}
		self.vBuf = None
		self.iBuf = None
		self.cBuf = None

		self.nBuf = None
		self.tBuf = None
		self._gpu_uploaded = False
		# Buffer objects are shared by Qt contexts in one share group, while VAOs
		# are context-local. Keep one VAO configuration per live context.
		self._context_vaos = {}
		self._mock_context_resources = {'vao': None, 'configured_revision': -1}
		self._share_group = None
		self._share_group_is_mock_context = False
		self._gpu_data_revision = 0
		self._edge_context_vaos = {}
		self._gpu_attributes = set()
		self._texture_uploaded = False
		self._render_layout_key = None
		self._render_layout = None
		self._render_layout_refs = ()
		self.materials = {
			'' : Mesh.Material() # default material
		}
		self.currentMaterial = ''
		self._pending_texture_release = []

	def pick(self, context):
		"""Return the nearest exact surface hit for a finite picking context.

		The query uses the direct NumPy MeshOps backend and the composed
		object-to-world transform. The returned face ID is the source polygon ID;
		metadata identifies the derived triangle and its barycentric boundary
		classification. Degenerate triangles are skipped by MeshOps. Invalid,
		non-finite, or singular object transforms raise ``ValueError``. This is
		geometric object-level picking and does not test visibility or occlusion.
		"""
		from .picking import PickHit, PickingContext
		from .meshops.ray_intersection import (
			HIT_EDGE, HIT_VERTEX, cast_mesh_rays,
		)

		if not isinstance(context, PickingContext):
			raise TypeError("context must be a PickingContext")
		object_to_world = np.asarray(self.getGlobalTransformation(), dtype=np.float64)
		result = cast_mesh_rays(
			self, context.ray.origin, context.ray.direction,
			t_min=context.ray.t_min, t_max=context.ray.t_max,
			transform=object_to_world,
		)
		if not result.hit[0]:
			return ()
		triangle_id = int(result.triangle_ids[0])
		source_polygon_id = int(result.source_polygon_ids[0])
		flags = int(result.flags[0])
		metadata = {
			"triangle_id": triangle_id,
			"source_polygon_id": source_polygon_id,
			"barycentric": tuple(float(value) for value in result.barycentric[0]),
			"hit_edge": bool(flags & int(HIT_EDGE)),
			"hit_vertex": bool(flags & int(HIT_VERTEX)),
		}
		return (PickHit(
			self, result.points[0], "face", element_id=source_polygon_id,
			screen_distance=0.0, ray_parameter=float(result.t[0]),
			metadata=metadata,
		),)
	@property
	def m_faces(self):
		"""Triangle connectivity; writable and aliased in traditional mode."""
		if self._polygon_indices is not None:
			view = self._faces.view()
			view.flags.writeable = False
			return view
		return self._faces

	@m_faces.setter
	def m_faces(self, faces):
		if getattr(self, '_polygon_indices', None) is not None:
			raise RuntimeError("discard polygon topology before replacing m_faces")
		self._faces = faces
		if hasattr(self, 'vBuf'):
			self._edge_topology_revision += 1
			self._invalidate_render_cache()

	@property
	def m_vertices(self):
		return self._vertices

	@m_vertices.setter
	def m_vertices(self, vertices):
		if getattr(self, '_polygon_indices', None) is not None and hasattr(self, '_vertices'):
			coordinates = self._validated_polygon_coordinates(vertices, self._vertices.shape)
			vertices = coordinates
		self._vertices = vertices
		if hasattr(self, '_cached_local_bb'):
			if getattr(self, '_polygon_indices', None) is not None:
				self.m_vnormals = np.empty((0, 3), dtype=np.float32)
				self.m_fnormals = np.empty((0, 3), dtype=np.float32)
			self.invalidate_bb()
			self._invalidate_render_cache()

	@staticmethod
	def _validated_polygon_coordinates(vertices, expected_shape=None, copy=True):
		"""Return owned float32 coordinates after complete polygon-mode validation."""
		coordinates = np.asarray(vertices)
		if coordinates.ndim != 2 or coordinates.shape[1:] != (3,):
			raise ValueError("polygon-mode vertices must have shape (N,3)")
		if expected_shape is not None and coordinates.shape != expected_shape:
			raise ValueError("polygon-mode coordinate updates must preserve vertex count and shape")
		if coordinates.dtype.kind not in 'iuf' or not np.all(np.isfinite(coordinates)):
			raise ValueError("vertex coordinates must be finite real numbers")
		if (not copy and coordinates.dtype == np.float32 and coordinates.flags.c_contiguous
				and coordinates.flags.owndata):
			owned = coordinates
		else:
			owned = np.array(coordinates, dtype=np.float32, order='C', copy=True)
		if not np.all(np.isfinite(owned)):
			raise ValueError("vertex coordinates are outside float32 range")
		return owned

	def _invalidate_render_cache(self):
		"""Clear CPU render buffers without deleting context-owned GL objects."""
		for name in ('vBuf', 'iBuf', 'cBuf', 'nBuf', 'tBuf'):
			if hasattr(self, name):
				setattr(self, name, None)
		if hasattr(self, '_gpu_uploaded'):
			self._gpu_uploaded = False
			self._gpu_data_revision += 1
			self._gpu_attributes = set()
			self._texture_uploaded = False
			self._render_layout_key = None
			self._render_layout = None
			self._render_layout_refs = ()
		self._edge_coordinate_key = None
		self._edge_vertex_uploaded = False

	def _current_context_resources(self):
		"""Return context-local VAO state using Qt's actual share-group identity."""
		context = QOpenGLContext.currentContext()
		if context is None:
			# Retain support for deterministic mocked GL tests without a Qt context.
			self._mock_context_resources['vao'] = self.vao
			return None, self._mock_context_resources, False
		context_id = self._context_native_id(context)
		if context_id not in self._context_vaos and self._context_vaos:
			self._purge_destroyed_context_resources()
		resources = self._context_vaos.get(context_id)
		if resources is not None and self._context_was_destroyed(resources.get('_context')):
			self._forget_context_resources(context_id)
		share_group = context.shareGroup()
		mock_context_group = share_group is None
		if share_group is None:
			# Minimal compatibility for mocked contexts used in headless tests.
			share_group = context
		if self._share_group is not None:
			same_group = share_group is self._share_group
			if not same_group:
				try:
					same_group = share_group == self._share_group
				except RuntimeError:
					same_group = False
			if not same_group:
				if self._share_group_is_mock_context:
					# Test doubles expose no QOpenGLContextGroup. Their context
					# object is still the only valid sharing comparison operand.
					old_members = (self._share_group,)
				else:
					try:
						old_members = self._share_group.shares()
					except RuntimeError as error:
						if (sip.isdeleted(self._share_group)
								or 'has been deleted' in str(error)):
							old_members = ()
						else:
							raise RuntimeError("Unable to inspect a live Mesh OpenGL share group")
				if self._share_group_is_mock_context:
					same_group = QOpenGLContext.areSharing(context, old_members[0])
				else:
					contexts = (member for member in old_members
						if isinstance(member, QOpenGLContext) and not sip.isdeleted(member))
					same_group = any(QOpenGLContext.areSharing(context, member)
						for member in contexts)
				if not same_group and old_members:
					raise RuntimeError("Mesh GPU buffers cannot be used from a non-sharing OpenGL context")
				if not same_group:
					self._context_vaos.clear()
					self._edge_context_vaos.clear()
					self.vao = self._edge_vao = None
					self._reset_share_group_resources()
		self._share_group = share_group
		self._share_group_is_mock_context = mock_context_group
		resources = self._context_vaos.get(context_id)
		if resources is None:
			resources = {
				'vao': None,
				'configured_revision': -1,
				'_context': context,
			}
			self._context_vaos[context_id] = resources
		return context, resources, True

	@staticmethod
	def _context_native_id(context):
		"""Return native Qt context identity, with object identity for test doubles."""
		try:
			return int(sip.unwrapinstance(context))
		except (TypeError, RuntimeError):
			return id(context)

	def _purge_destroyed_context_resources(self):
		"""Drop VAO records whose native Qt context has been destroyed."""
		dead_context_ids = set()
		for context_id, resources in self._context_vaos.items():
			if self._context_was_destroyed(resources.get('_context')):
				dead_context_ids.add(context_id)
		for context_id in dead_context_ids:
			self._context_vaos.pop(context_id, None)
			self._edge_context_vaos.pop(context_id, None)

	@staticmethod
	def _context_was_destroyed(context):
		"""Check Qt wrapper invalidation without inspecting test doubles."""
		if not isinstance(context, QOpenGLContext):
			return False
		try:
			return sip.isdeleted(context)
		except RuntimeError:
			return True

	def _forget_context_resources(self, context_id):
		"""Forget context-local VAOs when their owning viewer destroys its context."""
		self._context_vaos.pop(context_id, None)
		self._edge_context_vaos.pop(context_id, None)

	def _reset_share_group_resources(self):
		"""Forget handles destroyed with the final context in a share group."""
		self.v_vbo = self.c_vbo = self.n_vbo = self.t_vbo = self.ebo = None
		self._edge_vbo = self._edge_ebo = None
		self.vao = self._edge_vao = None
		self._gpu_uploaded = False
		self._gpu_attributes = set()
		self._edge_vertex_uploaded = False
		self._edge_index_uploaded = False
		self._texture_uploaded = False
		self.shader_program = self.wboit_shader = self._edge_program = None
		self.uniform_locs = self.wboit_uniform_locs = self._edge_uniforms = {}
		self._shader_failed = False
		self._pending_texture_release.clear()
		for material in self.materials.values():
			material.dTexture = None

	def _surface_vao(self):
		"""Return the surface VAO belonging to the current context."""
		context = QOpenGLContext.currentContext()
		if context is None:
			return self.vao
		context_id = self._context_native_id(context)
		resources = self._context_vaos.get(context_id)
		if resources is not None:
			owner = resources.get('_context')
			if owner is None or self._context_native_id(owner) != context_id:
				return None
		return None if resources is None else resources['vao']

	@property
	def edge_display_mode(self):
		"""Return the new display mode unless a legacy caller changed gl_renderAs."""
		if self.gl_renderAs != self._edge_mode_gl_render_as:
			return None
		return self._edge_display_mode

	@edge_display_mode.setter
	def edge_display_mode(self, mode):
		if mode not in (None, 'faces', 'edges', 'faces_edges', 'triangles', 'vertices'):
			raise ValueError(f"unsupported edge display mode: {mode!r}")
		self._edge_display_mode = mode
		self._edge_mode_gl_render_as = self.gl_renderAs

	def _ensure_traditional_topology(self, operation):
		if self.hasPolygonTopology():
			raise RuntimeError(f"{operation} is unavailable in polygon mode; discard polygon topology first")

	def notifyRenderDataChanged(self, geometry_changed=False, topology_changed=True):
		"""Invalidate render data after supported direct in-place attribute edits.

		Call after changing vertices, colors, normals, texture coordinates, texture
		indices, or faces in place. Set geometry_changed for vertex edits and
		topology_changed for face/connectivity edits; its default preserves safe
		invalidation for older calls that do not identify the edited arrays. Callers
		must recalculate normals after vertex edits when they are needed.
		"""
		if geometry_changed:
			self.m_vnormals = np.empty((0, 3), dtype=np.float32)
			self.m_fnormals = np.empty((0, 3), dtype=np.float32)
			self.invalidate_bb()
		if topology_changed:
			self._edge_topology_revision += 1
		self._invalidate_render_cache()

	@staticmethod
	def _validate_polygon_arrays(indices, offsets, vertex_count):
		"""Validate packed connectivity and return owned uint32 arrays."""
		indices = np.asarray(indices)
		offsets = np.asarray(offsets)
		if indices.ndim != 1 or offsets.ndim != 1:
			raise ValueError("connectivity and offsets must be one-dimensional")
		if (indices.size and indices.dtype.kind not in 'iu') or offsets.dtype.kind not in 'iu':
			raise TypeError("connectivity and offsets must use integer dtypes")
		if offsets.size == 0 or int(offsets[0]) != 0 or int(offsets[-1]) != indices.size:
			raise ValueError("offsets must start at zero and end at connectivity length")
		if offsets.size and np.any(offsets > np.iinfo(np.uint32).max):
			raise OverflowError("polygon offsets exceed uint32 capacity")
		if np.any(offsets[1:] < offsets[:-1]):
			raise ValueError("offsets must be monotonically nondecreasing")
		lengths = np.diff(offsets.astype(np.int64, copy=False))
		if np.any((lengths != 3) & (lengths != 4)):
			raise ValueError("only triangle and quad polygons are supported")
		if indices.size and np.any(indices > np.iinfo(np.uint32).max):
			raise OverflowError("vertex indices exceed uint32 capacity")
		if indices.size and (np.any(indices < 0) or np.any(indices >= vertex_count)):
			raise ValueError("vertex index is outside the vertex array")
		if indices.size > np.iinfo(np.uint32).max or offsets.size > np.iinfo(np.uint32).max:
			raise OverflowError("polygon topology exceeds uint32 capacity")
		owned_indices = np.array(indices, dtype=np.uint32, order='C', copy=True)
		owned_offsets = np.array(offsets, dtype=np.uint32, order='C', copy=True)
		if lengths.size and np.all(lengths == 3):
			rows = owned_indices.reshape(-1, 3)
			if np.any((rows[:, 0] == rows[:, 1]) | (rows[:, 1] == rows[:, 2]) | (rows[:, 2] == rows[:, 0])):
				raise ValueError("a polygon cannot repeat a vertex index")
		elif lengths.size and np.all(lengths == 4):
			rows = owned_indices.reshape(-1, 4)
			if np.any(np.diff(np.sort(rows, axis=1), axis=1) == 0):
				raise ValueError("a polygon cannot repeat a vertex index")
		else:
			for start, end in zip(owned_offsets[:-1], owned_offsets[1:]):
				poly = owned_indices[int(start):int(end)]
				if np.unique(poly).size != poly.size:
					raise ValueError("a polygon cannot repeat a vertex index")
		for array in (owned_indices, owned_offsets):
			array.flags.writeable = False
		return owned_indices, owned_offsets, lengths

	@staticmethod
	def _triangulate_fan(indices, offsets, lengths):
		"""Triangulate with a fixed fan, the only strategy currently implemented.

		For quads the 0-to-2 diagonal yields a piecewise-planar pair of triangles,
		not a bilinear patch or subdivision surface.
		"""
		tri_count = int(np.sum(lengths - 2, dtype=np.int64))
		triangles = np.empty((tri_count, 3), dtype=np.uint32)
		mapping = np.empty(tri_count, dtype=np.uint32)
		if lengths.size and np.all(lengths == 3):
			triangles[:] = indices.reshape(-1, 3)
			mapping[:] = np.arange(lengths.size, dtype=np.uint32)
		elif lengths.size and np.all(lengths == 4):
			quads = indices.reshape(-1, 4)
			triangles[0::2] = quads[:, [0, 1, 2]]
			triangles[1::2] = quads[:, [0, 2, 3]]
			mapping[:] = np.repeat(np.arange(lengths.size, dtype=np.uint32), 2)
		else:
			cursor = 0
			for polygon_id, (start, end) in enumerate(zip(offsets[:-1], offsets[1:])):
				poly = indices[int(start):int(end)]
				count = len(poly) - 2
				triangles[cursor:cursor + count] = np.column_stack((
					np.repeat(poly[0], count), poly[1:-1], poly[2:]))
				mapping[cursor:cursor + count] = polygon_id
				cursor += count
		triangles.flags.writeable = False
		mapping.flags.writeable = False
		return triangles, mapping

	@staticmethod
	def _pack_polygons(polygons):
		"""Pack regular arrays directly and mixed row sequences with a simple loop."""
		if isinstance(polygons, np.ndarray) and polygons.ndim == 2:
			if polygons.shape[1] not in (3, 4):
				raise ValueError("regular polygon arrays must have three or four columns")
			if polygons.dtype.kind not in 'iu' and polygons.size:
				raise TypeError("polygon connectivity must use an integer dtype")
			width = polygons.shape[1]
			if polygons.shape[0] > np.iinfo(np.uint32).max - 1:
				raise OverflowError("polygon topology exceeds uint32 capacity")
			indices = polygons.reshape(-1)
			offsets = np.arange(polygons.shape[0] + 1, dtype=np.uint64) * width
			return indices, offsets
		rows = list(polygons)
		if not rows:
			return np.empty(0, dtype=np.uint32), np.array([0], dtype=np.uint32)
		arrays = []
		for row in rows:
			arr = np.asarray(row)
			if arr.ndim != 1 or arr.dtype.kind not in 'iu':
				raise TypeError("each polygon must be a one-dimensional integer sequence")
			if arr.dtype.kind == 'i' and np.any(arr < 0):
				raise ValueError("vertex indices cannot be negative")
			if arr.size and np.any(arr > np.iinfo(np.uint32).max):
				raise OverflowError("vertex indices exceed uint32 capacity")
			arrays.append(arr)
		lengths = np.fromiter((len(row) for row in arrays), dtype=np.int64)
		if np.any((lengths != 3) & (lengths != 4)):
			raise ValueError("only triangle and quad polygons are supported")
		# Normalize only after checking values so mixed signed/unsigned arrays
		# cannot promote to float or wrap negative values during concatenation.
		indices = np.concatenate([arr.astype(np.uint64, copy=False) for arr in arrays])
		offsets = np.empty(len(arrays) + 1, dtype=np.uint64)
		offsets[0] = 0
		np.cumsum(lengths, out=offsets[1:])
		if offsets[-1] > np.iinfo(np.uint32).max:
			raise OverflowError("polygon topology exceeds uint32 capacity")
		return indices, offsets

	@classmethod
	def createFromPolygons(cls, vertices, polygons, offsets=None, parent=None):
		"""Create a mesh with authoritative triangle/quad topology.

		Connectivity and offsets use uint32 internally. Quads use the fixed
		0-to-2 fan diagonal; this structural triangulation does not establish
		geometric validity for concave, self-intersecting, or nonplanar quads.
		"""
		mesh = cls(parent)
		mesh._vertices = np.asarray(vertices)
		if offsets is None:
			packed, offsets = cls._pack_polygons(polygons)
		else:
			packed = polygons
		mesh.setPolygons(packed, offsets)
		return mesh

	def setPolygons(self, connectivity, offsets=None):
		"""Atomically replace topology from packed CSR arrays or polygon rows."""
		coordinates = self._validated_polygon_coordinates(
			self.m_vertices, copy=not self.hasPolygonTopology())
		if offsets is None:
			connectivity, offsets = self._pack_polygons(connectivity)
		indices, offsets, lengths = self._validate_polygon_arrays(
			connectivity, offsets, len(self.m_vertices))
		triangles, mapping = self._triangulate_fan(indices, offsets, lengths)
		self._vertices = coordinates
		self._polygon_indices, self._polygon_offsets = indices, offsets
		self._faces = triangles
		self._triangle_to_polygon = mapping
		self._source_triangle_count = int(np.count_nonzero(lengths == 3))
		self._source_quad_count = int(np.count_nonzero(lengths == 4))
		self._edge_topology_revision += 1
		self.m_fcolors = np.empty((0, 4), dtype=np.ubyte)
		self.m_fnormals = np.empty((0, 3), dtype=np.float32)
		self.m_vnormals = np.empty((0, 3), dtype=np.float32)
		self.m_tindices = np.empty((0, 3), dtype=np.uint)
		self._invalidate_render_cache()
		self.invalidate_bb()

	def hasPolygonTopology(self):
		"""Return whether authoritative polygon connectivity is active."""
		return self._polygon_indices is not None

	def setVertexCoordinates(self, vertices):
		"""Replace coordinates without changing vertex count or index ordering.

		In polygon mode input must be finite real numeric data shaped (N,3); the
		mesh stores an owned C-contiguous float32 copy. Existing non-geometric
		attributes remain indexed as before.

		In-place writes through m_vertices remain possible but cannot be observed
		for cache invalidation; call this method after such edits when derived
		normals or render buffers must be refreshed.
		"""
		if not self.hasPolygonTopology():
			self.m_vertices = vertices
			return
		self.m_vertices = vertices

	def isTriangleMesh(self):
		return not self.hasPolygonTopology() or bool(np.all(np.diff(self._polygon_offsets) == 3))

	def isQuadMesh(self):
		return self.hasPolygonTopology() and bool(len(self._polygon_offsets) > 1 and np.all(np.diff(self._polygon_offsets) == 4))

	def getPolygons(self):
		"""Return polygon connectivity rows; legacy meshes return triangle views."""
		if self.hasPolygonTopology():
			return tuple(self._polygon_indices[int(a):int(b)] for a, b in zip(self._polygon_offsets[:-1], self._polygon_offsets[1:]))
		return tuple(self._faces[i] for i in range(len(self._faces)))

	def getQuads(self):
		"""Return a read-only (Q,4) view/copy; mixed meshes raise ValueError."""
		if not self.hasPolygonTopology():
			return np.empty((0, 4), dtype=self._faces.dtype)
		lengths = np.diff(self._polygon_offsets)
		if lengths.size and np.all(lengths == 3):
			return np.empty((0, 4), dtype=np.uint32)
		if np.any(lengths == 3):
			raise ValueError("mixed topology contains triangles; use getPolygons()")
		return self._polygon_indices.reshape(-1, 4)

	def getTriangles(self):
		"""Return the derived triangle array (legacy mode returns m_faces)."""
		return self.m_faces

	def getTriangleToPolygon(self):
		"""Return triangle-to-polygon mapping, or None for legacy meshes."""
		if self._triangle_to_polygon is None:
			return None
		view = self._triangle_to_polygon.view()
		view.flags.writeable = False
		return view

	def polygonCount(self):
		return len(self._polygon_offsets) - 1 if self.hasPolygonTopology() else len(self._faces)

	def triangleCount(self):
		return len(self._faces)

	def sourcePolygonTypeCounts(self):
		"""Return cached authoritative (triangle, quad) source polygon counts."""
		if not self.hasPolygonTopology():
			return len(self._faces), 0
		return self._source_triangle_count, self._source_quad_count

	def getPolygonEdges(self):
		"""Return unique undirected polygon edges without fan diagonals."""
		if not self.hasPolygonTopology():
			polygons = self._faces
			if not len(polygons):
				return np.empty((0, 2), dtype=self._faces.dtype)
			edges = np.concatenate((polygons[:, [0, 1]], polygons[:, [1, 2]], polygons[:, [2, 0]]))
		else:
			lengths = np.diff(self._polygon_offsets)
			polygons = self._polygon_indices
			if not len(lengths):
				return np.empty((0, 2), dtype=np.uint32)
			if np.all(lengths == 3):
				rows = polygons.reshape(-1, 3)
				edges = np.concatenate((rows[:, [0, 1]], rows[:, [1, 2]], rows[:, [2, 0]]))
			elif np.all(lengths == 4):
				rows = polygons.reshape(-1, 4)
				edges = np.concatenate((rows[:, [0, 1]], rows[:, [1, 2]], rows[:, [2, 3]], rows[:, [3, 0]]))
			else:
				rows = self.getPolygons()
				edges = np.concatenate([np.column_stack((poly, np.roll(poly, -1))) for poly in rows])
		edges.sort(axis=1)
		return np.unique(edges, axis=0)

	def _ensure_edge_indices(self):
		"""Cache sorted source-edge connectivity separately from face render buffers."""
		topology_key = (self._edge_topology_revision, id(self._polygon_indices), id(self._faces),
			self._polygon_indices.shape if self._polygon_indices is not None else None,
			self._faces.shape)
		if topology_key != self._edge_topology_key:
			self._edge_indices = self.getPolygonEdges().astype(np.uint32, copy=False).reshape(-1)
			self._edge_topology_key = topology_key
			self._edge_index_uploaded = False
			self._edge_coordinate_key = None
		coordinate_key = (id(self.m_vertices), self.m_vertices.shape, self.m_vertices.dtype.str)
		if coordinate_key != self._edge_coordinate_key:
			self._edge_coordinate_key = coordinate_key
			self._edge_vertex_uploaded = False
		return self._edge_indices

	def _compile_edge_program(self):
		"""Compile the small unlit shader used by source polygon edges."""
		vertex_source = """#version 330 core
layout(location=0) in vec3 aPos;
uniform mat4 model;
uniform mat4 view;
uniform mat4 projection;
void main() { gl_Position = projection * view * model * vec4(aPos, 1.0); }
"""
		fragment_source = """#version 330 core
uniform vec3 edgeColor;
out vec4 FragColor;
void main() { FragColor = vec4(edgeColor, 1.0); }
"""
		shaders = []
		try:
			for source, kind in ((vertex_source, GL_VERTEX_SHADER), (fragment_source, GL_FRAGMENT_SHADER)):
				shader = glCreateShader(kind)
				glShaderSource(shader, source)
				glCompileShader(shader)
				if not glGetShaderiv(shader, GL_COMPILE_STATUS):
					raise RuntimeError(glGetShaderInfoLog(shader))
				shaders.append(shader)
			program = glCreateProgram()
			for shader in shaders:
				glAttachShader(program, shader)
			glLinkProgram(program)
			if not glGetProgramiv(program, GL_LINK_STATUS):
				raise RuntimeError(glGetProgramInfoLog(program))
			self._edge_program = program
			self._edge_uniforms = {name: glGetUniformLocation(program, name)
				for name in ('model', 'view', 'projection', 'edgeColor')}
		finally:
			for shader in shaders:
				glDeleteShader(shader)

	def _render_polygon_edges(self):
		"""Draw cached source edges using original vertex coordinates."""
		indices = self._ensure_edge_indices()
		if not len(indices):
			return
		context, _, has_context = self._current_context_resources()
		if self._edge_program is None:
			self._compile_edge_program()
		if has_context:
			context_id = self._context_native_id(context)
			edge_resources = self._edge_context_vaos.get(context_id)
			if edge_resources is None:
				edge_resources = {'vao': None, '_context': context}
				self._edge_context_vaos[context_id] = edge_resources
			edge_vao = edge_resources['vao']
		else:
			edge_resources = None
			edge_vao = self._edge_vao
		if edge_vao is None:
			edge_vao = glGenVertexArrays(1)
			if edge_resources is None:
				self._edge_vao = edge_vao
			else:
				edge_resources['vao'] = edge_vao
		if self._edge_vbo is None:
			self._edge_vbo = glGenBuffers(1)
		if self._edge_ebo is None:
			self._edge_ebo = glGenBuffers(1)
		old_vao = int(glGetIntegerv(GL_VERTEX_ARRAY_BINDING))
		old_array_buffer = int(glGetIntegerv(GL_ARRAY_BUFFER_BINDING))
		old_program = int(glGetIntegerv(GL_CURRENT_PROGRAM))
		glBindVertexArray(edge_vao)
		glBindBuffer(GL_ARRAY_BUFFER, self._edge_vbo)
		if not self._edge_vertex_uploaded:
			glBufferData(GL_ARRAY_BUFFER, self.m_vertices.nbytes,
				np.ascontiguousarray(self.m_vertices, dtype=np.float32), GL_STATIC_DRAW)
		glVertexAttribPointer(0, 3, GL_FLOAT, False, 0, None)
		glEnableVertexAttribArray(0)
		glBindBuffer(GL_ELEMENT_ARRAY_BUFFER, self._edge_ebo)
		if not self._edge_index_uploaded:
			glBufferData(GL_ELEMENT_ARRAY_BUFFER, indices.nbytes, indices, GL_STATIC_DRAW)
		self._edge_vertex_uploaded = True
		self._edge_index_uploaded = True
		glUseProgram(self._edge_program)
		model = np.empty((4, 4), dtype=np.float32)
		projection = np.empty((4, 4), dtype=np.float32)
		glGetFloatv(GL_MODELVIEW_MATRIX, model)
		glGetFloatv(GL_PROJECTION_MATRIX, projection)
		glUniformMatrix4fv(self._edge_uniforms['model'], 1, GL_FALSE, model)
		glUniformMatrix4fv(self._edge_uniforms['view'], 1, GL_FALSE, np.identity(4, dtype=np.float32))
		glUniformMatrix4fv(self._edge_uniforms['projection'], 1, GL_FALSE, projection)
		glUniform3f(self._edge_uniforms['edgeColor'], *self.edge_color)
		width_range = glGetFloatv(GL_ALIASED_LINE_WIDTH_RANGE)
		line_width = min(max(float(self.edge_width), float(width_range[0])), float(width_range[1]))
		old_width = float(glGetFloatv(GL_LINE_WIDTH))
		polygon_modes = glGetIntegerv(GL_POLYGON_MODE)
		try:
			glPolygonMode(GL_FRONT_AND_BACK, GL_FILL)
			glLineWidth(line_width)
			glDrawElements(GL_LINES, len(indices), GL_UNSIGNED_INT, None)
		finally:
			glPolygonMode(GL_FRONT_AND_BACK, int(polygon_modes[0]))
			glLineWidth(old_width)
			glBindVertexArray(old_vao)
			glBindBuffer(GL_ARRAY_BUFFER, old_array_buffer)
			glUseProgram(old_program)

	def _render_overlay_surface(self):
		"""Draw a filled surface slightly behind its depth-tested edge overlay."""
		offset_enabled = glIsEnabled(GL_POLYGON_OFFSET_FILL)
		offset = (float(glGetFloatv(GL_POLYGON_OFFSET_FACTOR)),
			float(glGetFloatv(GL_POLYGON_OFFSET_UNITS)))
		try:
			glEnable(GL_POLYGON_OFFSET_FILL)
			glPolygonOffset(1.0, 1.0)
			self.renderWithShaders2()
		finally:
			glPolygonOffset(*offset)
			if not offset_enabled:
				glDisable(GL_POLYGON_OFFSET_FILL)

	def discardPolygonTopology(self):
		"""Convert derived triangles to writable legacy topology and clear polygon storage."""
		if not self.hasPolygonTopology():
			return
		self._faces = np.array(self._faces, copy=True)
		self._polygon_indices = self._polygon_offsets = self._triangle_to_polygon = None
		self._source_triangle_count = self._source_quad_count = 0
		self._edge_topology_revision += 1
		self._invalidate_render_cache()

	def _after_deep_copy(self, clone):
		"""Restore topology protection and clear caches on the detached copy."""
		if clone.hasPolygonTopology():
			for array in (clone._polygon_indices, clone._polygon_offsets,
					  clone._triangle_to_polygon, clone._faces):
				array.flags.writeable = False
		clone._invalidate_render_cache()
		clone._edge_vao = clone._edge_vbo = clone._edge_ebo = clone._edge_program = None
		clone._edge_uniforms = {}
		clone._edge_vertex_uploaded = False
		clone._edge_index_uploaded = False
		clone._context_vaos = {}
		clone._edge_context_vaos = {}
		clone._mock_context_resources = {'vao': None, 'configured_revision': -1}
		clone._share_group = None
		clone._share_group_is_mock_context = False

	def _is_runtime_attribute(self, name):
		"""Exclude per-context caches and context references from deep copies."""
		context_attributes = (
			'_context_vaos', '_edge_context_vaos', '_mock_context_resources',
			'_share_group', '_share_group_is_mock_context',
		)
		return name in context_attributes or super()._is_runtime_attribute(name)

	def _copy_attribute(self, name, value, memo):
		"""Copy material values while dropping context-owned texture objects."""
		if name != 'materials':
			return super()._copy_attribute(name, value, memo)
		materials = {}
		for material_name, material in value.items():
			copied = Mesh.Material()
			for field in ('ambient', 'diffuse', 'specular'):
				setattr(copied, field, list(getattr(material, field)))
			for field in ('alpha', 'shinines', 'dTexFileName'):
				setattr(copied, field, getattr(material, field))
			image = getattr(material, 'dTexImage', None)
			copied.dTexImage = image.copy() if image is not None and hasattr(image, 'copy') else super()._copy_attribute('dTexImage', image, memo)
			copied.dTexture = None
			materials[material_name] = copied
		return materials

	def addVertex(self, x, y, z):
		self._ensure_traditional_topology('addVertex')
		return super().addVertex(x, y, z)

	def addFace(self, face, ti=None):
		self._ensure_traditional_topology('addFace')
		self.m_faces = np.vstack([self.m_faces, face])
		if ti is not None and len(ti) == len(face):
			self.m_tindices = np.vstack([self.m_tindices, ti])

	def triangulate(self, vertices):
		triangles = []
		for i in range(1, len(vertices) - 1):
			triangle = [vertices[0], vertices[i], vertices[i + 1]]
			triangles.append(triangle)
		return triangles

	def addFaceX(self, face, ti=None):
		self._ensure_traditional_topology('addFaceX')
		def add_faces(faces, tis=None):
			if tis is not None:
				self.m_faces = np.vstack([self.m_faces] + faces)
				self.m_tindices = np.vstack([self.m_tindices] + tis)
			else:
				self.m_faces = np.vstack([self.m_faces] + faces)

		if ti is not None and len(ti) != len(face):
			raise ValueError("number of texture indices do not match face indices")

		if len(face) > 3:
			new_faces = self.triangulate(face)
			new_tis = self.triangulate(ti) if ti and len(ti) == len(face) else None
			add_faces(new_faces, new_tis)
		else:
			add_faces([face], [ti] if ti and len(ti) == len(face) else None)

	# def addFaceX(self, face, ti=None):
	# 	def add_faces(faces, tis=None):
	# 		last_idx = None
	# 		for f in faces:
	# 			t = tis.pop(0) if tis else None
	# 			last_idx = self.addFace(face=f, ti=t)
	# 		return last_idx

	# 	if ti is not None and len(ti) != len(face):
	# 		raise ValueError("number of texture indices do not match face indices")

	# 	if len(face) > 3:
	# 		new_faces = self.triangulate(face)
	# 		new_tis = self.triangulate(ti) if ti and len(ti) == len(face) else None
	# 		return add_faces(new_faces, new_tis)
	# 	else:
	# 		return add_faces([face], [ti] if ti and len(ti) == len(face) else None)

	@staticmethod
	def getNormal(v0, v1, v2):
		# wektor f.A->f.B
		v01 = v1 - v0

		# wektor f.A->f.C
		v02 = v2 - v0

		# iloczyn wektorowy
		cross_product = np.cross(v01, v02)

		# Normalizacja
		norm = np.linalg.norm(cross_product)
		vn = cross_product / norm if norm != 0 else cross_product

		return vn


	def test(self):
		self.addVertex(-5.0, -5.0, 0.0)
		self.addVertex(-5.0, 5.0, 0.0)
		self.addVertex(5.0, 5.0, 0.0)
		self.addVertex(5.0, -5.0, 0.0)

		self.addFace(0, 1, 2)
		self.addFace(2, 3, 0)

		return self

	@staticmethod
	def test2():
		phi = (1.0 + math.sqrt(5.0)) / 2.0

		vertices = [ [1, 1, 1],
			[1, 1, -1],
			[1, -1, 1],
			[1, -1, -1],
			[-1, 1, 1],
			[-1, 1, -1],
			[-1, -1, 1],
			[-1, -1, -1],
			[0, 1 / phi, phi],
			[0, 1 / phi, -phi],
			[0, -1 / phi, phi],
			[0, -1 / phi, -phi],
			[1 / phi, phi, 0],
			[1 / phi, -phi, 0],
			[-1 / phi, phi, 0],
			[-1 / phi, -phi, 0],
			[phi, 0, 1 / phi],
			[phi, 0, -1 / phi],
			[-phi, 0, 1 / phi],
			[-phi, 0, -1 / phi]]

		faces5 = [ [0, 12, 14, 4,8 ],
			[0, 16, 17, 1, 12 ],
			[0, 8, 10, 2,16 ],
			[1,9,5,14,12],
			[1,17,3,11,9],
			[2,13,3,17,16],
			[2,10,6,15,13],
			[3,13,15,7,11],
			[4,18,6,10,8],
			[4,14,5,19,18],
			[5,9,11,7,19],
			[6,18,19,7,15] ]

		mesh = Mesh()

		# Dodawanie wierzchołków
		for i in range(20):
			mesh.addVertex(vertices[i][0], vertices[i][1], vertices[i][2])

		# Dodawanie ścian
		for i in range(12):
			mesh.addFaceX([faces5[i][0], faces5[i][1], faces5[i][2], faces5[i][3], faces5[i][4]])

		return mesh

	def calcFN(self):
		faces = self.m_faces
		# Krok 1: Ekstrakcja współrzędnych wierzchołków
		v0_indices = faces[:, 0]
		v1_indices = faces[:, 1]
		v2_indices = faces[:, 2]

		v0 = self.m_vertices[v0_indices]
		v1 = self.m_vertices[v1_indices]
		v2 = self.m_vertices[v2_indices]

		# Krok 2: Obliczanie wektorów krawędziowych
		v01 = v1 - v0
		v02 = v2 - v0

		# Krok 3: Iloczyn wektorowy i normalizacja
		cross_products = np.cross(v01, v02)
		norms = np.linalg.norm(cross_products, axis=1)
		norms[norms == 0] = 1  # Zapobieganie dzieleniu przez zero
		self.m_fnormals = (cross_products.T / norms).T  # Normalizacja dla każdej normalnej
		self._invalidate_render_cache()

	def triangleArea(self, pA, pB, pC):
		vAB = np.array(pB) - np.array(pA)
		vAC = np.array(pC) - np.array(pA)
		cross_product = np.cross(vAB, vAC)
		area = 0.5 * np.linalg.norm(cross_product)
		return area

	def calcVN(self, weighted=True):
		faces = self.m_faces
		# Wyodrębnienie współrzędnych wierzchołków dla każdej ściany
		pA = self.m_vertices[faces[:, 0]]
		pB = self.m_vertices[faces[:, 1]]
		pC = self.m_vertices[faces[:, 2]]

		# # Obliczanie wektorów tworzących ściany
		# vAB = pB - pA
		# vAC = pC - pA

		# # Obliczanie normalnych za pomocą iloczynu wektorowego
		# normals = np.cross(vAB, vAC)

		vAB = self.m_vertices[faces[:, 1]] - self.m_vertices[faces[:, 0]]
		vAC = self.m_vertices[faces[:, 2]] - self.m_vertices[faces[:, 0]]

		# Ensure shapes are valid for cross product
		if vAB.shape[-1] not in (2, 3) or vAC.shape[-1] not in (2, 3):
			raise ValueError("vAB and vAC must be 2D or 3D vectors")

		normals = np.cross(vAB, vAC)


		if not weighted:
			normals_lengths = np.linalg.norm(normals, axis=1)
			normals_lengths[normals_lengths == 0] = 1  # Zapobieganie dzieleniu przez zero
			normals = normals / normals_lengths[:, np.newaxis]

		# Sumowanie normalnych dla wierzchołków — bincount zamiast np.add.at
		nv = len(self.m_vertices)
		faces_flat = faces.ravel()          # (3*nf,)
		normals_rep = np.repeat(normals, 3, axis=0)  # (3*nf, 3)
		tmpN = np.empty((nv, 3), dtype=np.float64)
		for d in range(3):
			tmpN[:, d] = np.bincount(faces_flat, weights=normals_rep[:, d], minlength=nv)

		# Normalizacja normalnych
		norms = np.linalg.norm(tmpN, axis=1)
		norms[norms == 0] = 1  # Zapobieganie dzieleniu przez zero
		self.m_vnormals = (tmpN / norms[:, np.newaxis]).astype(np.float32)
		self._invalidate_render_cache()

	@staticmethod
	def _array_layout_token(array):
		"""Describe buffer layout cheaply without comparing array contents."""
		return (id(array), getattr(array, 'shape', None),
			getattr(getattr(array, 'dtype', None), 'str', None))

	def _current_render_layout_key(self):
		material = self.materials[self.currentMaterial]
		return (
			self._array_layout_token(self.m_vertices),
			self._array_layout_token(self._faces),
			self._array_layout_token(self.m_vcolors),
			self._array_layout_token(self.m_fcolors),
			self._array_layout_token(self.m_vnormals),
			self._array_layout_token(self.m_fnormals),
			self._array_layout_token(self.m_tcoords),
			self._array_layout_token(self.m_tindices),
			bool(self.b_renderTexture), bool(material.hasTexture()),
			self.currentMaterial,
		)

	def _render_layout_needs_refresh(self):
		"""Check lightweight render state; array contents are compared only on rebuild."""
		return (self._render_layout is None
			or self._current_render_layout_key() != self._render_layout_key)

	def _refresh_render_layout(self):
		"""Rebuild cached CPU/GPU buffers when an application-visible layout changes."""
		key = self._current_render_layout_key()
		if self._render_layout is not None and key == self._render_layout_key:
			return self._render_layout

		self._invalidate_render_cache()
		drawVN = self.m_vnormals.shape[0] == self.m_vertices.shape[0]
		drawFN = self.m_fnormals.shape[0] == self.m_faces.shape[0]
		drawVC = self.m_vcolors.shape[0] == self.m_vertices.shape[0]
		drawFC = self.m_fcolors.shape[0] == self.m_faces.shape[0]
		material = self.materials[self.currentMaterial]
		drawT = (self.b_renderTexture and material.hasTexture()
			and self.m_tindices.shape[0] == self.m_faces.shape[0]
			and self.m_tcoords.ndim == 2 and self.m_tcoords.shape[1:] == (2,)
			and len(self.m_tcoords) > 0)
		shared_texture_indices = (drawT and np.array_equal(self.m_tindices, self.m_faces))
		needDuplication = (drawFC or drawFN or
			(drawT and (not shared_texture_indices
				or len(self.m_tcoords) != len(self.m_vertices))))
		self._render_layout = {
			'drawVN': drawVN, 'drawFN': drawFN,
			'drawVC': drawVC, 'drawFC': drawFC,
			'drawC': drawVC or drawFC, 'drawN': drawVN or drawFN,
			'drawT': drawT, 'needDuplication': needDuplication,
		}
		self._render_layout_key = key
		# Keep old array objects alive until the next key is computed so ids cannot be reused.
		self._render_layout_refs = (self.m_vertices, self._faces, self.m_vcolors,
			self.m_fcolors, self.m_vnormals, self.m_fnormals,
			self.m_tcoords, self.m_tindices)
		return self._render_layout


	def _prepare_render_buffers(self):
		layout = self._refresh_render_layout()
		drawVN, drawFN = layout['drawVN'], layout['drawFN']
		drawVC, drawFC = layout['drawVC'], layout['drawFC']
		drawC, drawN, drawT = layout['drawC'], layout['drawN'], layout['drawT']
		needDuplication = layout['needDuplication']
		if self.vBuf is None:
			# Sprawdzamy czy trzeba duplikować wierzchołki (gdy atrybuty mają różne indeksy)
			if needDuplication:
				# Duplikujemy wierzchołki - każdy trójkąt ma osobne kopie wierzchołków
				f = self.m_faces
				self.vBuf = self.m_vertices[f].reshape(-1, 3).astype(np.float32)  # (nf*3, 3)
				self.iBuf = np.arange(len(self.vBuf), dtype=np.uint32)  # (nf*3,) sekwencyjne indeksy

				if drawVC:
					self.cBuf = self.m_vcolors[f].reshape(-1, 4).astype(np.ubyte)
				elif drawFC:
					self.cBuf = np.repeat(self.m_fcolors, 3, axis=0).astype(np.ubyte)

				if drawVN:
					self.nBuf = self.m_vnormals[f].reshape(-1, 3).astype(np.float32)
				elif drawFN:
					self.nBuf = np.repeat(self.m_fnormals, 3, axis=0).astype(np.float32)
			else:
				# Używamy indeksowania - wysyłamy tylko unikalne wierzchołki
				self.vBuf = self.m_vertices.astype(np.float32)  # (nv, 3)
				self.iBuf = self.m_faces.astype(np.uint32).ravel()  # (nf*3,) flat array indeksów

				if drawVC:
					self.cBuf = self.m_vcolors.astype(np.ubyte)
				if drawVN:
					self.nBuf = self.m_vnormals.astype(np.float32)

		if drawT:
			if self.tBuf is None:
				# Tekstury - używamy m_tindices (które mogą być różne od m_faces w OBJ)
				if not needDuplication and np.array_equal(self.m_tindices, self.m_faces):
					self.tBuf = self.m_tcoords.astype(np.float32)
				else:
					self.tBuf = self.m_tcoords[self.m_tindices].reshape(-1, 2).astype(np.float32)

		# Wgraj dane do GPU tylko raz (nie przy każdej klatce)
		context, context_resources, has_context = self._current_context_resources()
		vao = context_resources['vao']
		needs_configuration = (not self._gpu_uploaded or
			context_resources['configured_revision'] != self._gpu_data_revision)
		if needs_configuration:
			upload_data = not self._gpu_uploaded
			# Tworzenie VAO - przechowuje cały stan vertex attributes
			if vao is None:
				vao = glGenVertexArrays(1)
				context_resources['vao'] = vao
				if not has_context:
					self.vao = vao
			glBindVertexArray(vao)

			if self.v_vbo is None:
				self.v_vbo = glGenBuffers(1)
			glBindBuffer(GL_ARRAY_BUFFER, self.v_vbo)
			if upload_data:
				glBufferData(GL_ARRAY_BUFFER, self.vBuf.nbytes, self.vBuf, GL_STATIC_DRAW)
			glVertexAttribPointer(0, 3, GL_FLOAT, False, 0, None)
			glEnableVertexAttribArray(0)
			self._gpu_attributes.add(0)

			# Element Buffer Object dla indeksów
			if self.ebo is None:
				self.ebo = glGenBuffers(1)
			glBindBuffer(GL_ELEMENT_ARRAY_BUFFER, self.ebo)
			if upload_data:
				glBufferData(GL_ELEMENT_ARRAY_BUFFER, self.iBuf.nbytes, self.iBuf, GL_STATIC_DRAW)

			if drawC:
				new_color_buffer = self.c_vbo is None
				if self.c_vbo is None:
					self.c_vbo = glGenBuffers(1)
				glBindBuffer(GL_ARRAY_BUFFER, self.c_vbo)
				if upload_data or new_color_buffer:
					glBufferData(GL_ARRAY_BUFFER, self.cBuf.nbytes, self.cBuf, GL_STATIC_DRAW)
				glVertexAttribPointer(1, 4, GL_UNSIGNED_BYTE, True, 0, None)
				glEnableVertexAttribArray(1)
				self._gpu_attributes.add(1)
			else:
				glDisableVertexAttribArray(1)

			if drawN:
				new_normal_buffer = self.n_vbo is None
				if self.n_vbo is None:
					self.n_vbo = glGenBuffers(1)
				glBindBuffer(GL_ARRAY_BUFFER, self.n_vbo)
				if upload_data or new_normal_buffer:
					glBufferData(GL_ARRAY_BUFFER, self.nBuf.nbytes, self.nBuf, GL_STATIC_DRAW)
				glVertexAttribPointer(2, 3, GL_FLOAT, True, 0, None)
				glEnableVertexAttribArray(2)
				self._gpu_attributes.add(2)
			else:
				glDisableVertexAttribArray(2)

			glBindVertexArray(0)  # Unbind VAO
			self._gpu_uploaded = True
			context_resources['configured_revision'] = self._gpu_data_revision

		# Tekstury mogą być ładowane dynamicznie, więc upload osobno
		if drawT:
			glBindVertexArray(vao)
			if self.t_vbo is None:
				self.t_vbo = glGenBuffers(1)
			glBindBuffer(GL_ARRAY_BUFFER, self.t_vbo)
			if not self._texture_uploaded:
				glBufferData(GL_ARRAY_BUFFER, self.tBuf.nbytes, self.tBuf, GL_STATIC_DRAW)
			glVertexAttribPointer(3, 2, GL_FLOAT, False, 0, None)
			glEnableVertexAttribArray(3)
			self._gpu_attributes.add(3)
			self._texture_uploaded = True
			glBindVertexArray(0)
		else:
			glBindVertexArray(vao)
			glDisableVertexAttribArray(3)
			self._gpu_attributes.discard(3)
			glBindVertexArray(0)

		return layout


	def renderWithShaders2(self):
		if getattr(self, '_shader_failed', False):
			return
		self._current_context_resources()
		self._ensure_current_material_texture()

		# Usuń flagę blokady - problem był w tym że nie pozwalała na normalne renderowanie
		# Zamiast tego OpenGL kolejkuje komendy więc nie ma problemu z "współbieżnością"

		if self.shader_program is None:
			# Inicjalizacja i konfiguracja shaderów

			try:
				vertex_shader = load_and_compile_shader('mesh.vert', GL_VERTEX_SHADER)
				fragment_shader = load_and_compile_shader('mesh.frag', GL_FRAGMENT_SHADER)
			except Exception as e:
				print( e )
				self._shader_failed = True
				return

			# Tworzenie programu shaderów
			program = glCreateProgram()
			glAttachShader(program, vertex_shader)
			glAttachShader(program, fragment_shader)
			glLinkProgram(program)

			# Sprawdzanie, czy program został powiązany poprawnie
			if not glGetProgramiv(program, GL_LINK_STATUS):
				print(glGetProgramInfoLog(program))
				glDeleteProgram(program)
				self._shader_failed = True
				return

			self.shader_program = program

			# Cache uniform locations (wywoływane tylko raz, nie w każdej klatce!)
			self.uniform_locs = {
				'useVColors': glGetUniformLocation(program, "useVColors"),
				'myColor': glGetUniformLocation(program, "myColor"),
				'useVNormals': glGetUniformLocation(program, "useVNormals"),
				'useTexture': glGetUniformLocation(program, "useTexture"),
				'texture1': glGetUniformLocation(program, "texture1"),
				'useFlatShading': glGetUniformLocation(program, "useFlatShading"),
				'model': glGetUniformLocation(program, "model"),
				'view': glGetUniformLocation(program, "view"),
				'projection': glGetUniformLocation(program, "projection")
			}

			# Usuwanie shaderów (już nie są potrzebne po powiązaniu programu)
			glDeleteShader(vertex_shader)
			glDeleteShader(fragment_shader)

		# Używanie programu shaderów
		glUseProgram(self.shader_program)

		layout = self._prepare_render_buffers()
		drawC, drawN, drawT = layout['drawC'], layout['drawN'], layout['drawT']
		# Używamy cache'owanych uniform locations zamiast glGetUniformLocation w każdej klatce
		dC = self.materials[self.currentMaterial].diffuse + [self.materials[self.currentMaterial].alpha]
		glUniform4f(self.uniform_locs['myColor'], dC[0], dC[1], dC[2], dC[3])
		glUniform1i(self.uniform_locs['useVColors'], 1 if drawC else 0)
		glUniform1i(self.uniform_locs['useVNormals'], 1 if drawN else 0)

		if drawT:
			glActiveTexture(GL_TEXTURE0)
			glBindTexture(GL_TEXTURE_2D, self.materials[self.currentMaterial].dTexture.textureId())
			glUniform1i(self.uniform_locs['texture1'], 0)
			glUniform1i(self.uniform_locs['useTexture'], 1)
		else:
			glUniform1i(self.uniform_locs['useTexture'], 0)

		glUniform1i(self.uniform_locs['useFlatShading'], 0 if self.b_renderSmooth else 1)

		# Bindujemy VAO - automatycznie ustawia wszystkie vertex attributes
		glBindVertexArray(self._surface_vao())

		# Pobierz macierze z OpenGL (konieczne dla poprawnego wyświetlania)
		model = np.empty((4,4), dtype=np.float32)
		projection = np.empty((4,4), dtype=np.float32)
		view = np.identity(4, dtype=np.float32)

		glGetFloatv(GL_MODELVIEW_MATRIX, model)
		glGetFloatv(GL_PROJECTION_MATRIX, projection)

		# Używamy cache'owanych uniform locations
		glUniformMatrix4fv(self.uniform_locs['model'], 1, GL_FALSE, model)
		glUniformMatrix4fv(self.uniform_locs['view'], 1, GL_FALSE, view)
		glUniformMatrix4fv(self.uniform_locs['projection'], 1, GL_FALSE, projection)

		# Używamy glDrawElements zamiast glDrawArrays - renderuje tylko unikalne wierzchołki
		glDrawElements(GL_TRIANGLES, len(self.iBuf), GL_UNSIGNED_INT, None)

		# Unbind VAO
		glBindVertexArray(0)

		glUseProgram(0) # Wyłączenie programu shaderów

		# Podstawowe statystyki (pierwszy frame)
		if not hasattr(self, '_frame_count'):
			self._frame_count = 0
			print(f"\n=== MESH RENDERING STARTED ===")
			print(f"Triangles: {len(self.iBuf)//3:,}, Unique Vertices: {len(self.vBuf):,}")
			print(f"Memory: Vertices={self.vBuf.nbytes/1024/1024:.1f}MB, Indices={self.iBuf.nbytes/1024/1024:.1f}MB")

		self._frame_count += 1


	# def renderWithShaders(self):
	# 	if self.shader_program is None:
	# 		# Inicjalizacja i konfiguracja shaderów
	# 		vertex_shader = compile_shader(Mesh_vertex_shader_code, GL_VERTEX_SHADER)
	# 		fragment_shader = compile_shader(Mesh_fragment_shader_code, GL_FRAGMENT_SHADER)

	# 		# Tworzenie programu shaderów
	# 		self.shader_program = glCreateProgram()
	# 		glAttachShader(self.shader_program, vertex_shader)
	# 		glAttachShader(self.shader_program, fragment_shader)
	# 		glLinkProgram(self.shader_program)

	# 		# Sprawdzanie, czy program został powiązany poprawnie
	# 		if not glGetProgramiv(self.shader_program, GL_LINK_STATUS):
	# 			print(glGetProgramInfoLog(self.shader_program))
	# 			raise Exception("Error linking shaders")

	# 		# Usuwanie shaderów (już nie są potrzebne po powiązaniu programu)
	# 		glDeleteShader(vertex_shader)
	# 		glDeleteShader(fragment_shader)

	# 	# Używanie programu shaderów
	# 	glUseProgram(self.shader_program)

	# 	drawN = self.m_vnormals.shape[0] == self.m_vertices.shape[0]
	# 	drawC = self.m_vcolors.shape[0] == self.m_vertices.shape[0]

	# 	# Przygotowanie VBOs i EBO
	# 	if self.vbo is None:
	# 		self.vbo = glGenBuffers(1)
	# 	glBindBuffer(GL_ARRAY_BUFFER, self.vbo)
	# 	glBufferData(GL_ARRAY_BUFFER, self.m_vertices.nbytes, self.m_vertices, GL_STATIC_DRAW)

	# 	if drawC:
	# 		if self.cvbo is None:
	# 			self.cvbo = glGenBuffers(1)
	# 		glBindBuffer(GL_ARRAY_BUFFER, self.cvbo)
	# 		glBufferData(GL_ARRAY_BUFFER, self.m_vcolors.nbytes, self.m_vcolors, GL_STATIC_DRAW)

	# 	if drawN:
	# 		if self.nvbo is None:
	# 			self.nvbo = glGenBuffers(1)
	# 		glBindBuffer(GL_ARRAY_BUFFER, self.nvbo)
	# 		glBufferData(GL_ARRAY_BUFFER, self.m_vnormals.nbytes, self.m_vnormals, GL_STATIC_DRAW)


	# 	if self.ebo is None:
	# 		self.ebo = glGenBuffers(1)
	# 	glBindBuffer(GL_ELEMENT_ARRAY_BUFFER, self.ebo)
	# 	glBufferData(GL_ELEMENT_ARRAY_BUFFER, self.m_faces.nbytes, self.m_faces, GL_STATIC_DRAW)


	# 	# Konfiguracja atrybutów wierzchołków
	# 	glBindBuffer(GL_ARRAY_BUFFER, self.vbo)
	# 	glVertexAttribPointer(0, 3, GL_FLOAT, False, 0, None)
	# 	glEnableVertexAttribArray(0)

	# 	useVColors_loc = glGetUniformLocation(self.shader_program, "useVColors")
	# 	if drawC:
	# 		glBindBuffer(GL_ARRAY_BUFFER, self.cvbo)
	# 		glVertexAttribPointer(1, 4, GL_UNSIGNED_BYTE, True, 0, None)
	# 		glEnableVertexAttribArray(1)
	# 		glUniform1i(useVColors_loc, 1)
	# 	else:
	# 		glUniform1i(useVColors_loc, 0)

	# 	useVNormals_loc = glGetUniformLocation(self.shader_program, "useVNormals")
	# 	if drawN:
	# 		glBindBuffer(GL_ARRAY_BUFFER, self.nvbo)
	# 		glVertexAttribPointer(2, 3, GL_FLOAT, True, 0, None)
	# 		glEnableVertexAttribArray(2)
	# 		glUniform1i(useVNormals_loc, 1)
	# 	else:
	# 		glUniform1i(useVNormals_loc, 0)

	# 	useTexture_loc = glGetUniformLocation(self.shader_program, "useTexture")
	# 	glUniform1i(useTexture_loc, 0)

	# 	model_loc = glGetUniformLocation(self.shader_program, "model")
	# 	view_loc = glGetUniformLocation(self.shader_program, "view")
	# 	projection_loc = glGetUniformLocation(self.shader_program, "projection")

	# 	model = np.array((4,4),dtype=np.float32)
	# 	projection = np.array((4,4),dtype=np.float32)

	# 	glGetFloatv(GL_MODELVIEW_MATRIX, model)
	# 	glGetFloatv(GL_PROJECTION_MATRIX, projection)

	# 	view = np.array([[1,0,0,0],[0,1,0,0],[0,0,1,0],[0,0,0,1]], dtype=np.float32)

	# 	glUniformMatrix4fv(model_loc, 1, GL_FALSE, model)
	# 	glUniformMatrix4fv(view_loc, 1, GL_FALSE, view)
	# 	glUniformMatrix4fv(projection_loc, 1, GL_FALSE, projection)


	# 	# Renderowanie
	# 	glBindBuffer(GL_ELEMENT_ARRAY_BUFFER, self.ebo)
	# 	glDrawElements(GL_TRIANGLES, len(self.m_faces) * 3, GL_UNSIGNED_INT, None)

	# 	# Oczyszczanie
	# 	glBindBuffer(GL_ARRAY_BUFFER, 0)
	# 	glBindBuffer(GL_ELEMENT_ARRAY_BUFFER, 0)

	# 	glDisableVertexAttribArray(0)
	# 	if drawC:
	# 		glDisableVertexAttribArray(1)
	# 	if drawN:
	# 		glDisableVertexAttribArray(2)

	# 	glUseProgram(0) # Wyłączenie programu shaderów

	@property
	def is_transparent(self):
		alpha = self.materials[self.currentMaterial].alpha
		mode = self.edge_display_mode
		result = (mode != 'edges' and
			(mode in ('faces', 'faces_edges') or (mode is None and self.gl_renderAs == GL_TRIANGLES))
			and alpha < 0.999)
		# Debug: print tylko gdy się zmienia
		if not hasattr(self, '_last_is_transparent') or self._last_is_transparent != result:
			print(f"[MESH] '{self.label}' is_transparent changed: {getattr(self, '_last_is_transparent', None)} -> {result} (alpha={alpha:.3f})")
			self._last_is_transparent = result
		return result

	def _compile_wboit_shader(self):
		"""Kompiluje shader WBOIT dla tego mesha."""
		print(f"[WBOIT] Kompilowanie WBOIT shader...")
		try:
			vs = load_and_compile_shader('mesh.vert', GL_VERTEX_SHADER)
			fs = load_and_compile_shader('wboit_mesh.frag', GL_FRAGMENT_SHADER)
			prog = glCreateProgram()
			glAttachShader(prog, vs)
			glAttachShader(prog, fs)
			glLinkProgram(prog)
			if not glGetProgramiv(prog, GL_LINK_STATUS):
				print(glGetProgramInfoLog(prog))
				glDeleteProgram(prog)
				return
			glDeleteShader(vs)
			glDeleteShader(fs)

			# USUŃ stary shader jeśli istnieje
			if self.wboit_shader is not None:
				glDeleteProgram(self.wboit_shader)

			self.wboit_shader = prog
			self.wboit_uniform_locs = {
				'model':          glGetUniformLocation(prog, 'model'),
				'view':           glGetUniformLocation(prog, 'view'),
				'projection':     glGetUniformLocation(prog, 'projection'),
				'myColor':        glGetUniformLocation(prog, 'myColor'),
				'useVColors':     glGetUniformLocation(prog, 'useVColors'),
				'useVNormals':    glGetUniformLocation(prog, 'useVNormals'),
				'useTexture':     glGetUniformLocation(prog, 'useTexture'),
				'useFlatShading': glGetUniformLocation(prog, 'useFlatShading'),
				'texture1':       glGetUniformLocation(prog, 'texture1'),
				'u_wboit_pass':   glGetUniformLocation(prog, 'u_wboit_pass'),
				'u_cameraPos':    glGetUniformLocation(prog, 'u_cameraPos'),
			}
			print(f"[WBOIT] Shader skompilowany: program={prog}")
		except Exception as e:
			print(f"WBOIT mesh shader error: {e}")
			self._shader_failed = True

	def _apply_polygon_mode(self):
		if self.gl_renderAs == GL_POINTS:
			glPolygonMode(GL_FRONT, GL_POINT)
			glPolygonMode(GL_BACK, GL_POINT)
		elif self.gl_renderAs == GL_LINES:
			glPolygonMode(GL_FRONT, GL_LINE)
			glPolygonMode(GL_BACK, GL_LINE)
		else:
			glPolygonMode(GL_FRONT, GL_FILL)
			glPolygonMode(GL_BACK, GL_FILL)

	def render_wboit(self, pass_idx, cull_mode=None, camera_pos=None):
		"""WBOIT rendering – tylko dla przezroczystych mesha (is_transparent=True).
		Wywoływane gdy AP.wboit_pass >= 0.
		"""
		# Renderujemy wyłącznie przezroczyste meshe – nieprzezroczyste są obsługiwane
		# w normalnym opaque pass z poprawnym depth testem.
		if not self.is_transparent:
			return

		if not len(self.m_faces):
			return
		self._current_context_resources()
		self._ensure_current_material_texture()

		if getattr(self, '_shader_failed', False):
			return
		if self.wboit_shader is None:
			self._compile_wboit_shader()
		if self.wboit_shader is None:
			return
		# Refresh identical geometry/attribute buffers before either opaque or WBOIT drawing.
		self._prepare_render_buffers()
		if self._surface_vao() is None:
			return

		# Workspace ustawia stan OpenGL - mesh tylko używa
		glUseProgram(self.wboit_shader)
		glUniform1i(self.wboit_uniform_locs['u_wboit_pass'], pass_idx)

		mat = self.materials[self.currentMaterial]
		dC  = mat.diffuse + [mat.alpha]
		glUniform4f(self.wboit_uniform_locs['myColor'], *dC)

		layout = self._refresh_render_layout()
		drawC = layout['drawC']
		drawN = layout['drawN']
		drawT = layout['drawT']

		glUniform1i(self.wboit_uniform_locs['useVColors'],    1 if drawC else 0)
		glUniform1i(self.wboit_uniform_locs['useVNormals'],   1 if drawN else 0)
		glUniform1i(self.wboit_uniform_locs['useFlatShading'], 0 if self.b_renderSmooth else 1)

		if drawT:
			glActiveTexture(GL_TEXTURE0)
			glBindTexture(GL_TEXTURE_2D, mat.dTexture.textureId())
			glUniform1i(self.wboit_uniform_locs['texture1'],  0)
			glUniform1i(self.wboit_uniform_locs['useTexture'], 1)
		else:
			glUniform1i(self.wboit_uniform_locs['useTexture'], 0)

		model      = np.empty((4, 4), dtype=np.float32)
		projection = np.empty((4, 4), dtype=np.float32)
		view       = np.identity(4,   dtype=np.float32)
		glGetFloatv(GL_MODELVIEW_MATRIX,  model)
		glGetFloatv(GL_PROJECTION_MATRIX, projection)
		glUniformMatrix4fv(self.wboit_uniform_locs['model'],      1, GL_FALSE, model)
		glUniformMatrix4fv(self.wboit_uniform_locs['view'],       1, GL_FALSE, view)
		glUniformMatrix4fv(self.wboit_uniform_locs['projection'], 1, GL_FALSE, projection)

		# Przekaż pozycję kamery do weight function
		if camera_pos is not None:
			glUniform3f(self.wboit_uniform_locs['u_cameraPos'], *camera_pos)
		else:
			# Fallback - użyj (0, 0, 200) jako domyślna pozycja kamery
			glUniform3f(self.wboit_uniform_locs['u_cameraPos'], 0.0, 0.0, 200.0)

		glPolygonMode(GL_FRONT, GL_FILL)
		glPolygonMode(GL_BACK, GL_FILL)
		glBindVertexArray(self._surface_vao())

		# Workspace ustawia culling - mesh tylko rysuje
		# (Nie robimy tutaj włączania/wyłączania culling ani dwóch draw calls)
		glDrawElements(GL_TRIANGLES, len(self.iBuf), GL_UNSIGNED_INT, None)

		glBindVertexArray(0)
		glUseProgram(0)

	def _ensure_current_material_texture(self):
		"""Create and release GPU textures only while a mesh render context is active."""
		self._release_pending_material_textures()
		material = self.materials.get(self.currentMaterial)
		if material is None or material.dTexture is not None or material.dTexImage is None:
			return
		if material.dTexImage.isNull():
			return
		material.dTexture = QOpenGLTexture(material.dTexImage.mirrored())

	def _release_pending_material_textures(self):
		"""Release textures queued by GUI edits while a valid GL context is current."""
		pending, self._pending_texture_release = self._pending_texture_release, []
		for texture in pending:
			texture.destroy()

	def setMaterialTextureImage(self, material_name, image, filename=''):
		"""Replace CPU texture data and defer old GPU resource release to rendering."""
		if material_name not in self.materials:
			raise KeyError(material_name)
		material = self.materials[material_name]
		if material.dTexture is not None:
			self._pending_texture_release.append(material.dTexture)
		material.dTexture = None
		material.dTexImage = image.copy()
		material.dTexFileName = filename
		self._invalidate_render_cache()

	def removeMaterialTexture(self, material_name):
		"""Remove CPU texture data and defer GPU resource release to rendering."""
		if material_name not in self.materials:
			raise KeyError(material_name)
		material = self.materials[material_name]
		if material.dTexture is not None:
			self._pending_texture_release.append(material.dTexture)
		material.dTexture = None
		material.dTexImage = None
		material.dTexFileName = ''
		self._invalidate_render_cache()

	def renderSelf(self):
		from .globals import AP

		if AP.wboit_pass is not None:
			if AP.wboit_pass >= 0:
				# WBOIT passes (0=accum, 1=reveal): tylko przezroczyste meshe przez WBOIT shader.
				# Nieprzezroczyste są już wyrenderowane w opaque pass – pomijamy je tutaj.
				if self.is_transparent:
					self.render_wboit(AP.wboit_pass)
				return
			else:
				# AP.wboit_pass == -1: opaque-only pass.
				# Pomijamy przezroczyste – zostaną wyrenderowane przez WBOIT.
				if self.is_transparent:
					return
				# Nieprzezroczyste: przepadaj do normalnego renderowania poniżej.

		# New display modes leave gl_renderAs untouched for legacy callers.
		mode = self.edge_display_mode
		if mode == 'edges':
			self._render_polygon_edges()
			return
		# Normalne renderowanie
		if not len(self.m_faces):
			PointCloud.renderSelf(self)
		else:
			glEnable(GL_COLOR_MATERIAL)
			glColorMaterial(GL_FRONT_AND_BACK, GL_AMBIENT_AND_DIFFUSE)
			if mode in ('faces', 'faces_edges'):
				glPolygonMode(GL_FRONT_AND_BACK, GL_FILL)
			elif mode in ('triangles', 'vertices'):
				glPolygonMode(GL_FRONT_AND_BACK, GL_LINE if mode == 'triangles' else GL_POINT)
			else:
				self._apply_polygon_mode()

			if self.is_transparent:
				# Dwuprzebiegowy render dla przezroczystych zamkniętych siatek:
				# 1. tylne ścianki (back faces) – rysowane pierwsze (dalej od kamery)
				# 2. przednie ścianki (front faces) – rysowane drugie (bliżej kamery)
				# Gwarantuje poprawny back-to-front bez sortowania trójkątów.
				glEnable(GL_CULL_FACE)
				glCullFace(GL_FRONT)
				(self._render_overlay_surface if mode == 'faces_edges'
					else self.renderWithShaders2)()
				glCullFace(GL_BACK)
				(self._render_overlay_surface if mode == 'faces_edges'
					else self.renderWithShaders2)()
				glDisable(GL_CULL_FACE)
			else:
				(self._render_overlay_surface if mode == 'faces_edges'
					else self.renderWithShaders2)()
			if mode == 'faces_edges' and AP.wboit_pass in (None, -1):
				self._render_polygon_edges()

			glDisable(GL_COLOR_MATERIAL)





	def invert_normals(self):
		if not self.hasPolygonTopology():
			for i in range(self.m_faces.shape[0]):
				tmp = self.m_faces[i][0]
				self.m_faces[i][0] = self.m_faces[i][2]
				self.m_faces[i][2] = tmp
			self.calcVN()
			self._edge_topology_revision += 1
			self._invalidate_render_cache()
			return

		old_triangles = self._faces
		new_connectivity = np.array(self._polygon_indices, copy=True)
		lengths = np.diff(self._polygon_offsets).astype(np.int64)
		if lengths.size and np.all(lengths == 3):
			rows = new_connectivity.reshape(-1, 3)
			rows[:, 1:] = rows[:, [2, 1]]
		elif lengths.size and np.all(lengths == 4):
			rows = new_connectivity.reshape(-1, 4)
			rows[:, 1:] = rows[:, [3, 2, 1]]
		else:
			for start, end in zip(self._polygon_offsets[:-1], self._polygon_offsets[1:]):
				start, end = int(start), int(end)
				new_connectivity[start + 1:end] = self._polygon_indices[start + 1:end][::-1]
		new_connectivity.flags.writeable = False
		triangles, mapping = self._triangulate_fan(new_connectivity, self._polygon_offsets, lengths)
		if lengths.size and np.all(lengths == 4):
			order = np.arange(len(old_triangles), dtype=np.int64).reshape(-1, 2)[:, ::-1].reshape(-1)
		elif lengths.size and np.all(lengths == 3):
			order = np.arange(len(old_triangles), dtype=np.int64)
		else:
			triangle_offsets = np.empty(len(lengths) + 1, dtype=np.int64)
			triangle_offsets[0] = 0
			np.cumsum(lengths - 2, out=triangle_offsets[1:])
			quad_ids = np.flatnonzero(lengths == 4)
			order = np.arange(len(old_triangles), dtype=np.int64)
			starts = triangle_offsets[quad_ids]
			order[starts] = starts + 1
			order[starts + 1] = starts
		self._faces = triangles
		self._polygon_indices = new_connectivity
		self._triangle_to_polygon = mapping
		if len(self.m_fcolors) == len(old_triangles):
			self.m_fcolors = np.array(self.m_fcolors[order], copy=True)
		if len(self.m_tindices) == len(old_triangles):
			self.m_tindices = np.array(self.m_tindices[order][:, [0, 2, 1]], copy=True)
		self.calcFN()
		self.calcVN()
		self._invalidate_render_cache()


	def export_as_obj(self, obj_file_name='v:/fast_test.obj'):
		"""Export derived triangle geometry; polygon connectivity is not preserved."""
		objFile = open(obj_file_name, 'w')
		objFile.write(f"# .obj file created with pyDpVision\n\n")
		for pt in self.m_vertices:
			txt = f"v {pt[0]:.6f} {pt[1]:.6f} {pt[2]:.6f}\n"
			objFile.write(txt)
		objFile.write(f"# {self.m_vertices.shape[0]} vertices, 0 vertices normals\n\n")

		for tr in self.m_faces:
			txt = f"f {tr[0]+1} {tr[1]+1} {tr[2]+1}\n"
			objFile.write(txt)
		objFile.write(f"# {self.m_faces.shape[0]} faces, 0 coords texture\n\n")

		objFile.close()

	@staticmethod
	def create(vertices = [], faces = [], invert_normals = False):
		mesh = Mesh()
		mesh.m_vertices = np.array(vertices, dtype=np.float32)
		mesh.m_faces =  np.array(faces, dtype=np.uint)
		#mesh.m_vcolors = np.zeros((len(vertices), 4), dtype=np.ubyte)
		#mesh.m_vcolors[:] = [255,255,0,255]

		if invert_normals:
			mesh.invert_normals()
		else:
			mesh.calcVN()

		return mesh

	def to_grid25D(self, **kwargs):
		from .conversion import mesh_to_grid25D
		return mesh_to_grid25D(self, **kwargs)

	def info(self):
		return f"Mesh: {len(self.m_vertices)} vertices, {len(self.m_faces)} faces"
