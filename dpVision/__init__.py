# __init__.py

from .annotation import Annotation
#from .annotationEdge import AnnotationEdge
from .annotationElipsoide import AnnotationElipsoide
from .annotationPath import AnnotationPath
from .annotationPlane import AnnotationPlane
from .annotationPoint import AnnotationPoint
from .annotationSphere import AnnotationSphere
from .annotationTriangle import AnnotationTriangle
from .baseObject import BaseObject
from .binaryVolume import BinaryVolume
from .fingerprint import (
	FINGERPRINT_ENCODING_VERSION, FingerprintResult, FingerprintStatus,
	SavedContentKind, SavedContentState, content_fingerprint,
	fingerprint_value, projected_fingerprint, clear_saved_content,
	record_saved_content, saved_content_state,
)
from .colormaps import make_colormap, COLORMAPS
from .conversion import mesh_to_grid25D, grid_to_mesh
from .dHJoint import DHJoint
from .dHModel import DHModel, DHLink
from .globals import Globals, AP
from .gridData64 import GridData64
from .sphereGrid import SphereGrid
from .image import Image
from .nDimCloud import NDimCloud
from .mainApplication import MainApplication
from .mesh import Face, Mesh
from .motion import Motion
from .object import Object
from .parser import Parser
from .parser import ThreadedParser
from .pluginInterface import PluginInterface
from .pointCloud import Vertex, PointCloud
from .prosta import Prosta, Prosta3D, intersection_point, intersection_point2
from .shaders import load_and_compile_shader, compile_shader
from .sphere import Sphere
from .transform import Transform
from .virtualTransform import VirtualTransform
# VirtualXRay and the RTG backend now live in plugins/virtRTG.
from .volumetric import Volumetric, SliceMetadata
from .volumeInterop import binary_from_threshold, mask_volumetric
from .volumeGeometry import (
	GeometryError, UnsupportedGeometryError, GeometryKind, GeometryProvenance,
	SliceGeometry, RegularGridGeometry, SliceStackGeometry,
	SliceStackClassification, VolumeGeometry, classify_slice_stack,
	grids_congruent, compose_intrinsic_affine,
)
from .workspace import Workspace, move_sibling
# Legacy direct RTG exports stay disabled here because plugin loading owns that integration.
# from .xrayProjection import (
# 	XRayProjectionGeometry,
# 	XRayPhysicsModel,
# 	XRayProjectionQualityProfile,
# 	XRayProjectionConfig,
# 	XRayProjectionStats,
# 	ProjectedTrianglePixelStack,
# 	XRayScalarPreprocessor,
# 	XRayPresentationModel,
# 	RawPresentationModel,
# 	FilmLikePresentationModel,
# 	DigitalRadiographyPresentationModel,
# 	ensure_xray_source_config,
# 	XRaySampleSource,
# 	MeshXRaySource,
# 	VolumetricXRaySource,
# 	XRayProjector,
# 	XRayScene,
# 	normalize_projection_to_uint8,
# 	normalize_projection_to_uint16,
# 	save_projection_png,
# 	save_projection_tiff,
# 	save_projection_dicom,
# )


__all__ = [
			"Annotation", #"AnnotationEdge",
			"AnnotationElipsoide", "AnnotationPath", "AnnotationPlane", "AnnotationPoint", "AnnotationSphere", "AnnotationTriangle",
		    "BaseObject",
		    "BinaryVolume",
		    "FINGERPRINT_ENCODING_VERSION", "FingerprintResult", "FingerprintStatus",
		    "SavedContentKind", "SavedContentState", "content_fingerprint",
		    "fingerprint_value", "projected_fingerprint",
		    "clear_saved_content", "record_saved_content", "saved_content_state",
			"mesh_to_grid25D", "grid_to_mesh",
			"DHJoint", "DHModel", "DHLink",
			"Globals", "AP",
			"GridData64", "SphereGrid", "make_colormap", "COLORMAPS",
			"Image",
			"MainApplication",
			"Face", "Mesh",
			"Motion", "NDimCloud", "Object",
			"Parser",
			"ThreadedParser",
			"PluginInterface",
			"Vertex", "PointCloud",
			"Prosta", "Prosta3D", "intersection_point", "intersection_point2",
			"load_and_compile_shader", "load_shader", "compile_shader",
			"Sphere",
			"Transform",
			"VirtualTransform",
			# "VirtualXRay" is provided by plugins/virtRTG/pluginMain.py at runtime.
			"Volumetric", "SliceMetadata",
			"binary_from_threshold", "mask_volumetric",
			"GeometryError", "UnsupportedGeometryError", "GeometryKind", "GeometryProvenance",
			"SliceGeometry", "RegularGridGeometry", "SliceStackGeometry",
			"SliceStackClassification", "VolumeGeometry", "classify_slice_stack",
			"grids_congruent", "compose_intrinsic_affine",
			"Workspace",
			"move_sibling",
			# "XRayProjectionGeometry", "XRayPhysicsModel", "XRayProjectionQualityProfile", "XRayProjectionConfig", "XRayProjectionStats", "ProjectedTrianglePixelStack",
			# "XRayScalarPreprocessor", "ensure_xray_source_config",
			# "XRayPresentationModel", "RawPresentationModel", "FilmLikePresentationModel", "DigitalRadiographyPresentationModel",
			# "XRaySampleSource", "MeshXRaySource", "VolumetricXRaySource", "XRayProjector", "XRayScene",
			# "normalize_projection_to_uint8", "normalize_projection_to_uint16",
			# "save_projection_png", "save_projection_tiff", "save_projection_dicom",
		]
