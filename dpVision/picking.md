# Object picking query contract

`dpVision.picking` provides renderer-independent query and result values. It does
not traverse a scene, rank hits, select objects, test visibility, or require a
viewer or OpenGL context. A caller supplies a `ViewTransformSnapshot` and Qt
logical screen position; the object type owns its hit detection and may return
zero, one, or several `PickHit` records.

## PickingContext

Construct `PickingContext(snapshot, screen_position, tolerance_pixels=5.0)`.
Construction copies the `ViewTransformSnapshot` and derives all query geometry
from it and the finite `(x, y)` logical-pixel position. This prevents callers
from passing inconsistent screen positions, segments and rays. The position is
top-left-origin Qt logical coordinates; tolerance is finite, nonnegative logical
pixels. The context exposes:

- `snapshot`: a detached view snapshot.
- `screen_position`: detached, read-only float64 `(x, y)`.
- `segment`: the finite near-to-far `Segment3D` in scene/world millimeters.
- `ray`: the corresponding near-origin `Ray3D`, retaining `t` in `[0, 1]`.
- `tolerance_pixels`: the screen-space tolerance.

Ray direction is unnormalized. Its parameter is dimensionless for this finite
segment, not a physical distance. `local_ray(object_to_world)` applies the
inverse affine transform to origin and direction without normalizing; nested,
rotated and nonuniformly scaled transforms preserve the same parameter interval.
The supplied transform maps object-local coordinates to scene/world
millimeters.

`PickingContext` uses object identity for equality and hashing. Its snapshot
matrices are immutable even if callers try to re-enable NumPy writes, so the
derived segment and ray cannot be invalidated through the exposed arrays.

## PickHit

`PickHit(object, position, element_type, element_id=None, screen_distance=0.0,
ray_parameter=None, metadata=None)` describes one hit. `position` is a detached,
read-only finite float64 world-mm coordinate. `screen_distance` is finite and
nonnegative logical pixels. `element_type` is an open, nonempty string
identifier; plugins can use namespaced identifiers without host registration.
`element_id` and `metadata` are optional, type-specific values and are otherwise
unrestricted.

When supplied, `ray_parameter` is a finite nonnegative parameter for an exact
intersection on the context ray. The producing object must ensure the parameter
falls in the context ray's interval. Omit it for approximate screen-proximity
hits whose representative world point is off-ray; do not infer an intersection
from proximity alone. The host validates scalar shape and finiteness but does
not require every accepted hit to be an exact ray intersection.
`PickHit` also uses object identity for equality and hashing. The API does not
apply a context-independent upper bound to `ray_parameter`; a producer with a
query context is responsible for checking its interval. The first Mesh picking
implementation must enforce its originating context's finite interval.

## Mesh surface picking

`Mesh.pick(context)` returns either an empty tuple or one nearest exact surface
hit. It uses `dpVision.meshops.cast_mesh_rays()` directly, with the context's
world-space near-to-far ray and closed `[0, 1]` parameter interval. Directions
remain unnormalized, so the reported parameter is the original context
parameter rather than a distance. The returned position is reconstructed on
that original world-space ray in scene millimeters.

The method applies `Mesh.getGlobalTransformation()`, including parent
transforms, to the query through the existing MeshOps transform argument.
Non-finite and singular transforms raise `ValueError`; no repair or fallback is
attempted. Empty meshes and meshes without a valid intersected triangle return
no hits. Direct MeshOps skips degenerate triangles while retaining valid
triangles in a mixed mesh. Mesh geometry and attributes are not changed, and no
Open3D index is created.

A surface hit has `element_type="face"` and `element_id` equal to the original
source polygon ID (legacy triangle meshes use their triangle IDs). Metadata is
a detached dictionary with `triangle_id`, `source_polygon_id`, immutable tuple
`barycentric`, and boolean `hit_edge` and `hit_vertex` fields. These flags
classify the accepted derived triangle using the direct NumPy MeshOps
barycentric tolerance. They do not indicate that the user selected a source
polygon boundary edge or vertex. The hit has `screen_distance=0` because it is
on the exact ray.

This is object-level geometric picking. It does not traverse other scene
objects, check rendered visibility or occlusion, or dispatch mouse events.
Framebuffer picking answers a different question based on the rendered pixel
and depth buffer; an object-level geometric hit does not establish that the
surface is visible in the rendered scene. `tolerance_pixels` is not used to
expand ray intersection acceptance and remains available for future proximity
queries.

Prepared-index reuse is deferred. `MeshSpatialIndex` owns a geometry and
transform snapshot, while Mesh has no geometry revision identity that proves
the snapshot still corresponds to the current object. Callers may query an
index directly when they own that correspondence, but `Mesh.pick()` never
selects or caches one automatically.

## Point-cloud screen-proximity picking

`PointCloud.pick(context)` returns either `()` or one `PickHit` for a geometric
point center. It projects finite rows of `m_vertices` using the snapshot and
composed global object transform, then accepts projected points inside the
clip volume whose Euclidean distance from `context.screen_position` is at most
the closed `context.tolerance_pixels` boundary. The result uses
`element_type="point"`, the original vertex index as `element_id`, and the
source point transformed into world scene millimeters as `position`. It does
not move the result onto the query ray; `ray_parameter` is `None`. Metadata
contains detached `screen_coordinates` in Qt logical pixels and `ndc_depth`.

The deterministic object-level policy chooses minimum screen distance, then
minimum NDC depth among exact floating-point distance ties, then the lowest
original point index among remaining exact ties. This is depth-based tie
breaking only; it is not visibility testing. A point behind another point,
another scene object, or an opaque surface may still be selected. Neither
POINTS nor SPLAT rendering size, spacing estimates, shader coverage, nor
framebuffer state changes the explicit tolerance. `project_points()` supplies
the established perspective/orthographic, clip, logical-coordinate,
display-unit and viewport/DPR conventions.

An empty cloud returns no hit. The vertex array must be real numeric `(N, 3)`;
malformed shapes and non-real dtypes raise `ValueError`. Individual rows with
NaN or infinity are skipped. A non-finite, non-affine or singular composed
object transform raises `ValueError`; the method does not repair it. The scan
uses bounded NumPy batches, takes `O(N)` time and `O(C)` temporary memory for
chunk size `C`, and retains only one best result. It creates no persistent
cache or spatial index. Projection and transform arithmetic use float64, so
near clip boundaries and exact tie cases remain subject to floating-point
rounding. The context ray is not consulted or reinterpreted.

```python
from dpVision.picking import PickingContext

viewer = active_viewer
cloud = retained_point_cloud_reference
snapshot = viewer.view_transform_snapshot()
context = PickingContext(snapshot, (320.5, 180.5), tolerance_pixels=4.0)
hits = cloud.pick(context)
```

For a reusable console example with a deterministic projected point query,
optional temporary annotation and explicit cleanup, run
`dev/pointcloud_picking_console_demo.py`. Capture and retain an explicit cloud
reference before visualization or selection changes when making repeated
queries; this avoids depending on which object the properties panel currently
selects.

## Object contract

`BaseObject.pick(context)` defaults to an empty tuple. Subclasses may override
it independently and return an iterable of `PickHit` instances. A pick method
does not receive a mouse event and does not claim a mouse gesture. Existing
mouse callbacks and viewer gesture ownership are unchanged.

## Examples

Capture a query from the active viewer without coupling an object algorithm to
the viewer. `pos` below is a `QPointF` from the caller; pass its values in Qt
logical coordinates:

```python
from dpVision.picking import PickingContext

viewer = active_viewer
snapshot = viewer.view_transform_snapshot()
context = PickingContext(snapshot, (pos.x(), pos.y()), tolerance_pixels=4.0)
hits = scene_object.pick(context)
```

The same query can be made from a synthetic snapshot, with no live viewer or
OpenGL context:

```python
import numpy as np
from dpVision.view_transform import ViewTransformSnapshot, orthographic_projection_matrix
from dpVision.picking import PickingContext

snapshot = ViewTransformSnapshot(
    orthographic_projection_matrix(-100, 100, -75, 75, 1, 1000),
    np.eye(4), np.eye(4), 1.0, "mm", "orthographic",
    (640, 480), (640, 480), (0, 0, 640, 480))
context = PickingContext(snapshot, (320.5, 180.5), tolerance_pixels=6.0)
local_ray = context.local_ray(object_to_world)
```

An object may return none, one, or multiple results. Here a plugin-defined
control-point proximity candidate is intentionally off the ray, so it omits an
exact `ray_parameter`:

```python
from dpVision.picking import PickHit

def pick(self, context):
    candidates = self.find_local_candidates(context.local_ray(self.getGlobalTransformation()))
    if not candidates:
        return ()
    return tuple(
        PickHit(self, candidate.world_position, "acme.control_point",
                element_id=candidate.control_id,
                screen_distance=candidate.distance_pixels,
                metadata={"candidate": candidate})
        for candidate in candidates
        if candidate.distance_pixels <= context.tolerance_pixels
    )
```

The example illustrates the contract only; no production object hit detection
is included in this stage.
