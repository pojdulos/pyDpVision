# Screen projection and ray geometry

`dpVision.view_transform` is the CPU-side API for the ordinary mono
`GLViewer` snapshot. It uses float64 NumPy matrices, column vectors and scene
coordinates in millimeters. The snapshot composes local points as
`projection @ view @ viewer_transform @ display_scale @ object_to_world`.
Object transforms can include nested parent transforms and nonuniform scales.

`project_points(snapshot, points, object_to_world=None)` accepts one `(3,)`
point or an `(N, 3)` batch. The result exposes `screen` in Qt logical widget
coordinates, `ndc`, NDC `depth`, `valid`, `inside_clip`, `behind`, and
`zero_divisor`. `valid` indicates a finite homogeneous result, a nonzero
divisor, and finite NDC and screen coordinates after division and viewport
mapping. Overflow or nonfinite results make `valid` false; no arbitrary
clamping threshold is applied to finite projections. `inside_clip` tests all
three NDC coordinates against `[-1, 1]` and does not imply scene visibility or
absence of occlusion. Coordinates are continuous and measured from pixel edges;
pixel centers are at `n + 0.5`.

`unproject_points(snapshot, screen_points, depth, depth_mode='ndc',
object_to_world=None)` accepts explicit OpenGL NDC depth `[-1, 1]` or window
depth `[0, 1]`. Any finite depth value is accepted, including values outside
those standard intervals; such values mathematically extrapolate beyond the
clip volume. Depth is not clamped, and extrapolation does not imply visibility
or clip inclusion. Without an object transform it returns world millimeters;
with one it returns object-local coordinates. It inverts once for a complete
batch and raises `ValueError` for singular transforms or nonfinite homogeneous,
Cartesian or transformed results.

The snapshot's `logical_size` is Qt logical pixels. `framebuffer_size` and
`viewport=(x, y, width, height)` are OpenGL framebuffer pixels, with the
viewport origin at bottom-left. Screen coordinates use top-left origin. Mapping
uses independent horizontal and vertical framebuffer/logical ratios, so
fractional DPR rounding does not silently assume a single exact ratio. The
snapshot records `framebuffer_size_source`: `resizeGL` means dimensions passed
to production `glViewport` were observed; `dpr_estimate` means the widget has
not yet received a resize callback and dimensions use rounded logical-size times
DPR estimates. No renderer viewport behavior is changed.

`unproject_segment(snapshot, screen_point)` returns the finite near-to-far
`Segment3D`. `segment_to_ray(segment)` uses the near point as origin and the
unnormalized far-minus-near vector as direction. The default ray interval is
`[0, 1]`, which retains the near/far clipping interval; pass `finite=False` to
set the upper parameter limit to infinity. A ray is `origin + t * direction`;
`t` is not a physical distance unless the direction is normalized in the
metric frame being used.

`transform_points`, `transform_vectors`, `transform_segment`, and
`transform_ray` apply affine frame changes. Points receive linear transform
and translation; vectors receive only the linear transform. `transform_ray`
does not normalize and therefore preserves the same ray parameter under
nonuniform scaling. `inverse_affine` rejects singular transforms.

`Ray3D` and `Segment3D` accept finite numeric sequences or arrays of shape
`(3,)`, copy them to detached float64 storage, and expose coordinates read-only.
Segment endpoints must also yield a finite direction.
Rays reject zero directions and require a finite nonnegative lower parameter
plus an ordered interval; a finite upper parameter or positive infinity is
allowed. Ray directions remain unnormalized. Zero-length segments are allowed
as degenerate point segments, but cannot be converted to rays.

`ViewTransformSnapshot` copies its matrices into immutable float64 storage;
ordinary NumPy writes and attempts to re-enable the `WRITEABLE` flag fail.
`world_to_eye()` and `world_to_clip()` each return a fresh, independently
writable composition. `ViewTransformSnapshot`, `Ray3D`, and `Segment3D` use
object identity for equality and hashing because their array coordinates do not
define a public value-comparison contract. `ProjectionResult` retains its
existing generated dataclass comparison behavior; changing that separate result
API is outside this contract correction.

Example using a viewer snapshot:

```python
from dpVision.view_transform import project_points, unproject_points

snapshot = viewer.view_transform_snapshot()
point_world_mm = [12.0, -4.0, 8.0]
projected = project_points(snapshot, point_world_mm)
point_again = unproject_points(snapshot, projected.screen, projected.depth)
print(projected.screen, projected.inside_clip, point_again)
```

See `dev/view_transform_console_experiment.py` for a selected-Mesh console
example. Its default numerical mode is non-mutating. Pass `visualize=True` to
add labelled temporary `AnnotationPoint` and `AnnotationPath` objects for the
selected Mesh face point, a short bounded ray portion, and a separate screen
position's near segment. The visualization never adds the full far-clipping
segment. Run `cleanup_view_transform_demo()` to remove only those temporary
objects and restore the properties panel selection. The active GLViewer is used
by default; with no active viewer, pass one explicitly. The separate `Mesh.pick(context)` adapter uses this snapshot-derived finite
ray for object-level geometric surface hit testing, but does not test rendered
visibility or framebuffer occlusion, select objects, or handle manipulator
interaction.
