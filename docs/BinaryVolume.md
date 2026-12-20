# BinaryVolume

`dpVision.BinaryVolume` is an independent scene object for dense binary masks
on a regular 3D grid. It does not derive from `Volumetric` and does not change
existing volume storage or rendering behavior.

## Representation and ownership

The logical shape is `(Z, Y, X)`. The object owns a C-contiguous `uint8` array
with shape `(Z, Y, ceil(X / 8))`. Bits run along X in little-endian order:
voxel X=0 is bit 0 of each row's first byte. High padding bits at the end of
each row are always zero. There is no additional word alignment.

Construct from shape and grid geometry, optionally filling all voxels:

```python
from dpVision import BinaryVolume

mask = BinaryVolume(
    (128, 192, 257),
    origin_xyz=(10.0, -4.0, 2.0),
    spacing_xyz=(0.5, 0.5, 1.25),
)
```

`BinaryVolume.from_array()` accepts only a three-dimensional NumPy bool array
in ZYX order and packs it into independent storage. `from_slices()` accepts an
iterator of 2D bool arrays and packs one slice at a time. Neither constructor
retains references to caller arrays. `to_numpy()` always allocates a dense bool
result; it unpacks to a new byte buffer and views that buffer as bool to avoid a
second full-volume cast. The packed array is not exposed by the public API.

`shape_zyx`, `voxel_count`, and `packed_payload_size` report logical dimensions,
grid locations, and packed payload bytes. Zero-sized dimensions are valid and
produce a zero-voxel grid. A nonzero grid with all bits clear is an empty mask.

## Geometry

Voxel indices and coordinate vectors are XYZ, while array shape is ZYX. The
origin is the object-local center coordinate of voxel `(0, 0, 0)`. Spacing is
finite and strictly positive. `basis_xyz` stores the three orientation axes in
its columns. The basis must be finite and orthonormal within absolute tolerance
`1e-6`; both determinant signs are accepted. Values are validated as supplied,
never silently normalized. Geometry changes use `set_geometry()` and advance
`geometry_revision` only after all inputs validate.

`voxel_to_coordinate()` and `coordinate_to_voxel()` map between XYZ voxel-center
coordinates and fractional object-local coordinates. They do not apply the
scene transformation. `geometric_bounds()` returns an object-local axis-aligned
bounding box around the eight grid-edge corners, including half-voxel extents.
`voxel_volume` is the product of XYZ spacing, expressed in `mm^3` under the
application's millimeter scene-coordinate convention. `occupied_volume` is
`occupied_count() * voxel_volume`, also in `mm^3`. These are object-local grid
volumes: they do not apply a parent or scene transform. The scene hierarchy
continues to position and transform the object independently. Scene-global
alignment is not part of grid compatibility: `is_grid_compatible()` compares shape, origin,
spacing, and basis with absolute tolerance `1e-6` and zero relative tolerance.
Boolean operations reject incompatible intrinsic grids; callers remain
responsible for comparing scene placements.

## Access and mutation

Voxel access uses `get_voxel(x, y, z)`, `set_voxel(x, y, z, value)`,
`get_voxels(indices_xyz)`, and `set_voxels(indices_xyz, values)`. Indices must
be integers and in bounds; negative indices do not wrap. Batch values are bool
vectors. For repeated voxel indices, the final value in the input order wins.
Batch updates combine per-byte set and clear masks, preserving writes to
different bits in the same byte.

`get_xy_slice(z)`, `get_xz_slice(y)`, and `get_yz_slice(x)` allocate only the
requested plane. `get_region(x_slice, y_slice, z_slice)` extracts a bounded
region; `set_region(...)` replaces one from a bool ZYX array of matching shape.
Slices must have unit step and explicit bounds may not be negative, reversed,
or outside the grid. `fill()` changes all voxels. Successful data mutations
advance `data_revision` and mark the scene object modified. Geometry updates
advance `geometry_revision` separately.

`get_voxel()` and `set_voxel()` use direct byte/bit access while preserving the
same strict index and bool validation as the batch API. `occupied_count()` uses
`numpy.bitwise_count()` in chunks of at most 1 MiB and sums with uint64
accumulation. It does not materialize a full-volume integer or bool array.

## Boolean operations and copies

`union`, `intersection`, `difference`, `xor`, and `complement` return detached
objects with independent packed storage. Their `_inplace` variants modify the
receiver and return it. Binary operations validate intrinsic grid compatibility
before writing. Difference uses a bounded 1 MiB scratch buffer; padding is
cleared after all operations. No operation resamples or aligns grids.

`copy()` and inherited `deep_copy()` produce independent scene-object copies.
A detached copy drops cached hierarchy bounds because its children are not
copied by `deep_copy()`. Revision counters support cache invalidation but are
excluded from content fingerprints; actual packed data and geometry remain in
the fingerprint.

## Scene properties and persistence

BinaryVolume uses the normal `Object` scene hierarchy, visibility, selection,
transformation, copy, deletion, and bounds behavior. Its properties panel shows
logical dimensions, counts, occupancy, packed size, grid geometry, and physical
volume in object-local `mm^3`. The grid origin and spacing use the application's
millimeter scene-coordinate convention. Occupied count is recalculated only
after `data_revision` changes. Long property labels and status values wrap in
the dock, and form rows move the value below its label when the available width
is limited. The orthogonal slice preview action remains sized to the dock.

The optional opaque surface preview counts six-face boundary voxels with
`numpy.bitwise_count()` directly on packed bytes, then generates sorted flat
indices using vectorized packed-plane tiles. X-neighbor bits carry across byte
boundaries. Temporary packed slabs are limited by a 4 MiB working bound; index
output is separately limited by the render budget. The renderer draws
camera-independent voxel-center point sprites using the local grid basis,
anisotropic spacing, current scene transform, and each view's projection. A
sprite approximates voxel coverage; it is not an exact projected voxel face.
Optional lighting is off by default. When enabled, the renderer estimates an
outward occupancy gradient for each retained boundary sample. It uses a
separable weighted 3x3x3 neighborhood stencil; ambiguous gradients fall back to
the six-face stencil, and a safe +Z grid direction handles a zero gradient.
The unit grid-space direction is octahedrally encoded as two signed 16-bit
values (four bytes per sample). These normals are derived rendering data and
never change or enter the persisted BinaryVolume mask. The shader transforms
them by the inverse transpose of the scene view, grid basis, and anisotropic
spacing, including left-handed bases and nonuniform scene transforms. Lighting
uses a camera-relative diffuse direction with a restrained ambient term.

Lighting preparation is shared by all viewer contexts. It stores a second
four-byte normal array and uploads one normal buffer per context. The existing
total GPU budget includes both indices and normals; lit preparation reserves
half of each context share for each array. The unlit path keeps the original
four-byte index attribute and does not calculate or upload normals. When the
existing indices leave enough room, enabling lighting calculates and uploads
only the normals; disabling it releases their GPU storage without re-uploading
indices. If the combined arrays would exceed a context's share, lighting
preparation selects fewer indices so both arrays fit. Camera, visibility,
color, and scene transform changes do not regenerate or upload the prepared
arrays.

One CPU index array is prepared and shared across the object's viewer contexts
for each data revision and total budget. Each context owns only its OpenGL
program, vertex array, and GPU index buffer. Color, splat size, scene transform,
geometry, camera, and visibility changes do not rebuild or upload boundary
indices. A data edit or budget change triggers one new shared preparation, then
the required contexts upload that generation. The transient CPU cache is
excluded from fingerprints and is skipped before deep-copying; copies retain
independent scientific packed storage and start without renderer state.

The 4-1024 MiB setting is the total logical GPU index payload for one object.
It is divided evenly across at most four viewer contexts, so the worst-case GPU
payload across contexts stays within the setting. Unused shares are reserved for
hidden or inactive views and are not borrowed by active views. Each context's
share also caps the one shared CPU index array. During replacement, old and new
CPU arrays can coexist temporarily; spatial selection additionally uses a
bounded one-bit-per-sample-cell map and fixed-size vector chunks. Packed
extraction scratch remains bounded separately. Reducing the budget attempts to
release old per-context buffers; if a hidden or unavailable context cannot be
made current safely, the properties panel reports that release as pending.
At most four viewer contexts are rendered; additional contexts skip this
preview and the quality indicator reports the limit.

When reduction is needed at up to an eightfold boundary-to-sample ratio, the
renderer keeps the first boundary voxel in each cell of a regular spatial grid.
For stronger reduction it uses faster deterministic ordinal sampling. Both
methods may omit small structures: spatial sampling can combine multiple
structures in one grid cell, while ordinal sampling can miss disconnected
components or alias along spatial directions. Sampling never edits or
downsamples the authoritative mask. A grid with more than `2^32 - 1` voxel
locations is not renderable by this uint32-index path.

## Volumetric interoperability

`binary_from_threshold(volume, lower, upper)` creates a packed BinaryVolume
using inclusive bounds. Threshold arguments are exact integers or the exact
binary floating values supplied by the caller. Integer source values are
compared using exact integer bounds; floating source values are compared to
those exact threshold values without promoting a complete slice or volume.
Float thresholds passed as decimal text by the GUI are first parsed as Python
binary `float` values. Nonfinite threshold arguments are rejected, and NaN or
infinite source samples are excluded. Results are named from the source volume
and interval.

For multi-slice DICOM data, `SliceThickness` remains a separate slab-thickness
field. General scalar DICOM import remains able to load irregular or tilted
slice series. BinaryVolume conversion and masking require a regular orthogonal
grid: the candidate center-to-center step is fit to the complete position
sequence and each center must be within `1e-4` mm of that grid. This full-stack
fit avoids accumulating small decimal rounding differences from the first
neighbor step. Orientation axes use absolute tolerance `1e-6`; position and
spacing comparisons use `1e-4` mm. The basis supplied to `BinaryVolume` is
checked at its documented `1e-6` orthonormal tolerance. Irregular, tilted,
sheared or inconsistent grids and non-identical effective scene
transformations are rejected with an explanation. The operation never
resamples, reorders or normalizes input. Source data is read one slice at a
time.

`mask_volumetric(volume, mask, replacement, inside=True)` returns an independent
Volumetric with source values retained inside the mask and replacement values
outside it. Set `inside=False` to retain values outside. Replacement must be
finite and exactly representable in the source dtype. Geometry and effective
scene transformations must agree; the mask is unpacked one plane at a time.
Both functions are exported by `dpVision` for plugin use. The Volumetric
properties panel reads integer threshold and replacement values as base-10
integers, preserving values beyond binary64's exact-integer range. Float inputs
use Python's binary `float` representation. The panel identifies a selected
mask by scene-object identity, even when labels repeat.

Masking preserves retained source samples exactly, including NaN and infinities.
The result's `m_min` and `m_max` use finite output samples only; retained
nonfinite values do not make display statistics nondeterministic. If no finite
output sample exists, both extrema use the finite replacement value. A usable
finite source display window is retained; otherwise the result extrema define
the display window. Derived results retain header-only DICOM source metadata
and source provenance when present, omit copied pixel payloads, and mark pixel
data as changed so export uses derived-series handling.

The slice preview shows XY, XZ, and YZ planes using the bounded slice accessors.
It displays foreground white on black, labels the plane and selected index, and
fits each image using its physical in-plane spacing ratio. It never unpacks the
complete volume.

The `.dpvision` scene archive stores the packed payload in a versioned `.dpvb`
sidecar. The sidecar includes the logical shape, exact origin, spacing, and
orientation followed by unchanged row-aligned packed bytes. The archive reader
validates the version, exact payload length, geometry, and zero padding bits;
it rejects malformed data rather than repairing it. Historical archives
without BinaryVolume entries remain readable.

ATMDL uses its established external-asset shell convention. It writes the
BinaryVolume as a content-addressed companion `.dpvision` archive in a sibling
`<scene>.assets` directory and references that archive from the scene file.
Copy or move the companion directory with the `.atmdl` or `.dpw` document.
Content-addressed companions are retained when the object changes; old assets
are not automatically pruned.

Surface preview settings are persisted with normal scene object metadata; no
OpenGL handles or prepared boundary indices are persisted.
DPV stores the lighting flag and preview color and scale with round-trip-safe
decimal precision. ATMDL companion identity includes the persisted lighting
state, so changing it cannot reuse a companion with different scene metadata.

## Current limits

The renderer is an approximate opaque preview and does not provide exact voxel
face rasterization, transparency integration, morphology, mesh extraction,
Volumetric conversion, or resampling. Empty masks do not change the grid domain.
No automatic cropping or domain expansion occurs.
