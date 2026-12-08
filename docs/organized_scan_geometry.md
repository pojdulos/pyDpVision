# Organized scan geometry in `SphereGrid`

`SphereGrid` keeps the public entry point for organized scan data. Its geometry
mode identifies the single authoritative representation for each object:

| Mode | Authoritative arrays | Sample coordinates |
| --- | --- | --- |
| `regular_spherical` | float32 `range_map` | Cell-center angles derived from the angular bounds |
| `separable_spherical` | float32 `range_map`, optional per-column azimuth and per-row elevation | Stored angular vectors where present; regular cell-center angles for a missing vector |
| `cartesian_xyz32` | float32 `(H, W, 3)` XYZ | Stored local XYZ values |
| `cartesian_xyz64` | float64 `(H, W, 3)` XYZ | Stored local XYZ values |

The legacy constructor remains spherical:

```python
grid = SphereGrid(range_map, azimuth_range=(-180, 180),
                  elevation_range=(-90, 90),
                  az_per_col=azimuth_by_column,
                  el_per_row=elevation_by_row)
```

Create an organized Cartesian grid explicitly:

```python
grid = SphereGrid.from_cartesian_xyz(
    xyz, validity=validity,
    row_index_offset=source_first_row,
    column_index_offset=source_first_column,
    local_coordinate_system="scan-local",
    unit="m")
```

`xyz` must have shape `(H, W, 3)` and dtype float32 or float64. The factory
retains one owned C-order geometry array at the input precision and one
boolean geometry-validity array. Non-finite coordinate triples are invalid.
Finite `(0, 0, 0)` is valid unless the supplied validity mask marks it invalid.
If no mask is supplied, all finite Cartesian triples are valid. Input arrays
and returned public geometry/mask views cannot be mutated through the object;
replace data through the explicit mutation methods so cached scene bounds are
invalidated and fingerprints change with content.
When `source_record_mask` is supplied, geometry validity is intersected with
record presence. Validity can never reactivate a missing cell, and changing
geometry does not create source records.

### Experimental read-only disk-backed Cartesian storage

`SphereGrid.from_cartesian_npy(directory)` opens the narrow storage collection
described by `spheregrid-storage.json` and its named `.npy` arrays. XYZ32/64,
boolean validity, optional boolean source-record presence, float32 intensity,
and optional uint8 RGB are memory-mapped read-only. RGB supports both per-point
`(H, W, 3)` and between-point-cell `(H-1, W-1, 3)` layouts, matching resident
`SphereGrid` behavior. All mapped arrays must be C-contiguous; Fortran-order or
other strided storage is rejected because bounded flat access requires C-order.
The storage opener does not add general strided-storage support.

Manifest schema and supported array collection, filename types, regular-file
backing entries, metadata, array shapes/dtypes/layout, and validity consistency
are checked when opening. Filenames are limited to fixed names in the
collection; symbolic-link and Windows reparse-point backing files are rejected.
This does not claim containment against every filesystem or directory reparse
behavior. External backing files must not be modified, truncated, replaced, or
removed while mapped grids or exported array views are in use. Read-only mapping
prevents writes through this object; it does not make external files immutable
or prevent other processes from changing them. The optional `unit` argument to
`from_cartesian_npy()` asserts the unit recorded in the descriptor and raises
on mismatch; it never relabels coordinates.

External storage is never removed. Application-owned temporary storage can be
created with `SphereGrid.create_cartesian_npy(xyz, temporary=True, ...)`.
After normal final-reference release, the last grid/deep-copy/view mapping
triggers a bounded cleanup retry. Failed removal emits a warning. Failed
creation or validation closes opened mappings/handles where possible and
removes the newly created collection directory with the same warning on
failure.
Cleanup is best-effort: normal interpreter shutdown may stop the daemon retry
before it finishes, and abnormal process termination is not covered. The
temporary path is owned by the creating grid family; do not reopen it through
`from_cartesian_npy()`, which creates an external non-owning mapping and is not
a supported way to extend the temporary lifetime. Supplying `directory=` to
the creation method creates a new application-written collection at that
explicit location and does not make it temporary.
The small JSON file is only an internal array-collection descriptor, not a
scene or scientific interchange format. Validity consistency is checked in row
blocks during open; this validation reads all XYZ and mask rows and can place
mapped pages in the process working set even though they remain file-backed.

`create_cartesian_npy()` writes existing input arrays in row blocks, then maps
the resulting files. It may still run while the complete imported arrays are
resident; it does not reduce importer peak memory or provide streaming import.
Construction does not silently copy the mapped arrays back into resident
NumPy arrays. Disk-backed objects share their read-only mapped arrays when
deep-copied; resident `deep_copy()` behavior remains independent-copy behavior.
Replacement of geometry, validity, origin, intensity or RGB is explicitly
rejected for disk-backed objects. To modify data, create a separate storage
collection and construct another object.

The public XYZ, validity, presence and optional-attribute accessors are
read-only views for mapped objects. `get_xyz()` is a read-only cell view;
indexed access returns only the selected cells; `iter_xyz_blocks()` returns
bounded views. Bounds, range calculations, automatic global color statistics
and rendering preparation process blocks and do not materialize full
authoritative geometry or attributes. Content fingerprints traverse arrays in
bounded chunks and do not include backing paths or mapping state. `to_point_cloud()`
allocates a complete valid-point output array. E57 export stages complete
per-scan channel arrays for its subprocess writer. Those operations can require
memory proportional to exported/converted content; this stage does not make
them out-of-core. No scene serialization format is introduced.

Grid-local indices address array cells. `get_grid_indices(row, column)` returns
the corresponding source row and column after adding the configured offsets.
`get_xyz(row, column)` returns geometry regardless of validity; call
`is_valid(row, column)` separately. `iter_xyz_blocks(block_size=65536)` yields
source-row indices, source-column indices, XYZ, and validity for every cell in
bounded blocks. Cartesian blocks preserve the authoritative dtype. Spherical
blocks return float32 reconstructed points using the selected cell's stored
angles or its regular cell-center sample position. The vectorized
`get_xyz_at_indices(rows, columns)` accepts broadcastable grid-local integer
indices, returns a read-only XYZ array, and preserves authoritative Cartesian
dtype. It lets selected render consumers gather geometry without depending on
the backing array implementation. `get_range()` returns the stored spherical
range or derives stable Euclidean distance from Cartesian XYZ to the
acquisition origin. Cartesian subtraction and norm calculation use
float64 intermediates and nested `hypot` to reduce overflow and underflow.
Coordinates are not shifted by this calculation.

When replacing Cartesian geometry, omitted `validity` preserves the old mask
and intersects it with the replacement's finite-coordinate condition. Supplying
a replacement mask explicitly may activate or deactivate finite cells; a
non-finite coordinate always remains invalid. This differs from construction,
where an omitted mask starts with every finite sample valid. Acquisition-origin
metadata is float64 for both Cartesian storage modes and remains float64 across
geometry replacement. Legacy spherical origins remain float32.

For spherical grids, the existing `origin` field remains an offset added to
reconstructed points. For Cartesian grids, coordinates already lie in the
scan-local frame; `acquisition_origin` (also available through the legacy
`origin` property) is metadata and does not shift XYZ. Parent scene transforms
remain responsible for external pose and unit scaling. The default GUI E57
path remains spherical; `ParserE57.load_cartesian_scan()` provides the
documented opt-in Cartesian import API. Regular spherical
azimuth/elevation bounds must be finite pairs. Public assignment to either
parameter is controlled and invalidates bounds, fingerprints through the
stored values, and spherical render geometry. Explicit spherical validity is
intersected with finite nonnegative ranges and finite stored angle vectors.
Explicit validity may retain zero range; negative physical ranges are always
invalid. The constructor's default remains finite positive range. Nonfinite
regular angular bounds are rejected; nonfinite entries in separable angle
vectors invalidate the corresponding cells. Acquisition origins must contain
three finite values at construction and mutation; malformed mutation is
rejected before object state changes.

## Lifecycle and currently supported consumers

For resident grids, `deep_copy()` creates independent XYZ and validity arrays.
For disk-backed grids, deep copies share the read-only mappings and their
storage owner. Read-only describes access through this process's arrays; it
does not protect against external modification of the backing files. The
authoritative arrays participate in object content
fingerprints; storage paths, mapping state, OpenGL state and derived render
diagnostics do not. `replace_cartesian_geometry()` replaces the owned XYZ
array at float32 or float64 precision while retaining topology and aligned
display attributes on resident grids. `set_geometry_validity()` replaces
requested validity on resident grids subject to finite coordinates,
nonnegative spherical range, and explicit source-record presence. Both
operations reject disk-backed grids. Spherical range updates use the existing `range_map` setter or
`update_data()`; its getter is read-only and the setter requires the existing
grid shape. Assigning `range_map` resets validity to the legacy finite,
positive-range rule; call `set_geometry_validity()` afterward when an explicit
mask is needed. Geometry mutations invalidate scene bounds and mark spherical
render data stale for refresh on the next render.

PointCloud conversion and local bounding boxes support both storage families.
Spherical local bounds are computed from the same bounded float32 coordinate
reconstruction returned by geometry access, including poles, seams and origins.
Cartesian `PointCloud.m_vertices` retains XYZ32/XYZ64 in current conversion;
downstream PointCloud renderers and consumers may cast to float32 or use
float32 OpenGL attributes, so XYZ64 storage does not guarantee end-to-end
float64 processing. SphereGrid's spherical VBO preparation uses bounded index
chunks instead of full-grid int64 row and column meshgrids. Geometry mutation
also refreshes stale allocations when rendering enters through the WBOIT path.
Spherical rendering, texture fallback, point/splat VBO upload and E57 export
continue to support the existing spherical representations. Cartesian grids
use the sampled point/splat VBO path described below; the dedicated
`export_cartesian_scans()` API supports Cartesian E57 export. Accessing
`range_map` on a Cartesian grid raises explicitly; no full derived range array
is created. Opt-in E57 Cartesian import and export support are documented in
`e57_organized_geometry.md`. ATMDL/DPW,
DPV and historical `.dpvision` serialization have not been extended for
Cartesian-backed grids. Their capability checks reject SphereGrid, and their
save paths preserve an existing target in the tested rejection cases. No
serializer may claim to preserve this geometry without an explicit supported
representation.

## Rendering behavior

`SphereGrid` renders Cartesian XYZ32 and XYZ64 through the sampled VBO path.
The renderer selects cells using the same square-root stride and pixel-cap
policy as spherical rendering, then gathers XYZ and aligned intensity/RGB only
for valid selected cells. Preparation scans selected validity in blocks bounded
to 65,536 selected-grid cells; its only full selected payload is the VBO sent to
the GPU. It does not create a full XYZ copy, full PointCloud, or full range map.
Source row/column offsets remain metadata and do not change sample order.

XYZ64 remains authoritative. GPU positions are derived float32 offsets from the
first selected valid sample. The renderer composes that anchor into the current
modelview and projection matrices for each draw, so camera, object transforms,
and display-unit changes update uniforms without rebuilding or reuploading the
VBO. This local rebasing retains small differences between points at large
coordinate magnitudes better than direct float32 conversion. GPU positions and
OpenGL matrices are still float32; precision can degrade when the selected
extent itself is very large or the view transform has large translations.
No authoritative coordinates or fingerprints are modified.

Point rendering supports RGB, intensity, greyscale, range color and uniform
color with the existing attribute fallback rules. Gaussian splats support those
same color choices and ordinary plus WBOIT rendering. Their acquisition-relative
range is computed from selected authoritative XYZ and `acquisition_origin` with
float64 differences. The Cartesian footprint is a visualization estimate:
half the smallest distance to a valid four-connected selected neighbor,
provided at least two such neighbors exist. With fewer than two neighbors, it
is zero and the renderer uses its existing 1-pixel minimum. The minimum limits
the effect of large adjacent depth jumps when other local neighbors provide
smaller spacing; the two-neighbor requirement avoids treating one unsupported
gap as local spacing. This conservative policy can undersize splats at
boundaries and in sparse or narrow grids. It does not estimate a continuous
surface, reject every possible multi-direction depth edge, or claim physical
sensor-footprint accuracy. It never changes authoritative geometry.

Cartesian automatic range and intensity color bounds use all authoritative
valid samples, independent of visualization stride, and are computed in
bounded blocks then cached until the corresponding data changes. Nonfinite
intensity values are omitted from automatic statistics and rendered with the
existing zero-value fallback. Manual `vmin`/`vmax` values remain in control.
When intensity is absent, the existing range-color fallback remains active.
Spherical grids retain their existing `vmin`/`vmax` behavior; this change does
not redesign spherical statistics or their handling of nonfinite attributes.
Cartesian `UNCERTAINTY` coloring and the angular texture-reconstruction path
remain unsupported because Cartesian grids have no separable angular
increments. These operations reject explicitly; they do not substitute a
spherical approximation.

GPU objects are shared among Qt contexts in the same share group. SphereGrid
records and validates that group, refreshes the VBO only after geometry
revision changes, and releases its buffer, textures and programs when the scene
removal path removes the owning object. Context teardown clears stale names
when the last context in the share group goes away; OpenGL then owns native
cleanup. A non-sharing context is rejected instead of binding resource names
from an unrelated namespace. Share-group behavior is limited to the application's
Qt widget hierarchy and has not been established for arbitrary external
contexts.

## Remaining production migration inventory

- E57 GUI rendering migration: keep default GUI import spherical until
  Cartesian rendering, indexing, pose placement and units are verified.
- E57 export limitations: preserve implemented XYZ, supported indices,
  validity and scan pose; nonzero acquisition origins and unsupported channel
  encodings are rejected, and unknown metadata is omitted.
- Rendering and decimation: Cartesian point/splat VBO rendering is implemented
  with bounded selected-cell preparation. Continue validating native
  performance and memory on supported GPUs; rendering performance remains
  tracked separately in issue #84.
- Persistence: make an explicit compatibility decision for every supported
  scene/archive format before claiming round-trip support.
- Additional E57 measurement channels: define typed, aligned attributes with
  independent validity, units, field identity and provenance only when their
  importer/exporter use is scoped.

Issues #83 and #87 remain open until the demonstrated production fidelity
defects are resolved and verified. Native Z+F and FARO access remain secondary
and are not prerequisites for that work.
