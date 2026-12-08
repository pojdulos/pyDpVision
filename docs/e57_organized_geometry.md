# Opt-in organized Cartesian E57 geometry

`ParserE57.load_cartesian_scan(path, scan_index=0)` is an explicit Python API
for sources whose E57 scan stores Cartesian coordinates and explicit
`rowIndex` and `columnIndex` fields. The ordinary parser and GUI continue to
load scans through the existing spherical path.
Decoding runs in a worker process so the E57 native runtime is isolated from
the application's OpenGL and Qt libraries.

Existing calls return a resident `SphereGrid`. Programmatic callers may select
`ParserE57.load_cartesian_scan(path, scan_index, disk_backed=True)` or call
`import_cartesian_scan(..., disk_backed=True)` to keep the result in temporary,
read-only NPY mappings. The returned grid owns normal-lifetime cleanup; its
backing remains until the grid, shared deep copies, and exported array views
release the mappings. Abnormal process termination is not a cleanup guarantee.
`buffer_capacity` may be supplied to either API for deterministic testing; the
default is 65,536 records. Resident imports materialize XYZ, validity, source
presence, intensity, and RGB into resident arrays. Disk-backed imports do not
copy those channels after decoding. Failed worker decoding or mapping removes
the new staging directory when normal cleanup succeeds. The existing
whole-scan implementation remains available as
`import_cartesian_scan_reference` for equivalence checks and is not the
production default.

The bounded worker reads fixed-capacity libE57Format blocks and scatters by
explicit row and column indices directly to the dense output mappings. It
rejects duplicate indices within a block or against previously scattered
records and verifies the final decoded record count. The completed storage
manifest is written only after all mapped output files have been flushed and
closed. No supported progress cancellation is exposed by this synchronous
programmatic API.

## Geometry and indexing

Imported XYZ is scan-local and remains in E57 metres. The E57 pose is retained
separately as `grid.e57_pose_matrix`; callers must apply it once when placing
the scan in the host scene, using the existing millimetre convention. The
acquisition origin remains independent metadata and is not added to XYZ.
Source index minima become `row_index_offset` and `column_index_offset`.

The importer rejects missing row/column fields, inconsistent bounds,
duplicate cell indices, and records outside declared bounds. It never uses
record order as a substitute for missing organization. A dense grid stores
missing cells as NaN and distinguishes them from source records through the
read-only `source_record_mask`. Present records marked invalid by
`cartesianInvalidState`, or having nonfinite coordinates, remain represented
but are false in `validity`. A cell can be valid only when a source record is
present. Construction, validity mutation, geometry replacement and cloning
preserve `validity <= source_record_mask`; validity changes never create
source records. Bounds, PointCloud conversion and E57 export consume the same
validity mask. A valid zero XYZ is retained.

Declared E57 single precision is stored as XYZ32 only when each decoded
coordinate is exactly representable in float32. Double, mixed, scaled-integer,
unknown, or not-exactly-representable coordinate data uses XYZ64. Spherical
only sources are rejected by this API; reconstruction from spherical fields
is not described as preservation of original Cartesian coordinates.

`cartesianInvalidState == 0` is treated as valid; any nonzero state is
explicitly invalid. If that field is absent, finite decoded XYZ is treated as
valid. Nonfinite coordinates are always invalid. Invalid-state values beyond
zero/nonzero are not currently preserved as distinct states.
The current pye57 decoder binds `rowIndex` and `columnIndex` to `uint16`
buffers. The importer inspects their declared integer ranges before decoding
and rejects fields or declared bounds outside `[0, 65535]`, preventing
truncation. Dense allocation is limited to 64 million grid cells; larger or
excessively sparse extents are rejected before array allocation.

## Current limits

The import API reads one scan per call, so multiple scans can be selected by
their E57 scan index. It preserves supported intensity and RGB values in
existing aligned arrays, but not their source encoding or unsupported
measurement fields.

`ParserE57.save_organized_scans(grids, path)` exports multiple spherical and
Cartesian grids as E57 Cartesian point records. XYZ32 is written as E57
single; XYZ64 as E57 double. Invalid finite records present in
`source_record_mask` are emitted with `cartesianInvalidState=1`; missing cells
are omitted. Programmatic grids without that mask emit valid cells only.
Input coordinates and pose translations must use metres. Declared grid extent
is retained in E57 index bounds even when edge rows or columns have no records.
Row/column indices must fit the current writer's 0..65535 bound. Intensity and
RGB are written when aligned to points. RGB must use integer prototypes within
the 8-bit channel range; intensity must use E57 single precision. Unsupported
or unsafe channel encodings are rejected instead of narrowed or wrapped.
E57 Cartesian bounds are computed from valid scan-local XYZ and do not include
the pose, following the [libE57Format `Data3D` coordinate-frame contract](https://asmaloney.github.io/libE57Format-docs/da/d40/structe57_1_1_data3_d.html).
The pose must be a finite proper rigid transform. Nonzero
`acquisition_origin` is rejected because this export path has no independent
E57 field for that metadata. Environmental measurements and acquisition times
are omitted when unknown rather than written as fabricated zeros. Other E57
fields and metadata are not claimed. The export is staged in the target
directory and replaces the target only after successful completion. Scene
hierarchy transforms beyond the stored E57 scan pose are not exported. No
default GUI behavior or scene persistence has changed.

`spherical_to_cartesian(grid)` returns a new XYZ32 grid from reconstructed
spherical samples and does not replace its input. It retains source index
offsets, supported pose metadata, origin metadata and aligned RGB/intensity
arrays; negative physical ranges are invalid in the result. A nonzero
acquisition origin cannot be exported through the current E57 path and is
rejected before an existing destination is replaced. Conversion cannot recover
original source Cartesian measurements. Cartesian-to-spherical conversion is
deferred because it is lossy.
