# Organized E57 scans in the graphical interface

## Import modes

The E57 open dialog remembers the last selected mode. **Spherical (legacy)** remains the initial default. **Cartesian - Resident** keeps authoritative organized XYZ arrays in RAM. **Cartesian - Disk-backed** keeps them in temporary read-only NPY mappings; this storage is not a permanent saved project asset and cannot be edited in place.

Cartesian imports retain organized source indices, record presence, validity, local XYZ in metres, supported intensity and RGB, scan names and source pose. The scan Transform applies the pose and metre-to-workspace millimetre conversion without baking it into the XYZ array. Cartesian mode requires supported Cartesian source records and rejects an unsupported scan instead of attaching a partial result. Cancellation removes unpublished temporary storage and does not attach a partial scan hierarchy.

## Associated color images

**Use associated color image if available** is enabled initially and remembered. It applies to all modes. The loader tries `<stem>_<scan_index>_color.jpg` and then `<stem>_color.jpg`. Matching point-grid images are used directly; images one pixel smaller along both axes represent between-point cells and use four-neighbor sampling. Other dimensions are resampled using the legacy bilinear policy. JPEG EXIF orientation is not applied. Missing or unreadable images fall back to embedded E57 point RGB.

The grid retains one active RGB representation and records its provenance. Disable the option to preserve original point RGB. E57 export rejects a grid whose active colors came from an external image, rather than representing resampled colors as original record values. Standard embedded E57 `images2D` import/export is not supported by this workflow.

## Rendering and navigation

Free 3D viewers retain requested Gaussian splats. Fixed XY/XZ/YZ multiview panels render points by default; **Windows > Render splats in fixed multiview panels** overrides this. The policy does not alter source geometry or saved object settings.

Splat diameter uses range multiplied by the larger nominal acquisition-angle increment, with visualization stride applied once. If angle channels are missing, the Cartesian importer can estimate regular increments from bounded representative grid profiles; an unreliable estimate falls back to point-sized rendering. The estimate changes neither XYZ nor other scientific fields. Euclidean distances across depth discontinuities are not used to estimate coverage.

Orthographic view size is the vertical half-extent; aspect ratio determines width. Scan viewpoints initialize the projection reference depth from a bounded sample of valid ranges. Orthographic wheel zoom changes the visible extent, while perspective LOOK_AROUND wheel zoom changes the field of view without moving the observer. Display-unit changes scale camera lengths consistently.

## Persistence limitations

Organized Cartesian E57 export requires a supported source-pose hierarchy. Edited transforms, unsupported hierarchy content, and mixed spherical/Cartesian export are rejected before replacing the output. Geometry editing and workspace serialization are not supported for mapped arrays. See [organized E57 geometry](e57_organized_geometry.md) and [organized scan geometry](organized_scan_geometry.md) for representation and format contracts.

## Performance logging

Use **Windows > Enable DEBUG performance logging** to collect bounded color diagnostics, operation timings, selected samples, storage representation and logical GL resource sizes. **Windows > Open performance log** opens the actual rotating log file. Disable logging after collecting the needed information; review source paths and object labels before sharing logs. CPU draw submission and OpenGL upload-return timings do not establish GPU completion or physical display time.
