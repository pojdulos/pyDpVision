# Changelog

## [1.89.2] - Locale-independent volumetric import

- Set the process numeric locale to C before application workers and plugins start, while preserving localized Qt numeric input. Keep unsupported geometry notices visible in legacy rendering modes.
- Historical accepted host verification recorded 2,113 passed, 2 skipped and two known GUI minimum-width failures. An intermittent native Image fingerprint crash remains a documented limitation. This is not a fresh run of the public snapshot.

## [1.89.1] - Legacy volumetric rendering hotfix

- Correct legacy slice-thickness lookup for a nonzero first slice with subsampling.

## [1.89.0] - Volumetric geometry ownership and compatibility

- Distinguish authoritative regular-grid and slice-stack geometry from renderer capability; preserve voxel storage during geometry edits and protect authoritative DICOM geometry. Treat unresolved NIfTI transform selection explicitly.

## [1.88.0] - Shared volumetric geometry model

- Introduce immutable regular affine and per-slice geometry values, coordinate transformations, conditioning checks and grid congruence.

## [1.87.0] - Volumetric geometry and interoperability audit

- Diagnostic milestone only; no production implementation changes in that stage.

## [1.86.0] - BinaryVolume morphology

- Add dilation, erosion, opening and closing with physical-radius semantics and bounded packed processing. Strong anisotropy and large radii can increase cost or hit explicit resource guards.

## [1.85.0] - Seeded component extraction

- Add six-connected extraction with inclusive threshold semantics, SciPy default and optional Numba backend.

## [1.84.0] - BinaryVolume and Volumetric interoperability

- Add independent bit-packed masks with grid geometry, persistence, rendering, bounded threshold conversion and scalar-volume masking.

Public version numbering continues from the original 1.0.0 baseline.

## [1.83.0] - Optimize volumetric sampling, projections and memory usage

- Prepare cubic spline coefficients once per resampling operation and reuse them across output layers, preserving existing interpolation semantics.
- Avoid full-volume float32 copies for supported nearest/linear interpolation, ordinary slab and oblique sampling, and unwindowed max/min projections. Retain the existing conversion for sum/mean reductions and unsupported sampling types.
- Reduce temporary allocations during integer drawing promotion while retaining lossless conversion checks, including bounded checks for 64-bit integer inputs.
- Add numerical regression tests for interpolation, projections and integer promotion. The accepted development comparison found numerical equality across 120 small-case operation outputs and one large cubic resampling result; no unconditional bitwise-equivalence guarantee is claimed.

## [1.82.0] - Optimize lossless volumetric storage and DICOM import

- Preserve compact lossless DICOM storage and reduce import memory without changing the existing Volumetric API.
- Protect scalar writes, Gaussian filtering and windowing against losing fractional values with compact integer backing.
- Retain the ndarray dtype contract for direct caller mutation; full-volume temporaries and localized-write promotion remain areas for improvement.

## [1.80.0] - Improve volumetric rendering and introduce surface splats

- Add opt-in performance diagnostics and improve volumetric depth sorting, rendering correctness, and adaptive resource handling.
- Reduce avoidable slice allocations and uniform queries, bound HQ point construction, and release object-owned GL resources on removal.
- Add opt-in opaque depth-tested surface splats and optional simplified lighting.

## [1.75.0] - Introduce organized scan geometry and memory-efficient E57 processing

- Add organized scan geometry with authoritative Cartesian coordinates, source record masks and faithful E57 import/export.
- Support Cartesian resident and temporary disk-backed storage, bounded decoding, associated color images and GUI import modes.
- Improve scan navigation, splat footprints and rendering policy; add performance logging and production E57 regression fixtures.

## [1.66.0] - Introduce multiview visualization and advanced camera navigation

- Add camera-relative navigation, WBOIT resource lifecycle management and a production multiview layout with orthographic and 3D views.
- Improve object-content fingerprints, external persistence and save confirmation.
- Add observer-centric navigation, scanner and workspace viewpoints, and consistent display-unit changes.

## [1.60.0] - Introduce robust workspace persistence and object change detection

- Improve ATMDL/DPW saving, legacy compatibility and parsing context.
- Add Open Workspace and systematic object change detection.
- Provide interactive saving of new and modified external scene data.

## [1.53.0] - Improve scene interaction, rendering and geometric picking

- Add sibling reordering and improve the integrated Python console and its layout.
- Introduce context-aware mesh rendering and explicit view projection, ray and picking APIs.
- Add direct and prepared mesh ray intersections, mesh and point-cloud picking, and point-cloud properties.

## [1.40.0] - Add mesh segmentation and mesh-to-mesh cutting

- Introduce edge-barrier segmentation and mesh-to-mesh cutting with local face subdivision.
- Preserve detached results, source provenance and explicit validation of cut topology.

## [1.38.0] - Introduce mesh topology diagnostics and nonmanifold repair

- Extend mesh diagnostics and add duplicate polygon removal, consistent orientation, and controlled vertex welding and separation.
- Add nonmanifold edge separation, repair planning, bounded alternative partition search and automated repair.

## [1.29.0] - Extend mesh subdivision, surface analysis and scripting

- Add bidirectional surface overlap analysis, constrained local face splitting and topology-preserving nonmanifold subdivision.
- Extend mesh operations to live scene objects and add script execution to the Python console.

## [1.24.0] - Introduce advanced mesh processing and intersection operations

- Add height-field projection, plane clipping, planar hole filling and local mesh patching.
- Add boundary bridging, mesh concatenation, submesh extraction and mesh-to-mesh intersection with explicit transforms and provenance.

## [1.15.0] - Add object interaction, spatial queries and integrated Python console

- Declare Open3D 0.20.0 for prepared mesh spatial queries.
- Add object-level mouse gesture handling and drag ownership.
- Introduce mesh topology inspection, cleanup, spatial queries, mesh-plane intersection and contour extraction.
- Add an integrated persistent Python console and path annotations.

## [1.6.1] - Polygon meshes and extended mesh I/O

- Introduce centralized application version metadata and update the About dialog for pyDpVision.
- Add authoritative triangle and quad connectivity, derived rendering triangles, topology-aware mesh operations and polygon-edge display modes.
- Extend OBJ and PLY import/export and add optional DPVM geometry sidecars for lossless supported polygon state in scene archives.
- Improve Mesh Properties, material transparency, texture preview and replacement.
- Improve volumetric preview, volume-of-interest selection and NRRD/NIfTI geometry handling.
- Add host unit tests and document the DPVM format.

### Known limitations

- Polygon edge overlays are not composed into transparent WBOIT output. Quad triangulation uses a fixed diagonal and does not model a bilinear surface.

## [1.0.0] - Initial public baseline

- Original publicly available pyDpVision application (tag v1.0.0).
- The subsequent AnnotationPoints commit is retained as a separate development step.
