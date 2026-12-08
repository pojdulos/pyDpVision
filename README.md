# pyDpVision

pyDpVision is a Python-based research application for interactive scientific and medical 3D visualization and geometric data processing. It continues the original C++ [`dpVision`](https://github.com/pojdulos/dpVision) project and uses Qt, OpenGL and NumPy.

## Features

- Triangle and polygon meshes, point clouds, organized scans, volumetric images and annotations in a transformable scene hierarchy.
- Mesh topology inspection, spatial queries, intersections, clipping, patching, subdivision and repair operations.
- DICOM, NRRD, NIfTI, OBJ, PLY, STL and E57 workflows, with support varying by format and data representation.
- Interactive single-view and multiview visualization, orthographic and perspective cameras, scan viewpoints, splat rendering and weighted blended order-independent transparency.
- Volume preview, volume-of-interest selection and copying, surface extraction, compact lossless volumetric storage and memory-efficient sampling where supported.
- Organized Cartesian E57 import with in-memory and temporary disk-backed representations.
- Workspace persistence, external asset change detection, integrated Python console and plugin support.

## Getting started

Use Python 3 and a graphics driver compatible with the application's OpenGL requirements. On Windows:

```powershell
python -m venv .venv
.venv\Scripts\activate
pip install -r requirements.txt
python main.py
```

Alternatively, run `setup.bat` followed by `run.bat`.

## Plugins

The host discovers plugin entry points under `plugins/`. The included `plugins/myPlugin01/` is a minimal integration example. Additional plugins are maintained separately. Optional VirtRTG dependencies can be installed with `setup.bat virtRTG` after obtaining that plugin and placing it in `plugins/virtRTG/`.

## Documentation

- [Integrated Python Console](docs/python-console.md)
- [DPVM geometry format](docs/DPVM_FORMAT.md)
- [Organized scan geometry](docs/organized_scan_geometry.md)
- [Organized E57 import/export](docs/e57_organized_geometry.md)
- [Cartesian E57 GUI workflow](docs/e57_cartesian_gui.md)
- [Changelog](CHANGELOG.md)

## Repository layout

```text
main.py            application entry point
dpVision/          application package and resources
plugins/           sample plugin and extension namespace
sample_data/       demonstration assets
docs/              user and format documentation
tests/             unit and regression tests
```

Run the host tests from the prepared environment with `python -m pytest`. Native GUI and OpenGL behavior also requires testing on a suitable desktop. The accepted development baseline has known minimum-width test failures in Python Console and SphereGrid Properties, and an intermittent Image fingerprint subprocess failure on Windows. The publication snapshot has not been independently retested; not all GPU/driver combinations have been verified.

## Status and limitations

pyDpVision is research software under active development. APIs, file formats and behavior may evolve. Some workflows are experimental; see the format and workflow documentation for limitations. It has not been validated for clinical diagnosis, treatment planning, safety-critical or other decision-critical use. Verify results independently before relying on them for research conclusions.

## License

[Apache License 2.0](LICENSE).
