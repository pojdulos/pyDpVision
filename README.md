# pyDpVision

`pyDpVision` is a Python application in the broader [`dpVision`](https://github.com/pojdulos/dpVision) ecosystem. It remains an actively evolving scientific-visualization and research environment; interfaces and behavior may change between accepted development stages.

## Project Status

Version 1.89.2 is the host revision used in the frozen VirtRTG research configuration F1, together with VirtRTG 1.21.1. It includes independent bit-packed binary volumes, bounded voxel morphology, explicit volumetric geometry and ownership contracts, and locale-independent numeric startup and volumetric import. See [BinaryVolume](docs/BinaryVolume.md), [Volume geometry](docs/VOLUME_GEOMETRY.md), and [CHANGELOG](CHANGELOG.md). The application remains a research prototype; support depends on geometry, backend and workload. No clinical or general projection-validation claim is made.

## Intended Scope

The project is meant to evolve into a Python desktop environment for 3D scientific visualization, with a focus on data such as:

- point clouds
- triangle meshes
- volumetric medical data such as CT and MRI
- experimental research workflows and visualization tools

The current codebase already contains the beginnings of a Qt/OpenGL application, scene objects, parsers, and sample data, but it should not be considered production-ready.

Some parts of the repository are intended to cover workflows around:

- scene hierarchies and transformable objects
- OpenGL-based interactive visualization
- parsers for meshes, point clouds, images, and volumetric data
- experimental plugin-style extensions

## Plugins

The application includes an experimental plugin mechanism and scans the `plugins/` directory for plugin entry points.

This repository currently contains a very simple example plugin in `plugins/myPlugin01/`. It should be treated as a minimal integration example rather than a finished feature. Its main value is to show the current plugin entry structure and how a plugin can attach itself to the application menu and lifecycle.

## Running It

If you still want to inspect or try the current state locally:

```powershell
python -m venv .venv
.venv\Scripts\activate
pip install -r requirements.txt
python main.py
```

There is also a simple setup script:

```powershell
setup.bat
```

To install the optional dependencies declared by a locally available plugin,
pass its name to the setup script. For example, with the separate `virtRTG`
repository cloned into `plugins/virtRTG`:

```powershell
setup.bat virtRTG
```

Start the application from the prepared environment with:

```powershell
run.bat
```

## Selecting and copying a volume of interest

The Volumetric properties panel includes a VOI box with inclusive, zero-based
ranges for X (columns), Y (rows), and Z (slices). Use **Full volume** to reset
the ranges, or **Select VOI in 2D...** to select a rectangle on a slice preview.
Each rectangle updates the two visible axes and keeps the third range unchanged.
Use another plane to set the remaining range. Disable **Select VOI** to return
to crosshair navigation.

Yellow outlines show the VOI in XY, YZ, and ZX. A dashed outline means the
current slice lies outside the VOI. The preview keeps the full image visible
for orientation. Oblique views do not support VOI selection.

**Copy VOI** creates an independent volume beside the source in the workspace.
The copy preserves voxel values and spatial geometry; display windowing and
color filters do not change the copied data. Select the new `_VOI` object and
use the usual save action to export it. DICOM export creates a derived series.

## Repository Layout

```text
main.py             application entry point
dpVision/           main package
sample_data/        sample assets and input data
plugins/            plugin area and experimental extensions
```

## Warning

This repository is provided strictly as-is.

- no guarantee of correctness
- no guarantee of completeness
- no guarantee of stability
- no guarantee of backward compatibility
- no guarantee of fitness for any particular purpose
- no guarantee of continued maintenance, support, or updates

Do not rely on it for production, clinical, diagnostic, safety-critical, or decision-critical use.

This codebase is a research and development prototype. It may contain serious bugs, invalid assumptions, incomplete implementations, and misleading results.

By using this repository, you accept that you do so entirely at your own risk.

To the maximum extent permitted by applicable law, the authors and contributors disclaim any warranties, express or implied, and shall not be liable for any claim, damage, loss, data loss, malfunction, or any direct, indirect, incidental, consequential, or other liability arising from the use of this code, the generated data, or any conclusions derived from it.

## License

See [LICENSE](./LICENSE).
