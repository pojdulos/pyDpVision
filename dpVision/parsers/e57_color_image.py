"""Legacy filename-based E57 associated JPEG discovery and decoding."""

import os

import numpy as np


def load_associated_color_jpeg(e57_path, scan_index, rows, columns):
    """Return ``(RGB, provenance)`` using the historical sidecar policy.

    Images already matching the point grid or the between-point cell grid are
    preserved as-is. Other dimensions are bilinearly resized to the point grid,
    matching the legacy importer behavior.
    """
    stem = os.path.splitext(os.path.basename(os.fspath(e57_path)))[0]
    folder = os.path.dirname(os.path.abspath(os.fspath(e57_path)))
    candidates = (os.path.join(folder, f"{stem}_{int(scan_index)}_color.jpg"),
                  os.path.join(folder, f"{stem}_color.jpg"))
    errors = []
    for path in candidates:
        if not os.path.isfile(path):
            continue
        try:
            from PIL import Image
            with Image.open(path) as source:
                original_size = tuple(source.size)
                image = source.convert("RGB")
                if image.size not in ((columns, rows), (columns - 1, rows - 1)):
                    resampling = getattr(Image, "Resampling", Image)
                    image = image.resize((columns, rows), resampling.BILINEAR)
                    policy = "bilinear_resize_to_point_grid"
                    layout = "point_associated"
                elif image.size == (columns, rows):
                    policy = "direct"
                    layout = "point_associated"
                else:
                    policy = "legacy_between_point_sampling"
                    layout = "between_point_cells"
                # The array owns its decoded bytes independently of Pillow's
                # image object; no additional full-raster copy is needed.
                rgb = np.asarray(image, dtype=np.uint8)
            return rgb, {
                "source": "associated_external_jpeg",
                "filename": os.path.basename(path),
                "path": os.path.abspath(path),
                "source_dimensions": [original_size[1], original_size[0]],
                "active_dimensions": [int(rgb.shape[0]), int(rgb.shape[1])],
                "layout": layout,
                "mapping_policy": policy,
            }
        except Exception as exc:
            errors.append(f"{path}: {type(exc).__name__}: {exc}")
    return None, {"source": "embedded_e57_point_rgb", "errors": errors,
                  "candidates_checked": [os.path.abspath(p) for p in candidates]}
