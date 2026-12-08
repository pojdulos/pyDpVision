"""Probkowanie profili intensywnosci przy powierzchni granicy TMJ."""

from dataclasses import dataclass

import numpy as np

from ..geometry import VolumeContext, sample_volume_world


@dataclass
class BoundaryProfile:
    """Profil intensywnosci wzdluz normalnej w jednym wierzcholku powierzchni."""

    s: np.ndarray
    I: np.ndarray
    dIds: np.ndarray


def _sampling_positions(range_mm, step_mm):
    """Zbuduj rownomierna os probkowania obejmujaca punkt s=0."""
    range_mm = float(range_mm)
    step_mm = float(step_mm)
    if not np.isfinite(range_mm) or range_mm <= 0:
        raise ValueError("range_mm must be a finite positive number.")
    if not np.isfinite(step_mm) or step_mm <= 0:
        raise ValueError("step_mm must be a finite positive number.")

    # Budujemy os symetrycznie wokol zera. Mnozenie przez zero gwarantuje
    # dokladna probke s=0, takze dla nietypowych krokow, np. 0.17 mm.
    count = int(np.floor(range_mm / step_mm + 1e-10))
    positions = np.arange(-count, count + 1, dtype=np.float32) * np.float32(step_mm)
    if positions.size < 2:
        raise ValueError("step_mm must produce at least two samples.")
    return positions


def _validate_profile_inputs(ctx, vertices, normals):
    """Sprawdz ksztalty danych wejsciowych i zwroc tablice float32."""
    if not isinstance(ctx, VolumeContext):
        raise TypeError("ctx must be a VolumeContext.")

    vertices = np.asarray(vertices, dtype=np.float32)
    normals = np.asarray(normals, dtype=np.float32)
    if vertices.ndim != 2 or vertices.shape[1] != 3:
        raise ValueError("vertices must have shape (N, 3).")
    if normals.shape != vertices.shape:
        raise ValueError("normals must have the same shape as vertices.")
    if np.any(~np.isfinite(vertices)) or np.any(~np.isfinite(normals)):
        raise ValueError("vertices and normals must contain finite values.")

    lengths = np.linalg.norm(normals, axis=1)
    if np.any(lengths <= np.finfo(np.float32).eps):
        raise ValueError("normals must be non-zero vectors.")
    return vertices, normals / lengths[:, None]


def sample_all_profiles(ctx, vertices, normals, range_mm=3.0, step_mm=0.1):
    """Probkuj profile dla wszystkich wierzcholkow jednym batch-em.

    Punkty probkowania sa budowane jako ``vertex + s * normal``. Wszystkie
    punkty trafiaja do jednego wywolania ``sample_volume_world``; dzieki temu
    koszt interpolacji scipy nie rosnie przez petle po wierzcholkach.
    """
    vertices, normals = _validate_profile_inputs(ctx, vertices, normals)
    positions = _sampling_positions(range_mm, step_mm)

    points_world = (
        vertices[:, None, :] + positions[None, :, None] * normals[:, None, :]
    )
    values = sample_volume_world(ctx, points_world.reshape(-1, 3), order=1)
    values = values.reshape(vertices.shape[0], positions.size)
    derivatives = np.gradient(values, positions, axis=1)

    return [
        BoundaryProfile(
            s=positions.copy(),
            I=values[index].copy(),
            dIds=np.asarray(derivatives[index], dtype=np.float32).copy(),
        )
        for index in range(vertices.shape[0])
    ]


def sample_boundary_profile(ctx, vertex, normal, range_mm=3.0, step_mm=0.1):
    """Probkuj profil CBCT wzdluz normalnej w jednym wierzcholku.

    ``s=0`` odpowiada pozycji ``vertex``, a dodatni kierunek probkowania jest
    zgodny z ``normal``. Pochodna ``dIds`` jest liczona wzgledem odleglosci w
    milimetrach i ma jednostke jednostek intensywnosci/mm.
    """
    vertices = np.asarray(vertex, dtype=np.float32)
    normals = np.asarray(normal, dtype=np.float32)
    if vertices.shape != (3,) or normals.shape != (3,):
        raise ValueError("vertex and normal must have shape (3,).")

    return sample_all_profiles(
        ctx,
        vertices.reshape(1, 3),
        normals.reshape(1, 3),
        range_mm=range_mm,
        step_mm=step_mm,
    )[0]


__all__ = [
    "BoundaryProfile",
    "sample_boundary_profile",
    "sample_all_profiles",
]
