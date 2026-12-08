"""Kontrakt geometrii wolumenu dla pipeline'u TMJ Boundary.

Wolumen jest przechowywany jako tablica ``[z, y, x]``, natomiast publiczne
funkcje transformacji przyjmuja wspolrzedne indeksowe ``[x, y, z]``.
"""

from dataclasses import dataclass

import numpy as np
from scipy.ndimage import map_coordinates


_BASIS_TOLERANCE = 1e-5


@dataclass
class VolumeContext:
    """Kontekst geometryczny wolumenu uzywany przez caly pipeline."""

    volume: np.ndarray
    spacing: np.ndarray
    origin: np.ndarray
    basis: np.ndarray

    def __post_init__(self):
        """Normalizuje typy danych i sprawdza kontrakt geometryczny."""
        self.volume = np.asarray(self.volume, dtype=np.float32)
        self.spacing = np.asarray(self.spacing, dtype=np.float32)
        self.origin = np.asarray(self.origin, dtype=np.float32)
        self.basis = np.asarray(self.basis, dtype=np.float32)

        if self.volume.ndim != 3:
            raise ValueError("volume must have shape (Z, Y, X).")
        if self.spacing.shape != (3,):
            raise ValueError("spacing must have shape (3,).")
        if self.origin.shape != (3,):
            raise ValueError("origin must have shape (3,).")
        if self.basis.shape != (3, 3):
            raise ValueError("basis must have shape (3, 3).")
        if np.any(~np.isfinite(self.spacing)) or np.any(self.spacing <= 0):
            raise ValueError("spacing must contain finite positive values.")
        if np.any(~np.isfinite(self.origin)) or np.any(~np.isfinite(self.basis)):
            raise ValueError("origin and basis must contain finite values.")
        if not np.allclose(self.basis.T @ self.basis, np.eye(3), atol=_BASIS_TOLERANCE):
            raise ValueError("basis must be orthonormal within tolerance 1e-5.")

    @classmethod
    def from_volumetric(cls, vol):
        """Buduje kontekst z obiektu ``Volumetric`` pyDpVision."""
        origin, basis, spacing = vol.get_volume_geometry()
        volume = getattr(vol, "m_volume", None)
        if volume is None and hasattr(vol, "_volume_array"):
            volume = vol._volume_array()
        if volume is None:
            raise ValueError("Volumetric object does not provide volume data.")
        return cls(
            volume=np.asarray(volume, dtype=np.float32),
            spacing=spacing,
            origin=origin,
            basis=basis,
        )


@dataclass
class VOIResult:
    """Wynik wyciecia podwolumenu i odpowiadajacej mu maski."""

    ctx: VolumeContext
    mask: np.ndarray
    parent_offset_ijk: np.ndarray


def _points_array(points, name):
    """Return points as ``(N, 3)`` and whether the input was one point."""
    array = np.asarray(points, dtype=np.float32)
    if array.shape == (3,):
        return array.reshape(1, 3), True
    if array.ndim == 2 and array.shape[1] == 3:
        return array, False
    raise ValueError(f"{name} must have shape (3,) or (N, 3).")


def voxel_to_world(ctx, ijk_xyz):
    """Konwertuje indeksy voxeli ``[x,y,z]`` na wspolrzedne world [mm]."""
    points, single = _points_array(ijk_xyz, "ijk_xyz")
    world = ctx.origin + (points * ctx.spacing) @ ctx.basis.T
    return world[0] if single else world


def world_to_voxel(ctx, xyz_world):
    """Konwertuje wspolrzedne world [mm] na ulamkowe indeksy ``[x,y,z]``."""
    points, single = _points_array(xyz_world, "xyz_world")
    scaled = (points - ctx.origin) @ ctx.basis
    voxel = scaled / ctx.spacing
    return voxel[0] if single else voxel


def sample_volume_world(ctx, points_world, order=1):
    """Probkuje wolumen w punktach world z interpolacja scipy."""
    points, _ = _points_array(points_world, "points_world")
    points_voxel = world_to_voxel(ctx, points)
    # map_coordinates expects array axes in storage order: [z, y, x].
    coordinates_zyx = points_voxel[:, [2, 1, 0]].T
    values = map_coordinates(
        ctx.volume,
        coordinates_zyx,
        order=order,
        mode="constant",
        cval=0.0,
    )
    return np.asarray(values, dtype=np.float32)


def validate_geometry_match(reference_ctx, candidate_ctx):
    """Sprawdz zgodnosc geometrii dwoch wolumenow voxel-to-voxel.

    Funkcja nie wykonuje resamplingu; niezgodnosc jest bledem, aby uniknac
    cichego uzycia maski w innym ukladzie wspolrzednych.
    """
    if not isinstance(reference_ctx, VolumeContext) or not isinstance(candidate_ctx, VolumeContext):
        raise TypeError("reference_ctx and candidate_ctx must be VolumeContext instances.")
    if reference_ctx.volume.shape != candidate_ctx.volume.shape:
        raise ValueError("Mask volume must have the same shape as the CBCT volume.")
    if not (
        np.allclose(reference_ctx.spacing, candidate_ctx.spacing, rtol=0.0, atol=1e-4)
        and np.allclose(reference_ctx.origin, candidate_ctx.origin, rtol=0.0, atol=1e-3)
        and np.allclose(reference_ctx.basis, candidate_ctx.basis, rtol=0.0, atol=1e-4)
    ):
        raise ValueError(
            "Mask geometry does not match the CBCT volume "
            "(shape, spacing, origin or orientation). Resampling is not automatic."
        )


def extract_voi(ctx, mask, center_world, size_mm):
    """Wytnij prostokatny VOI wokol punktu w ukladzie world.

    ``size_mm`` opisuje rozmiar wzdluz lokalnych osi wolumenu. Granice sa
    zaokraglane na zewnatrz do pelnych voxeli, a nastepnie przycinane do
    zakresu danych. Zwracany ``parent_offset_ijk`` pozwala przeliczyc lokalne
    indeksy VOI na indeksy wolumenu nadrzednego.
    """
    mask_array = np.asarray(mask, dtype=bool)
    if mask_array.shape != ctx.volume.shape:
        raise ValueError("mask must have the same shape as ctx.volume.")

    center = np.asarray(center_world, dtype=np.float32)
    if center.shape != (3,) or np.any(~np.isfinite(center)):
        raise ValueError("center_world must be a finite vector with shape (3,).")

    size = np.asarray(size_mm, dtype=np.float32)
    if size.ndim == 0:
        size = np.repeat(size, 3)
    if size.shape != (3,) or np.any(~np.isfinite(size)) or np.any(size <= 0):
        raise ValueError("size_mm must be a positive scalar or vector with shape (3,).")

    center_ijk = world_to_voxel(ctx, center)
    half_size_ijk = size / ctx.spacing / 2.0
    lower = np.floor(center_ijk - half_size_ijk).astype(np.int64)
    upper = np.ceil(center_ijk + half_size_ijk).astype(np.int64)

    shape_xyz = np.asarray(ctx.volume.shape[::-1], dtype=np.int64)
    lower = np.maximum(lower, 0)
    upper = np.minimum(upper, shape_xyz)
    if np.any(upper <= lower):
        raise ValueError("Requested VOI does not overlap the volume.")

    # Tablica ma osie [z, y, x], ale offset i geometria sa w [x, y, z].
    x0, y0, z0 = lower.tolist()
    x1, y1, z1 = upper.tolist()
    volume = ctx.volume[z0:z1, y0:y1, x0:x1].copy()
    voi_mask = mask_array[z0:z1, y0:y1, x0:x1].copy()
    voi_origin = voxel_to_world(ctx, lower.astype(np.float32))
    voi_ctx = VolumeContext(
        volume=volume,
        spacing=ctx.spacing.copy(),
        origin=voi_origin,
        basis=ctx.basis.copy(),
    )
    return VOIResult(
        ctx=voi_ctx,
        mask=voi_mask,
        parent_offset_ijk=lower,
    )
