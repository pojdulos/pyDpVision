"""Generowanie poczatkowej powierzchni kosci z maski VOI."""

import numpy as np

from dpVision import Mesh
from dpVision.marchingCubes import taubin_smooth

from ..geometry import VOIResult, sample_volume_world, voxel_to_world


def _orient_normals_outward(mesh, voi):
    """Ustaw normalne tak, aby strona maski rowna jeden byla wnetrzem.

    Wierzcholki marching cubes leza na izopowierzchni, dlatego probkowanie
    samego wierzcholka nie rozstrzyga orientacji. Porownujemy srednia maske po
    obu stronach normalnych w odleglosci polowy voxela.
    """
    normals = np.asarray(mesh.m_vnormals, dtype=np.float32)
    if not len(normals):
        return

    mask_ctx = voi.ctx.__class__(
        volume=voi.mask.astype(np.float32),
        spacing=voi.ctx.spacing,
        origin=voi.ctx.origin,
        basis=voi.ctx.basis,
    )
    probe_distance = float(np.min(voi.ctx.spacing) * 0.75)
    plus = sample_volume_world(
        mask_ctx, mesh.m_vertices + probe_distance * normals, order=1
    )
    minus = sample_volume_world(
        mask_ctx, mesh.m_vertices - probe_distance * normals, order=1
    )

    # Normalna skierowana do wnetrza daje wiecej maski po stronie plus.
    if np.nanmean(plus - minus) > 0.0:
        mesh.m_vnormals *= -1.0


def extract_initial_surface(voi: VOIResult, smooth_normals=False,
                            taubin_iterations=0) -> Mesh:
    """Generuje poczatkowa siatke kosci z binarnej maski VOI.

    Wspolrzedne zwracanej siatki sa w ukladzie world. Opcjonalne wygladzanie
    dotyczy wylacznie kopii wierzcholkow uzytej do obliczenia normalnych; sama
    geometria siatki pozostaje powierzchnia wygenerowana z maski.
    """
    if not isinstance(voi, VOIResult):
        raise TypeError("voi must be a VOIResult.")
    if voi.mask.shape != voi.ctx.volume.shape:
        raise ValueError("voi.mask must have the same shape as voi.ctx.volume.")
    if taubin_iterations < 0 or int(taubin_iterations) != taubin_iterations:
        raise ValueError("taubin_iterations must be a non-negative integer.")

    import mcubes

    points_zyx, faces = mcubes.marching_cubes(
        np.asarray(voi.mask, dtype=np.float32), 0.5
    )
    # PyMCubes follows the storage axes of the input array: [z,y,x].
    points_xyz = points_zyx[:, [2, 1, 0]].astype(np.float32)
    vertices_world = voxel_to_world(voi.ctx, points_xyz)
    faces = np.asarray(faces, dtype=np.uint)

    mesh = Mesh.create(vertices=vertices_world, faces=faces)

    if (smooth_normals and taubin_iterations > 0 and len(mesh.m_vertices)
            and len(mesh.m_faces)):
        smoothed_vertices = taubin_smooth(
            mesh.m_vertices, mesh.m_faces, iterations=int(taubin_iterations)
        )
        normal_mesh = Mesh.create(vertices=smoothed_vertices, faces=mesh.m_faces)
        mesh.m_vnormals = normal_mesh.m_vnormals.copy()

    _orient_normals_outward(mesh, voi)
    return mesh



__all__ = ['extract_initial_surface']
