# Volume operations

`dpVision.volumeops` contains optional numerical operations for volume data.
It preserves the `seeded_component` import and behavior and adds physical-space
morphology for `BinaryVolume` objects:

```python
from dpVision import volumeops

result = volumeops.dilate(mask, radius_mm=3.0)
result = volumeops.erode(mask, radius_mm=2.0)
result = volumeops.opening(mask, radius_mm=1.0)
result = volumeops.closing(mask, radius_mm=1.0)
```

Each morphology function accepts a `BinaryVolume`, validates a finite,
non-negative real radius in millimeters, and returns a new detached
`BinaryVolume`. The source data is not changed. The result has the source shape,
origin, spacing and basis; it owns its packed bytes and has no inherited source
reference or scene parent. Runtime rendering caches start empty.

The grid is treated as voxel centers in local coordinates. The structuring
element contains offsets whose squared physical distance is at most the squared
radius. Each binary64 spacing and radius is interpreted as its exact represented
rational and compared using integer arithmetic. This rule is independent of
axis iteration order and avoids an epsilon or backend-specific threshold.
Samples beyond the input domain are background. Erosion therefore removes
foreground touching the domain boundary when the structuring element reaches
outside it. Opening and closing compose on a zero-extended domain and crop to
the input grid after both operations.

The implementation operates on little-bit-order packed rows through a private
storage contract. A tiled packed backend bounds its shifted scratch to a small
number of Z slices. Exact offset enumeration has a conservative candidate
limit of 250,000 offsets; this guard applies only to explicit packed
enumeration.

When the exact represented spacings and radius produce the same integer
threshold from the largest and smallest spacing, the public selector can use a
blockwise unit-grid Euclidean feature transform. It computes both thresholds
as exact rational floors, `K_min = floor((radius / max(spacing))**2)` and
`K_max = floor((radius / min(spacing))**2)`. If they agree at K, each integer
squared lattice distance is admitted by the physical ball exactly when it is
at most K, even when the binary64 spacings are not identical. If they differ,
the canonical packed rational implementation is used. There is no tolerance,
rounding of spacing, or geometry change. The fast path is selected when the
candidate offset cube exceeds 2,000,
the volume has at least 4,096 voxels, every padded block axis is at most 4,096
voxels, and the conservative per-block temporary estimate is at most 64 MiB.
The production core block is 32 x 96 x 96 voxels before halo and erosion-face
padding are added to that estimate.
The physical threshold is computed as the exact rational
`K = floor((radius / spacing) ** 2)` using the represented binary64 inputs.
SciPy returns closest-background feature indices; the implementation
calculates the squared lattice distance from those indices in `int64` and
compares it with integer `K`. It does not threshold a rounded floating-point
distance. At equal spacing, physical ball membership is exactly equivalent to
`dx*dx + dy*dy + dz*dz <= K`.

The numerical bound follows the SciPy 1.17.1 feature-transform implementation
(`NI_EuclideanFeatureTransform` and `_VoronoiFT`, based on Maurer et al.). With
each local axis at most 4,096, coordinate differences are at most 4,095.
In three dimensions the largest terms in the Voronoi comparison are bounded
conservatively by `2 * 4095**3` each, with the sum of absolute terms below
`2**40`; all are exact integers representable in binary64. The squared
distance sums are below `3 * 4095**2`. Thus the source's floating-point
comparisons preserve the integer comparisons, and its selected feature is a
nearest lattice source. Feature coordinates fit SciPy's `int32` output. This
argument is limited to the unweighted, three-dimensional local transforms;
unsupported block dimensions and memory estimates use the canonical packed
path. It relies on SciPy returning nearest feature indices for the unweighted
Euclidean feature transform. SciPy 1.17.1 source was inspected and is the
installed and tested version for this stage. SciPy remains unpinned in the
dependency declaration: supported releases must preserve the documented
`distance_transform_edt(..., sampling=None, return_distances=False,
return_indices=True)` contract and pass the exact packed-versus-EDT regression
checks. A future implementation is not certified by this argument alone; its
feature-transform implementation and numerical behavior must be requalified
before making the same exactness claim. See the [SciPy 1.17.1 implementation](https://raw.githubusercontent.com/scipy/scipy/v1.17.1/scipy/ndimage/src/ni_morphology.c)
and the [SciPy 1.17.1 EDT API documentation](https://docs.scipy.org/doc/scipy-1.17.1/reference/generated/scipy.ndimage.distance_transform_edt.html).

EDT reads packed input by local halo blocks and writes packed output cores;
it never unpacks a full volume. The halo is `floor(sqrt(K))` samples per axis.
Artificial erosion block faces are foreground, while true grid exterior faces
are background. Opening stays on the source grid. Closing expands by one
structuring-element halo: every source sample that can affect the final
erosion lies within that halo of the cropped grid, and values beyond it are at
least `halo + 1` lattice steps away. Empty-source blocks are handled without
calling EDT. The private `_apply_backend(..., backend="edt")` diagnostic
returns the actual backend name (`block_edt`, `packed`, or `packed_fallback`)
alongside the result. It can force EDT for small exact-comparison fixtures;
public selection uses the conservative workload policy above.

Packed and EDT compositions release intermediates as soon as possible. Full
mask detection checks logical voxels and ignores row padding bits. No distance
array is retained; the EDT block temporarily holds SciPy `int32` feature
indices, Boolean input/work arrays and bounded `int64` core distance scratch.

`BinaryVolume` and `Volumetric` remain separate object types. Morphology does
not resample data or apply scene transforms; it uses the intrinsic grid
spacing only.
