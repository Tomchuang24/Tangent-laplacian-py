"""Lifted neighborhoods -> spatial local Delaunay stars -> tufted Laplacian."""
from dataclasses import dataclass, field
import warnings

import numpy as np
from scipy import sparse
from scipy.spatial import Delaunay, QhullError

from .config import resolve_config
from .backends import native_module, native_options
from .geometry import (as_faces, as_points, bilateral_normals, estimate_normals, knn,
                       mesh_normals, spatial_scale, tangent_embedding, tangent_frames,
                       unit_normals)


@dataclass
class LaplacianResult:
    L: sparse.csr_matrix
    M: sparse.csr_matrix
    points: np.ndarray
    normals: np.ndarray
    frames: np.ndarray
    neighbors: np.ndarray
    triangles: np.ndarray
    alpha: float
    spatial_scale: float
    isolated_vertices: np.ndarray
    skipped_patches: int
    timings_ms: dict = field(default_factory=dict)
    _native_handle: object = field(default=None, repr=False)

    @property
    def mass(self):
        return self.M.diagonal()


def local_triangulations(points, frames, neighbors, tolerance=1e-12):
    """Spatial 2D Delaunay triangulation; prune every non-center triangle.

    Repeated global triangles from different center stars are intentionally
    retained, matching the overlapping-local-triangulation construction. Qhull
    operates on normalized 2D coordinates; no random jitter changes the geometry.
    """
    triangles = []
    skipped = 0
    for i, row in enumerate(neighbors):
        offsets = points[row] - points[i]
        coordinates = offsets @ frames[i, :2].T
        scale = np.max(np.abs(coordinates))
        if not np.isfinite(scale) or scale <= 0:
            skipped += 1
            continue
        coordinates = np.vstack((np.zeros((1, 2)), coordinates / scale))
        global_ids = np.r_[i, row]
        # Coincident projected samples cannot occupy separate vertices of a 2D
        # triangulation. Keep the center in preference to an identical neighbor.
        _, first = np.unique(coordinates, axis=0, return_index=True)
        first = np.sort(first)
        coordinates, global_ids = coordinates[first], global_ids[first]
        if len(coordinates) < 3:
            skipped += 1
            continue
        singular = np.linalg.svd(coordinates, compute_uv=False)
        if singular[1] <= tolerance * singular[0]:
            skipped += 1
            continue
        try:
            simplices = Delaunay(coordinates).simplices
        except QhullError:
            skipped += 1
            continue
        star = simplices[np.any(simplices == 0, axis=1)]
        count_before = len(triangles)
        for tri in star:
            a, b, c = coordinates[tri]
            delta1, delta2 = b - a, c - a
            det = delta1[0] * delta2[1] - delta1[1] * delta2[0]
            if abs(det) <= tolerance:
                continue
            ids = global_ids[tri]
            # Store center first for diagnostics, maintaining cyclic orientation.
            ids = np.roll(ids, -int(np.flatnonzero(ids == i)[0]))
            triangles.append(ids)
        if len(triangles) == count_before:
            skipped += 1
    return np.asarray(triangles, dtype=np.int64).reshape(-1, 3), skipped


def _tufted_matrices(points, triangles, mollify_factor, h, isolated_policy):
    # Compact ourselves: upstream fills unreferenced Laplacian rows with identity,
    # which would incorrectly destroy constant fields at those samples.
    used, inverse = np.unique(triangles, return_inverse=True)
    missing = np.setdiff1d(np.arange(len(points)), used, assume_unique=True)
    if len(missing) and isolated_policy == "error":
        raise ValueError(f"{len(missing)} points appear in no retained triangle "
                         f"(first indices: {missing[:8].tolist()}). Increase n_neighbors, "
                         "check normals/degeneracies, or choose isolated_policy='zero'.")
    if not len(triangles):
        raise ValueError("no valid local triangles; input must sample a 2D surface")
    import robust_laplacian

    compact_points = points[used].copy()
    compact_points -= 0.5 * compact_points.min(axis=0) + 0.5 * compact_points.max(axis=0)
    compact_faces = inverse.reshape(-1, 3)
    L_compact, M_compact = robust_laplacian.mesh_laplacian(
        compact_points, compact_faces, mollify_factor=mollify_factor)
    # Each smooth interior triangle is represented in approximately three local
    # center stars. Scale BOTH stiffness and mass, as in the upstream cloud path.
    # This is not exact area recovery for irregular sampling or boundary patches.
    coo = (L_compact / 3.0).tocoo()
    L = sparse.coo_matrix((coo.data, (used[coo.row], used[coo.col])),
                          shape=(len(points), len(points))).tocsr()
    mass = np.zeros(len(points))
    mass[used] = M_compact.diagonal() / 3.0
    if len(missing):
        positive = mass[mass > 0]
        mass[missing] = (np.median(positive) if len(positive) else h*h) * 1e-8
        warnings.warn(f"{len(missing)} isolated points have zero diffusion and placeholder mass; "
                      "inspect result.isolated_vertices", RuntimeWarning, stacklevel=3)
    if (not np.isfinite(L.data).all() or not np.isfinite(mass).all()
            or np.any(mass <= 0)):
        raise RuntimeError("tufted backend returned invalid stiffness or nonpositive mass")
    L.eliminate_zeros()
    return L, sparse.diags(mass, format="csr"), missing


def build_laplacian(points, faces=None, *, normals=None, config=None, **options):
    """Build a surface operator; the lift affects kNN ONLY.

    faces, when provided, supply mesh normal information. Both mesh and cloud
    inputs then use newly constructed local triangles, not the original faces.
    Supplied normals override estimation; bilateral filtering is controlled by
    normal_filter_iterations (set to 0 to preserve supplied normal projectors).
    """
    cfg = resolve_config(config, **options)
    points = as_points(points)
    faces = as_faces(faces, len(points))
    if cfg.backend == "native":
        native = native_module().build(
            points, faces, np.empty((0, 3)) if normals is None else unit_normals(normals, len(points)),
            native_options(cfg))
        isolated = np.asarray(native.isolated, dtype=np.int64)
        if len(isolated):
            warnings.warn(f"{len(isolated)} isolated points have zero diffusion and placeholder mass; "
                          "inspect result.isolated_vertices", RuntimeWarning, stacklevel=2)
        return LaplacianResult(native.L.tocsr(), native.M.tocsr(), native.points, native.normals,
                               native.frames, native.neighbors, native.triangles, native.alpha,
                               native.h, isolated, native.skipped_patches,
                               dict(native.timings_ms), native)
    h = spatial_scale(points, cfg.workers)
    if normals is not None:
        normals = unit_normals(normals, len(points))
    elif len(faces):
        normals = mesh_normals(points, faces, cfg.normal_neighbors, cfg.workers)
    else:
        normals = estimate_normals(points, cfg.normal_neighbors, cfg.workers, backend="scipy")
    normals = bilateral_normals(
        points, normals, k=cfg.normal_filter_neighbors, iterations=cfg.normal_filter_iterations,
        sigma_spatial=cfg.normal_filter_sigma_spatial or 2*h,
        sigma_angle=cfg.normal_filter_sigma_angle, workers=cfg.workers, backend="scipy")
    alpha = h*h if cfg.alpha is None else float(cfg.alpha)
    embedding = tangent_embedding(points, normals, alpha, backend="scipy")
    neighbors, _ = knn(embedding, cfg.n_neighbors, cfg.workers)
    frames = tangent_frames(normals)
    triangles, skipped = local_triangulations(points, frames, neighbors, cfg.degeneracy_tolerance)
    L, M, isolated = _tufted_matrices(points, triangles, cfg.mollify_factor, h, cfg.isolated_policy)
    return LaplacianResult(L, M, points.copy(), normals, frames, neighbors, triangles,
                           alpha, h, isolated, skipped)


def point_cloud_laplacian(points, *, normals=None, config=None, **options):
    """Return (L, M), SciPy CSR matrices indexed like the input point cloud."""
    result = build_laplacian(points, normals=normals, config=config, **options)
    return result.L, result.M


def mesh_laplacian(vertices, faces, *, normals=None, config=None, **options):
    """Return (L, M), rebuilding local connectivity from lifted kNN on vertices."""
    result = build_laplacian(vertices, faces, normals=normals, config=config, **options)
    return result.L, result.M


def diffuse(L, M, values, time, steps=1, *, backend="native"):
    """Backward Euler: (M + time/steps * L)u_next = M*u; factor once.

    values is (N,) or (N,C); time is total elapsed diffusion time.
    """
    from scipy.sparse.linalg import splu

    values = np.asarray(values, dtype=np.float64)
    if values.ndim not in (1, 2) or values.shape[0] != L.shape[0]:
        raise ValueError("values must have shape (N,) or (N, C)")
    if not np.isfinite(values).all() or not np.isfinite(time) or time < 0:
        raise ValueError("values must be finite and time finite and nonnegative")
    if isinstance(steps, bool) or not isinstance(steps, (int, np.integer)) or steps < 1:
        raise ValueError("steps must be a positive integer")
    if time == 0:
        return values.copy()
    if backend == "native":
        scalar = values.ndim == 1
        output = native_module().diffuse(L.tocsc(), M.tocsc(),
                                         values[:, None] if scalar else values, time, steps)
        return output[:, 0] if scalar else output
    if backend != "scipy":
        raise ValueError("backend must be 'native' or 'scipy'")
    solve = splu((M + (time / steps) * L).tocsc()).solve
    for _ in range(steps):
        values = solve(M @ values)
    return values
