"""Spatial normals, bilateral filtering, and exact tangent-lifted kNN.

The embedding is used ONLY for neighbor selection. All tangent charts and
triangle lengths used downstream remain in the original spatial geometry.
"""
import numpy as np
from scipy.spatial import cKDTree


def as_points(points):
    points = np.asarray(points, dtype=np.float64)
    if points.ndim != 2 or points.shape[1] != 3 or len(points) < 3:
        raise ValueError("points must have shape (N, 3), with N >= 3")
    if not np.isfinite(points).all():
        raise ValueError("points must be finite")
    return np.ascontiguousarray(points)


def as_faces(faces, n):
    if faces is None:
        return np.empty((0, 3), dtype=np.int64)
    faces = np.asarray(faces)
    if faces.ndim != 2 or faces.shape[1] != 3:
        raise ValueError("faces must have shape (F, 3); use None for a point cloud")
    if not np.issubdtype(faces.dtype, np.integer):
        raise ValueError("face indices must have integer dtype")
    if faces.size and (faces.min() < 0 or faces.max() >= n):
        raise ValueError("face indices are out of range")
    if np.any(np.diff(np.sort(faces, axis=1), axis=1) == 0):
        raise ValueError("faces cannot repeat a vertex index")
    return np.ascontiguousarray(faces, dtype=np.int64)


def unit_normals(normals, n):
    normals = np.asarray(normals, dtype=np.float64)
    if normals.shape != (n, 3) or not np.isfinite(normals).all():
        raise ValueError("normals must be finite and have shape (N, 3)")
    # Scale first to avoid overflow when normalizing large supplied values.
    scale = np.max(np.abs(normals), axis=1)
    if np.any(scale == 0):
        raise ValueError("normals must be nonzero")
    normals = normals / scale[:, None]
    return normals / np.linalg.norm(normals, axis=1, keepdims=True)


def knn(coordinates, k, workers=1):
    """Exact float64 kNN, excluding self by INDEX even at duplicate positions."""
    coordinates = np.ascontiguousarray(coordinates, dtype=np.float64)
    k = min(k, len(coordinates) - 1)
    distances, indices = cKDTree(coordinates).query(coordinates, k=k + 1, workers=workers)
    # Move self to the end, preserving distance order of every other entry.
    order = np.argsort(indices == np.arange(len(coordinates))[:, None], axis=1, kind="stable")
    indices = np.take_along_axis(indices, order, axis=1)[:, :k]
    distances = np.take_along_axis(distances, order, axis=1)[:, :k]
    return indices, distances


def spatial_scale(points, workers=1):
    _, distances = knn(points, min(6, len(points) - 1), workers)
    positive = distances[:, -1]
    positive = positive[positive > 0]
    if not len(positive):
        raise ValueError("points have no resolvable spatial extent")
    h = float(np.median(positive))
    if not np.isfinite(h * h) or h * h <= np.finfo(float).tiny:
        raise ValueError("rescale points to a numerically representable spatial scale")
    return h


def _stable_sign(normals):
    axis = np.argmax(np.abs(normals), axis=1)
    return normals * np.where(normals[np.arange(len(normals)), axis] < 0, -1, 1)[:, None]


def estimate_normals(points, k=30, workers=1, *, backend="native", neighbor_backend="auto"):
    """Spatial PCA normals, with explicit rejection of rank-one neighborhoods."""
    points = as_points(points)
    if k < 2:
        raise ValueError("normal k must be >= 2")
    if backend == "native":
        from .backends import native_module
        return native_module().estimate_normals(points, k, workers, neighbor_backend)
    if backend != "scipy":
        raise ValueError("backend must be 'native' or 'scipy'")
    neighbors, _ = knn(points, k, workers)
    normals = np.empty_like(points)
    for start in range(0, len(points), 4096):
        stop = min(start + 4096, len(points))
        # Work with offsets, avoiding loss of precision in a large global translation.
        offsets = points[neighbors[start:stop]] - points[start:stop, None, :]
        local = np.concatenate((np.zeros((stop - start, 1, 3)), offsets), axis=1)
        local -= local.mean(axis=1, keepdims=True)
        scale = np.max(np.abs(local), axis=(1, 2))
        local /= np.maximum(scale, np.finfo(float).tiny)[:, None, None]
        values, vectors = np.linalg.eigh(np.einsum("nki,nkj->nij", local, local))
        invalid = values[:, 1] <= 1e-12 * np.maximum(values[:, 2], np.finfo(float).tiny)
        if np.any(invalid):
            bad = (np.flatnonzero(invalid) + start)[:8]
            raise ValueError(f"PCA neighborhood is rank deficient at points {bad.tolist()}; "
                             "increase normal_neighbors or supply valid normals")
        normals[start:stop] = vectors[:, :, 0]
    return _stable_sign(normals)


def mesh_normals(points, faces, k=30, workers=1):
    """Area-weighted normal projectors, independent of input face winding."""
    edge1 = points[faces[:, 1]] - points[faces[:, 0]]
    edge2 = points[faces[:, 2]] - points[faces[:, 0]]
    # One global normalization leaves relative area weights unchanged.
    extent = max(np.max(np.abs(edge1)), np.max(np.abs(edge2)))
    if extent == 0:
        raise ValueError("mesh faces have zero area")
    raw = np.cross(edge1 / extent, edge2 / extent)
    area2 = np.linalg.norm(raw, axis=1)
    valid = area2 > 0
    if not np.any(valid):
        raise ValueError("mesh faces have zero area")
    directions = raw[valid] / area2[valid, None]
    contributions = np.einsum("ni,nj,n->nij", directions, directions, area2[valid])
    covariance = np.zeros((len(points), 3, 3))
    for corner in range(3):
        np.add.at(covariance, faces[valid, corner], contributions)
    values, vectors = np.linalg.eigh(covariance)
    normals = vectors[:, :, -1]
    missing = values[:, -1] <= 0
    if np.any(missing):
        normals[missing] = estimate_normals(points, k=k, workers=workers, backend="scipy")[missing]
    return _stable_sign(normals)


def bilateral_normals(points, normals, *, k=30, iterations=2,
                      sigma_spatial=None, sigma_angle=25.0, workers=1,
                      backend="native", neighbor_backend="auto"):
    """Synchronous bilateral filtering of normal projectors, no point motion.

    Angular distances are acos(abs(dot(n_i,n_j))), so independent input normal
    sign flips give the same output normal projectors, including orthogonal
    neighbors. Extract the dominant eigenvector, preserving each input sign
    locally. This is NOT global orientation.
    """
    points = as_points(points)
    normals = unit_normals(normals, len(points))
    if k < 2 or not isinstance(iterations, (int, np.integer)) or iterations < 0:
        raise ValueError("k must be >= 2 and iterations a nonnegative integer")
    if not np.isfinite(sigma_angle) or not 0 < sigma_angle <= 90:
        raise ValueError("sigma_angle must be in (0, 90]")
    if sigma_spatial is not None and (not np.isfinite(sigma_spatial) or sigma_spatial <= 0):
        raise ValueError("sigma_spatial must be finite and positive")
    if backend == "native":
        from .backends import native_module
        return native_module().bilateral_normals(
            points, normals, k, iterations, -1. if sigma_spatial is None else sigma_spatial,
            sigma_angle, workers, neighbor_backend)
    if backend != "scipy":
        raise ValueError("backend must be 'native' or 'scipy'")
    if sigma_spatial is None:
        sigma_spatial = 2 * spatial_scale(points, workers)
    if not np.isfinite(sigma_spatial) or sigma_spatial <= 0:
        raise ValueError("sigma_spatial must be finite and positive")
    if iterations == 0:
        return normals
    neighbors, distances = knn(points, k, workers)
    spatial_weights = np.exp(-0.5 * (distances / sigma_spatial) ** 2)
    angular_sigma = np.deg2rad(sigma_angle)
    for _ in range(iterations):
        updated = np.empty_like(normals)
        for start in range(0, len(points), 4096):
            stop = min(start + 4096, len(points))
            other = normals[neighbors[start:stop]]
            dot = np.einsum("ni,nki->nk", normals[start:stop], other)
            theta = np.arccos(np.clip(np.abs(dot), 0, 1))
            weights = spatial_weights[start:stop] * np.exp(-0.5 * (theta / angular_sigma) ** 2)
            covariance = np.einsum("ni,nj->nij", normals[start:stop], normals[start:stop])
            covariance += np.einsum("nk,nki,nkj->nij", weights, other, other)
            _, vectors = np.linalg.eigh(covariance)
            candidate = vectors[:, :, -1]
            signs = np.einsum("ni,ni->n", candidate, normals[start:stop])
            updated[start:stop] = candidate * np.where(signs < 0, -1, 1)[:, None]
        normals = updated
    return normals


def tangent_frames(normals):
    """Return (N,3,3) frames whose ROWS are tangent X, tangent Y, normal."""
    normals = unit_normals(normals, len(normals))
    axes = np.eye(3)[np.argmin(np.abs(normals), axis=1)]
    tangent_x = axes - np.einsum("ni,ni->n", axes, normals)[:, None] * normals
    tangent_x /= np.linalg.norm(tangent_x, axis=1, keepdims=True)
    tangent_y = np.cross(normals, tangent_x)
    return np.stack((tangent_x, tangent_y, normals), axis=1)


def tangent_embedding(points, normals, alpha, *, backend="native"):
    """Exact compressed lift: distance² = dx² + alpha*(1-dot(n_i,n_j)²)."""
    points = as_points(points)
    normals = unit_normals(normals, len(points))
    if not np.isfinite(alpha) or alpha < 0:
        raise ValueError("alpha must be finite and nonnegative")
    if backend == "native":
        from .backends import native_module
        return native_module().tangent_embedding(points, normals, alpha)
    if backend != "scipy":
        raise ValueError("backend must be 'native' or 'scipy'")
    a, b, c = normals.T
    normal_coordinates = np.column_stack(((a*a-b*b)/2, (a*a+b*b-2*c*c)/np.sqrt(12),
                                          a*b, a*c, b*c))
    center = 0.5 * points.min(axis=0) + 0.5 * points.max(axis=0)
    embedding = np.column_stack((points - center, np.sqrt(alpha) * normal_coordinates))
    if not np.isfinite(embedding).all():
        raise ValueError("rescale points/alpha to avoid embedding overflow")
    return embedding
