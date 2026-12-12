import numpy as np
import pytest
from scipy.spatial.distance import cdist

from tangent_laplacian import (LaplacianConfig, bilateral_normals, estimate_normals,
                               tangent_embedding)
from tangent_laplacian.geometry import knn, tangent_frames


def test_embedding_metric_and_sign_invariance(backend):
    rng = np.random.default_rng(17)
    points, normals = rng.normal(size=(2, 41, 3))
    normals /= np.linalg.norm(normals, axis=1, keepdims=True)
    alpha = .37
    embedding = tangent_embedding(points, normals, alpha, backend=backend)
    expected = cdist(points, points, "sqeuclidean") + alpha * (1 - (normals @ normals.T)**2)
    np.testing.assert_allclose(cdist(embedding, embedding, "sqeuclidean"), expected, atol=1e-14)
    signs = rng.choice([-1, 1], size=(len(points), 1))
    np.testing.assert_array_equal(embedding, tangent_embedding(points, normals*signs, alpha, backend=backend))


def test_knn_matches_bruteforce_and_excludes_duplicate_self():
    rng = np.random.default_rng(4)
    coordinates = rng.normal(size=(32, 8))
    found, _ = knn(coordinates, 9)
    distances = cdist(coordinates, coordinates)
    np.fill_diagonal(distances, np.inf)
    np.testing.assert_array_equal(found, np.argsort(distances, axis=1)[:, :9])
    coordinates[1] = coordinates[0]
    found, _ = knn(coordinates, 100)
    assert found.shape == (32, 31)
    assert not np.any(found == np.arange(32)[:, None])


def test_plane_normals_and_frames(plane, backend):
    points, normals, _ = plane
    estimated = estimate_normals(points, k=12, backend=backend)
    np.testing.assert_allclose(np.abs(np.sum(estimated*normals, axis=1)), 1)
    frames = tangent_frames(estimated)
    np.testing.assert_allclose(frames @ frames.transpose(0, 2, 1),
                               np.tile(np.eye(3), (len(points), 1, 1)), atol=1e-14)
    np.testing.assert_allclose(np.linalg.det(frames), 1, atol=1e-14)


def test_filter_reduces_noise_and_respects_normal_signs(plane, backend):
    points, normals, _ = plane
    rng = np.random.default_rng(22)
    noisy = normals + .06*rng.normal(size=normals.shape)
    noisy /= np.linalg.norm(noisy, axis=1, keepdims=True)
    signs = rng.choice([-1, 1], size=(len(points), 1))
    filtered = bilateral_normals(points, noisy, backend=backend)
    flipped = bilateral_normals(points, noisy*signs, backend=backend)
    np.testing.assert_allclose(filtered*signs, flipped, atol=1e-13)
    assert np.mean(1-filtered[:, 2]**2) < np.mean(1-noisy[:, 2]**2)


def test_collinear_pca_rejected(backend):
    points = np.column_stack((np.arange(12), np.zeros((12, 2))))
    with pytest.raises(ValueError, match="rank deficient"):
        estimate_normals(points, backend=backend)


def test_filter_sign_invariance_at_orthogonal_crossing(crossing, backend):
    points, normals = crossing
    signs = np.random.default_rng(5).choice([-1, 1], size=(len(points), 1))
    filtered = bilateral_normals(points, normals, backend=backend)
    flipped = bilateral_normals(points, normals*signs, backend=backend)
    np.testing.assert_allclose(np.einsum("ni,nj->nij", filtered, filtered),
                               np.einsum("ni,nj->nij", flipped, flipped), atol=1e-14)


@pytest.mark.parametrize("options", [dict(n_neighbors=1), dict(alpha=-1), dict(alpha=np.nan),
    dict(normal_filter_iterations=-1), dict(normal_filter_sigma_angle=0),
    dict(workers=0), dict(isolated_policy="identity"), dict(mollify_factor=None)])
def test_bad_config_rejected(options):
    with pytest.raises(ValueError):
        LaplacianConfig(**options)
