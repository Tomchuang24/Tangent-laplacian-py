import numpy as np
import pytest
from scipy.spatial.distance import cdist

from tangent_laplacian import LaplacianConfig, available_backends, build_laplacian

native = pytest.importorskip("tangent_laplacian._native")
pytestmark = pytest.mark.native


@pytest.mark.parametrize("search", ["nanoflann", "bruteforce"])
def test_native_query_matches_bruteforce(search):
    coordinates = np.random.default_rng(4).normal(size=(83, 8))
    neighbors, distances = native.knn(coordinates, 17, 2, search)
    expected = cdist(coordinates, coordinates)
    np.fill_diagonal(expected, np.inf)
    order = np.argsort(expected, axis=1)[:, :17]
    np.testing.assert_array_equal(neighbors, order)
    np.testing.assert_allclose(distances, np.take_along_axis(expected, order, axis=1))


def test_native_duplicate_self_exclusion():
    coordinates = np.zeros((12, 8))
    for search in native.neighbor_backends():
        neighbors, distances = native.knn(coordinates, 11, 2, search)
        assert not np.any(neighbors == np.arange(12)[:, None])
        np.testing.assert_array_equal(distances, 0)


def test_native_pipeline_avoids_python_computation(plane, monkeypatch):
    import tangent_laplacian.core as core

    def forbidden(*args, **kwargs):
        pytest.fail("native pipeline invoked Python numerical implementation")
    for name in ("local_triangulations", "estimate_normals", "bilateral_normals",
                 "knn", "_tufted_matrices"):
        monkeypatch.setattr(core, name, forbidden)
    points, _, _ = plane
    result = build_laplacian(points, n_neighbors=14, workers=2)
    assert result._native_handle is not None
    assert result.timings_ms["total"] > 0
    assert available_backends()["native_available"]


def test_native_parallel_and_search_backend_agreement():
    # Avoid ties so the NN set has a unique exact answer.
    points = np.random.default_rng(3).uniform(-1, 1, size=(79, 3))
    points[:, 2] = 0
    options = dict(n_neighbors=16, normal_filter_iterations=0)
    kd = build_laplacian(points, workers=1, neighbor_backend="nanoflann", **options)
    parallel = build_laplacian(points, workers=2, neighbor_backend="nanoflann", **options)
    brute = build_laplacian(points, workers=2, neighbor_backend="bruteforce", **options)
    for result in (parallel, brute):
        np.testing.assert_array_equal(result.neighbors, kd.neighbors)
        np.testing.assert_allclose(result.L.toarray(), kd.L.toarray(), atol=1e-10)


def test_default_is_native_and_unknown_backend_rejected(plane):
    assert LaplacianConfig().backend == "native"
    with pytest.raises(ValueError, match="unknown native neighbor backend"):
        build_laplacian(plane[0], neighbor_backend="missing")
