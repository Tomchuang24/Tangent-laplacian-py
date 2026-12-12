from dataclasses import replace

import numpy as np

from tangent_laplacian import LaplacianConfig
from tangent_laplacian.diffusionnet import _cache_key, _compute_numpy, _read_cache, _write_cache


def test_cache_identity_includes_normals_settings_and_spectrum(plane):
    points, normals, faces = plane
    config = LaplacianConfig()
    key = _cache_key(points, faces, normals, 8, config)
    assert key != _cache_key(points, faces, normals, 9, config)
    assert key != _cache_key(points, faces, normals, 8, replace(config, alpha=.4))
    assert key != _cache_key(points, faces, -normals, 8, config)
    assert key != _cache_key(points + .2, faces, normals, 8, config)
    # Empty point-cloud faces must be hashable too.
    assert _cache_key(points, np.empty((0, 3), dtype=np.int64), None, 8, config)


def test_cache_roundtrip_without_pickle(plane, tmp_path, backend):
    points, normals, faces = plane
    config = LaplacianConfig(n_neighbors=14, backend=backend)
    key = _cache_key(points, faces, normals, 8, config)
    operators = _compute_numpy(points, faces, normals, 8, config)
    path = tmp_path / "operators.npz"
    _write_cache(path, key, operators)
    loaded = _read_cache(path, key)
    for name in ("frames", "mass", "evals", "evecs"):
        np.testing.assert_array_equal(loaded[name], operators[name])
    for name in ("L", "gradX", "gradY"):
        np.testing.assert_array_equal(loaded[name].toarray(), operators[name].toarray())
    assert not list(tmp_path.glob(".tangent-*"))
