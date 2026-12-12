import pytest

from tangent_laplacian import LaplacianConfig, available_backends, build_laplacian


def test_default_native_never_silently_falls_back(plane):
    assert LaplacianConfig().backend == "native"
    if not available_backends()["native_available"]:
        with pytest.raises(ImportError, match=r"native C\+\+ extension is unavailable"):
            build_laplacian(plane[0])


def test_scipy_rejects_native_search_setting():
    with pytest.raises(ValueError, match="scipy pipeline"):
        LaplacianConfig(backend="scipy", neighbor_backend="nanoflann")
