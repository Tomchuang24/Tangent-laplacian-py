import numpy as np
import pytest
from scipy.spatial import Delaunay
from importlib.util import find_spec


@pytest.fixture(params=["scipy", "native"])
def backend(request):
    if request.param == "native" and find_spec("tangent_laplacian._native") is None:
        pytest.skip("native C++ extension is not built")
    return request.param


@pytest.fixture
def plane():
    x, y = np.meshgrid(np.linspace(-1, 1, 8), np.linspace(-1, 1, 8))
    points = np.column_stack((x.ravel(), y.ravel(), np.zeros(x.size)))
    normals = np.tile([0., 0., 1.], (len(points), 1))
    faces = Delaunay(points[:, :2]).simplices
    return points, normals, faces


@pytest.fixture
def crossing(plane):
    points, normals, _ = plane
    other = points[:, [0, 2, 1]]
    return np.vstack((points, other)), np.vstack((normals, normals[:, [0, 2, 1]]))


@pytest.fixture
def sphere():
    n = 320
    i = np.arange(n)
    z = 1 - 2 * (i + .5) / n
    r = np.sqrt(1 - z*z)
    angle = i * np.pi * (3 - np.sqrt(5))
    points = np.column_stack((r*np.cos(angle), r*np.sin(angle), z))
    return points, points.copy()
