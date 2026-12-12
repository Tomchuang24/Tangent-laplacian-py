import importlib.util
from pathlib import Path
import sys

import numpy as np
import pytest


@pytest.fixture
def example():
    path = Path(__file__).resolve().parents[1] / "examples" / "polyscope_diffusion.py"
    spec = importlib.util.spec_from_file_location("polyscope_example", path)
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


def test_numpy_and_text_loading(example, tmp_path):
    data = example.crossing_planes(6)
    npz = tmp_path / "cloud.npz"
    np.savez(npz, points=data.points, normals=data.normals, labels=data.labels)
    loaded = example.load_input(npz)
    np.testing.assert_array_equal(loaded.points, data.points)
    np.testing.assert_array_equal(loaded.normals, data.normals)
    np.testing.assert_array_equal(loaded.labels, data.labels)
    xyz = tmp_path / "cloud.xyz"
    np.savetxt(xyz, np.column_stack((data.points, data.normals)))
    loaded = example.load_input(xyz)
    np.testing.assert_allclose(loaded.points, data.points)
    np.testing.assert_allclose(loaded.normals, data.normals)


@pytest.mark.parametrize("ascii_format", [False, True])
def test_ply_loading_with_normals_and_faces(example, tmp_path, ascii_format):
    plyfile = pytest.importorskip("plyfile")
    vertices = np.array([(0., 0., 0., 0., 0., 1.), (1., 0., 0., 0., 0., 1.),
                         (0., 1., 0., 0., 0., 1.)],
                        dtype=[(name, "f4") for name in ("x", "y", "z", "nx", "ny", "nz")])
    faces = np.array([([0, 1, 2],)], dtype=[("vertex_indices", "i4", (3,))])
    path = tmp_path / "triangle.ply"
    plyfile.PlyData([plyfile.PlyElement.describe(vertices, "vertex"),
                     plyfile.PlyElement.describe(faces, "face")], text=ascii_format).write(path)
    loaded = example.load_input(path)
    np.testing.assert_array_equal(loaded.points, [[0, 0, 0], [1, 0, 0], [0, 1, 0]])
    np.testing.assert_array_equal(loaded.normals, [[0, 0, 1]]*3)
    np.testing.assert_array_equal(loaded.faces, [[0, 1, 2]])


def test_noise_reproducibility_and_normalization(example):
    data = example.crossing_planes(6)
    translated = 3*data.points + [10, -20, 30]
    clean, noisy, scale = example.prepare_points(translated, .01, 4)
    np.testing.assert_allclose(clean, data.points, atol=1e-14)
    assert scale == 3
    _, repeated, _ = example.prepare_points(translated, .01, 4)
    np.testing.assert_array_equal(noisy, repeated)
    assert np.any(clean != noisy)


def test_headless_demo_and_result_file(example, tmp_path, backend, capsys):
    path = tmp_path / "result.npz"
    example.main(["--grid", "12", "--neighbors", "16", "--k-eig", "8", "--noise", ".01",
                  "--no-gui", "--backend", backend, "--save-results", str(path)])
    with np.load(path, allow_pickle=False) as stored:
        assert stored["heat_gradient"].shape == stored["points"].shape
        assert stored["evecs"].shape == (288, 8)
        assert float(stored["mass"] @ stored["heat"]) == pytest.approx(1, abs=1e-10)
        other = stored["labels"] != stored["labels"][stored["source"].item()]
        assert np.max(np.abs(stored["heat"][other])) < 1e-12
    assert '"components": 2' in capsys.readouterr().out
