import json
import subprocess
import sys

import numpy as np
from scipy import sparse


def test_headless_preprocessing_cli(plane, tmp_path, backend):
    points, normals, faces = plane
    input_path, output_path = tmp_path / "input.npz", tmp_path / "operators.npz"
    np.savez(input_path, points=points, normals=normals, faces=faces)
    run = subprocess.run([sys.executable, "-m", "tangent_laplacian.cli", str(input_path),
                          str(output_path), "--neighbors", "14", "--k-eig", "8", "--backend", backend],
                         capture_output=True, text=True, check=True)
    report = json.loads(run.stdout)
    assert report["points"] == len(points) and report["eigenvectors"] == 8
    with np.load(output_path, allow_pickle=False) as stored:
        L = sparse.csr_matrix((stored["L_data"], stored["L_indices"], stored["L_indptr"]),
                              shape=tuple(stored["L_shape"]))
        residual = L @ stored["evecs"] - stored["mass"][:, None]*stored["evecs"]*stored["evals"]
        assert np.linalg.norm(residual) < 1e-9
        np.testing.assert_allclose(L @ np.ones(len(points)), 0, atol=1e-12)
