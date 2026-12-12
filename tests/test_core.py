import numpy as np
import pytest
import robust_laplacian
from scipy.sparse.csgraph import connected_components

from tangent_laplacian import (build_laplacian, diffuse, eigendecomposition,
                               gradient_operators, mesh_laplacian, point_cloud_laplacian)
from tangent_laplacian.core import _tufted_matrices


def test_tufted_properties_and_backend_equivalence(plane, backend):
    points, normals, _ = plane
    result = build_laplacian(points, normals=normals, n_neighbors=14, backend=backend)
    L, M = result.L, result.M
    assert L.shape == M.shape == (len(points), len(points))
    assert np.all(M.diagonal() > 0)
    np.testing.assert_allclose(L.toarray(), L.toarray().T, atol=1e-12)
    np.testing.assert_allclose(L @ np.ones(len(points)), 0, atol=1e-12)
    off = L.tocoo()
    assert np.max(off.data[off.row != off.col]) <= 1e-12
    assert np.linalg.eigvalsh(L.toarray()).min() >= -1e-12
    expected_L, expected_M = robust_laplacian.mesh_laplacian(points, result.triangles)
    np.testing.assert_allclose(L.toarray(), expected_L.toarray()/3, atol=1e-12)
    np.testing.assert_allclose(M.diagonal(), expected_M.diagonal()/3, atol=1e-12)
    for center, b, c in result.triangles:
        assert b in result.neighbors[center] and c in result.neighbors[center]


def test_diffusion_preserves_constant_mass_and_nonnegativity(plane, backend):
    points, normals, _ = plane
    L, M = point_cloud_laplacian(points, normals=normals, n_neighbors=14, backend=backend)
    ones = np.ones(len(points))
    np.testing.assert_allclose(diffuse(L, M, ones, time=.8, steps=3, backend=backend), ones, atol=1e-12)
    values = np.zeros((len(points), 2))
    values[4, 0] = 1
    values[20, 1] = 3
    output = diffuse(L, M, values, time=.2, steps=2, backend=backend)
    assert output.min() >= -1e-14
    np.testing.assert_allclose(M.diagonal() @ output, M.diagonal() @ values, atol=1e-12)


def test_crossing_sheets_stay_separate(crossing, backend):
    points, normals = crossing
    result = build_laplacian(points, normals=normals, alpha=10., n_neighbors=14, backend=backend)
    half = len(points)//2
    assert np.all(result.neighbors[:half] < half)
    assert np.all(result.neighbors[half:] >= half)
    assert connected_components(result.L, directed=False, return_labels=False) == 2
    values = np.zeros(len(points))
    values[0] = 1
    output = diffuse(result.L, result.M, values, time=1, backend=backend)
    np.testing.assert_array_equal(output[half:], 0)
    grad_x, grad_y = gradient_operators(result)
    assert grad_x[:half, half:].nnz == grad_y[:half, half:].nnz == 0
    with pytest.raises(ValueError, match="connected components"):
        eigendecomposition(result.L, result.mass, 1, backend=backend)
    eigenvalues, eigenvectors = eigendecomposition(result.L, result.mass, 8, backend=backend)
    assert np.max(eigenvalues[:2]) < 1e-8
    # All component constants must remain in the truncated spectral space.
    indicator = np.r_[np.ones(half), np.zeros(half)]
    reconstructed = eigenvectors @ (eigenvectors.T @ (result.mass*indicator))
    np.testing.assert_allclose(reconstructed, indicator, atol=1e-10)


def test_auto_alpha_scales_with_geometry(backend):
    # Avoid kNN and cocircular triangulation ties so this checks the full
    # scale-invariance contract rather than arbitrary tie-breaking behavior.
    points = np.random.default_rng(17).uniform(-1, 1, size=(64, 3))
    points[:, 2] = 0
    normals = np.tile([0., 0., 1.], (len(points), 1))
    original = build_laplacian(points, normals=normals, n_neighbors=14, backend=backend)
    scaled = build_laplacian(7*points, normals=normals, n_neighbors=14, backend=backend)
    assert scaled.alpha == pytest.approx(49*original.alpha)
    np.testing.assert_array_equal(original.neighbors, scaled.neighbors)
    np.testing.assert_allclose(original.L.toarray(), scaled.L.toarray(), atol=1e-10)
    np.testing.assert_allclose(original.mass*49, scaled.mass, atol=1e-12)


def test_mesh_normals_ignore_face_winding(plane, backend):
    points, _, faces = plane
    result = build_laplacian(points, faces, n_neighbors=14, backend=backend)
    flipped = build_laplacian(points, faces[:, ::-1], n_neighbors=14, backend=backend)
    np.testing.assert_allclose(result.normals, flipped.normals)
    np.testing.assert_allclose(result.L.toarray(), flipped.L.toarray(), atol=1e-12)
    L, M = mesh_laplacian(points, faces, n_neighbors=14, backend=backend)
    assert L.shape == M.shape == (len(points), len(points))


def test_gradients_reproduce_affine_fields(plane, backend):
    points, normals, _ = plane
    result = build_laplacian(points, normals=normals, n_neighbors=14, backend=backend)
    grad_x, grad_y = gradient_operators(result)
    field = points @ np.array([2., -3., 0.]) + 4
    np.testing.assert_allclose(grad_x @ field, result.frames[:, 0] @ [2., -3., 0.], atol=1e-12)
    np.testing.assert_allclose(grad_y @ field, result.frames[:, 1] @ [2., -3., 0.], atol=1e-12)
    np.testing.assert_allclose(grad_x @ np.ones(len(points)), 0, atol=1e-12)
    np.testing.assert_allclose(grad_y @ np.ones(len(points)), 0, atol=1e-12)


def test_sparse_generalized_eigenproblem(sphere, backend):
    points, normals = sphere  # >256 samples exercises sparse eigsh
    result = build_laplacian(points, normals=normals, n_neighbors=20, backend=backend)
    values, vectors = eigendecomposition(result.L, result.mass, 16, backend=backend)
    np.testing.assert_allclose(vectors.T @ (result.mass[:, None]*vectors), np.eye(16), atol=1e-10)
    residual = result.L @ vectors - result.mass[:, None]*vectors*values
    assert np.linalg.norm(residual) / np.linalg.norm(result.L @ vectors) < 1e-7
    assert values[0] < 1e-8
    assert np.all(np.diff(values) >= 0)


def test_isolated_vertices_do_not_get_identity_stiffness():
    points = np.array([[0., 0, 0], [1, 0, 0], [0, 1, 0], [10, 10, 0]])
    triangles = np.array([[0, 1, 2]])
    with pytest.raises(ValueError, match="appear in no retained triangle"):
        _tufted_matrices(points, triangles, 1e-5, 1., "error")
    with pytest.warns(RuntimeWarning, match="isolated"):
        L, M, missing = _tufted_matrices(points, triangles, 1e-5, 1., "zero")
    np.testing.assert_array_equal(missing, [3])
    assert L[3].nnz == 0 and M[3, 3] > 0
    np.testing.assert_allclose(diffuse(L, M, np.ones(4), .1, backend="scipy"), 1)


def test_smallest_surface_cloud(backend):
    points = np.array([[0., 0, 0], [1, 0, 0], [0, 1, 0]])
    result = build_laplacian(points, backend=backend)
    assert result.neighbors.shape == (3, 2)
    assert np.all(result.mass > 0)
    values, vectors = eigendecomposition(result.L, result.mass, 128, backend=backend)
    assert values.shape == (3,) and vectors.shape == (3, 3)


@pytest.mark.parametrize("kind", ["nan", "zero_normal", "bad_faces", "float_faces"])
def test_invalid_input(plane, kind, backend):
    points, normals, faces = (x.copy() for x in plane)
    if kind == "nan":
        points[0, 0] = np.nan
    elif kind == "zero_normal":
        normals[0] = 0
    elif kind == "bad_faces":
        faces[0, 0] = -1
    else:
        faces = faces.astype(float)
    with pytest.raises(ValueError):
        build_laplacian(points, faces, normals=normals, backend=backend)
