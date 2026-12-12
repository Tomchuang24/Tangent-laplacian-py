"""Mass-orthonormal spectra and tangent gradients for DiffusionNet."""
import numpy as np
from scipy import sparse
from scipy.linalg import eigh
from scipy.sparse.csgraph import connected_components
from scipy.sparse.linalg import eigsh


def gradient_operators(result):
    """Least-squares spatial gradients over the SAME lifted kNN neighborhoods.

    The two matrices map constants to zero. They approximate local derivatives;
    they are not asserted to be a factorization of the tufted stiffness matrix.
    """
    if result._native_handle is not None:
        grad_x, grad_y = result._native_handle.gradients()
        result.timings_ms = dict(result._native_handle.timings_ms)
        return grad_x.tocsr(), grad_y.tocsr()
    rows, cols, data_x, data_y = [], [], [], []
    for i, neighbors in enumerate(result.neighbors):
        coords = (result.points[neighbors] - result.points[i]) @ result.frames[i, :2].T
        scale = np.max(np.abs(coords))
        if scale <= 0:
            continue
        coefficients = np.linalg.pinv(coords / scale, rcond=1e-10) / scale
        row_x = np.r_[-coefficients[0].sum(), coefficients[0]]
        row_y = np.r_[-coefficients[1].sum(), coefficients[1]]
        rows.extend([i] * (len(neighbors) + 1))
        cols.extend(np.r_[i, neighbors])
        data_x.extend(row_x)
        data_y.extend(row_y)
    n = len(result.points)
    grad_x = sparse.coo_matrix((data_x, (rows, cols)), shape=(n, n)).tocsr()
    grad_y = sparse.coo_matrix((data_y, (rows, cols)), shape=(n, n)).tocsr()
    grad_x.eliminate_zeros()
    grad_y.eliminate_zeros()
    return grad_x, grad_y


def eigendecomposition(L, mass, k_eig=128, *, backend="native"):
    """Solve L phi = M phi lambda with phi.T M phi = I.

    Return min(k_eig,N) modes. Full dense solves are limited to N<=512.
    A negative shift regularizes sparse inversion without changing L or its
    nullspace. No diagonal perturbation is added to the returned operator.
    """
    if isinstance(k_eig, bool) or not isinstance(k_eig, (int, np.integer)) or k_eig < 0:
        raise ValueError("k_eig must be a nonnegative integer")
    mass = np.asarray(mass, dtype=np.float64)
    n = L.shape[0]
    if mass.shape != (n,) or not np.isfinite(mass).all() or np.any(mass <= 0):
        raise ValueError("mass must have shape (N,) and be finite and positive")
    if backend == "native":
        from .backends import native_module
        return native_module().spectrum(L.tocsc(), mass, k_eig)
    if backend != "scipy":
        raise ValueError("backend must be 'native' or 'scipy'")
    k = min(k_eig, n)
    if k == 0:
        return np.empty(0), np.empty((n, 0))
    components = connected_components(L, directed=False, return_labels=False)
    if k < components:
        raise ValueError(f"k_eig={k} is smaller than the {components} connected components; "
                         "include all zero modes for component-preserving diffusion")
    if k >= n and n > 512:
        raise ValueError("full eigenbasis is limited to N<=512; choose k_eig < N")
    inv_sqrt = 1 / np.sqrt(mass)
    diagonal = sparse.diags(inv_sqrt)
    normalized = (diagonal @ L @ diagonal).tocsr()
    operator_scale = float(np.max(np.abs(normalized.diagonal())))
    if n <= 256 or k >= n:
        values, vectors = eigh(normalized.toarray(), subset_by_index=(0, k - 1))
    elif operator_scale == 0:
        values, vectors = np.zeros(k), np.eye(n, k)
    else:
        values, vectors = eigsh(normalized, k=k, sigma=-1e-8*operator_scale, which="LM",
                                tol=1e-9, v0=np.random.default_rng(0).normal(size=n))
    order = np.argsort(values)
    values, vectors = values[order], vectors[:, order]
    if values.min() < -1e-8 * max(operator_scale, np.finfo(float).tiny):
        raise RuntimeError("tufted Laplacian has a significantly negative eigenvalue")
    values = np.maximum(values, 0)
    vectors = inv_sqrt[:, None] * vectors
    # Reproducible sign for simple eigenvalues; degenerate eigenspaces may rotate.
    signs = vectors[np.argmax(np.abs(vectors), axis=0), np.arange(k)]
    vectors *= np.where(signs < 0, -1, 1)[None, :]
    return values, vectors
