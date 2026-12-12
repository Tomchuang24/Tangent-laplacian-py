"""DiffusionNet's seven-operator interface, without importing DiffusionNet.

Use these functions in dataset preprocessing instead of
diffusion_net.geometry.get_operators / get_all_operators. Geometry preprocessing
is CPU/float64 and nondifferentiable. Outputs match verts' dtype and device;
feature and network-parameter autograd work normally in the downstream model.
"""
from dataclasses import asdict
import hashlib
from importlib.metadata import version
import json
import os
from pathlib import Path
import tempfile
from zipfile import BadZipFile

import numpy as np
import scipy
from scipy import sparse

from .config import resolve_config
from .core import build_laplacian
from .geometry import as_faces, as_points, unit_normals
from .operators import eigendecomposition, gradient_operators

_DENSE = ("frames", "mass", "evals", "evecs")
_SPARSE = ("L", "gradX", "gradY")
_ORDER = ("frames", "mass", "L", "evals", "evecs", "gradX", "gradY")
_CACHE_SCHEMA = "tangent-laplacian-0.2.0-operators-v2"


def _torch():
    try:
        import torch
    except ImportError as exc:
        raise ImportError("DiffusionNet operators require PyTorch; install "
                          "tangent-laplacian[torch] or your server's CUDA PyTorch build") from exc
    return torch


def _numpy(value):
    if hasattr(value, "detach"):
        return value.detach().cpu().numpy()
    return np.asarray(value)


def _inputs(verts, faces, normals):
    torch = _torch()
    if not torch.is_tensor(verts) or verts.dtype not in (torch.float32, torch.float64):
        raise TypeError("verts must be a float32 or float64 torch tensor")
    points = as_points(_numpy(verts))
    faces = as_faces(None if faces is None else _numpy(faces), len(points))
    normals = None if normals is None else unit_normals(_numpy(normals), len(points))
    return points, faces, normals


def _compute_numpy(points, faces, normals, k_eig, config):
    result = build_laplacian(points, faces, normals=normals, config=config)
    values, vectors = eigendecomposition(result.L, result.mass, k_eig, backend=config.backend)
    grad_x, grad_y = gradient_operators(result)
    return dict(frames=result.frames, mass=result.mass, L=result.L,
                evals=values, evecs=vectors, gradX=grad_x, gradY=grad_y)


def _to_torch(operators, verts):
    torch = _torch()
    output = {}
    for name in _DENSE:
        output[name] = torch.from_numpy(np.ascontiguousarray(operators[name])).to(
            dtype=verts.dtype, device=verts.device)
    for name in _SPARSE:
        coo = operators[name].tocoo()
        indices = torch.from_numpy(np.vstack((coo.row, coo.col)).astype(np.int64)).to(
            device=verts.device)
        values = torch.from_numpy(coo.data.copy()).to(dtype=verts.dtype, device=verts.device)
        output[name] = torch.sparse_coo_tensor(indices, values, size=coo.shape,
                                              device=verts.device, dtype=verts.dtype).coalesce()
    return tuple(output[name] for name in _ORDER)


def compute_operators(verts, faces=None, k_eig=128, normals=None, *, config=None, **options):
    """Return frames, mass, L, evals, evecs, gradX, gradY as torch tensors.

    faces can be None or an empty (0,3) integer tensor for point clouds. Mesh
    faces supply normals; local diffusion connectivity is rebuilt from lifted
    neighborhoods. k_eig=0 skips the spectrum; otherwise min(k_eig,N) modes.
    """
    cfg = resolve_config(config, **options)
    points, faces, normals = _inputs(verts, faces, normals)
    return _to_torch(_compute_numpy(points, faces, normals, k_eig, cfg), verts)


def _cache_key(points, faces, normals, k_eig, config):
    backend_version = "native-0.2.0" if config.backend == "native" else version("robust-laplacian")
    metadata = dict(schema=_CACHE_SCHEMA, config=asdict(config), k_eig=int(k_eig),
                    backend_version=backend_version, numpy=np.__version__, scipy=scipy.__version__)
    digest = hashlib.sha256(json.dumps(metadata, sort_keys=True,
                                      default=lambda x: x.item()).encode())
    for array in (points, faces, normals):
        if array is None:
            digest.update(b"none")
        else:
            array = np.ascontiguousarray(array)
            digest.update(str((array.shape, array.dtype.str)).encode())
            digest.update(array.tobytes(order="C"))
    return digest.hexdigest()


def _pack(operators):
    packed = {name: operators[name] for name in _DENSE}
    for name in _SPARSE:
        matrix = operators[name].tocsr()
        packed.update({name + "_data": matrix.data, name + "_indices": matrix.indices,
                       name + "_indptr": matrix.indptr, name + "_shape": np.array(matrix.shape)})
    return packed


def _read_cache(path, key):
    with np.load(path, allow_pickle=False) as stored:
        if stored["cache_key"].item() != key:
            raise ValueError("cache identity mismatch")
        operators = {name: stored[name] for name in _DENSE}
        for name in _SPARSE:
            operators[name] = sparse.csr_matrix(
                (stored[name + "_data"], stored[name + "_indices"], stored[name + "_indptr"]),
                shape=tuple(stored[name + "_shape"]))
    n = len(operators["mass"])
    if (operators["frames"].shape != (n, 3, 3)
            or operators["evecs"].shape != (n, len(operators["evals"]))
            or any(operators[name].shape != (n, n) for name in _SPARSE)
            or np.any(operators["mass"] <= 0)
            or any(not np.isfinite(operators[name]).all() for name in _DENSE)
            or any(not np.isfinite(operators[name].data).all() for name in _SPARSE)):
        raise ValueError("invalid cached operators")
    return operators


def _write_cache(path, key, operators):
    temporary = None
    try:
        with tempfile.NamedTemporaryFile(dir=path.parent, prefix=".tangent-", suffix=".npz",
                                         delete=False) as stream:
            temporary = stream.name
            np.savez_compressed(stream, cache_key=np.array(key), **_pack(operators))
        os.replace(temporary, path)
        temporary = None
    finally:
        if temporary is not None:
            Path(temporary).unlink(missing_ok=True)


def get_operators(verts, faces=None, k_eig=128, op_cache_dir=None, normals=None,
                  overwrite_cache=False, *, config=None, **options):
    """DiffusionNet-compatible interface with a separate, settings-aware cache.

    Cache identity includes points, faces, supplied normals, ALL construction
    settings, k_eig, schema and backend/numerical-library versions. Files contain
    float64 arrays and CSR matrices, use no pickle, and are atomically replaced.
    """
    cfg = resolve_config(config, **options)
    points, faces, normals = _inputs(verts, faces, normals)
    if isinstance(k_eig, bool) or not isinstance(k_eig, (int, np.integer)) or k_eig < 0:
        raise ValueError("k_eig must be a nonnegative integer")
    if op_cache_dir is None:
        return _to_torch(_compute_numpy(points, faces, normals, k_eig, cfg), verts)
    directory = Path(op_cache_dir)
    directory.mkdir(parents=True, exist_ok=True)
    key = _cache_key(points, faces, normals, k_eig, cfg)
    path = directory / ("tangent_" + key + ".npz")
    if not overwrite_cache:
        try:
            return _to_torch(_read_cache(path, key), verts)
        except (OSError, ValueError, KeyError, EOFError, BadZipFile):
            pass
    operators = _compute_numpy(points, faces, normals, k_eig, cfg)
    _write_cache(path, key, operators)
    return _to_torch(operators, verts)


def get_all_operators(verts_list, faces_list, k_eig, op_cache_dir=None, normals=None,
                      *, config=None, **options):
    """Return seven lists, like diffusion_net.geometry.get_all_operators()."""
    if len(verts_list) != len(faces_list) or (normals is not None and len(normals) != len(verts_list)):
        raise ValueError("vertices, faces, and optional normals lists must have matching lengths")
    outputs = [[] for _ in _ORDER]
    for i, (verts, faces) in enumerate(zip(verts_list, faces_list)):
        values = get_operators(verts, faces, k_eig, op_cache_dir,
                               None if normals is None else normals[i], config=config, **options)
        for destination, value in zip(outputs, values):
            destination.append(value)
    return tuple(outputs)
