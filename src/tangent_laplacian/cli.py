"""Headless NPZ preprocessing, without PyTorch or a viewer dependency."""
import argparse
from dataclasses import asdict
import json

import numpy as np

from .config import LaplacianConfig
from .core import build_laplacian
from .operators import eigendecomposition, gradient_operators


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("input", help="NPZ with points (or vertices), optional normals and faces")
    parser.add_argument("output", help="Output NPZ with geometry, CSR operators and eigenbasis")
    parser.add_argument("--neighbors", type=int, default=30)
    parser.add_argument("--backend", choices=("native", "scipy"), default="native")
    parser.add_argument("--neighbor-backend", default="auto")
    parser.add_argument("--normal-neighbors", type=int, default=30)
    parser.add_argument("--alpha", type=float, default=None, help="Default: estimated spacing squared")
    parser.add_argument("--filter-iterations", type=int, default=2)
    parser.add_argument("--filter-angle", type=float, default=25, help="Angular bandwidth in degrees")
    parser.add_argument("--k-eig", type=int, default=128)
    parser.add_argument("--workers", type=int, default=1)
    args = parser.parse_args(argv)
    config = LaplacianConfig(backend=args.backend, neighbor_backend=args.neighbor_backend,
                             n_neighbors=args.neighbors, normal_neighbors=args.normal_neighbors,
                             alpha=args.alpha, normal_filter_iterations=args.filter_iterations,
                             normal_filter_sigma_angle=args.filter_angle, workers=args.workers)
    with np.load(args.input, allow_pickle=False) as data:
        points = data["points"] if "points" in data else data["vertices"]
        normals = data["normals"] if "normals" in data else None
        faces = data["faces"] if "faces" in data else None
        result = build_laplacian(points, faces, normals=normals, config=config)
    values, vectors = eigendecomposition(result.L, result.mass, args.k_eig, backend=config.backend)
    grad_x, grad_y = gradient_operators(result)
    output = dict(points=result.points, normals=result.normals, frames=result.frames,
                  neighbors=result.neighbors, triangles=result.triangles, mass=result.mass,
                  evals=values, evecs=vectors, alpha=np.array(result.alpha),
                  config=np.array(json.dumps(asdict(config))))
    for name, matrix in (("L", result.L), ("M", result.M), ("gradX", grad_x), ("gradY", grad_y)):
        matrix = matrix.tocsr()
        output.update({name + "_data": matrix.data, name + "_indices": matrix.indices,
                       name + "_indptr": matrix.indptr, name + "_shape": np.array(matrix.shape)})
    np.savez_compressed(args.output, **output)
    print(json.dumps(dict(points=len(result.points), triangles=len(result.triangles),
                          laplacian_nonzeros=result.L.nnz, alpha=result.alpha,
                          eigenvectors=len(values), skipped_patches=result.skipped_patches)))


if __name__ == "__main__":
    main()
