"""Headless example: independent diffusion on two spatially crossing planes."""
import numpy as np
import argparse
from scipy.sparse.csgraph import connected_components

import tangent_laplacian as tl


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--backend", choices=("native", "scipy"), default="native")
    parser.add_argument("--neighbor-backend", default="auto")
    args = parser.parse_args()
    x, y = np.meshgrid(np.linspace(-1, 1, 12), np.linspace(-1, 1, 12))
    plane = np.column_stack((x.ravel(), y.ravel(), np.zeros(x.size)))
    points = np.vstack((plane, plane[:, [0, 2, 1]]))
    normals = np.vstack((np.tile([0., 0., 1.], (len(plane), 1)),
                         np.tile([0., 1., 0.], (len(plane), 1))))
    result = tl.build_laplacian(points, normals=normals, alpha=10., n_neighbors=20,
                                backend=args.backend, neighbor_backend=args.neighbor_backend)
    heat = np.zeros(len(points))
    heat[0] = 1
    heat = tl.diffuse(result.L, result.M, heat, time=.2, steps=4, backend=args.backend)
    print("components:", connected_components(result.L, directed=False, return_labels=False))
    print("maximum heat on other sheet:", heat[len(plane):].max())
    print("tufted L shape / nonzeros:", result.L.shape, result.L.nnz)
    print("native timings (ms):", result.timings_ms)
    assert heat[len(plane):].max() == 0


if __name__ == "__main__":
    main()
