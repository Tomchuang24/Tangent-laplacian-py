"""Run with an installed upstream DiffusionNet and PyTorch (CPU or CUDA)."""
import argparse

import numpy as np
import scipy  # noqa: F401 -- import SciPy before torch for older environments
import torch
from diffusion_net.layers import DiffusionNet

from tangent_laplacian.diffusionnet import get_operators


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--cache", default="operator_cache")
    args = parser.parse_args()
    i = np.arange(512)
    z = 1 - 2*(i+.5)/len(i)
    r = np.sqrt(1-z*z)
    angle = i*np.pi*(3-np.sqrt(5))
    points = np.column_stack((r*np.cos(angle), r*np.sin(angle), z))
    verts = torch.tensor(points, dtype=torch.float32, device=args.device)
    faces = torch.empty((0, 3), dtype=torch.long, device=args.device)
    _, mass, L, evals, evecs, gradX, gradY = get_operators(
        verts, faces, k_eig=64, normals=verts, op_cache_dir=args.cache)
    model = DiffusionNet(C_in=3, C_out=4, C_width=32, N_block=2,
                         with_gradient_rotations=False).to(args.device)
    features = verts.clone().requires_grad_()
    prediction = model(features, mass, L=L, evals=evals, evecs=evecs,
                        gradX=gradX, gradY=gradY, faces=faces)
    prediction.square().mean().backward()
    print("prediction:", tuple(prediction.shape), "device:", prediction.device)
    print("finite feature gradients:", bool(torch.isfinite(features.grad).all()))


if __name__ == "__main__":
    main()
