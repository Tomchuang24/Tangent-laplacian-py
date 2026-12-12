"""Tufted spatial Laplacians with tangent-lifted neighbor selection."""
from .config import LaplacianConfig
from .backends import available_backends
from .core import (LaplacianResult, build_laplacian, diffuse, mesh_laplacian,
                   point_cloud_laplacian)
from .geometry import bilateral_normals, estimate_normals, tangent_embedding
from .operators import eigendecomposition, gradient_operators

__version__ = "0.2.0"
__all__ = ["LaplacianConfig", "LaplacianResult", "build_laplacian", "diffuse",
           "mesh_laplacian", "point_cloud_laplacian", "bilateral_normals",
           "estimate_normals", "tangent_embedding", "eigendecomposition",
           "gradient_operators", "available_backends"]
