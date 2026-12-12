"""All numerical settings, shared by construction and operator-cache keys."""
from __future__ import annotations

from dataclasses import dataclass, replace
from numbers import Integral

import numpy as np


@dataclass(frozen=True)
class LaplacianConfig:
    backend: str = "native"
    neighbor_backend: str = "auto"
    n_neighbors: int = 30
    normal_neighbors: int = 30
    alpha: float | None = None
    normal_filter_iterations: int = 2
    normal_filter_neighbors: int = 30
    normal_filter_sigma_spatial: float | None = None
    normal_filter_sigma_angle: float = 25.0  # degrees, unoriented angle
    mollify_factor: float = 1e-5
    degeneracy_tolerance: float = 1e-12
    isolated_policy: str = "error"  # alternatively "zero": zero stiffness, positive mass
    workers: int = 1

    def __post_init__(self):
        if self.backend not in ("native", "scipy"):
            raise ValueError("backend must be 'native' or 'scipy'")
        if not isinstance(self.neighbor_backend, str) or not self.neighbor_backend:
            raise ValueError("neighbor_backend must be a nonempty string")
        if self.backend == "scipy" and self.neighbor_backend not in ("auto", "scipy"):
            raise ValueError("the scipy pipeline uses neighbor_backend='scipy' or 'auto'")
        for name in ("n_neighbors", "normal_neighbors", "normal_filter_neighbors"):
            value = getattr(self, name)
            if isinstance(value, bool) or not isinstance(value, Integral) or value < 2:
                raise ValueError(f"{name} must be an integer >= 2")
        if (isinstance(self.normal_filter_iterations, bool)
                or not isinstance(self.normal_filter_iterations, Integral)
                or self.normal_filter_iterations < 0):
            raise ValueError("normal_filter_iterations must be a nonnegative integer")
        if (isinstance(self.workers, bool) or not isinstance(self.workers, Integral)
                or (self.workers != -1 and self.workers < 1)):
            raise ValueError("workers must be -1 or a positive integer")
        for name in ("alpha", "mollify_factor"):
            value = getattr(self, name)
            if value is not None and (not np.isfinite(value) or value < 0):
                raise ValueError(f"{name} must be finite and nonnegative")
        if self.mollify_factor is None:
            raise ValueError("mollify_factor cannot be None")
        value = self.normal_filter_sigma_spatial
        if value is not None and (not np.isfinite(value) or value <= 0):
            raise ValueError("normal_filter_sigma_spatial must be finite and positive")
        if not np.isfinite(self.normal_filter_sigma_angle) or not (
                0 < self.normal_filter_sigma_angle <= 90):
            raise ValueError("normal_filter_sigma_angle must be in (0, 90] degrees")
        if not np.isfinite(self.degeneracy_tolerance) or not (
                0 < self.degeneracy_tolerance < 1):
            raise ValueError("degeneracy_tolerance must be in (0, 1)")
        if self.isolated_policy not in ("error", "zero"):
            raise ValueError("isolated_policy must be 'error' or 'zero'")


def resolve_config(config=None, **options):
    if config is None:
        return LaplacianConfig(**options)
    if not isinstance(config, LaplacianConfig):
        raise TypeError("config must be a LaplacianConfig")
    return replace(config, **options) if options else config
