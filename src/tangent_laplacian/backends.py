"""Explicit backend dispatch: never silently replace native computation."""
from importlib.util import find_spec


def native_module():
    try:
        from . import _native
    except ImportError as exc:
        raise ImportError("The native C++ extension is unavailable. Build/install the package "
                          "with a C++17 compiler, or explicitly select backend='scipy' "
                          "after installing tangent-laplacian[reference].") from exc
    return _native


def available_backends():
    """Describe installed pipeline/search implementations without doing work."""
    native = find_spec("tangent_laplacian._native") is not None
    reference = find_spec("robust_laplacian") is not None
    output = {"pipelines": ["scipy"] if reference else [], "native_available": native,
              "reference_available": reference,
              "native_neighbors": [], "scipy_neighbors": ["scipy"], "openmp": False}
    if native:
        module = native_module()
        output["pipelines"].insert(0, "native")
        output["native_neighbors"] = module.neighbor_backends()
        output["openmp"] = module.openmp_enabled
    return output


def native_options(config):
    options = native_module().Options()
    for name in ("n_neighbors", "normal_neighbors", "normal_filter_neighbors",
                 "normal_filter_iterations", "workers", "mollify_factor",
                 "degeneracy_tolerance", "isolated_policy"):
        setattr(options, name, getattr(config, name))
    options.alpha = -1.0 if config.alpha is None else config.alpha
    options.sigma_spatial = (-1.0 if config.normal_filter_sigma_spatial is None
                             else config.normal_filter_sigma_spatial)
    options.sigma_angle = config.normal_filter_sigma_angle
    options.neighbor_backend = ("nanoflann" if config.neighbor_backend == "auto"
                                else config.neighbor_backend)
    return options
