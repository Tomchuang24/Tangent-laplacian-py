"""Load a cloud/mesh or generate crossing planes, add noise, and inspect operators.

Run from this package directory after installing tangent-laplacian:
    python -m pip install polyscope plyfile
    python examples/polyscope_diffusion.py
    python examples/polyscope_diffusion.py --normal-source estimate --noise 0.01
    python examples/polyscope_diffusion.py "D:/data/cloud.ply" --noise 0.005
    python examples/polyscope_diffusion.py --no-gui --save-results results.npz

Input formats: PLY (binary or ASCII, optional normals/triangular faces), NPZ
(points or vertices, optional normals/faces/labels), NPY, XYZ, TXT, CSV.
Text/NPY arrays contain XYZ or XYZ+normal columns. Coordinates are normalized
to a largest bounding-box side of 2 by default; --noise is per-coordinate
Gaussian standard deviation in those normalized units. Use --no-normalize to
keep file units. The default synthetic example supplies known clean normals;
--normal-source estimate exercises spatial PCA and bilateral normal filtering.
"""
from __future__ import annotations

import argparse
from dataclasses import dataclass
import json
from pathlib import Path
import time

import numpy as np
from scipy.sparse.csgraph import connected_components

import tangent_laplacian as tl


@dataclass
class InputData:
    points: np.ndarray
    normals: np.ndarray | None = None
    faces: np.ndarray | None = None
    labels: np.ndarray | None = None


def crossing_planes(grid=25):
    if grid < 4:
        raise ValueError("grid must be >= 4")
    x, y = np.meshgrid(np.linspace(-1, 1, grid), np.linspace(-1, 1, grid))
    xy = np.column_stack((x.ravel(), y.ravel(), np.zeros(x.size)))
    points = np.vstack((xy, xy[:, [0, 2, 1]]))
    normals = np.vstack((np.tile([0., 0., 1.], (len(xy), 1)),
                         np.tile([0., 1., 0.], (len(xy), 1))))
    labels = np.repeat([0, 1], len(xy))
    return InputData(points, normals, labels=labels)


def load_input(path):
    path = Path(path)
    suffix = path.suffix.lower()
    if suffix == ".npz":
        with np.load(path, allow_pickle=False) as stored:
            key = "points" if "points" in stored else "vertices"
            return InputData(stored[key].copy(),
                             stored["normals"].copy() if "normals" in stored else None,
                             stored["faces"].copy() if "faces" in stored else None,
                             stored["labels"].copy() if "labels" in stored else None)
    if suffix == ".ply":
        try:
            from plyfile import PlyData
        except ImportError as exc:
            raise ImportError("PLY loading requires: python -m pip install plyfile") from exc
        ply = PlyData.read(str(path))
        vertex = ply["vertex"].data
        points = np.column_stack([vertex[name] for name in ("x", "y", "z")])
        normals = None
        if all(name in vertex.dtype.names for name in ("nx", "ny", "nz")):
            normals = np.column_stack([vertex[name] for name in ("nx", "ny", "nz")])
        faces = None
        if "face" in ply and len(ply["face"].data):
            face_data = ply["face"].data
            key = "vertex_indices" if "vertex_indices" in face_data.dtype.names else "vertex_index"
            polygons = face_data[key]
            if any(len(face) != 3 for face in polygons):
                raise ValueError("PLY faces must be triangular; triangulate the mesh before loading")
            faces = np.asarray(list(polygons), dtype=np.int64)
        return InputData(points, normals, faces)
    if suffix == ".npy":
        array = np.load(path, allow_pickle=False)
    elif suffix in (".xyz", ".txt", ".csv"):
        array = np.loadtxt(path, delimiter="," if suffix == ".csv" else None, ndmin=2)
    else:
        raise ValueError("supported inputs: .ply, .npz, .npy, .xyz, .txt, .csv")
    if array.ndim != 2 or array.shape[1] not in (3, 6):
        raise ValueError("NPY/text input must have 3 XYZ columns or 6 XYZ+normal columns")
    return InputData(array[:, :3], array[:, 3:6] if array.shape[1] == 6 else None)


def prepare_points(points, noise_sigma, seed, normalize=True):
    clean = np.asarray(points, dtype=np.float64).copy()
    if clean.ndim != 2 or clean.shape[1] != 3 or len(clean) < 3 or not np.isfinite(clean).all():
        raise ValueError("points must be finite (N,3), N>=3")
    if not np.isfinite(noise_sigma) or noise_sigma < 0:
        raise ValueError("noise must be finite and nonnegative")
    scale = 1.0
    if normalize:
        lo, hi = clean.min(axis=0), clean.max(axis=0)
        scale = float(np.max(hi-lo)/2)
        if scale <= 0:
            raise ValueError("input has no spatial extent")
        clean = (clean - (0.5*lo + 0.5*hi))/scale
    noisy = clean + np.random.default_rng(seed).normal(0, noise_sigma, clean.shape)
    return clean, noisy, scale


def heat_and_gradient(result, grad_x, grad_y, evals, evecs, source, diffusion_time,
                      steps=4, backend="native"):
    # A unit integrated-mass impulse: M @ initial = e_source.
    initial = np.zeros(len(result.points))
    initial[source] = 1.0/result.mass[source]
    heat = tl.diffuse(result.L, result.M, initial, diffusion_time, steps, backend=backend)
    spectral_heat = evecs @ (np.exp(-diffusion_time*evals)*evecs[source])
    gx, gy = grad_x @ heat, grad_y @ heat
    gradient = gx[:, None]*result.frames[:, 0, :] + gy[:, None]*result.frames[:, 1, :]
    return heat, spectral_heat, gradient


def save_results(path, result, clean, faces, labels, evals, evecs, heat, spectral_heat,
                 gradient, source, diffusion_time, grad_x, grad_y):
    output = dict(points=result.points, clean_points=clean, normals=result.normals,
                  frames=result.frames, neighbors=result.neighbors, triangles=result.triangles,
                  mass=result.mass, evals=evals, evecs=evecs, heat=heat,
                  spectral_heat=spectral_heat, heat_gradient=gradient,
                  source=np.array(source), diffusion_time=np.array(diffusion_time))
    if faces is not None:
        output["faces"] = faces
    if labels is not None:
        output["labels"] = labels
    for name, matrix in (("L", result.L), ("M", result.M), ("gradX", grad_x), ("gradY", grad_y)):
        matrix = matrix.tocsr()
        output.update({name+"_data": matrix.data, name+"_indices": matrix.indices,
                       name+"_indptr": matrix.indptr, name+"_shape": np.array(matrix.shape)})
    np.savez_compressed(path, **output)


def show_viewer(result, clean, faces, labels, grad_x, grad_y, evals, evecs,
                source, diffusion_time, steps, backend, heat, spectral_heat, gradient):
    try:
        import polyscope as ps
        import polyscope.imgui as ui
    except ImportError as exc:
        raise ImportError("Visualization requires: python -m pip install polyscope") from exc

    ps.set_program_name("Tangent Laplacian: noisy geometry, heat, spectrum and gradients")
    ps.init()
    ps.set_ground_plane_mode("none")
    width = max(float(np.ptp(result.points, axis=0).max()), 1e-6)
    offset = np.array([1.3*width, 0., 0.])
    heat_cloud = ps.register_point_cloud("1 - Heat diffusion", result.points, radius=.002)
    eigen_cloud = ps.register_point_cloud("2 - Eigenfunction", result.points+offset, radius=.002)
    gradient_cloud = ps.register_point_cloud("3 - Heat gradient", result.points+2*offset, radius=.002)
    ps.register_point_cloud("Clean reference (left)", clean, enabled=False, radius=.002)
    ps.register_surface_mesh("Local triangle soup (before tufting)", result.points,
                             result.triangles, enabled=False)
    if faces is not None and len(faces):
        ps.register_surface_mesh("Input mesh", result.points, faces, enabled=False)
    for cloud in (heat_cloud, eigen_cloud, gradient_cloud):
        cloud.add_vector_quantity("Filtered normals", result.normals, enabled=False)
        if labels is not None:
            cloud.add_scalar_quantity("Sheet labels", labels, datatype="categorical", enabled=False)

    nonzero = np.flatnonzero(evals > 1e-8*max(float(evals[-1]), 1.))
    eigen_index = int(nonzero[0]) if len(nonzero) else 0
    state = dict(source=source, log_time=float(np.log10(diffusion_time)),
                 eigen_index=eigen_index, status="", displayed_time=diffusion_time,
                 displayed_source=source)

    def update_heat(h, hs, grad, current_source):
        heat_cloud.add_scalar_quantity("Implicit heat", h, enabled=True, cmap="viridis")
        heat_cloud.add_scalar_quantity("Spectral heat (truncated basis)", hs, enabled=False)
        heat_cloud.add_scalar_quantity("M^-1 L heat", (result.L @ h)/result.mass, enabled=False)
        gradient_cloud.add_scalar_quantity("Heat gradient magnitude", np.linalg.norm(grad, axis=1),
                                           enabled=True, cmap="viridis")
        gradient_cloud.add_vector_quantity("Heat gradient", grad, enabled=True, length=.015)
        for panel, shift in enumerate((np.zeros(3), offset, 2*offset)):
            ps.register_point_cloud(f"Source {panel+1}", result.points[[current_source]]+shift,
                                     radius=.007, color=(1., .1, .1))

    def update_eigenfunction():
        eigen_cloud.add_scalar_quantity("Eigenfunction", evecs[:, state["eigen_index"]],
                                        datatype="symmetric", enabled=True, cmap="coolwarm")

    update_heat(heat, spectral_heat, gradient, source)
    update_eigenfunction()

    def callback():
        ui.TextUnformatted("Left: heat | middle: eigenfunction | right: gradient")
        _, state["source"] = ui.SliderInt("Source index", state["source"], 0, len(result.points)-1)
        _, state["log_time"] = ui.SliderFloat("log10(diffusion time)", state["log_time"],
                                             float(np.log10(diffusion_time)-3),
                                             float(np.log10(diffusion_time)+3))
        ui.TextUnformatted(f"Displayed source={state['displayed_source']}, t={state['displayed_time']:.5g}")
        if ui.Button("Compute heat and gradient"):
            try:
                t = 10.**state["log_time"]
                h, hs, grad = heat_and_gradient(result, grad_x, grad_y, evals, evecs,
                                                state["source"], t, steps, backend)
                update_heat(h, hs, grad, state["source"])
                state.update(displayed_time=t, displayed_source=state["source"], status="")
            except Exception as exc:
                state["status"] = str(exc)
        changed, state["eigen_index"] = ui.SliderInt("Eigenfunction index", state["eigen_index"],
                                                     0, len(evals)-1)
        if changed:
            update_eigenfunction()
        ui.TextUnformatted(f"Eigenvalue = {evals[state['eigen_index']]:.7g}")
        ui.TextUnformatted("Spectral heat uses a truncated basis and may contain negative values.")
        if state["status"]:
            ui.TextUnformatted(state["status"])

    ps.set_user_callback(callback)
    ps.show()


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("input", nargs="?", type=Path, help="Omit to generate two crossing planes")
    parser.add_argument("--grid", type=int, default=25, help="Samples per side of each synthetic plane")
    parser.add_argument("--noise", type=float, default=.01, help="Gaussian standard deviation per coordinate")
    parser.add_argument("--seed", type=int, default=7)
    parser.add_argument("--no-normalize", action="store_true")
    parser.add_argument("--normal-source", choices=("auto", "estimate", "input"), default="auto")
    parser.add_argument("--neighbors", type=int, default=30)
    parser.add_argument("--normal-neighbors", type=int, default=30)
    parser.add_argument("--filter-iterations", type=int, default=2)
    parser.add_argument("--filter-angle", type=float, default=25.)
    parser.add_argument("--alpha", type=float, default=None, help="Default: 1 for demo, automatic for files")
    parser.add_argument("--k-eig", type=int, default=24)
    parser.add_argument("--time", type=float, default=None, help="Default: 5 times spatial spacing squared")
    parser.add_argument("--steps", type=int, default=4)
    parser.add_argument("--source", type=int, default=None, help="Zero-based vertex index")
    parser.add_argument("--backend", choices=("native", "scipy"), default="native")
    parser.add_argument("--neighbor-backend", default="auto")
    parser.add_argument("--workers", type=int, default=1)
    parser.add_argument("--no-gui", action="store_true", help="Compute and validate without opening Polyscope")
    parser.add_argument("--save-results", type=Path, default=None)
    args = parser.parse_args(argv)
    if args.k_eig < 1:
        parser.error("--k-eig must be positive for this visualization")
    if args.steps < 1 or (args.time is not None and (not np.isfinite(args.time) or args.time <= 0)):
        parser.error("--steps must be positive and --time finite and positive")
    data = load_input(args.input) if args.input is not None else crossing_planes(args.grid)
    clean, points, scale = prepare_points(data.points, args.noise, args.seed, not args.no_normalize)
    normals = None if args.normal_source == "estimate" else data.normals
    # Forced estimation means spatial PCA even when a mesh file has faces.
    # Original faces remain available for display and export.
    faces_for_build = None if args.normal_source == "estimate" else data.faces
    if args.normal_source == "input" and normals is None:
        parser.error("--normal-source input requires normals in the input file")
    if data.labels is not None and np.asarray(data.labels).shape != (len(points),):
        parser.error("labels must have shape (N,)")
    alpha = 1.0 if args.input is None and args.alpha is None else args.alpha
    print(f"Building {args.backend} operators for {len(points)} noisy samples...", flush=True)
    started = time.perf_counter()
    result = tl.build_laplacian(points, faces_for_build, normals=normals, backend=args.backend,
                                neighbor_backend=args.neighbor_backend, workers=args.workers,
                                n_neighbors=args.neighbors, normal_neighbors=args.normal_neighbors,
                                normal_filter_iterations=args.filter_iterations,
                                normal_filter_sigma_angle=args.filter_angle, alpha=alpha)
    grad_x, grad_y = tl.gradient_operators(result)
    components = connected_components(result.L, directed=False, return_labels=False)
    print(f"Computing {min(args.k_eig, len(points))} generalized eigenpairs; components={components}...",
          flush=True)
    evals, evecs = tl.eigendecomposition(result.L, result.mass, args.k_eig, backend=args.backend)
    if args.source is None:
        source = 0 if args.input is not None else int(np.argmin(np.linalg.norm(
            clean[:len(points)//2] - [-.7, -.5, 0], axis=1)))
    else:
        source = args.source
    if not 0 <= source < len(points):
        parser.error("--source is outside the vertex range")
    diffusion_time = args.time if args.time is not None else 5*result.spatial_scale**2
    heat, spectral_heat, gradient = heat_and_gradient(result, grad_x, grad_y, evals, evecs,
                                                      source, diffusion_time, args.steps, args.backend)
    residual = result.L @ evecs - result.mass[:, None]*evecs*evals
    relative_residual = np.linalg.norm(residual)/max(np.linalg.norm(result.L @ evecs), 1e-15)
    report = dict(points=len(points), triangle_stars=len(result.triangles), components=int(components),
                  normal_source=("supplied" if normals is not None else
                                 "mesh" if faces_for_build is not None and len(faces_for_build) else "PCA"),
                  noise_sigma=args.noise, noise_sigma_original_units=args.noise*scale,
                  alpha=result.alpha, source=source, diffusion_time=diffusion_time,
                  heat_mass=float(result.mass @ heat), minimum_heat=float(heat.min()),
                  eigen_residual=float(relative_residual),
                  maximum_orthogonality_error=float(np.max(np.abs(
                      evecs.T @ (result.mass[:, None]*evecs)-np.eye(len(evals))))),
                  total_seconds=time.perf_counter()-started, native_timings_ms=result.timings_ms)
    if data.labels is not None:
        other = data.labels != data.labels[source]
        report["heat_mass_on_other_sheet"] = float(result.mass[other] @ heat[other])
    print(json.dumps(report, indent=2))
    print("Eigenvalues:", np.array2string(evals, precision=5))
    if not np.isfinite(heat).all() or not np.isfinite(gradient).all():
        raise RuntimeError("nonfinite heat or gradients")
    if args.save_results is not None:
        save_results(args.save_results, result, clean, data.faces, data.labels, evals, evecs,
                     heat, spectral_heat, gradient, source, diffusion_time, grad_x, grad_y)
        print(f"Saved results: {args.save_results}")
    if not args.no_gui:
        show_viewer(result, clean, data.faces, data.labels, grad_x, grad_y, evals, evecs,
                    source, diffusion_time, args.steps, args.backend, heat, spectral_heat, gradient)


if __name__ == "__main__":
    main()
