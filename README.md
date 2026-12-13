# Tangent Laplacian 0.2

A C++17 numerical library with Python bindings for tufted spatial Laplacians
constructed from tangent-lifted neighborhoods. Accepts meshes and point clouds;
includes the seven-operator Python adapter for
[DiffusionNet](https://arxiv.org/abs/2012.00888).

## Visual teaser: point-cloud segmentation

**TangentNet (ours)** uses tangent-lifted neighborhoods and tufted Laplacian
operators in DiffusionNet. The figures compare it with **DiffusionNet's default
point-cloud operators** on clean and noisy SHREC inputs.

![SHREC shape 7 segmentation: ground truth, DiffusionNet and TangentNet, each shown from two opposite views under clean input and Gaussian noise. Red points indicate incorrect predictions.](teasor/shape_7_segmentation_errors.png)

**One example: SHREC shape 7.** Each condition contains 8,441 labeled points;
correct predictions retain their ground-truth class color and errors appear in
red. At Gaussian noise **σ = 0.01**, TangentNet reduces pointwise error from
**33.35% to 16.43%**, an improvement of **16.92 percentage points**. Noise-free
errors are 10.22% versus 6.63%; at σ = 0.02, they are 58.83% versus 49.65%
(DiffusionNet versus TangentNet).

![Noise generalization on 18 SHREC test shapes and 171,653 points: DiffusionNet versus TangentNet point accuracy on noise-free inputs and Gaussian noise with sigma 0.02.](teasor/noise_generalization_accuracy_clean_vs_0p02.png)

**Test-set generalization.** Across **18 SHREC test shapes and 171,653 points**,
the reported overall point accuracies are:

| Input condition | DiffusionNet | TangentNet (ours) | Accuracy gain |
|---|---:|---:|---:|
| Noise-free | 88.91% | **89.84%** | +0.93 percentage points |
| Gaussian noise, σ = 0.02 | 49.29% | **52.27%** | +2.98 percentage points |

Here σ is the Gaussian standard deviation in normalized point coordinates.

## Metric-space construction and related work

The learning backbone is
[DiffusionNet: Discretization Agnostic Learning on Surfaces](https://arxiv.org/abs/2012.00888)
by Sharp, Attaiki, Crane, and Ovsjanikov (2022). TangentNet uses its diffusion
architecture with the tangent-aware operator construction in this package.

The tangent representation follows Petrov, Nabizadeh, Dodik, and Solomon's
[Tangent Blow-Ups for Processing Non-Manifold Geometry](https://doi.org/10.1111/cgf.70527)
(*Computer Graphics Forum*, 2026), which defines neighborhoods and differential
operators on a metric space of positions and tangent planes. For surfaces in
3D, a lifted sample lies in the product space

$$
\widetilde{x}_i=(x_i,T_i)\in\mathbb{R}^3\times\mathrm{Gr}(2,3),
\qquad P_i=I-n_i n_i^\top,
$$

where $n_i$ is a unit normal and $P_i$ projects onto the tangent plane $T_i$.
For $\alpha>0$, the chordal product metric is

$$
d_\alpha(\widetilde{x}_i,\widetilde{x}_j)^2
=\lVert x_i-x_j\rVert^2+\frac{\alpha}{2}\lVert P_i-P_j\rVert_F^2
=\lVert x_i-x_j\rVert^2+\alpha\left(1-(n_i^\top n_j)^2\right).
$$

The metric is invariant to normal sign. Our compressed 8D coordinates reproduce
it exactly, so an ordinary Euclidean kNN backend can query the lifted samples.
In this package, the lifted metric **selects neighbors**; projection and triangle
lengths stay spatial. We then use Sharp and Crane's
[tufted Laplacian](https://www.cs.cmu.edu/~kmcrane/Projects/NonmanifoldLaplace/)
for diffusion. This combines the tangent metric with a spatial tufted
discretization; it does not reproduce the CGF paper's lifted kernel Laplacian.

## Architecture and backend selection

The default **native** path executes the numerical pipeline in C++:

```
supplied normals / spatial PCA / mesh normals
    -> bilateral normal-projector filtering
    -> exact compressed 8D tangent lift
    -> selectable native kNN backend
    -> spatial 2D local triangulations, retaining center stars
    -> spatial 3D lengths, mollification, tufted cover and intrinsic flips
    -> sparse stiffness L and mass M
```

Native least-squares gradients, sparse diffusion, and generalized eigensolves
are exposed through the binding. Python performs validation, sparse/tensor
conversion, and optional caching; it does not run per-point numerical loops on
the native path. Heavy binding calls release the Python GIL.

| Setting | Options | Purpose |
|---|---|---|
| `backend` | `"native"` (default), `"scipy"` | Entire pipeline and operator solver implementation |
| `neighbor_backend` | `"auto"` (default), `"nanoflann"`, `"bruteforce"` | Search within the native pipeline; auto selects nanoflann |

The SciPy reference accepts `neighbor_backend="auto"` or `"scipy"` and uses
cKDTree/Qhull plus the pip robust-laplacian backend. It must be explicitly
selected; there is **no silent fallback** if the native extension is unavailable.

```python
import tangent_laplacian as tl

print(tl.available_backends())
result = tl.build_laplacian(points, normals=normals,
    backend="native", neighbor_backend="nanoflann", workers=-1)
check = tl.build_laplacian(points, normals=normals,
    backend="native", neighbor_backend="bruteforce")
reference = tl.build_laplacian(points, normals=normals, backend="scipy")
```

Brute force is a correctness/extension example, not a large-cloud accelerator.
Both native search implementations use exact float64 distances, exclude self
by index, and permit concurrent queries. Ties may select different equally near
neighbors across backends.

## C++ extension points

| Source | Responsibility |
|---|---|
| `cpp/include/tangent_laplacian/core.h` | Public options, result, pipeline, solver and search interfaces |
| `cpp/src/neighbors.cpp` | Search factory registry, nanoflann and brute force |
| `cpp/src/pipeline.cpp` | Normals, filtering, lift, triangulation, tufted assembly, cached gradients |
| `cpp/src/solvers.cpp` | Sparse diffusion and mass-orthonormal spectra |
| `cpp/src/bindings.cpp` | pybind11 interface and GIL release |

To add a C++ search backend, implement `tl::NeighborIndex::query()` and register
a factory with `tl::register_neighbor_backend(name, factory)`. It owns/shares
coordinates and must support concurrent queries, returning unique indices and
squared L2 distances in ascending order. See `cpp/tests/core_test.cpp` for custom
registration. This registry belongs to the linked C++ core; it does not invoke
Python callbacks in parallel queries. FLANN, FAISS, approximate-search and GPU
providers are not bundled yet.

The geometry algorithm does not depend on nanoflann APIs. Other triangulation or
tufted implementations can be added behind the public `tl::build`/`Result`
contract without changing Python's output interface. The native local
triangulator uses normalized 2D Bowyer-Watson insertion with long-double circle
tests and deterministic ties. These are floating-point predicates, not certified
exact arithmetic. The SciPy reference uses Qhull; identical triangulations in
cocircular/degenerate cases are not promised.

## Computation and memory

- One spatial index/query is reused for spacing, PCA and filtering, then released
  before lifted search. One 8D index supplies diffusion neighborhoods.
- No N-by-N distance matrix is created. Embedding storage is 64 bytes/sample
  (float64), excluding indexes, neighbors, sparse matrices and solver fill-in.
- OpenMP parallelizes queries, PCA, bilateral updates, local triangulations and
  gradients. `workers=1` is default; -1 uses available workers. Without OpenMP,
  these loops run serially. Tufted construction is native but not claimed parallel.
- Gradients are computed lazily once per native result. Matrix-only construction
  does not fit gradients.
- Diffusion factors once per call and reuses the factor across steps.
- Native spectra use dense Eigen for N<=256; larger inputs use sparse shifted
  inverse iteration with oversampling, Rayleigh-Ritz and checked convergence.
  Nonconvergence raises, without silently switching solvers.
- `result.timings_ms` reports measured native stages. Requesting gradients updates
  their timing and the total. No native speedup or large-cloud benchmark is claimed.

## Build and install on a cloud server

Requires Python 3.8+, a C++17 compiler, and CMake 3.20+. Eigen, Geometry Central
and its small header dependencies are vendored. There are no sibling-repository
imports, absolute machine paths, or CMake network downloads. Pip installs the
Python build tools scikit-build-core and pybind11.

On Debian/Ubuntu, after transferring this directory:

```bash
sudo apt-get update
sudo apt-get install -y build-essential cmake python3-dev python3-venv
python3 -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
python -m pip install .
python examples/diffuse_crossing_planes.py
```

The 0.2 source archive in `dist/` is independently transferable. Source builds
produce platform/Python-specific wheels; the old 0.1 pure-Python wheel does not
contain this native implementation. On Windows, use Visual Studio C++ tools
and a Windows SDK; MSVC builds use `/bigobj`.

Install `python -m pip install ".[reference]"` for the reference implementation,
or `python -m pip install -e ".[test]"` for the complete test suite. The native
backend does not depend on the pip robust-laplacian package. Without a compiler,
the reference can be run from source with `PYTHONPATH=src` and its dependencies.

Disable OpenMP with `python -m pip install . -Ccmake.define.TL_OPENMP=OFF`.
Build/use the C++ library without Python:

```bash
cmake -S . -B build-cpp -DTL_BUILD_PYTHON=OFF -DTL_BUILD_TESTS=ON -DCMAKE_BUILD_TYPE=Release
cmake --build build-cpp --config Release --parallel 2
ctest --test-dir build-cpp -C Release --output-on-failure
```

Consumers can use `add_subdirectory()` and link `tangent_laplacian_core`.
The Dockerfile builds on Python 3.11:

```bash
docker build -t tangent-laplacian .
docker run --rm tangent-laplacian
```

### Legacy Python 3.8 DiffusionNet environment

Package requirements permit the existing NumPy 1.20.2, SciPy 1.6.3, and PyTorch
1.8.1 versions. Build tools are pinned to scikit-build-core 0.10.7 and pybind11
2.13.6, which support Python 3.8. Configuration annotations are deferred for 3.8.
No C++ algorithms or operator defaults change.

Inside the activated legacy environment, build from source without changing
runtime dependencies:

```bash
CMAKE_BUILD_PARALLEL_LEVEL=2 python -m pip install --no-deps .
python -c "import tangent_laplacian as tl; print(tl.available_backends())"
```

The compiler must support C++17 and link against a compatible C++ runtime for
the target Conda environment. Rebuild for Linux/Python 3.8; do not reuse a Windows
Python 3.10 extension. The native backend does not use the environment's pip
robust-laplacian 0.2.4 installation. Avoid `[torch]`, `[viz]`, `[reference]`, or
`[test]` extras when preserving the exact existing environment; the reference
and visualization extras retain their newer optional dependency requirements.

The new viewer was tested against Polyscope 2.6.1 APIs, not legacy Polyscope
0.1.6. Use `--no-gui` for numerical work until viewer compatibility is checked.
Compatibility edits do not constitute a verified build or model test on the
exact Python 3.8.8 / PyTorch 1.8.1 Linux environment.

## Python API and mathematical contract

```python
L, M = tl.point_cloud_laplacian(points, normals=normals, n_neighbors=30,
                              alpha=None, backend="native")
L, M = tl.mesh_laplacian(vertices, faces, backend="native")
result = tl.build_laplacian(points, normals=normals, workers=-1)
gradX, gradY = tl.gradient_operators(result)
evals, evecs = tl.eigendecomposition(result.L, result.mass, 64, backend="native")
smoothed = tl.diffuse(L, M, signal, time=.01, steps=4, backend="native")
```

L/M are SciPy CSR matrices in input order. L is the positive-semidefinite weak
stiffness; M is diagonal lumped mass. Mesh faces supply normals; local diffusion
connectivity is rebuilt on vertices. The **lift only defines k neighbors**:

`distance² = spatial_distance² + alpha * (1 - dot(n_i,n_j)²)`.

Projection and triangle lengths stay spatial. Center stars retain repeated
triangles from different neighborhoods; both L and M are divided by three,
following approximate local triple coverage. This is not exact area recovery
under irregular sampling. Intrinsic flips can introduce edges outside the kNN
list. No extra angular pruning is inserted.

Options are `tl.LaplacianConfig` fields or construction keywords:

| Option | Default |
|---|---|
| `backend`, `neighbor_backend` | `"native"`, `"auto"` |
| `n_neighbors`, `normal_neighbors`, `normal_filter_neighbors` | 30 each, capped at N-1 |
| `alpha` | None: h², median sixth-spatial-neighbor distance h |
| `normal_filter_iterations` | 2; use 0 to retain supplied normal projectors |
| `normal_filter_sigma_spatial`, `normal_filter_sigma_angle` | None (2h), 25 degrees |
| `mollify_factor`, `degeneracy_tolerance` | 1e-5, 1e-12 |
| `isolated_policy` | `"error"`; `"zero"` warns and assigns zero stiffness/placeholder mass |
| `workers` | 1; -1 uses available workers |

Normal filtering averages weighted projectors and extracts the dominant normal,
retaining its local input sign. It does not move points or globally orient
normals. Standalone normal/filter/embedding Python helpers also default to native.

## DiffusionNet

Install the CPU/CUDA PyTorch build appropriate for the server and make upstream
[DiffusionNet](https://github.com/nmwsharp/diffusion-net) available. Replace its
operator import:

```python
from tangent_laplacian.diffusionnet import get_operators

frames, mass, L, evals, evecs, gradX, gradY = get_operators(
    verts, faces, k_eig=128, normals=normals,
    backend="native", neighbor_backend="nanoflann", workers=-1,
    op_cache_dir="operator_cache/tangent",
)
prediction = model(features, mass, L=L, evals=evals, evecs=evecs,
                   gradX=gradX, gradY=gradY, faces=faces)
```

`compute_operators` and `get_all_operators` also preserve the seven-output API.
Input vertices are float32/float64 torch tensors; faces can be None or empty
integer (0,3). Outputs match vertex dtype/device, with coalesced COO sparse
tensors and frames storing X/Y/normal as rows. Geometry preprocessing is CPU
float64 and nondifferentiable; the model's feature/parameter autograd is unchanged.
Use `with_gradient_rotations=False` in DiffusionNet for unoriented normals.

Eigenvectors satisfy `L phi = M phi lambda` and are M-orthonormal. k_eig=0 skips
the spectrum; otherwise min(k_eig,N) modes are returned, including every connected
component's zero mode. Full bases are limited to N<=512. Gradients use the same
lifted neighborhoods and spatial least squares, not an asserted exact
factorization of the tufted stiffness.

Cache identity includes backend/search settings, all parameters, geometry,
normals, spectrum size and backend versions. Files use float64 NPZ without pickle
and atomic replacement. Old 0.1 caches are distinct. Normalize positions before
requesting operators. See `examples/diffusionnet_forward.py`.

## Polyscope file/noisy crossing-plane example

From this package directory:

```bash
python -m pip install polyscope plyfile
python examples/polyscope_diffusion.py --noise 0.01
python examples/polyscope_diffusion.py --normal-source estimate --noise 0.01
python examples/polyscope_diffusion.py "path/to/cloud.ply" --noise 0.005
```

The first command generates two crossing planes with Gaussian position noise
and supplied clean plane normals. `--normal-source estimate` instead runs spatial
PCA before bilateral filtering, including for mesh files. PCA can mix sheets at
the crossing; the console reports heat mass transferred to the other sheet.

The viewer shows implicit heat, a selectable eigenfunction, and world-space heat
gradient vectors/magnitudes side by side. Sliders select a source index, diffusion
time and eigenfunction index; click **Compute heat and gradient** to apply source
or time edits. Truncated spectral heat and the local triangle soup are optional
quantities. The gradient is `gx * frame_X + gy * frame_Y`.

Supported inputs: PLY (including binary, optional normals/triangular faces), NPZ,
NPY, XYZ, TXT and CSV. NPZ uses `points` or `vertices`, optional `normals`, `faces`
and `labels`. NPY/text arrays contain 3 XYZ or 6 XYZ+normal columns. Coordinates
are normalized to a largest bounding-box side of 2 before noise is added;
`--noise` is standard deviation per coordinate in these units. Use
`--no-normalize` to retain file units and `--noise 0` to preserve input positions.

Use `--no-gui` for numerical execution only. `--save-results output.npz` exports
noisy positions, normals, eigenpairs, heat, gradients and sparse operators.
The demo defaults to alpha=1; file inputs default to automatic alpha, adjustable
with `--alpha`. GUI dependencies are optional (`.[viz]` for future installs).

## CLI, tests, and current native build status

```bash
tangent-laplacian input.npz operators.npz --backend native --neighbor-backend nanoflann --workers -1
python -m pytest -q
python -m build
```

NPZ input contains points (or vertices), optional normals and integer faces.
Output includes geometry, neighborhoods, triangles, mass, spectrum, and CSR
arrays for L/M/gradX/gradY (`*_data`, `*_indices`, `*_indptr`, `*_shape`).

Tests run common numerical checks against both installed implementations and add
native search agreement, parallel consistency and native dispatch checks.
`cpp/tests/` supplies a standalone test. CI defines Linux/Windows compilation
and actual upstream DiffusionNet model tests.

**Native revision status:** the user successfully built and installed the Windows
Python 3.10 native wheel. Against that installed extension, the existing native
and reference suite passed 57 tests (torch skipped), and six example/I/O checks
passed. The noisy 1,250-point demo was verified numerically, including its sparse
spectrum, diffusion and gradients. The interactive window was not launched here.
Linux/container builds and PyTorch model execution remain unverified.

## Limits and licensing

PCA can mix sheets; filtering cannot recover missing branch information reliably.
Coincident identical tangent planes cannot be separated by this first lift.
Fixed-k search can select other sheets if suitable samples are scarce. One input
vertex has one normal and one unknown. Collinear/coincident patches require
explicit handling. The crossing example uses known normals and explicit alpha.

Own code is MIT licensed. `vendor/README.md` records source revisions. Original
dependency licenses/notices are retained and installed with binary wheels.

## References

1. **DiffusionNet / learning backbone.** Nicholas Sharp, Souhaib Attaiki, Keenan
   Crane, and Maks Ovsjanikov. *DiffusionNet: Discretization Agnostic Learning on
   Surfaces*. ACM Transactions on Graphics, 2022.
   [Paper](https://arxiv.org/abs/2012.00888) ·
   [Implementation](https://github.com/nmwsharp/diffusion-net).
2. **Tangent lift / metric-space formulation.** Alice Petrov, Mohammad Sina
   Nabizadeh, Ana Dodik, and Justin Solomon. *Tangent Blow-Ups for Processing
   Non-Manifold Geometry*. Computer Graphics Forum, 2026, e70527.
   [Published paper](https://doi.org/10.1111/cgf.70527) ·
   [arXiv](https://arxiv.org/abs/2605.18215). See Section 4 for the product metric
   and its isometric embedding, and Section 6 for lifted differential operators.
3. **Tufted discretization.** Nicholas Sharp and Keenan Crane. *A Laplacian for
   Nonmanifold Triangle Meshes*. Computer Graphics Forum (SGP), 2020.
   [Project and paper](https://www.cs.cmu.edu/~kmcrane/Projects/NonmanifoldLaplace/).
