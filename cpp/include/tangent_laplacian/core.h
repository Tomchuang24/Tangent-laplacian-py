#pragma once
#include <Eigen/Core>
#include <Eigen/SparseCore>
#include <functional>
#include <memory>
#include <map>
#include <mutex>
#include <string>
#include <utility>
#include <vector>

namespace tl {
using Matrix = Eigen::Matrix<double, Eigen::Dynamic, Eigen::Dynamic, Eigen::RowMajor>;
using Indices = Eigen::Matrix<int, Eigen::Dynamic, Eigen::Dynamic, Eigen::RowMajor>;
using Vector = Eigen::VectorXd;
using Sparse = Eigen::SparseMatrix<double>;
using Frame = Eigen::Matrix3d;
using Hit = std::pair<double, int>; // squared distance, point index

// Implement this interface to add another native search backend. A backend
// owns/references its coordinate buffer and must permit concurrent const queries.
class NeighborIndex {
public:
  virtual ~NeighborIndex() = default;
  virtual std::vector<Hit> query(const double* point, int count) const = 0;
};
using NeighborFactory = std::function<std::unique_ptr<NeighborIndex>(std::shared_ptr<const Matrix>)>;
void register_neighbor_backend(const std::string& name, NeighborFactory factory);
std::vector<std::string> neighbor_backends();
std::unique_ptr<NeighborIndex> make_neighbor_index(std::shared_ptr<const Matrix>, const std::string&);
struct Neighborhoods { Indices indices; Matrix distances; };
Neighborhoods query_neighbors(const NeighborIndex&, const Matrix&, int k, int workers);
int thread_count(int workers);

struct Options {
  int n_neighbors = 30, normal_neighbors = 30, normal_filter_neighbors = 30;
  int normal_filter_iterations = 2, workers = 1;
  double alpha = -1., sigma_spatial = -1., sigma_angle = 25.;
  double mollify_factor = 1e-5, degeneracy_tolerance = 1e-12;
  std::string neighbor_backend = "nanoflann", isolated_policy = "error";
};

struct Result {
  Matrix points, normals;
  std::vector<Frame> frames; // columns X,Y,N internally; Python exports rows
  Indices neighbors, triangles;
  std::vector<int> isolated;
  Sparse L, M, gradX, gradY;
  double alpha = 0., h = 0.;
  int skipped_patches = 0;
  std::map<std::string,double> timings_ms;
  int workers = 1;
  bool gradients_ready = false;
  std::mutex gradient_mutex;
};

void validate_points(const Matrix&);
Matrix normalize_normals(const Matrix&, int n);
Matrix estimate_normals(const Matrix&, int k, int workers, const std::string& backend);
Matrix bilateral_normals(const Matrix&, const Matrix&, int k, int iterations,
                         double sigma_spatial, double sigma_angle, int workers,
                         const std::string& backend);
Matrix tangent_embedding(const Matrix&, const Matrix&, double alpha);
std::shared_ptr<Result> build(const Matrix& points, const Indices& faces,
                              const Matrix& normals, const Options&);
void compute_gradients(Result&);
std::pair<Vector, Matrix> spectrum(const Sparse&, const Vector& mass, int k);
Matrix diffuse(const Sparse& L, const Sparse& M, const Matrix& values, double time, int steps);
} // namespace tl
