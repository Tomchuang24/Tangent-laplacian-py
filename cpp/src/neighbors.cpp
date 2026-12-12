#include "tangent_laplacian/core.h"
#include <nanoflann/nanoflann.hpp>
#include <algorithm>
#include <cmath>
#include <map>
#include <mutex>
#include <stdexcept>
#ifdef _OPENMP
#include <omp.h>
#endif

namespace tl {
namespace {
class BruteForce final : public NeighborIndex {
  std::shared_ptr<const Matrix> x;
public:
  explicit BruteForce(std::shared_ptr<const Matrix> input) : x(std::move(input)) {}
  std::vector<Hit> query(const double* point, int count) const override {
    std::vector<Hit> hits(x->rows());
    for(int i=0;i<x->rows();++i) {
      double d=0.; for(int a=0;a<x->cols();++a) { double v=point[a]-(*x)(i,a);d+=v*v; }
      hits[i]={d,i};
    }
    count=std::min(count,static_cast<int>(hits.size()));
    std::partial_sort(hits.begin(),hits.begin()+count,hits.end());
    hits.resize(count);return hits;
  }
};
class NanoFlann final : public NeighborIndex {
  struct Data {
    std::shared_ptr<const Matrix> x;
    size_t kdtree_get_point_count() const {return x->rows();}
    double kdtree_get_pt(size_t i, size_t a) const {return (*x)(i,a);}
    template<class B> bool kdtree_get_bbox(B&) const {return false;}
  } data;
  using Tree = nanoflann::KDTreeSingleIndexAdaptor<nanoflann::L2_Simple_Adaptor<double,Data>,Data,-1,size_t>;
  std::unique_ptr<Tree> tree;
public:
  explicit NanoFlann(std::shared_ptr<const Matrix> input) : data{std::move(input)} {
    tree=std::make_unique<Tree>(static_cast<int>(data.x->cols()),data,nanoflann::KDTreeSingleIndexAdaptorParams(16));
    tree->buildIndex();
  }
  std::vector<Hit> query(const double* point, int count) const override {
    count=std::min(count,static_cast<int>(data.x->rows()));
    std::vector<size_t> indices(count);std::vector<double> distances(count);
    size_t found=tree->knnSearch(point,count,indices.data(),distances.data());
    std::vector<Hit> hits(found);
    for(size_t i=0;i<found;++i) hits[i]={distances[i],static_cast<int>(indices[i])};
    std::sort(hits.begin(),hits.end());return hits;
  }
};
std::map<std::string,NeighborFactory>& factories() {static std::map<std::string,NeighborFactory> f;return f;}
std::mutex& registry_mutex() {static std::mutex m;return m;}
}
int thread_count(int workers) {
  if(workers!= -1 && workers<1)throw std::invalid_argument("workers must be -1 or positive");
#ifdef _OPENMP
  return workers<0?omp_get_max_threads():workers;
#else
  return 1;
#endif
}
void register_neighbor_backend(const std::string& name, NeighborFactory factory) {
  if(name.empty()||name=="auto"||name=="nanoflann"||name=="bruteforce"||!factory)
    throw std::invalid_argument("invalid or reserved neighbor backend name");
  std::lock_guard<std::mutex> guard(registry_mutex());
  if(!factories().emplace(name,std::move(factory)).second)
    throw std::invalid_argument("neighbor backend is already registered");
}
std::vector<std::string> neighbor_backends() {
  std::vector<std::string> names{"nanoflann","bruteforce"};
  std::lock_guard<std::mutex> guard(registry_mutex());
  for(const auto& item:factories())names.push_back(item.first);return names;
}
std::unique_ptr<NeighborIndex> make_neighbor_index(std::shared_ptr<const Matrix> x,const std::string& name) {
  if(!x||x->rows()<2||x->cols()<1||!x->allFinite())throw std::invalid_argument("invalid search coordinates");
  if(name=="nanoflann"||name=="auto")return std::make_unique<NanoFlann>(std::move(x));
  if(name=="bruteforce")return std::make_unique<BruteForce>(std::move(x));
  NeighborFactory factory;
  {std::lock_guard<std::mutex> guard(registry_mutex());auto found=factories().find(name);
    if(found==factories().end())throw std::invalid_argument("unknown native neighbor backend: "+name);
    factory=found->second;}
  return factory(std::move(x));
}
Neighborhoods query_neighbors(const NeighborIndex& index,const Matrix& x,int k,int workers) {
  if(k<1)throw std::invalid_argument("neighbor count must be positive");
  k=std::min(k,static_cast<int>(x.rows())-1);
  Neighborhoods out;out.indices.resize(x.rows(),k);out.distances.resize(x.rows(),k);
  const int threads=thread_count(workers);
  // Do not let exceptions escape an OpenMP region.
  std::vector<std::string> errors(x.rows());
  #pragma omp parallel for num_threads(threads) schedule(static)
  for(int i=0;i<x.rows();++i) {
    try {
      auto hits=index.query(x.row(i).data(),k+1);int next=0;
      for(const auto& hit:hits)if(hit.second!=i&&next<k) {
        if(hit.second<0||hit.second>=x.rows()||!std::isfinite(hit.first)||hit.first<0)
          throw std::runtime_error("neighbor backend returned an invalid result");
        out.indices(i,next)=hit.second;out.distances(i,next)=std::sqrt(hit.first);++next;
      }
      if(next!=k)throw std::runtime_error("neighbor backend returned too few non-self neighbors");
    } catch(const std::exception& e){errors[i]=e.what();}
  }
  for(const auto& error:errors)if(!error.empty())throw std::runtime_error(error);
  return out;
}
} // namespace tl
