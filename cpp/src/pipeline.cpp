#include "tangent_laplacian/core.h"
#include "geometrycentral/surface/surface_mesh_factories.h"
#include "geometrycentral/surface/tufted_laplacian.h"
#include <Eigen/Eigenvalues>
#include <Eigen/Geometry>
#include <algorithm>
#include <array>
#include <chrono>
#include <cmath>
#include <limits>
#include <map>
#include <numeric>
#include <stdexcept>

namespace tl {
namespace {
using Vec3=Eigen::Vector3d;
using Vec2=Eigen::Vector2d;
using Clock=std::chrono::steady_clock;
double elapsed(Clock::time_point start){return std::chrono::duration<double,std::milli>(Clock::now()-start).count();}
double median(std::vector<double> values) {
  if(values.empty())throw std::invalid_argument("points have no spatial extent");
  size_t m=values.size()/2;std::nth_element(values.begin(),values.begin()+m,values.end());
  double v=values[m];if(values.size()%2==0)v=.5*(v+*std::max_element(values.begin(),values.begin()+m));
  return v;
}
void stable_sign(Vec3& n) {Eigen::Index a;n.cwiseAbs().maxCoeff(&a);if(n[a]<0)n=-n;}
Matrix pca(const Matrix& p,const Neighborhoods& nn,int k,int workers) {
  k=std::min(k,static_cast<int>(nn.indices.cols()));Matrix normals(p.rows(),3);
  std::vector<char> valid(p.rows(),1);const int threads=thread_count(workers);
  #pragma omp parallel for num_threads(threads) schedule(static)
  for(int i=0;i<p.rows();++i) {
    Vec3 mean=Vec3::Zero();double scale=0;
    for(int q=0;q<k;++q){Vec3 d=(p.row(nn.indices(i,q))-p.row(i)).transpose();mean+=d;scale=std::max(scale,d.cwiseAbs().maxCoeff());}
    if(scale==0){valid[i]=0;continue;}mean/=double(k+1);
    Vec3 d=-mean/scale;Frame covariance=d*d.transpose();
    for(int q=0;q<k;++q){d=((p.row(nn.indices(i,q))-p.row(i)).transpose()-mean)/scale;covariance.noalias()+=d*d.transpose();}
    Eigen::SelfAdjointEigenSolver<Frame> eig(covariance);
    if(eig.info()!=Eigen::Success||eig.eigenvalues()[1]<=1e-12*std::max(eig.eigenvalues()[2],std::numeric_limits<double>::min())){valid[i]=0;continue;}
    Vec3 n=eig.eigenvectors().col(0);stable_sign(n);normals.row(i)=n.transpose();
  }
  for(int i=0;i<p.rows();++i)if(!valid[i])throw std::invalid_argument("PCA neighborhood is rank deficient at point "+std::to_string(i));
  return normals;
}
double spacing(const Neighborhoods& nn) {
  int q=std::min(6,static_cast<int>(nn.distances.cols()))-1;std::vector<double> lengths;
  for(int i=0;i<nn.distances.rows();++i)if(nn.distances(i,q)>0)lengths.push_back(nn.distances(i,q));
  double h=median(std::move(lengths));
  if(!std::isfinite(h*h)||h*h<=std::numeric_limits<double>::min())throw std::invalid_argument("rescale points to a representable spatial scale");
  return h;
}
Matrix filter(const Matrix& input,const Neighborhoods& nn,int k,int iterations,
              double sigma_spatial,double sigma_angle,int workers) {
  k=std::min(k,static_cast<int>(nn.indices.cols()));Matrix old=input,next=input;
  const int threads=thread_count(workers);double radians=sigma_angle*std::acos(-1.)/180.;
  Matrix weights(input.rows(),k);
  #pragma omp parallel for num_threads(threads) schedule(static)
  for(int i=0;i<input.rows();++i)for(int q=0;q<k;++q){double d=nn.distances(i,q)/sigma_spatial;weights(i,q)=std::exp(-.5*d*d);}
  for(int it=0;it<iterations;++it) {
    #pragma omp parallel for num_threads(threads) schedule(static)
    for(int i=0;i<input.rows();++i) {
      Vec3 ni=old.row(i).transpose();Frame covariance=ni*ni.transpose();
      for(int q=0;q<k;++q){Vec3 nj=old.row(nn.indices(i,q)).transpose();double theta=std::acos(std::clamp(std::abs(ni.dot(nj)),0.,1.));
        double w=weights(i,q)*std::exp(-.5*theta*theta/(radians*radians));covariance.noalias()+=w*(nj*nj.transpose());}
      Eigen::SelfAdjointEigenSolver<Frame> eig(covariance);Vec3 n=eig.eigenvectors().col(2);
      if(n.dot(ni)<0)n=-n;next.row(i)=n.transpose();
    }
    old.swap(next);
  }
  return old;
}
Matrix mesh_normals_native(const Matrix& p,const Indices& faces,const Neighborhoods& nn,int k,int workers) {
  std::vector<Frame> cov(p.rows(),Frame::Zero());double extent=0;
  for(int f=0;f<faces.rows();++f)for(int a=0;a<3;++a)
    extent=std::max(extent,(p.row(faces(f,a))-p.row(faces(f,(a+1)%3))).cwiseAbs().maxCoeff());
  if(extent==0)throw std::invalid_argument("mesh faces have zero area");
  for(int f=0;f<faces.rows();++f){Vec3 a=(p.row(faces(f,1))-p.row(faces(f,0))).transpose()/extent;
    Vec3 b=(p.row(faces(f,2))-p.row(faces(f,0))).transpose()/extent;Vec3 raw=a.cross(b);double area=raw.norm();
    if(area>0){Frame contribution=(raw*raw.transpose())/area;for(int a=0;a<3;++a)cov[faces(f,a)]+=contribution;}}
  Matrix normals(p.rows(),3);std::vector<char> missing(p.rows(),0);const int threads=thread_count(workers);
  #pragma omp parallel for num_threads(threads) schedule(static)
  for(int i=0;i<p.rows();++i){Eigen::SelfAdjointEigenSolver<Frame> eig(cov[i]);
    if(eig.eigenvalues()[2]<=0){missing[i]=1;continue;}
    Vec3 n=eig.eigenvectors().col(2);stable_sign(n);normals.row(i)=n.transpose();}
  if(std::find(missing.begin(),missing.end(),1)!=missing.end()){
    Matrix fallback=pca(p,nn,k,workers);for(int i=0;i<p.rows();++i)if(missing[i])normals.row(i)=fallback.row(i);}
  return normals;
}
std::vector<Frame> frames_for(const Matrix& normals) {
  std::vector<Frame> frames(normals.rows());
  for(int i=0;i<normals.rows();++i){Vec3 n=normals.row(i).transpose();Eigen::Index a;n.cwiseAbs().minCoeff(&a);
    Vec3 x=Vec3::Unit(a)-n[a]*n;x.normalize();frames[i].col(0)=x;frames[i].col(1)=n.cross(x);frames[i].col(2)=n;}
  return frames;
}
struct Tri {int a,b,c;};
long double orient(const Vec2& a,const Vec2& b,const Vec2& c) {
  return (static_cast<long double>(b.x())-a.x())*(static_cast<long double>(c.y())-a.y())-
         (static_cast<long double>(b.y())-a.y())*(static_cast<long double>(c.x())-a.x());
}
bool inside_circle(const Vec2& a,const Vec2& b,const Vec2& c,const Vec2& p) {
  long double ax=static_cast<long double>(a.x())-p.x(),ay=static_cast<long double>(a.y())-p.y();
  long double bx=static_cast<long double>(b.x())-p.x(),by=static_cast<long double>(b.y())-p.y();
  long double cx=static_cast<long double>(c.x())-p.x(),cy=static_cast<long double>(c.y())-p.y();
  long double det=(ax*ax+ay*ay)*(bx*cy-by*cx)-(bx*bx+by*by)*(ax*cy-ay*cx)+(cx*cx+cy*cy)*(ax*by-ay*bx);
  // Inclusive cocircular tie handling, with deterministic insertion order.
  return det>=0;
}
std::vector<std::array<int,3>> patch(int center,const Matrix& points,const Frame& frame,
                                    const Indices& nn,double tolerance) {
  std::vector<Vec2> coordinates{Vec2::Zero()};std::vector<int> ids{center};double scale=0;
  for(int q=0;q<nn.cols();++q){Vec3 delta=(points.row(nn(center,q))-points.row(center)).transpose();
    Vec2 xy=frame.leftCols<2>().transpose()*delta;scale=std::max(scale,xy.cwiseAbs().maxCoeff());coordinates.push_back(xy);ids.push_back(nn(center,q));}
  if(scale==0)return {};for(auto& xy:coordinates)xy/=scale;
  std::vector<Vec2> unique;std::vector<int> global;
  for(size_t i=0;i<coordinates.size();++i){bool duplicate=false;
    for(const auto& xy:unique)if((coordinates[i]-xy).squaredNorm()<=tolerance*tolerance){duplicate=true;break;}
    if(!duplicate){unique.push_back(coordinates[i]);global.push_back(ids[i]);}}
  if(unique.size()<3)return {};
  int n=static_cast<int>(unique.size());unique.push_back(Vec2(-20,-20));unique.push_back(Vec2(20,-20));unique.push_back(Vec2(0,20));
  std::vector<Tri> triangles{{n,n+1,n+2}};
  for(int i=0;i<n;++i){std::map<std::pair<int,int>,std::pair<int,std::pair<int,int>>> edges;std::vector<Tri> keep;
    for(const auto& t:triangles){if(inside_circle(unique[t.a],unique[t.b],unique[t.c],unique[i])){
      for(auto e:std::array<std::pair<int,int>,3>{{{t.a,t.b},{t.b,t.c},{t.c,t.a}}}){
        auto key=std::minmax(e.first,e.second);auto& value=edges[{key.first,key.second}];value.first++;value.second=e;}
    }else keep.push_back(t);}
    for(const auto& item:edges)if(item.second.first==1){auto e=item.second.second;long double a=orient(unique[e.first],unique[e.second],unique[i]);
      if(a>0)keep.push_back({e.first,e.second,i});else if(a<0)keep.push_back({e.second,e.first,i});}
    triangles.swap(keep);
  }
  std::vector<std::array<int,3>> output;
  for(const auto& t:triangles){if(t.a>=n||t.b>=n||t.c>=n||(t.a!=0&&t.b!=0&&t.c!=0))continue;
    if(std::abs(orient(unique[t.a],unique[t.b],unique[t.c]))<=tolerance)continue;
    std::array<int,3> tri{{global[t.a],global[t.b],global[t.c]}};
    if(tri[1]==center)std::rotate(tri.begin(),tri.begin()+1,tri.end());
    else if(tri[2]==center)std::rotate(tri.begin(),tri.begin()+2,tri.end());output.push_back(tri);}
  return output;
}
void triangulate(Result& out,double tolerance,int workers) {
  std::vector<std::vector<std::array<int,3>>> stars(out.points.rows());
  std::vector<std::string> errors(out.points.rows());const int threads=thread_count(workers);
  #pragma omp parallel for num_threads(threads) schedule(dynamic,32)
  for(int i=0;i<out.points.rows();++i){try{stars[i]=patch(i,out.points,out.frames[i],out.neighbors,tolerance);}
    catch(const std::exception& e){errors[i]=e.what();}}
  size_t count=0;for(size_t i=0;i<stars.size();++i){if(!errors[i].empty())throw std::runtime_error(errors[i]);count+=stars[i].size();if(stars[i].empty())out.skipped_patches++;}
  out.triangles.resize(count,3);size_t row=0;for(const auto& star:stars)for(const auto& tri:star){for(int a=0;a<3;++a)out.triangles(row,a)=tri[a];row++;}
}
void tufted(Result& out,const Options& options) {
  namespace gc=geometrycentral;namespace surface=geometrycentral::surface;
  const int n=static_cast<int>(out.points.rows());std::vector<int> old_to_new(n,-1),used;
  for(int f=0;f<out.triangles.rows();++f)for(int a=0;a<3;++a)old_to_new[out.triangles(f,a)]=0;
  for(int i=0;i<n;++i){if(old_to_new[i]==0){old_to_new[i]=static_cast<int>(used.size());used.push_back(i);}else out.isolated.push_back(i);}
  if(!out.isolated.empty()&&options.isolated_policy=="error")throw std::invalid_argument(
    std::to_string(out.isolated.size())+" points appear in no retained triangle; check normals or increase n_neighbors");
  if(out.triangles.rows()==0)throw std::invalid_argument("no valid local triangles; input must sample a 2D surface");
  std::vector<gc::Vector3> positions;Vec3 center=.5*out.points.colwise().minCoeff().transpose()+.5*out.points.colwise().maxCoeff().transpose();
  for(int i:used){Vec3 p=out.points.row(i).transpose()-center;positions.push_back({p.x(),p.y(),p.z()});}
  std::vector<std::vector<size_t>> faces(out.triangles.rows(),std::vector<size_t>(3));
  for(int f=0;f<out.triangles.rows();++f)for(int a=0;a<3;++a)faces[f][a]=old_to_new[out.triangles(f,a)];
  std::unique_ptr<surface::SurfaceMesh> mesh;std::unique_ptr<surface::VertexPositionGeometry> geom;
  std::tie(mesh,geom)=surface::makeSurfaceMeshAndGeometry(faces,positions);
  Sparse L,M;std::tie(L,M)=surface::buildTuftedLaplacian(*mesh,*geom,options.mollify_factor);
  std::vector<Eigen::Triplet<double>> entries;entries.reserve(L.nonZeros());
  for(int c=0;c<L.outerSize();++c)for(Sparse::InnerIterator it(L,c);it;++it)entries.emplace_back(used[it.row()],used[it.col()],it.value()/3.);
  out.L.resize(n,n);out.L.setFromTriplets(entries.begin(),entries.end());out.L.prune(0.);out.L.makeCompressed();
  entries.clear();Vector mass=Vector::Zero(n);std::vector<double> positive;
  for(int j=0;j<static_cast<int>(used.size());++j){mass[used[j]]=M.coeff(j,j)/3.;if(mass[used[j]]>0)positive.push_back(mass[used[j]]);}
  if(!out.isolated.empty()){double value=(positive.empty()?out.h*out.h:median(positive))*1e-8;for(int i:out.isolated)mass[i]=value;}
  for(int i=0;i<n;++i){if(!std::isfinite(mass[i])||mass[i]<=0)throw std::runtime_error("tufted backend returned nonpositive mass");entries.emplace_back(i,i,mass[i]);}
  for(int c=0;c<out.L.outerSize();++c)for(Sparse::InnerIterator it(out.L,c);it;++it)if(!std::isfinite(it.value()))throw std::runtime_error("nonfinite tufted stiffness");
  out.M.resize(n,n);out.M.setFromTriplets(entries.begin(),entries.end());
}
void gradients(Result& out,int workers) {
  const int n=static_cast<int>(out.points.rows()),k=static_cast<int>(out.neighbors.cols());
  std::vector<std::vector<Eigen::Triplet<double>>> x(n),y(n);const int threads=thread_count(workers);
  #pragma omp parallel for num_threads(threads) schedule(static)
  for(int i=0;i<n;++i){Eigen::Matrix<double,2,Eigen::Dynamic> offsets(2,k);double scale=0;
    for(int q=0;q<k;++q){offsets.col(q)=out.frames[i].leftCols<2>().transpose()*(out.points.row(out.neighbors(i,q))-out.points.row(i)).transpose();scale=std::max(scale,offsets.col(q).cwiseAbs().maxCoeff());}
    if(scale==0)continue;offsets/=scale;Eigen::Matrix2d gram=offsets*offsets.transpose();
    Eigen::SelfAdjointEigenSolver<Eigen::Matrix2d> eig(gram);Eigen::Vector2d inverse=Eigen::Vector2d::Zero();
    for(int a=0;a<2;++a)if(eig.eigenvalues()[a]>1e-20*eig.eigenvalues()[1])inverse[a]=1./eig.eigenvalues()[a];
    Eigen::Matrix<double,2,Eigen::Dynamic> coefficients=(eig.eigenvectors()*inverse.asDiagonal()*eig.eigenvectors().transpose())*offsets/scale;
    x[i].reserve(k+1);y[i].reserve(k+1);x[i].emplace_back(i,i,-coefficients.row(0).sum());y[i].emplace_back(i,i,-coefficients.row(1).sum());
    for(int q=0;q<k;++q){x[i].emplace_back(i,out.neighbors(i,q),coefficients(0,q));y[i].emplace_back(i,out.neighbors(i,q),coefficients(1,q));}}
  std::vector<Eigen::Triplet<double>> tx,ty;tx.reserve(n*(k+1));ty.reserve(n*(k+1));
  for(int i=0;i<n;++i){tx.insert(tx.end(),x[i].begin(),x[i].end());ty.insert(ty.end(),y[i].begin(),y[i].end());}
  out.gradX.resize(n,n);out.gradY.resize(n,n);out.gradX.setFromTriplets(tx.begin(),tx.end());out.gradY.setFromTriplets(ty.begin(),ty.end());out.gradX.prune(0.);out.gradY.prune(0.);
}
} // namespace
void validate_points(const Matrix& points) {
  if(points.cols()!=3||points.rows()<3||points.rows()>std::numeric_limits<int>::max()||!points.allFinite())throw std::invalid_argument("points must be finite (N,3), N>=3");
}
Matrix normalize_normals(const Matrix& input,int n) {
  if(input.rows()!=n||input.cols()!=3||!input.allFinite())throw std::invalid_argument("normals must be finite (N,3)");
  Matrix output=input;for(int i=0;i<n;++i){double scale=output.row(i).cwiseAbs().maxCoeff();if(scale==0)throw std::invalid_argument("normals must be nonzero");output.row(i)/=scale;output.row(i).normalize();}return output;
}
Matrix estimate_normals(const Matrix& points,int k,int workers,const std::string& backend) {
  validate_points(points);if(k<2)throw std::invalid_argument("normal k must be >=2");
  auto data=std::make_shared<Matrix>(points);auto index=make_neighbor_index(data,backend);
  auto nn=query_neighbors(*index,*data,k,workers);return pca(points,nn,k,workers);
}
Matrix bilateral_normals(const Matrix& points,const Matrix& input,int k,int iterations,double sx,double sa,int workers,const std::string& backend) {
  validate_points(points);auto normals=normalize_normals(input,points.rows());
  if(k<2||iterations<0||!std::isfinite(sa)||sa<=0||sa>90||!std::isfinite(sx)||sx==0)throw std::invalid_argument("invalid bilateral filter settings");
  if(iterations==0)return normals;auto data=std::make_shared<Matrix>(points);auto index=make_neighbor_index(data,backend);
  auto nn=query_neighbors(*index,*data,std::max(6,k),workers);if(sx<0)sx=2*spacing(nn);
  return filter(normals,nn,k,iterations,sx,sa,workers);
}
Matrix tangent_embedding(const Matrix& points,const Matrix& input,double alpha) {
  validate_points(points);auto normals=normalize_normals(input,points.rows());
  if(!std::isfinite(alpha)||alpha<0)throw std::invalid_argument("alpha must be finite and nonnegative");
  Matrix embedded(points.rows(),8);Vec3 center=.5*points.colwise().minCoeff().transpose()+.5*points.colwise().maxCoeff().transpose();double s=std::sqrt(alpha);
  for(int i=0;i<points.rows();++i){embedded.block(i,0,1,3)=points.row(i)-center.transpose();double a=normals(i,0),b=normals(i,1),c=normals(i,2);
    embedded(i,3)=s*(a*a-b*b)/2.;embedded(i,4)=s*(a*a+b*b-2*c*c)/std::sqrt(12.);embedded(i,5)=s*a*b;embedded(i,6)=s*a*c;embedded(i,7)=s*b*c;}
  if(!embedded.allFinite())throw std::invalid_argument("rescale points/alpha to avoid embedding overflow");return embedded;
}
std::shared_ptr<Result> build(const Matrix& points,const Indices& faces,const Matrix& normals,const Options& options) {
  validate_points(points);thread_count(options.workers);
  if(faces.cols()!=3)throw std::invalid_argument("faces must be (F,3)");
  for(int f=0;f<faces.rows();++f)for(int a=0;a<3;++a)if(faces(f,a)<0||faces(f,a)>=points.rows()||faces(f,a)==faces(f,(a+1)%3))throw std::invalid_argument("invalid face indices");
  if(options.n_neighbors<2||options.normal_neighbors<2||options.normal_filter_neighbors<2||options.normal_filter_iterations<0||
     !std::isfinite(options.alpha)||options.alpha< -1.||!std::isfinite(options.sigma_spatial)||options.sigma_spatial==0||
     !std::isfinite(options.sigma_angle)||options.sigma_angle<=0||options.sigma_angle>90||
     !std::isfinite(options.mollify_factor)||options.mollify_factor<0||!std::isfinite(options.degeneracy_tolerance)||options.degeneracy_tolerance<=0||options.degeneracy_tolerance>=1||
     (options.isolated_policy!="error"&&options.isolated_policy!="zero"))throw std::invalid_argument("invalid native pipeline options");
  auto out=std::make_shared<Result>();out->points=points;auto total=Clock::now(),start=total;
  std::shared_ptr<const Matrix> spatial(out,&out->points);auto spatial_index=make_neighbor_index(spatial,options.neighbor_backend);
  out->timings_ms["spatial_index"]=elapsed(start);start=Clock::now();
  int spatial_k=std::max({6,normals.rows()?0:options.normal_neighbors,options.normal_filter_iterations?options.normal_filter_neighbors:0});
  auto nn=query_neighbors(*spatial_index,*spatial,spatial_k,options.workers);out->h=spacing(nn);
  out->timings_ms["spatial_query"]=elapsed(start);start=Clock::now();
  if(normals.rows())out->normals=normalize_normals(normals,points.rows());
  else if(faces.rows())out->normals=mesh_normals_native(points,faces,nn,options.normal_neighbors,options.workers);
  else out->normals=pca(points,nn,options.normal_neighbors,options.workers);
  out->timings_ms["normal_estimation"]=elapsed(start);start=Clock::now();
  if(options.normal_filter_iterations)out->normals=filter(out->normals,nn,options.normal_filter_neighbors,options.normal_filter_iterations,
      options.sigma_spatial<0?2*out->h:options.sigma_spatial,options.sigma_angle,options.workers);
  out->timings_ms["normal_filter"]=elapsed(start);nn=Neighborhoods{};spatial_index.reset();spatial.reset();start=Clock::now();
  out->alpha=options.alpha<0?out->h*out->h:options.alpha;
  auto embedded=std::make_shared<Matrix>(tangent_embedding(points,out->normals,out->alpha));
  auto lifted_index=make_neighbor_index(embedded,options.neighbor_backend);out->timings_ms["lifted_index"]=elapsed(start);start=Clock::now();
  out->neighbors=query_neighbors(*lifted_index,*embedded,options.n_neighbors,options.workers).indices;
  out->timings_ms["lifted_query"]=elapsed(start);lifted_index.reset();embedded.reset();spatial_index.reset();spatial.reset();
  start=Clock::now();out->frames=frames_for(out->normals);triangulate(*out,options.degeneracy_tolerance,options.workers);
  out->timings_ms["triangulation"]=elapsed(start);start=Clock::now();tufted(*out,options);
  out->timings_ms["tufted"]=elapsed(start);out->workers=options.workers;
  out->timings_ms["gradients"]=0.;out->timings_ms["total"]=elapsed(total);return out;
}
void compute_gradients(Result& result) {
  std::lock_guard<std::mutex> guard(result.gradient_mutex);
  if(result.gradients_ready)return;
  auto start=Clock::now();gradients(result,result.workers);result.gradients_ready=true;
  result.timings_ms["gradients"]=elapsed(start);result.timings_ms["total"]+=result.timings_ms["gradients"];
}
} // namespace tl
