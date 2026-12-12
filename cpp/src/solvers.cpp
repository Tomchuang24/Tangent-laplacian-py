#include "tangent_laplacian/core.h"
#include <Eigen/Eigenvalues>
#include <Eigen/QR>
#include <Eigen/SparseCholesky>
#include <algorithm>
#include <cmath>
#include <queue>
#include <random>
#include <stdexcept>

namespace tl {
namespace {
int components(const Sparse& L) {
  int count=0;std::vector<char> seen(L.rows(),0);std::queue<int> pending;
  for(int root=0;root<L.rows();++root)if(!seen[root]){
    seen[root]=1;pending.push(root);count++;
    while(!pending.empty()){int i=pending.front();pending.pop();
      for(Sparse::InnerIterator it(L,i);it;++it)if(it.value()!=0&&!seen[it.row()]){seen[it.row()]=1;pending.push(static_cast<int>(it.row()));}}
  }return count;
}
Eigen::MatrixXd orthonormal(const Eigen::MatrixXd& x) {
  Eigen::HouseholderQR<Eigen::MatrixXd> qr(x);
  return qr.householderQ()*Eigen::MatrixXd::Identity(x.rows(),x.cols());
}
void finite_sparse(const Sparse& A) {
  if(A.rows()!=A.cols()||A.rows()==0)throw std::invalid_argument("operator must be nonempty and square");
  for(int c=0;c<A.outerSize();++c)for(Sparse::InnerIterator it(A,c);it;++it)
    if(!std::isfinite(it.value()))throw std::invalid_argument("operator contains nonfinite entries");
}
}
std::pair<Vector,Matrix> spectrum(const Sparse& L,const Vector& mass,int requested) {
  finite_sparse(L);const int n=static_cast<int>(L.rows());
  if(requested<0||mass.size()!=n||!mass.allFinite()||(mass.array()<=0).any())throw std::invalid_argument("invalid spectrum size or mass");
  int k=std::min(n,requested);if(k==0)return {Vector(0),Matrix(n,0)};
  int nc=components(L);if(k<nc)throw std::invalid_argument("k_eig is smaller than the number of connected components");
  if(k>=n&&n>512)throw std::invalid_argument("full eigenbasis is limited to N<=512; choose k_eig<N");
  Vector inverse=mass.array().sqrt().inverse();Sparse A=L;
  for(int c=0;c<A.outerSize();++c)for(Sparse::InnerIterator it(A,c);it;++it)it.valueRef()*=inverse[it.row()]*inverse[it.col()];
  double scale=0.;for(int i=0;i<n;++i)scale=std::max(scale,std::abs(A.coeff(i,i)));
  if(scale<=0)scale=1.;A/=scale;
  Vector values;Eigen::MatrixXd vectors;
  if(n<=256||k>=n) {
    Eigen::SelfAdjointEigenSolver<Eigen::MatrixXd> eig{Eigen::MatrixXd(A)};
    if(eig.info()!=Eigen::Success)throw std::runtime_error("dense native eigensolve failed");
    values=eig.eigenvalues().head(k);vectors=eig.eigenvectors().leftCols(k);
  } else {
    const int block=std::min(n-1,std::max(k+16,k+std::min(k,64)));
    Sparse shifted=A;for(int i=0;i<n;++i)shifted.coeffRef(i,i)+=1e-4;shifted.makeCompressed();
    Eigen::SimplicialLDLT<Sparse> solve;solve.compute(shifted);
    if(solve.info()!=Eigen::Success||(solve.vectorD().array()<=0).any())throw std::runtime_error("native spectrum factorization failed");
    std::mt19937 random(0);std::normal_distribution<double> normal;
    Eigen::MatrixXd Q(n,block);for(int c=0;c<block;++c)for(int r=0;r<n;++r)Q(r,c)=normal(random);
    Q=orthonormal(Q);bool converged=false;
    for(int iteration=0;iteration<500;++iteration){
      Eigen::MatrixXd Y=solve.solve(Q);if(!Y.allFinite())throw std::runtime_error("nonfinite native inverse iteration");
      Q=orthonormal(Y);Eigen::MatrixXd AQ=A*Q;Eigen::MatrixXd rayleigh=Q.transpose()*AQ;
      rayleigh=(.5*(rayleigh+rayleigh.transpose())).eval();Eigen::SelfAdjointEigenSolver<Eigen::MatrixXd> eig(rayleigh);
      if(eig.info()!=Eigen::Success)throw std::runtime_error("native Rayleigh-Ritz solve failed");
      values=eig.eigenvalues().head(k);vectors=Q*eig.eigenvectors().leftCols(k);
      Eigen::MatrixXd residual=A*vectors-vectors*values.asDiagonal();
      if(residual.colwise().norm().maxCoeff()<1e-11){converged=true;break;}
      Q=(Q*eig.eigenvectors()).eval();
    }
    if(!converged)throw std::runtime_error("native sparse spectrum did not converge; use backend='scipy' for this eigensolve");
  }
  if(values.minCoeff()< -1e-8)throw std::runtime_error("tufted Laplacian has a significantly negative eigenvalue");
  values=(values.array().max(0.)*scale).matrix();
  vectors=inverse.asDiagonal()*vectors;
  for(int c=0;c<k;++c){Eigen::Index row;vectors.col(c).cwiseAbs().maxCoeff(&row);if(vectors(row,c)<0)vectors.col(c)*=-1;}
  return {values,Matrix(vectors)};
}
Matrix diffuse(const Sparse& L,const Sparse& M,const Matrix& input,double time,int steps) {
  finite_sparse(L);finite_sparse(M);
  if(L.rows()!=M.rows()||input.rows()!=L.rows()||!input.allFinite()||!std::isfinite(time)||time<0||steps<1)
    throw std::invalid_argument("invalid diffusion input or settings");
  Matrix values=input;if(time==0)return values;
  Sparse system=M+(time/steps)*L;Eigen::SimplicialLDLT<Sparse> solver;solver.compute(system);
  if(solver.info()!=Eigen::Success||(solver.vectorD().array()<=0).any())throw std::runtime_error("diffusion factorization failed");
  for(int i=0;i<steps;++i){Eigen::MatrixXd rhs=M*values;values=solver.solve(rhs);
    if(solver.info()!=Eigen::Success||!values.allFinite())throw std::runtime_error("native diffusion solve failed");
    double residual=(system*values-rhs).norm()/std::max(rhs.norm(),1e-300);
    if(residual>1e-8)throw std::runtime_error("native diffusion residual is too large");}
  return values;
}
} // namespace tl
