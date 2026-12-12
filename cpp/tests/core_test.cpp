#include "tangent_laplacian/core.h"
#include <cmath>
#include <iostream>
#include <stdexcept>
void require(bool value,const char* message){if(!value)throw std::runtime_error(message);}
int main() {
  try {
    tl::Matrix points(9,3);int row=0;
    for(int y=0;y<3;++y)for(int x=0;x<3;++x)points.row(row++)<<x,y,0.;
    tl::Indices faces(0,3);tl::Matrix normals(9,3);normals.setZero();normals.col(2).setOnes();
    tl::Options options;options.n_neighbors=6;
    auto result=tl::build(points,faces,normals,options);
    require((result->L*tl::Vector::Ones(9)).norm()<1e-10,"row sums");
    require((result->M.diagonal().array()>0).all(),"positive mass");
    auto eigen=tl::spectrum(result->L,result->M.diagonal(),4);
    require(eigen.first[0]<1e-9,"constant eigenfunction");
    auto smoothed=tl::diffuse(result->L,result->M,tl::Matrix::Ones(9,1),.1,2);
    require((smoothed.array()-1).matrix().norm()<1e-10,"constant diffusion");
    auto coordinates=std::make_shared<tl::Matrix>(tl::tangent_embedding(points,normals,1.));
    auto kd=tl::make_neighbor_index(coordinates,"nanoflann");
    tl::register_neighbor_backend("custom_exact",[](std::shared_ptr<const tl::Matrix> x){
      return tl::make_neighbor_index(std::move(x),"bruteforce");});
    auto custom=tl::make_neighbor_index(coordinates,"custom_exact");
    require(kd->query(coordinates->row(0).data(),1)[0].second==0,"kd query");
    require(custom->query(coordinates->row(0).data(),1)[0].second==0,"registered backend");
    std::cout<<"Native core checks passed\n";return 0;
  }catch(const std::exception& e){std::cerr<<e.what()<<'\n';return 1;}
}
