#include "tangent_laplacian/core.h"
#include <pybind11/pybind11.h>
#include <pybind11/eigen.h>
#include <pybind11/numpy.h>
#include <pybind11/stl.h>
namespace py=pybind11;
PYBIND11_MODULE(_native,m) {
  m.doc()="Native tangent-neighborhood/tufted Laplacian pipeline";
  m.attr("version")="0.2.0";
#ifdef _OPENMP
  m.attr("openmp_enabled")=true;
#else
  m.attr("openmp_enabled")=false;
#endif
  py::class_<tl::Options>(m,"Options")
    .def(py::init<>())
    .def_readwrite("n_neighbors",&tl::Options::n_neighbors)
    .def_readwrite("normal_neighbors",&tl::Options::normal_neighbors)
    .def_readwrite("normal_filter_neighbors",&tl::Options::normal_filter_neighbors)
    .def_readwrite("normal_filter_iterations",&tl::Options::normal_filter_iterations)
    .def_readwrite("workers",&tl::Options::workers)
    .def_readwrite("alpha",&tl::Options::alpha)
    .def_readwrite("sigma_spatial",&tl::Options::sigma_spatial)
    .def_readwrite("sigma_angle",&tl::Options::sigma_angle)
    .def_readwrite("mollify_factor",&tl::Options::mollify_factor)
    .def_readwrite("degeneracy_tolerance",&tl::Options::degeneracy_tolerance)
    .def_readwrite("neighbor_backend",&tl::Options::neighbor_backend)
    .def_readwrite("isolated_policy",&tl::Options::isolated_policy);
  py::class_<tl::Result,std::shared_ptr<tl::Result>>(m,"Result")
    .def_readonly("points",&tl::Result::points)
    .def_readonly("normals",&tl::Result::normals)
    .def_readonly("neighbors",&tl::Result::neighbors)
    .def_readonly("triangles",&tl::Result::triangles)
    .def_readonly("L",&tl::Result::L)
    .def_readonly("M",&tl::Result::M)
    .def_readonly("alpha",&tl::Result::alpha)
    .def_readonly("h",&tl::Result::h)
    .def_readonly("isolated",&tl::Result::isolated)
    .def_readonly("skipped_patches",&tl::Result::skipped_patches)
    .def_property_readonly("timings_ms",[](tl::Result& result){
      std::lock_guard<std::mutex> guard(result.gradient_mutex);return result.timings_ms;})
    .def_property_readonly("frames",[](const tl::Result& result){
      py::array_t<double> out(std::vector<py::ssize_t>{static_cast<py::ssize_t>(result.frames.size()),3,3});
      auto view=out.mutable_unchecked<3>();for(size_t i=0;i<result.frames.size();++i)
        for(int a=0;a<3;++a)for(int c=0;c<3;++c)view(i,a,c)=result.frames[i](c,a);return out;})
    .def("gradients",[](tl::Result& result){
      {py::gil_scoped_release release;tl::compute_gradients(result);}
      return std::make_pair(result.gradX,result.gradY);});
  m.def("build",&tl::build,py::call_guard<py::gil_scoped_release>());
  m.def("estimate_normals",&tl::estimate_normals,py::call_guard<py::gil_scoped_release>());
  m.def("bilateral_normals",&tl::bilateral_normals,py::call_guard<py::gil_scoped_release>());
  m.def("tangent_embedding",&tl::tangent_embedding,py::call_guard<py::gil_scoped_release>());
  m.def("spectrum",&tl::spectrum,py::call_guard<py::gil_scoped_release>());
  m.def("diffuse",&tl::diffuse,py::call_guard<py::gil_scoped_release>());
  m.def("neighbor_backends",&tl::neighbor_backends);
  m.def("knn",[](const tl::Matrix& coordinates,int k,int workers,const std::string& backend){
    auto data=std::make_shared<tl::Matrix>(coordinates);auto index=tl::make_neighbor_index(data,backend);
    auto found=tl::query_neighbors(*index,*data,k,workers);return std::make_pair(found.indices,found.distances);
  },py::call_guard<py::gil_scoped_release>());
}
