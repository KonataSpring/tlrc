#include "binding/bindings.h"

PYBIND11_MODULE(_C, m) {
  tensor_nvcomp_pybind::bind_enums(m);
  tensor_nvcomp_pybind::bind_options(m);
  tensor_nvcomp_pybind::bind_package(m);
  tensor_nvcomp_pybind::bind_reports(m);
  tensor_nvcomp_pybind::bind_ops(m);
  tensor_nvcomp_pybind::bind_io(m);
}
