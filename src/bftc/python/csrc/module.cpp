#include "binding/bindings.h"

PYBIND11_MODULE(_C, m) {
  bftc::python::bind_enums(m);
  bftc::python::bind_options(m);
  bftc::python::bind_package(m);
  bftc::python::bind_reports(m);
  bftc::python::bind_ops(m);
  bftc::python::bind_io(m);
}
