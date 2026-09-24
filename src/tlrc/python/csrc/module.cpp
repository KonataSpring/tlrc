#include "binding/bindings.h"

PYBIND11_MODULE(_C, m) {
  tlrc::python::bind_enums(m);
  tlrc::python::bind_options(m);
  tlrc::python::bind_package(m);
  tlrc::python::bind_reports(m);
  tlrc::python::bind_ops(m);
  tlrc::python::bind_io(m);
}
