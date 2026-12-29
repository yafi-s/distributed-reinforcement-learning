#include "group.hpp"
#include <pybind11/pybind11.h>
#include <pybind11/stl.h>

namespace py = pybind11;
using namespace hedge;

PYBIND11_MODULE(_switch, m) {
    py::enum_<Mode>(m, "Mode")
        .value("uniform", Mode::uniform)
        .value("replica", Mode::replica)
        .value("race", Mode::race)
        .value("audit", Mode::audit);
    py::enum_<Status>(m, "Status")
        .value("accepted", Status::accepted)
        .value("ignored", Status::ignored)
        .value("stale", Status::stale)
        .value("duplicate", Status::duplicate)
        .value("unknown", Status::unknown)
        .value("failed", Status::failed)
        .value("conflict", Status::conflict);
    py::class_<Ticket>(m, "Ticket")
        .def(py::init<Id, Id, Index, Index, Index>())
        .def_readonly("version", &Ticket::version)
        .def_readonly("group", &Ticket::group)
        .def_readonly("slot", &Ticket::slot)
        .def_readonly("attempt", &Ticket::attempt)
        .def_readonly("worker", &Ticket::worker);
    py::class_<Group>(m, "Group")
        .def(py::init<Id, Id, Mode, const std::vector<Index> &, std::vector<Index>, Id, Index,
                      Index>(),
             py::arg("version"), py::arg("group"), py::arg("mode"), py::arg("planned"),
             py::arg("order"), py::arg("delay_us"), py::arg("max_attempts") = 3,
             py::arg("spare") = 1)
        .def("assign", &Group::assign)
        .def("resolve", &Group::resolve)
        .def("cancel", &Group::cancel)
        .def("next_hedge", &Group::next_hedge)
        .def_property_readonly("done", &Group::done)
        .def_property_readonly("impossible", &Group::impossible)
        .def_property_readonly("drained", &Group::drained)
        .def_property_readonly("early", &Group::early);
}
