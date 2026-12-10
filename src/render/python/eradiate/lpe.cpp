#include <mitsuba/render/eradiate/lpe.h>
#include <mitsuba/python/python.h>
#include <nanobind/stl/map.h>
#include <nanobind/stl/pair.h>
#include <nanobind/stl/string.h>
#include <nanobind/stl/vector.h>

MI_PY_EXPORT(lpe) {
    nb::class_<LPETables>(m, "LPETables", D(LPETables))
        .def_ro("next_state", &LPETables::next_state, D(LPETables, next_state))
        .def_ro("accept_mask", &LPETables::accept_mask, D(LPETables, accept_mask))
        .def_ro("start_state", &LPETables::start_state, D(LPETables, start_state))
        .def_ro("n_symbols", &LPETables::n_symbols, D(LPETables, n_symbols))
        .def_ro("tagged_events", &LPETables::tagged_events, D(LPETables, tagged_events));

    m.def("lpe_compile", &lpe_compile, "patterns"_a, "reverse"_a = false,
          D(lpe_compile));
}
