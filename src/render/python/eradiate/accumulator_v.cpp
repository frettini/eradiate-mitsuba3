#include <mitsuba/core/properties.h>
#include <mitsuba/render/scene.h>
#include <mitsuba/render/eradiate/accumulator.h>
#include <mitsuba/python/python.h>
#include <nanobind/stl/string.h>
#include <drjit/python.h>

MI_PY_EXPORT(PathEvent) {
    MI_PY_IMPORT_TYPES()
    auto pe = nb::class_<PathEvent>(m, "PathEvent", D(PathEvent))
        .def(nb::init<>())
        .def(nb::init<const PathEvent &>(), "other"_a, "Copy constructor")
        .def_field(PathEvent, segment,        D(PathEvent, segment))
        .def_field(PathEvent, si,             D(PathEvent, si))
        .def_field(PathEvent, mei,            D(PathEvent, mei))
        .def_field(PathEvent, throughput_in,  D(PathEvent, throughput_in))
        .def_field(PathEvent, throughput_out, D(PathEvent, throughput_out))
        .def_field(PathEvent, depth,          D(PathEvent, depth))
        .def_repr(PathEvent);

    MI_PY_DRJIT_STRUCT(pe, PathEvent, segment, si, mei, throughput_in,
                       throughput_out, depth);
}

MI_PY_EXPORT(Accumulator) {
    MI_PY_IMPORT_TYPES(Accumulator, Scene)

    auto acc = nb::class_<Accumulator, Object>(m, "Accumulator", D(Accumulator))
        .def("__repr__", &Accumulator::to_string)
        .def("set_scene", &Accumulator::set_scene, "scene"_a,
             D(Accumulator, set_scene))
        .def("accumulate", &Accumulator::accumulate, "ev"_a, "weight"_a,
             "active"_a = true, D(Accumulator, accumulate))
        .def("develop", &Accumulator::develop, D(Accumulator, develop))
        .def("n_paths", &Accumulator::n_paths, D(Accumulator, n_paths))
        .def("min_depth", &Accumulator::min_depth, D(Accumulator, min_depth))
        .def("max_depth", &Accumulator::max_depth, D(Accumulator, max_depth))
        .def("lpe", &Accumulator::lpe, D(Accumulator, lpe))
        .def("clear", &Accumulator::clear, D(Accumulator, clear));

    drjit::bind_traverse(acc);
}
