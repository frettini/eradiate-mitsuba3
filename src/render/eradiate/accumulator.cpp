#include <mitsuba/core/properties.h>
#include <mitsuba/render/eradiate/accumulator.h>
#include <mitsuba/render/eradiate/lpe.h>

NAMESPACE_BEGIN(mitsuba)

MI_VARIANT Accumulator<Float, Spectrum>::Accumulator(const Properties &props)
    : JitObject<Accumulator>(props.id()),
      m_flags(+AccumulatorFlags::Event),
      m_lpe(props.get<std::string_view>("lpe", ".*L")) {
    int min_depth = props.get<int>("min_depth", 0);
    int max_depth = props.get<int>("max_depth", -1);

    if (min_depth < 0)
        Throw("\"min_depth\" must be >= 0");
    if (max_depth < -1)
        Throw("\"max_depth\" must be set to -1 (infinite) or a value >= 0");

    m_min_depth = (uint32_t) min_depth;
    m_max_depth = (uint32_t) max_depth;

    if (m_min_depth > m_max_depth)
        Throw("\"min_depth\" must be smaller than \"max_depth\"");

    // Report syntax errors at load, the integrator compiles the pattern.
    lpe_check(m_lpe);
}

MI_VARIANT Accumulator<Float, Spectrum>::~Accumulator() { }

MI_VARIANT void Accumulator<Float, Spectrum>::set_scene(const Scene *) { }

MI_VARIANT typename Accumulator<Float, Spectrum>::TensorXf
Accumulator<Float, Spectrum>::develop() const {
    return m_n_paths ? m_data / ScalarFloat(m_n_paths) : m_data;
}

MI_VARIANT void Accumulator<Float, Spectrum>::clear() {
    using Array = typename TensorXf::Array;
    m_data = TensorXf(dr::zeros<Array>(m_data.size()), m_data.ndim(),
                      m_data.shape().data());
    m_n_paths = 0;
}

MI_VARIANT void Accumulator<Float, Spectrum>::init_data(std::initializer_list<size_t> shape) {
    using Array = typename TensorXf::Array;
    size_t size = 1;
    for (size_t s : shape)
        size *= s;
    m_data = TensorXf(dr::zeros<Array>(size), shape);
}

MI_VARIANT void Accumulator<Float, Spectrum>::put(const Float &value,
                                                  const UInt32 &idx,
                                                  const Mask &active) {
    if constexpr (!dr::is_jit_v<Float>) {
        if (!active)
            return;
#if defined(__GNUC__) || defined(__clang__)
        // Lock-free add: compare-and-swap loop, what LLVM emits for atomicrmw fadd on x86.
        // Replace with std::atomic_ref under C++20.
        ScalarFloat *ptr = m_data.array().data() + idx, old, sum;
        __atomic_load(ptr, &old, __ATOMIC_RELAXED);
        do {
            sum = old + value;
        } while (!__atomic_compare_exchange(ptr, &old, &sum, true,
                                            __ATOMIC_RELAXED, __ATOMIC_RELAXED));
#else
        std::lock_guard<std::mutex> lock(m_mutexes[idx % kStripes].m);
        m_data.array()[idx] += value;
#endif
    } else {
        dr::scatter_reduce(ReduceOp::Add, m_data.array(), value, idx, active);
    }
}

MI_VARIANT void Accumulator<Float, Spectrum>::traverse(TraversalCallback *cb) {
    cb->put("data", m_data, ParamFlags::NonDifferentiable);
    cb->put("n_paths", m_n_paths, ParamFlags::ReadOnly);
}

MI_INSTANTIATE_CLASS(Accumulator)
NAMESPACE_END(mitsuba)
