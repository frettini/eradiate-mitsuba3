#pragma once

#include <mitsuba/core/object.h>
#include <mitsuba/render/fwd.h>
#include <mitsuba/render/interaction.h>
#include <drjit/tensor.h>

#if !defined(__GNUC__) && !defined(__clang__)
#  include <array>
#  include <mutex>
#endif

NAMESPACE_BEGIN(mitsuba)

/**
 * \brief One segment of a light path and the event that ends it.
 *
 * A segment is a whole free flight, from the previous event (or the path's
 * start) to the next one, in world coordinates: periodic box crossings don't
 * split it. It ends with at most one event: a medium interaction (\c mei
 * valid), a surface interaction (\c si valid and <tt>si.t < mei.t</tt>), or
 * none (escape, or path killed at a box crossing). \c si.t and \c mei.t are
 * measured from the flight's last box crossing.
 */
template <typename Float, typename Spectrum>
struct PathEvent {
    MI_IMPORT_RENDER_BASIC_TYPES()
    using SurfaceInteraction3f = typename RenderAliases::SurfaceInteraction3f;
    using MediumInteraction3f  = typename RenderAliases::MediumInteraction3f;

    /// Free flight in world coordinates, \c maxt is its length.
    Ray3f segment;

    /// Surface interaction ending the segment. Not necessarily valid.
    SurfaceInteraction3f si;

    /// Medium interaction ending the segment. Not necessarily valid.
    MediumInteraction3f mei;

    /// Throughput carried along the segment and arriving at the event.
    Spectrum throughput_in;

    /// Throughput leaving the event, equal to \c throughput_in when there is no event.
    Spectrum throughput_out;

    /// Number of (non-null) scattering events before this segment.
    UInt32 depth;

    DRJIT_STRUCT(PathEvent, segment, si, mei, throughput_in, throughput_out, depth)
};

/// Accumulator properties.
enum class AccumulatorFlags : uint32_t {
    Empty   = 0x0,

    /// Records the event ending a segment (filter state after the event). Exclusive to \c Segment.
    Event   = 0x1,

    /// Records the segment (filter state before its end event). Exclusive to \c Event.
    Segment = 0x2,
};

MI_DECLARE_ENUM_OPERATORS(AccumulatorFlags)

/**
 * \brief Abstract base class for accumulators.
 *
 * An accumulator records a quantity along the light paths into its tensor.
 * The integrator calls \ref accumulate once per path segment; \ref develop
 * returns the result normalised by the number of paths.
 *
 * Accumulators are called on scalar pointers only (no vcall).
 */
template <typename Float, typename Spectrum>
class MI_EXPORT_LIB Accumulator : public JitObject<Accumulator<Float, Spectrum>> {
public:
    MI_IMPORT_TYPES(Scene)

    ~Accumulator();

    /// Called by the scene when it is loaded.
    virtual void set_scene(const Scene *scene);

    /**
     * \brief Record one path event if <tt>min_depth <= ev.depth < max_depth</tt>.
     *
     * \param ev      The path segment and its end event.
     * \param weight  Weight of the NEE connection to a sensor, 1 when the
     *                event is not connected to a sensor.
     * \param active  Lanes to accumulate.
     */
    void accumulate(const PathEvent &ev, const Spectrum &weight, Mask active) {
        active &= ev.depth >= m_min_depth && ev.depth < m_max_depth;
        accumulate_impl(ev, weight, active);
    }

    /// Return the accumulated data divided by the number of paths (zeros if
    /// no path was traced).
    virtual TensorXf develop() const;

    /// Reset the accumulated data and the path count to zero.
    virtual void clear();

    /// Called by the integrator with the number of paths it traced.
    void add_paths(uint32_t n) { m_n_paths += n; }

    /// Number of paths accumulated since the last \ref clear.
    uint32_t n_paths() const { return m_n_paths; }

    /// \ref AccumulatorFlags of this accumulator.
    uint32_t flags() const { return m_flags; }

    /// Smallest depth recorded.
    uint32_t min_depth() const { return m_min_depth; }

    /// Depth recorded up to (excluded), 2^32 - 1 if infinite.
    uint32_t max_depth() const { return m_max_depth; }

    /// Light path expression of what this accumulator records.
    const std::string &lpe() const { return m_lpe; }

    void traverse(TraversalCallback *cb) override;

    MI_DECLARE_PLUGIN_BASE_CLASS(Accumulator)

protected:
    Accumulator(const Properties &props);

    /// Record one path event, called by \ref accumulate on the lanes in the depth range.
    virtual void accumulate_impl(const PathEvent &ev, const Spectrum &weight,
                                 Mask active) = 0;

    /// Allocate zero-initialised storage of the given shape.
    void init_data(std::initializer_list<size_t> shape);

    /// Thread-safe <tt>m_data[idx] += value</tt>.
    void put(const Float &value, const UInt32 &idx, const Mask &active);

protected:
    // Note: we've kept the data in the parent as it is shared by all children.
    // Can be moved to the children if the different Accumulators need different
    // data formats.
    TensorXf m_data;

    /// Number of paths traced, set by the integrator. One render traces
    /// \c spp paths, which is a \c uint32_t.
    uint32_t m_n_paths = 0;

    /// \ref AccumulatorFlags, \c Event unless set by the plugin.
    uint32_t m_flags;

    uint32_t m_min_depth;
    uint32_t m_max_depth;
    std::string m_lpe;

#if !defined(__GNUC__) && !defined(__clang__)
private:
    // Fallback for compilers without __atomic builtins (MSVC): striped locks,
    // each on its own cache line. Replace with std::atomic_ref under C++20.
    static constexpr size_t kStripes = 64;
    struct alignas(64) PaddedMutex { std::mutex m; };
    std::array<PaddedMutex, kStripes> m_mutexes;
#endif
};

MI_EXTERN_CLASS(Accumulator)
NAMESPACE_END(mitsuba)
