#include <mitsuba/core/properties.h>
#include <mitsuba/core/ray.h>
#include <mitsuba/render/integrator.h>
#include <mitsuba/core/progress.h>
#include <mitsuba/render/bsdf.h>
#include <mitsuba/render/emitter.h>
#include <mitsuba/render/records.h>
#include <mitsuba/render/sampler.h>
#include <mitsuba/render/eradiate/accumulator.h>
#include <mitsuba/render/eradiate/path_matcher.h>
#include <mitsuba/render/medium.h>
#include <mitsuba/render/phase.h>
#include <nanothread/nanothread.h>
#include <drjit/array_traits.h>
#include <unordered_map>

NAMESPACE_BEGIN(mitsuba)

/**!

.. _integrator-paccumulator:

Particle tracer (:monosp:`paccumulator`)
----------------------------------------

.. pluginparameters::

 * - max_depth
   - |int|
   - Specifies the longest path depth in the generated output image (where -1
     corresponds to :math:`\infty`). A value of 1 will only render directly
     visible light sources. 2 will lead to single-bounce (direct-only)
     illumination, and so on. (Default: -1)

 * - rr_depth
   - |int|
   - Specifies the minimum path depth, after which the implementation will start
     to use the *russian roulette* path termination criterion. (Default: 5)

 * - hide_emitters
   - |bool|
   - Hide directly visible emitters. (Default: no, i.e. |false|)

 * - samples_per_pass
   - |bool|
   - If specified, divides the workload in successive passes with
     :paramtype:`samples_per_pass` samples per pixel.

 * - pbox_min, pbox_max
   - |point|
   - Minimum and maximum points of the periodic box: one cell of a laterally
     periodic slab, see below. (Default: none)

This integrator traces rays starting from light sources and passes each path
segment to the scene's :ref:`accumulators <sec-eradiate-accumulators>`. Their
results are read with ``develop()``, normalised by the number of paths traced.
The sensor only supplies the sampler and sample count. Use the
:ref:`nullsensor <plugin-sensor-nullsensor>` sensor when no image is needed. The
returned image is the sensor's (empty) film.

Supports participating media and their accelerated traversal with 3D
extremum structures.

**LPE**: Each accumulator records only the events or segments whose path matches its
light path expression (``lpe`` parameter, default ``.*L``: everything), e.g.
``<S,leaf>.*L`` records surface events on objects tagged ``leaf`` in the
scene's ``tags``. Patterns are written from the camera to the light (``C ...
L``), although paths are traced from the light. A pattern starts at the
recorded event (or segment start) and goes back to the emitter. Periodic
boundary crossings are not events: a path that re-enters the box from the
opposite face keeps its events unchanged.
See :ref:`sec-user-guide-lpe` for events, tags and syntax.

**Periodic box**: ``pbox_min`` and ``pbox_max`` enclose one repetition of the
periodic box, which extends infinitely on laterally, and is bounded vertically
by ``pbox_min.z <= z <= pbox_max.z``. Only repeats the surfaces inside the slabs.
Participating media are always queried at world position, use ``repeat`` or
wrapping texture to apply periodicity on media. Similarly, accumulators also
receive world positions, and a segment is a whole free flight, not cut at the
box's faces. There are no checks for objects overlapping the
periodic box. For correctness, ensure that objects are contained within it.

Note that unlike sensor-based integrators such as :ref:`path <integrator-path>`,
it is not possible to divide the workload in image-space tiles. The
:paramtype:`samples_per_pass` parameter allows splitting work in successive
passes of the given sample count per pixel. It is particularly useful in
wavefront mode.

Multiple channels simulation with participating media is not supported.

.. tabs::
    .. code-tab::  xml

        <scene version="3.0.0">
        <string name="tags" value="leaf:leaf_bsdf"/>
        <integrator type="paccumulator">
            <integer name="max_depth" value="8"/>
            <vector name="pbox_min" value="-1.0, -1.0, -1.0"/>
            <vector name="pbox_max" value=" 1.0,  1.0,  1.0"/>
        </integrator>
        <accumulator type="count" id="count">
            <integer name="min_depth" value="1"/>
            <string name="lpe" value="&lt;S,leaf&gt;.*L"/>
            <vector name="pbox_min" value="-1.0, -1.0, -1.0"/>
            <vector name="pbox_max" value=" 1.0,  1.0,  1.0"/>
        </accumulator>
        <!-- ... shapes, BSDF with id="leaf_bsdf", emitters -->
        </scene>

    .. code-tab:: python

        'tags': 'leaf:leaf_bsdf',
        'integrator':{
            'type': 'paccumulator',
            'max_depth': 8,
            'pbox_min': [-1.,-1.,-1.],
            'pbox_max': [ 1., 1., 1.],
        },
        'count': {'type': 'count', 'min_depth': 1, 'lpe': '<S,leaf>.*L',
                  'pbox_min': [-1.,-1.,-1.], 'pbox_max': [ 1., 1., 1.]},

 */


template <typename Float, typename Spectrum>
class VolumeIntegrator : public Integrator<Float, Spectrum> {
public:
    MI_IMPORT_BASE(Integrator, should_stop, aov_names, m_stop, m_timeout,
                    m_render_timer, m_hide_emitters)
    MI_IMPORT_TYPES(Scene, Sensor, Film, BSDF, BSDFPtr, ImageBlock, Sampler,
                     EmitterPtr)
    using PathMatcher = PathMatcher<Float, Spectrum>;

    /// Trace one light path per lane and pass its segments to the accumulators.
    virtual void sample(Scene *scene, Sensor *sensor,
        Sampler *sampler) = 0 ;

    // =========================================================================
    //! @{ \name Integrator interface implementation
    // =========================================================================

    TensorXf render(Scene *scene,
        Sensor *sensor,
        UInt32 seed = 0,
        uint32_t spp = 0,
        bool develop = true,
        bool evaluate = true) override {

        ScopedPhase sp(ProfilerPhase::Render);
        m_stop = false;

        Film *film = sensor->film();
        film->clear();

        auto &accumulators = scene->accumulators();
        std::vector<std::string> patterns;
        for (auto &acc : accumulators) {
            patterns.push_back(acc->lpe());
            acc->clear();
        }

        // Compile the patterns if they changed since the last render.
        if (patterns != m_patterns) {
            m_matcher = PathMatcher(patterns, /* reverse = */ true);
            m_patterns = std::move(patterns);
        }
        m_matcher.bind(scene->tag_names());

        // Potentially adjust the number of samples per pixel if spp != 0
        Sampler *sampler = sensor->sampler();
        if (spp)
            sampler->set_sample_count(spp);
        spp = sampler->sample_count();

        // Figure out how to divide up samples into passes, if needed
        uint32_t spp_per_pass = (m_samples_per_pass == (uint32_t) -1)
                                    ? spp
                                    : std::min(m_samples_per_pass, spp);

        if ((spp % spp_per_pass) != 0)
            Throw("sample_count (%d) must be a multiple of samples_per_pass (%d).",
                spp, spp_per_pass);

        uint32_t n_passes = spp / spp_per_pass;


        size_t samples_per_pass = (size_t) spp_per_pass;

        std::vector<std::string> aovs = aov_names();
        if (!aovs.empty())
            Throw("AOVs are not supported in the VolumeIntegrator!");
        film->prepare(aovs);

        // Special case: no emitters present in the scene.
        if (unlikely(scene->emitters().empty())) {
            Log(Info, "Rendering finished (no emitters found, returning black image).");
            TensorXf result;
            if (develop) {
                result = film->develop();
                dr::schedule(result);
            } else {
                film->schedule_storage();
            }
            return result;
        }

        /* Medium::sample_real_interaction only returns the weight of a whole
           free flight. This weight is 1 up to the real collision for the hero
           wavelength, and can be accounted for correctly for sensors that
           accumulate along the path, but won't be correct for other channels.
           Multiple channels with media are therefore not supported */
        if constexpr (dr::size_v<UnpolarizedSpectrum> > 1) {
            bool has_media = false;
            for (const auto &shape : scene->shapes())
                has_media |= shape->is_medium_transition();
            for (const auto &emitter : scene->emitters())
                has_media |= emitter->medium() != nullptr;
            if (has_media)
                Throw("Participating media are only supported in "
                      "single-channel (mono) variants.");
        }

        TensorXf result;
        size_t n_paths = 0;
        if constexpr (!dr::is_jit_v<Float>) {
            size_t n_threads = (uint32_t) (pool_size() + 1);

            Log(Info, "Starting render job (%u sample%s,%s %u thread%s)",
                spp, spp == 1 ? "" : "s",
                n_passes > 1 ? tfm::format(" %d passes,", n_passes) : "", n_threads,
                n_threads == 1 ? "" : "s");

            if (m_timeout > 0.f)
                Log(Info, "Timeout specified: %.2f seconds.", m_timeout);

            // Split up all samples between threads
            size_t grain_size =
                std::max(samples_per_pass / (4 * n_threads), (size_t) 1);

            std::mutex mutex;
            ref<ProgressReporter> progress = new ProgressReporter("Rendering");

            size_t total_samples = samples_per_pass * n_passes;

            seed *= (uint32_t) total_samples / (uint32_t) grain_size;
            std::atomic<size_t> samples_done(0);

            // Start the render timer (used for timeouts & log messages)
            m_render_timer.reset();
            dr::parallel_for(
                dr::blocked_range<size_t>(0, total_samples, grain_size),
                [&](const dr::blocked_range<size_t> &range) {

                    // Fork a non-overlapping sampler for the current worker
                    ref<Sampler> sampler = sensor->sampler()->clone();

                    sampler->seed(seed +
                                (uint32_t) range.begin() / (uint32_t) grain_size);

                    size_t ctr = 0;
                    for (auto i = range.begin(); i != range.end() && !should_stop(); ++i) {
                        sample(scene, sensor, sampler);
                        sampler->advance();

                        ctr++;
                        if (ctr > 10000) {
                            std::lock_guard<std::mutex> lock(mutex);
                            samples_done += ctr;
                            ctr = 0;
                            progress->update(samples_done / (ScalarFloat) total_samples);
                        }
                    }
                    samples_done += ctr;
                }
            );
            n_paths = samples_done;

            if (develop)
                result = film->develop();
        } else {
            if (n_passes > 1 && !evaluate) {
                Log(Warn, "render(): forcing 'evaluate=true' since multi-pass "
                        "rendering was requested.");
                evaluate = true;
            }

            constexpr size_t wavefront_size_limit = 0xffffffffu;
            if (samples_per_pass > wavefront_size_limit) {
                spp_per_pass /=
                    (uint32_t)((samples_per_pass + wavefront_size_limit - 1) /
                            wavefront_size_limit);
                n_passes = spp / spp_per_pass;
                samples_per_pass = (size_t) spp_per_pass;

                Log(Warn,
                    "The requested rendering task involves %zu Monte Carlo "
                    "samples, which exceeds the upper limit of 2^32 = 4294967296 "
                    "for this variant. Mitsuba will instead split the rendering "
                    "task into %zu smaller passes to avoid exceeding the limits.",
                    samples_per_pass, n_passes);
            }

            Log(Info, "Starting render job (%u sample%s%s)",
                spp, spp == 1 ? "" : "s",
                n_passes > 1 ? tfm::format(", %u passes", n_passes) : "");

            // Inform the sampler about the passes (needed in vectorized modes)
            sampler->set_samples_per_wavefront(spp_per_pass);

            // Seed the underlying random number generators, if applicable
            sampler->seed(seed, (uint32_t) samples_per_pass);

            Timer timer;
            n_paths = samples_per_pass * n_passes;
            for (size_t i = 0; i < n_passes; i++) {
                sample(scene, sensor, sampler);

                if (n_passes > 1) {
                    sampler->advance(); // Will trigger a kernel launch of size 1
                    sampler->schedule_state();
                }
            }

            if (develop) {
                result = film->develop();
                dr::schedule(result);
            } else {
                film->schedule_storage();
            }

            if (evaluate) {
                dr::eval();

                if (n_passes == 1 && jit_flag(JitFlag::VCallRecord) &&
                    jit_flag(JitFlag::LoopRecord)) {
                    Log(Info, "Code generation finished. (took %s)",
                        util::time_string((float) timer.value(), true));

                    /* Separate computation graph recording from the actual
                    rendering time in single-pass mode */
                    m_render_timer.reset();
                }

                dr::sync_thread();
            }
        }

        for (auto &acc : accumulators)
            acc->add_paths((uint32_t) n_paths);

        if (!m_stop && (evaluate || !dr::is_jit_v<Float>))
            Log(Info, "Rendering finished. (took %s)",
                util::time_string((float) m_render_timer.value(), true));

        return result;
    }

    //! @}
    // =========================================================================

    protected:
    /// Create an integrator
    VolumeIntegrator(const Properties &props) : Base(props) {

        m_samples_per_pass = props.get<uint32_t>("samples_per_pass", (uint32_t) -1);

        int rr_depth = props.get<int>("rr_depth", 5);
        if (rr_depth <= 0)
            Throw("\"rr_depth\" must be set to a value greater than zero!");

        m_rr_depth = (uint32_t) rr_depth;

        int max_depth = props.get<int>("max_depth", -1);
        if (max_depth < 0 && max_depth != -1)
            Throw("\"max_depth\" must be set to -1 (infinite) or a value >= 0");

        m_max_depth = (uint32_t) max_depth;

        m_matcher = PathMatcher(m_patterns, /* reverse = */ true);
    };

    /// Virtual destructor
    virtual ~VolumeIntegrator() {};

    MI_DECLARE_CLASS(VolumeIntegrator)
    protected:
    /**
    * \brief Number of samples to compute for each pass over the image blocks.
    *
    * Must be a multiple of the total sample count per pixel.
    * If set to (size_t) -1, all the work is done in a single pass (default).
    */
    uint32_t m_samples_per_pass;

    /**
    * Longest visualized path depth (\c -1 = infinite).
    * A value of \c 1 will visualize only directly visible light sources.
    * \c 2 will lead to single-bounce (direct-only) illumination, and so on.
    */
    uint32_t m_max_depth;

    /// Depth to begin using russian roulette
    uint32_t m_rr_depth;

    /// Patterns of the last rendered scene's accumulators.
    std::vector<std::string> m_patterns;

    /// Automaton of \c m_patterns (bit \c i is accumulator \c i).
    PathMatcher m_matcher;
};

// MI_EXTERN_CLASS(VolumeIntegrator)
// MI_INSTANTIATE_CLASS(VolumeIntegrator)


template <typename Float, typename Spectrum>
class ParticleAccumulatorIntegrator final : public VolumeIntegrator<Float, Spectrum> {
public:
    MI_IMPORT_BASE(VolumeIntegrator, m_samples_per_pass, m_hide_emitters,
                    m_rr_depth, m_max_depth, m_matcher)
    MI_IMPORT_TYPES(Scene, Sensor, Film, Sampler, ImageBlock, Emitter,
                    EmitterPtr, BSDF, BSDFPtr, Shape, ShapePtr, Medium, MediumPtr,
                    PhaseFunctionContext, PhaseFunctionPtr)

    ParticleAccumulatorIntegrator(const Properties &props) : Base(props) {

         if (props.has_property("pbox_min") && props.has_property("pbox_max")){
            ScalarPoint3f bbox_min = props.get<ScalarPoint3f>("pbox_min");
            ScalarPoint3f bbox_max = props.get<ScalarPoint3f>("pbox_max");
            m_pbox = ScalarBoundingBox3f(bbox_min, bbox_max);
        }
    }

    void traverse(TraversalCallback *callback) override {
        Base::traverse(callback);
        callback->put("max_depth", m_max_depth, +ParamFlags::NonDifferentiable);
    }

    void sample(Scene *scene, Sensor *sensor, Sampler *sampler) override {
        // Primary & further bounces illumination
        auto [ray, throughput, medium] = prepare_ray(scene, sensor, sampler);

        Float throughput_max = dr::max(unpolarized_spectrum(throughput));
        Mask active = throughput_max != 0.f;

        trace_light_ray(ray, scene, sampler, medium, throughput, active);
    }

    /// Samples a ray from a random emitter in the scene.
    std::tuple<Ray3f, Spectrum, MediumPtr> prepare_ray(const Scene *scene,
                                           const Sensor *sensor,
                                           Sampler *sampler) const {
        Float time = sensor->shutter_open();
        if (sensor->shutter_open_time() > 0)
            time += sampler->next_1d() * sensor->shutter_open_time();

        // Prepare random samples.
        Float wavelength_sample  = sampler->next_1d();
        Point2f direction_sample = sampler->next_2d(),
                position_sample  = sampler->next_2d();

        // Sample one ray from an emitter in the scene.
        auto [ray, ray_weight, emitter] = scene->sample_emitter_ray(
            time, wavelength_sample, direction_sample, position_sample);
        MediumPtr medium = emitter->medium();
        return { ray, ray_weight, medium };
    }

    /**
     * Intersects the given ray with the scene and recursively trace using
     * BSDF sampling. The given `throughput` should account for emitted
     * radiance from the sampled light source, wavelengths sampling weights,
     * etc. At each interaction, we attempt to connect to the sensor and add
     * the current radiance to the given `block`.
     *
     * Note: this will *not* account for directly visible emitters, since
     * they require a direct connection from the emitter to the sensor. See
     * \ref sample_visible_emitters.
     *
     * \return The radiance along the ray and an alpha value.
     */
    std::pair<Spectrum, Float>
    trace_light_ray(Ray3f ray, Scene *scene, Sampler *sampler,
                    MediumPtr initial_medium, Spectrum throughput,
                    Mask active = true) {
        // @PONDER: currently the throughput includes both the weighted emitted
        // radiance further weighted by the propability to sample the ray. We
        // could decide to rename this to Le, and have throughput act like in
        // backward tracers, starting at one. This would have an impact on the
        // Russian Roulette.

        // Tracks radiance scaling due to index of refraction changes
        Float eta(1.f);
        UInt32 depth = 0;

        // Initialize medium variables
        MediumPtr medium = initial_medium;
        UInt32 channel = 0;
        if (is_rgb_v<Spectrum>) {
            uint32_t n_channels = (uint32_t) dr::size_v<Spectrum>;
            channel = (UInt32) dr::minimum(sampler->next_1d(active) * n_channels, n_channels - 1);
        }

        // Initialize periodic bound variables
        bool periodic = m_pbox.valid();
        ScalarVector2f pmin(m_pbox.min.x(), m_pbox.min.y());
        ScalarVector2f pmax(m_pbox.max.x(), m_pbox.max.y());
        ScalarVector2f period = pmax - pmin;
        UInt32 max_periodic_iterations = 100000;
        UInt32 periodic_count = 0;
        // Lateral cell of the ray in the slab. world = ray.o + cell * period
        Vector2i cell = 0;

        active &= depth < m_max_depth;

        // Automaton state, the path starts at the emitter.
        UInt32 dfa_state = m_matcher.push(m_matcher.start(), +PathSymbol::L, 0u, true);

        // Current free flight: world start and distance up to this piece.
        // Boundary crossings cut a flight into pieces.
        Point3f flight_o = ray.o;
        Float flight_t = 0.f;

        struct LoopState {
            Mask active;
            UInt32 depth;
            UInt32 dfa_state;
            UInt32 periodic_count;
            Vector2i cell;
            Point3f flight_o;
            Float flight_t;
            Ray3f ray;
            Spectrum throughput;
            MediumPtr medium;
            Float eta;
            Sampler* sampler;

            DRJIT_STRUCT(LoopState, active, depth, dfa_state, periodic_count, cell, \
                flight_o, flight_t, ray, throughput, medium, eta, sampler)
        } ls = {
            active,
            depth,
            dfa_state,
            periodic_count,
            cell,
            flight_o,
            flight_t,
            ray,
            throughput,
            medium,
            eta,
            sampler
        };

        dr::tie(ls) = dr::while_loop(dr::make_tuple(ls),
            [](const LoopState& ls) { return ls.active; },
            [this, scene, channel, periodic, pmin, pmax, period,
            max_periodic_iterations](LoopState& ls) {

            Mask& active = ls.active;
            UInt32& depth = ls.depth;
            UInt32& dfa_state = ls.dfa_state;
            UInt32& periodic_count = ls.periodic_count;
            Vector2i& cell = ls.cell;
            Point3f& flight_o = ls.flight_o;
            Float& flight_t = ls.flight_t;
            Ray3f& ray = ls.ray;
            Spectrum& throughput = ls.throughput;
            MediumPtr& medium = ls.medium;
            Float& eta = ls.eta;
            Sampler* sampler = ls.sampler;

            Mask escaped_pbound = false, escaped_medium = false;

            /* -------------------- Periodic Slab Check --------------------- */
            // Check if the ray is on, entering, or leaving the periodic slab.
            // - inside: fold the ray, cell gives world coordinates.
            // - outside: ray in world coordinates.
            Mask in_slab = false;
            if (periodic) {
                ScalarFloat z0 = m_pbox.min.z(), z1 = m_pbox.max.z();
                const Float &oz = ray.o.z(), &dz = ray.d.z();
                in_slab = (oz > z0 && oz < z1)
                          || (oz == z0 && dz > 0.f)
                          || (oz == z1 && dz < 0.f);

                // Leaving the slab: back to world coordinates
                Mask leaving = active && !in_slab;
                dr::masked(ray.o.x(), leaving) += Float(cell.x()) * period.x();
                dr::masked(ray.o.y(), leaving) += Float(cell.y()) * period.y();
                dr::masked(cell, leaving) = 0;

                // Entering the slab, or spawned just outside the box: fold
                Vector2f o2(ray.o.x(), ray.o.y());
                Mask entering = active && in_slab && dr::any(o2 < pmin || o2 > pmax);
                Vector2i shift = Vector2i(dr::floor((o2 - pmin) / period));
                o2 = dr::clip(o2 - Vector2f(shift) * period, pmin, pmax);
                dr::masked(cell, entering) += shift;
                dr::masked(ray.o.x(), entering) = o2.x();
                dr::masked(ray.o.y(), entering) = o2.y();
            }
            // Lateral offset from the ray's coordinates to world coordinates
            Vector2f offset = periodic ? Vector2f(cell) * period : Vector2f(0.f);
            auto to_world = [&offset](Point3f p) {
                p.x() += offset.x();
                p.y() += offset.y();
                return p;
            };

            Mask active_medium = active && (medium != nullptr);
            Mask active_surface = active && !active_medium;

            /* ------------------------ Interactions ------------------------ */
            // Surface interaction
            SurfaceInteraction3f si =
            scene->ray_intersect(ray,
                /* ray_flags = */ +RayFlags::All,
                /* coherent = */ depth == 0u,
                active);

            // Periodic boundary interaction
            Float t_pbox = dr::Infinity<Float>;
            dr::mask_t<Vector3f> exit_axis = false;

            if (periodic && dr::any_or<true>(active)) {
                Vector3f d_rcp = dr::rcp(ray.d);

                // Full pbox test inside the periodic slab
                Mask inside = active && in_slab;
                if (dr::any_or<true>(inside)) {
                    auto [hit, tmin, tmax] = m_pbox.ray_intersect(ray);
                    dr::masked(t_pbox, inside && hit) = tmax;

                    // Determine the exit axis, exact comparison is correct here.
                    Vector3f bound = dr::select(d_rcp >= 0, m_pbox.max, m_pbox.min);
                    Vector3f t_far = (bound - ray.o) * d_rcp;
                    dr::masked(exit_axis, inside) = t_far == t_pbox;
                }

                // Slab test outside the periodic slab.
                Mask outside = active && !in_slab;
                if (dr::any_or<true>(outside)) {
                    Float t1 = (m_pbox.max.z() - ray.o.z()) * d_rcp.z();
                    Float t2 = (m_pbox.min.z() - ray.o.z()) * d_rcp.z();
                    Float t_entry = dr::select(t2 < t1, t2, t1);
                    Mask towards = outside && ray.d.z() != 0 && t_entry > 0.f;
                    dr::masked(t_pbox, towards) = t_entry;
                    dr::masked(exit_axis, towards) = dr::mask_t<Vector3f>(false, false, true);
                }

                escaped_pbound = active && t_pbox < si.t;
                dr::masked(si, escaped_pbound) = dr::zeros<SurfaceInteraction3f>();
            }

            dr::masked(ray.maxt, active) = dr::minimum(si.t, t_pbox);

            // Medium interaction
            MediumInteraction3f mei = dr::zeros<MediumInteraction3f>();
            UInt32 component = 0;
            UnpolarizedSpectrum medium_weight(1.f);

            if (dr::any_or<true>(active_medium)) {
                // Media are queried at world positions
                Ray3f world_ray = ray;
                world_ray.o = to_world(ray.o);
                auto [ms, weight] = medium->sample_real_interaction(
                    world_ray, sampler->next_1d(active_medium), channel,
                    active_medium);
                dr::masked(mei, active_medium)           = ms.mei;
                dr::masked(component, active_medium)     = ms.component;
                dr::masked(medium_weight, active_medium) = weight;

                escaped_medium = active_medium && !mei.is_valid();
                active_medium &= mei.is_valid();
            }
            escaped_pbound &= !mei.is_valid();

            // Free-flight weight, 1 in mono, the only variant with media.
            dr::masked(throughput, escaped_medium) *= medium_weight;

            /* ------------------- Segment and Filtering -------------------- */
            // The whole flight so far, in world coordinates (mei.p already is)
            PathEvent ev;
            ev.segment = ray;
            ev.segment.o = flight_o;
            ev.segment.maxt = flight_t + dr::minimum(ray.maxt, mei.t);
            dr::masked(flight_t, escaped_pbound) = ev.segment.maxt;
            ev.si = si;
            ev.si.p = to_world(si.p);
            ev.mei = mei;
            ev.throughput_in = throughput;
            ev.depth = depth;
            Mask active_in = active;
            UInt32 dfa_state_in = dfa_state;
            Mask has_event = false;

            /* ---------------------- Periodic boundary --------------------- */
            // Guard against getting stuck on lateral faces, e.g. a parallel ray
            Mask lateral = escaped_pbound && in_slab && (exit_axis.x() || exit_axis.y());
            dr::masked(periodic_count, lateral)         = periodic_count + 1;
            dr::masked(periodic_count, !escaped_pbound) = 0;

            if (dr::any_or<true>(escaped_pbound)) {
                active &= periodic_count < max_periodic_iterations;

                // Faces through which a ray moving along d enters and leaves the box
                dr::mask_t<Vector3f> positive = ray.d > 0.f;
                Point3f face_in  = dr::select(positive, m_pbox.min, m_pbox.max);
                Point3f face_out = dr::select(positive, m_pbox.max, m_pbox.min);

                Point3f p = ray(t_pbox);

                // Clip to avoid rounding errors
                Point3f o_in = dr::clip(p, m_pbox.min, m_pbox.max);
                // Lateral exit re-enters through the opposite face, z exit stays.
                o_in.x() = dr::select(exit_axis.x(), face_in.x(), o_in.x());
                o_in.y() = dr::select(exit_axis.y(), face_in.y(), o_in.y());
                o_in.z() = dr::select(exit_axis.z(), face_out.z(), o_in.z());

                // Exactly on the z face entered
                Point3f o_out = p;
                o_out.z() = face_in.z();

                // Lateral exits move to the next cell
                Vector2i step = dr::select(Vector2f(ray.d.x(), ray.d.y()) > 0.f, 1, -1);
                dr::masked(cell.x(), lateral && exit_axis.x()) += step.x();
                dr::masked(cell.y(), lateral && exit_axis.y()) += step.y();

                Point3f o = dr::select(in_slab, o_in, o_out);
                dr::masked(ray, escaped_pbound) = Ray3f(o, ray.d, ray.time, ray.wavelengths);
            }

            active_surface |= escaped_medium;
            active_surface &= si.is_valid();

            /* ----------------------- Medium event ------------------------- */
            // Single scattering albedo, the absorption part of the event.
            dr::masked(throughput, active_medium) *= medium_weight;

            dr::masked(depth, active_medium) += 1;
            has_event |= active_medium;

            PhaseFunctionPtr phase = nullptr;
            MediumInteraction3f phase_mei = mei;
            if (dr::any_or<true>(active_medium)) {
                std::tie(phase, phase_mei) =
                    mei.medium->phase_function(mei, component, active_medium);

                dfa_state = m_matcher.push(dfa_state, +PathSymbol::V,
                                       phase->tag(active_medium), active_medium);
            }

            active &= depth < (uint32_t) m_max_depth;
            active_medium &= active;

            /* ----------------------- Phase sampling ----------------------- */
            if (dr::any_or<true>(active_medium)) {
                PhaseFunctionContext phase_ctx(sampler);
                auto [wo, phase_weight, phase_pdf] = phase->sample(phase_ctx, phase_mei,
                    sampler->next_1d(active_medium),
                    sampler->next_2d(active_medium),
                    active_medium);
                active_medium &= phase_pdf > 0.f;

                // mei is in world coordinates, the ray goes back to the box's
                Ray3f spawned = mei.spawn_ray(wo);
                spawned.o.x() -= offset.x();
                spawned.o.y() -= offset.y();
                dr::masked(ray, active_medium)        = spawned;
                dr::masked(throughput, active_medium) *= phase_weight;
            }

            if (dr::any_or<true>(active_surface)) {
            /* ----------------------- BSDF sampling ------------------------ */
                BSDFPtr bsdf = si.bsdf(ray);

                // Sample BSDF * cos(theta).
                BSDFContext ctx(TransportMode::Importance);
                auto [bs, bsdf_val] =
                    bsdf->sample(ctx, si, sampler->next_1d(active_surface),
                                sampler->next_2d(active_surface), active_surface);

                // Using geometric normals (wo points to the camera)
                Float wi_dot_geo_n = dr::dot(si.n, -ray.d),
                    wo_dot_geo_n = dr::dot(si.n, si.to_world(bs.wo));

                // Prevent light leaks due to shading normals
                Mask valid = (wi_dot_geo_n * Frame3f::cos_theta(si.wi) > 0.f) &&
                             (wo_dot_geo_n * Frame3f::cos_theta(bs.wo) > 0.f);
                active &= !active_surface || valid;

                // Adjoint BSDF for shading normals -- [Veach, p. 155]
                Float correction = dr::abs((Frame3f::cos_theta(si.wi) * wo_dot_geo_n) /
                                        (Frame3f::cos_theta(bs.wo) * wi_dot_geo_n));

            /* ------------------- Update loop variables -------------------- */

                // A path ending here is absorbed: zero throughput_out.
                dr::masked(throughput, active_surface) *=
                    dr::select(valid, bsdf_val * correction, 0.f);
                dr::masked(eta, active_surface) *= bs.eta;

                Mask non_null_bsdf = active_surface && !has_flag(bs.sampled_type, BSDFFlags::Null);
                dr::masked(depth, non_null_bsdf) += 1;
                has_event |= non_null_bsdf;

                // The BSDF's tag, else the shape's (chosen on scene tags).
                UInt32 bsdf_tag  = bsdf->tag(non_null_bsdf);
                UInt32 shape_tag = si.shape->tag(non_null_bsdf && bsdf_tag == 0u);
                UInt32 tag = dr::select(bsdf_tag != 0u, bsdf_tag, shape_tag);
                dfa_state = m_matcher.push(dfa_state, +PathSymbol::S, tag, non_null_bsdf);

            /* ------------------------- Ray Update ------------------------- */
                dr::masked(ray, active_surface) = si.spawn_ray(si.to_world(bs.wo));

                Mask has_medium_trans                = active_surface && si.is_medium_transition();
                dr::masked(medium, has_medium_trans) = si.target_medium(ray.d);
            }

            /* ------------------------- Accumulate ------------------------- */
            // After the event and before Russian roulette, guarded by the
            // automaton (pre-event state for segments), not by active. The
            // accumulators apply their depth range. Segments are recorded when
            // the flight ends, or when the path is killed at a crossing.
            // Crossings change neither throughput (1 in media, mono) nor the
            // automaton state: those of the last piece are the flight's.
            ev.throughput_out = throughput;
            Mask flight_end = !escaped_pbound || !active;
            UInt32 accept_event   = m_matcher.accepts(dfa_state, active_in && has_event),
                   accept_segment = m_matcher.accepts(dfa_state_in, active_in && flight_end);
            auto &accumulators = scene->accumulators();
            for (size_t i = 0; i < accumulators.size(); ++i) {
                bool segment = has_flag(accumulators[i]->flags(), AccumulatorFlags::Segment);
                Mask pass = m_matcher.pass(i, segment ? accept_segment : accept_event);
                accumulators[i]->accumulate(ev, Spectrum(1.f), pass);
            }

            // A new flight starts from the event
            dr::masked(flight_o, !escaped_pbound) = to_world(ray.o);
            dr::masked(flight_t, !escaped_pbound) = 0.f;

            /* --------------------- Stopping criterion --------------------- */
            // Russian Roulette
            Mask use_rr = depth > m_rr_depth && !escaped_pbound;
            if (dr::any_or<true>(use_rr)) {
                Float q = dr::minimum(dr::max(unpolarized_spectrum(throughput)) * dr::square(eta), 0.95f);
                dr::masked(active, use_rr) &= sampler->next_1d(active) < q;
                dr::masked(throughput, use_rr) *= dr::rcp(q);
            }

            active &= dr::any(unpolarized_spectrum(throughput) != 0.f);
            active &= (active_surface | active_medium | escaped_pbound);
            active &= depth < (uint32_t) m_max_depth;
        },
        "Accumulator Integrator");

        return { ls.throughput, 1.f };
    }

    //! @}
    // =============================================================

    std::string to_string() const override {
        return tfm::format("ParticleAccumulatorIntegrator[\n"
                           "  max_depth = %i,\n"
                           "  rr_depth = %i,\n"
                           "  periodic_box = %s\n"
                           "]",
                           m_max_depth, m_rr_depth, m_pbox
                        );
    }

    MI_DECLARE_CLASS(ParticleAccumulatorIntegrator)
protected:
    ScalarBoundingBox3f m_pbox;

    MI_TRAVERSE_CB(Base, m_max_depth)
};

MI_EXPORT_PLUGIN(ParticleAccumulatorIntegrator);
NAMESPACE_END(mitsuba)
