#include <mitsuba/core/properties.h>
#include <mitsuba/core/ray.h>
#include <mitsuba/render/integrator.h>
#include <mitsuba/core/progress.h>
#include <mitsuba/render/bsdf.h>
#include <mitsuba/render/emitter.h>
#include <mitsuba/render/records.h>
#include <mitsuba/render/sampler.h>
#include <mitsuba/render/filter.h>
#include <mitsuba/render/medium.h>
#include <mitsuba/render/phase.h>
#include <nanothread/nanothread.h>
#include <drjit/array_traits.h>

NAMESPACE_BEGIN(mitsuba)

/**!

.. _integrator-paccumulator:

Particle tracer (:monosp:`paccumulator`)
-----------------------------------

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
   - |cube|
   - Bounding box minimum and maximum points that form the periodic boundary.
     When specified, rays generated within the box that exit from one of the
     lateral faces will re-enter from the opposing face. Only rays that exit
     from the top or bottom face will be terminated. Note that rays must be
     generated from within the box.
   - |exposed|

 * - film_scale
   - |float|
   - *Debug* Scales the number of samples by the number of pixels or voxels of
     the sensor. (Default: False)

This integrator traces rays starting from light sources and accumulates a value
at each interaction. It only supports sensors that implement the function
accumulate.

Supports participating media and their accelerated traversal with 3D
extremum structures.

Supports filtering of the accumulated values: BSDF, phase functions, and shape
have filter flags that specify whether an interaction with them should be
accumulated or not. This is paired with the min and max depths.

Note that unlike sensor-based integrators such as :ref:`path <integrator-path>`,
it is not possible to divide the workload in image-space tiles. The
:paramtype:`samples_per_pass` parameter allows splitting work in successive
passes of the given sample count per pixel. It is particularly useful in
wavefront mode.

Multiple channels simulation with participating media is not supported.

.. tabs::
    .. code-tab::  xml

        <integrator type="paccumulator">
            <integer name="min_depth" value="1"/>
            <integer name="max_depth" value="8"/>
            <vector name="pbox_min" value="-1.0, -1.0, -1.0"/>
            <vector name="pbox_max" value=" 1.0,  1.0,  1.0"/>
        </integrator>

    .. code-tab:: python

        'integrator':{
            'type': 'paccumulator',
            'max_depth': 1,
            'max_depth': 8,
            'pbox_min': [-1.,-1.,-1.],
            'pbox_max': [ 1., 1., 1.],
        }

 */


template <typename Float, typename Spectrum>
class VolumeIntegrator : public Integrator<Float, Spectrum> {
public:
    MI_IMPORT_BASE(Integrator, should_stop, aov_names, m_stop, m_timeout,
                    m_render_timer, m_hide_emitters)
    MI_IMPORT_TYPES(Scene, Sensor, Film, BSDF, BSDFPtr, ImageBlock, Sampler,
                     EmitterPtr)

    /**
     * \brief Sample the incident importance and splat the product of
     * importance and radiance to the film.
     *
     * \param scene
     *    The underlying scene
     *
     * \param sensor
     *    A sensor from which rays should be sampled
     *
     * \param sampler
     *    A source of (pseudo-/quasi-) random numbers
     *
     * \param block
     *    An image block that will be updated during the sampling process
     *
     * \param sample_scale
     *    A scale factor that must be applied to each sample to account
     *    for the film resolution and number of samples.
     */
    virtual void sample(const Scene */*scene*/, const Sensor */*sensor*/,
        Sampler */*sampler*/, ImageBlock */*block*/,
        ScalarFloat /*sample_scale*/) const {} ;

    virtual void sample(const Scene *scene, Sensor *sensor,
        Sampler *sampler, ScalarFloat sample_scale) const = 0 ;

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
        ScalarUInt32 film_size_prod = film->size_product(),
                     crop_size_prod = film->crop_size_product();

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


        size_t samples_per_pass = m_film_scale
                                ? (size_t) film_size_prod * (size_t) spp_per_pass
                                : (size_t) spp_per_pass;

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

        ScalarFloat sample_scale = m_film_scale
                                ? crop_size_prod / ScalarFloat(spp * film_size_prod)
                                : 1 / ScalarFloat(spp);

        TensorXf result;
        if constexpr (!dr::is_jit_v<Float>) {
            size_t n_threads = (uint32_t) (pool_size() + 1);

            Log(Info, "Starting render job (%u, %u sample%s,%s %u thread%s)",
                crop_size_prod, spp, spp == 1 ? "" : "s",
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
            Log(Info, "grain_size : %d, total_samples : %d, sample_scale: %f", grain_size, total_samples, sample_scale);
            dr::parallel_for(
                dr::blocked_range<size_t>(0, total_samples, grain_size),
                [&](const dr::blocked_range<size_t> &range) {

                    // Fork a non-overlapping sampler for the current worker
                    ref<Sampler> sampler = sensor->sampler()->clone();

                    sampler->seed(seed +
                                (uint32_t) range.begin() / (uint32_t) grain_size);

                    size_t ctr = 0;
                    for (auto i = range.begin(); i != range.end() && !should_stop(); ++i) {
                        Log(Debug, "inner loop : %d", i);
                        sample(scene, sensor, sampler, sample_scale);
                        sampler->advance();

                        ctr++;
                        if (ctr > 10000) {
                            std::lock_guard<std::mutex> lock(mutex);
                            samples_done += ctr;
                            ctr = 0;
                            progress->update(samples_done / (ScalarFloat) total_samples);
                        }
                    }
                    total_samples += ctr;
                }
            );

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
                samples_per_pass = (size_t) film_size_prod * (size_t) spp_per_pass;

                Log(Warn,
                    "The requested rendering task involves %zu Monte Carlo "
                    "samples, which exceeds the upper limit of 2^32 = 4294967296 "
                    "for this variant. Mitsuba will instead split the rendering "
                    "task into %zu smaller passes to avoid exceeding the limits.",
                    samples_per_pass, n_passes);
            }

            Log(Info, "Starting render job (%u, %u sample%s%s)",
                crop_size_prod, spp, spp == 1 ? "" : "s",
                n_passes > 1 ? tfm::format(", %u passes", n_passes) : "");

            // Inform the sampler about the passes (needed in vectorized modes)
            sampler->set_samples_per_wavefront(spp_per_pass);

            // Seed the underlying random number generators, if applicable
            sampler->seed(seed, (uint32_t) samples_per_pass);

            Timer timer;
            for (size_t i = 0; i < n_passes; i++) {
                sample(scene, sensor, sampler, sample_scale);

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

        m_film_scale = props.get<bool>("film_scale", false);

        int rr_depth = props.get<int>("rr_depth", 5);
        if (rr_depth <= 0)
            Throw("\"rr_depth\" must be set to a value greater than zero!");

        m_rr_depth = (uint32_t) rr_depth;

        int max_depth = props.get<int>("max_depth", -1);
        if (max_depth < 0 && max_depth != -1)
            Throw("\"max_depth\" must be set to -1 (infinite) or a value >= 0");

        m_max_depth = (uint32_t) max_depth;

        // Minimum recorded value.
        int min_depth = props.get<int>("min_depth", 0);

        if (min_depth < 0)
            m_min_depth = 0;
        else
            m_min_depth = (uint32_t) min_depth;

        if (m_min_depth > m_max_depth)
            Throw("\"min_depth\" must be set to 0 or a value smaller than max depth");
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

    uint32_t m_min_depth;

    /**
    * Longest visualized path depth (\c -1 = infinite).
    * A value of \c 1 will visualize only directly visible light sources.
    * \c 2 will lead to single-bounce (direct-only) illumination, and so on.
    */
    uint32_t m_max_depth;

    /// Depth to begin using russian roulette
    uint32_t m_rr_depth;


    bool m_film_scale;

};

// MI_EXTERN_CLASS(VolumeIntegrator)
// MI_INSTANTIATE_CLASS(VolumeIntegrator)


template <typename Float, typename Spectrum>
class ParticleAccumulatorIntegrator final : public VolumeIntegrator<Float, Spectrum> {
public:
    MI_IMPORT_BASE(VolumeIntegrator, m_samples_per_pass, m_hide_emitters,
                    m_rr_depth, m_min_depth, m_max_depth)
    MI_IMPORT_TYPES(Scene, Sensor, Film, Sampler, ImageBlock, Emitter,
                    EmitterPtr, BSDF, BSDFPtr, Shape, ShapePtr, Medium, MediumPtr,
                    PhaseFunctionContext)

    ParticleAccumulatorIntegrator(const Properties &props) : Base(props) {

         if (props.has_property("pbox_min") && props.has_property("pbox_max")){
            ScalarPoint3f bbox_min = props.get<ScalarPoint3f>("pbox_min");
            ScalarPoint3f bbox_max = props.get<ScalarPoint3f>("pbox_max");
            m_pbox = ScalarBoundingBox3f(bbox_min, bbox_max);
        }
    }

    void traverse(TraversalCallback *callback) override {
        Base::traverse(callback);
        callback->put("min_depth", m_min_depth, +ParamFlags::NonDifferentiable);
        callback->put("max_depth", m_max_depth, +ParamFlags::NonDifferentiable);
    }

    void sample(const Scene *scene, Sensor *sensor, Sampler *sampler, ScalarFloat sample_scale) const override {
        // Primary & further bounces illumination
        auto [ray, throughput, medium] = prepare_ray(scene, sensor, sampler);

        Float throughput_max = dr::max(unpolarized_spectrum(throughput));
        Mask active = throughput_max != 0.f;

        trace_light_ray(ray, scene, sensor, sampler, medium, throughput,
                        sample_scale, active);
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
    trace_light_ray(Ray3f ray, const Scene *scene, Sensor *sensor,
                    Sampler *sampler, MediumPtr initial_medium,
                    Spectrum throughput, ScalarFloat sample_scale,
                    Mask active = true) const {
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
        // Mask pbounds_valid = dr::neq(m_periodic_box, nullptr);
        Mask pbounds_valid = m_pbox.valid();
        UInt32 max_periodic_iterations = 100; // TODO: include with depth?
        UInt32 periodic_count = 0;

        // Initialize filter variables
        UInt32 sensor_filter = sensor->sensor_filter();

        Log(Debug, "trace_light_ray");

        if(dr::any(pbounds_valid && !m_pbox.contains(ray.o))){
            Log(Debug, "ray.o: %d.", ray.o);
            Log(Debug, "bbox: %d.", m_pbox);
            Throw("Periodic bounds but sampled ray not in contained in them");

        }

        if (m_max_depth >= 0)
            active &= depth < m_max_depth;

        struct LoopState {
            Mask active;
            UInt32 depth;
            UInt32 periodic_count;
            Ray3f ray;
            Spectrum throughput;
            Sensor* sensor;
            MediumPtr medium;
            Float eta;
            ScalarFloat sample_scale;
            Sampler* sampler;

            DRJIT_STRUCT(LoopState, active, depth, periodic_count, ray, \
                throughput, sensor, medium, eta, sample_scale, sampler)
        } ls = {
            active,
            depth,
            periodic_count,
            ray,
            throughput,
            sensor,
            medium,
            eta,
            sample_scale,
            sampler
        };

        dr::tie(ls) = dr::while_loop(dr::make_tuple(ls),
            [](const LoopState& ls) { return ls.active; },
            [this, scene, channel, pbounds_valid, sensor_filter, max_periodic_iterations](LoopState& ls) {

            Mask& active = ls.active;
            UInt32& depth = ls.depth;
            UInt32& periodic_count = ls.periodic_count;
            Ray3f& ray = ls.ray;
            Spectrum& throughput = ls.throughput;
            Sensor* sensor = ls.sensor;
            MediumPtr& medium = ls.medium;
            Float& eta = ls.eta;
            ScalarFloat& sample_scale = ls.sample_scale;
            Sampler* sampler = ls.sampler;

            Mask escaped_pbound = false, escaped_medium = false;

            Mask active_medium = active && (medium != nullptr);
            Mask active_surface = active && !active_medium;

            /* ------------------------ Interactions ------------------------ */
            // Surface interaction
            SurfaceInteraction3f si =
            scene->ray_intersect(ray,
                /* ray_flags = */ +RayFlags::All,
                /* coherent = */ depth == 0u,
                active);

            // Periodic box interaction
            Float t_pbox = dr::Infinity<Float>;
            dr::mask_t<Vector3f> exit_axis = false;

            if (dr::any_or<true>(pbounds_valid && active)) {
                auto [hit, tmin, tmax] = m_pbox.ray_intersect(ray);
                dr::masked(t_pbox, pbounds_valid && active && hit) = tmax;

                // Determine the exit axis, exact comparison is correct here.
                Vector3f d_rcp = dr::rcp(ray.d);
                Vector3f bound = dr::select(d_rcp >= 0, m_pbox.max, m_pbox.min);
                Vector3f t_far = (bound - ray.o) * d_rcp;
                exit_axis      = t_far == t_pbox;

                escaped_pbound = active && t_pbox < si.t;
                dr::masked(si, escaped_pbound) = dr::zeros<SurfaceInteraction3f>();
            }

            dr::masked(ray.maxt, active) = dr::minimum(si.t, t_pbox);

            // Medium interaction
            MediumInteraction3f mei = dr::zeros<MediumInteraction3f>();
            UInt32 component = 0;
            UnpolarizedSpectrum medium_weight(1.f);

            if (dr::any_or<true>(active_medium)) {
                auto [ms, weight] = medium->sample_real_interaction(
                    ray, sampler->next_1d(active_medium), channel,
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
            // Make copies of the input ray and throughput to pass to the Accumulator
            Ray3f segment = ray;
            segment.maxt = dr::minimum(ray.maxt, mei.t);
            Spectrum throughput_in = throughput;

            // Apply filtering, before the event updates depth
            Mask pass = active;
            // Null interaction are discarded, Periodic bounds have to be Null
            pass &= depth_filter(depth, UInt32(m_min_depth), UInt32(m_max_depth), sensor_filter);
            pass &= bsdf_filter(si, mei, sensor_filter);
            pass &= shape_filter(si, mei, sensor_filter);
            pass &= phase_filter(si, mei, sensor_filter, component);

            /* ---------------------- Periodic boundary --------------------- */
            // Guard against getting stuck, e.g. on a ray parallel to a face
            periodic_count = dr::select(escaped_pbound, periodic_count + 1, 0);

            if (dr::any_or<true>(escaped_pbound)) {
                // Leaving through the top or bottom face terminates the path
                active &= !(escaped_pbound && exit_axis.z());
                active &= periodic_count < max_periodic_iterations;

                // Re-enter through the opposite face(s), exact at edges and corners
                Point3f o = dr::clip(ray(t_pbox), m_pbox.min, m_pbox.max);
                dr::masked(o, exit_axis) = dr::select(ray.d > 0.f, m_pbox.min, m_pbox.max);
                dr::masked(ray, escaped_pbound) = Ray3f(o, ray.d, ray.time, ray.wavelengths);
            }

            active_surface |= escaped_medium;
            active_surface &= si.is_valid();

            /* ----------------------- Medium event ------------------------- */
            // Single scattering albedo, the absorption part of the event.
            dr::masked(throughput, active_medium) *= medium_weight;

            dr::masked(depth, active_medium) += 1;
            active &= depth < (uint32_t) m_max_depth;
            active_medium &= active;

            /* ----------------------- Phase sampling ----------------------- */
            if (dr::any_or<true>(active_medium)) {
                PhaseFunctionContext phase_ctx(sampler);
                auto [phase, phase_mei] = mei.medium->phase_function(
                    mei, component, active_medium);

                auto [wo, phase_weight, phase_pdf] = phase->sample(phase_ctx, phase_mei,
                    sampler->next_1d(active_medium),
                    sampler->next_2d(active_medium),
                    active_medium);
                active_medium &= phase_pdf > 0.f;

                dr::masked(ray, active_medium)        = mei.spawn_ray(wo);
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
                active &= !active_surface ||
                          ((wi_dot_geo_n * Frame3f::cos_theta(si.wi) > 0.f) &&
                           (wo_dot_geo_n * Frame3f::cos_theta(bs.wo) > 0.f));

                // Adjoint BSDF for shading normals -- [Veach, p. 155]
                Float correction = dr::abs((Frame3f::cos_theta(si.wi) * wo_dot_geo_n) /
                                        (Frame3f::cos_theta(bs.wo) * wi_dot_geo_n));

            /* ------------------- Update loop variables -------------------- */

                dr::masked(throughput, active_surface) *= bsdf_val * correction;
                dr::masked(eta, active_surface) *= bs.eta;

                Mask non_null_bsdf = active_surface && !has_flag(bs.sampled_type, BSDFFlags::Null);
                dr::masked(depth, non_null_bsdf) += 1;

            /* ------------------------- Ray Update ------------------------- */
                dr::masked(ray, active_surface) = si.spawn_ray(si.to_world(bs.wo));

                Mask has_medium_trans                = active_surface && si.is_medium_transition();
                dr::masked(medium, has_medium_trans) = si.target_medium(ray.d);
            }

            /* ------------------------- Accumulate ------------------------- */
            // After the event and before Russian roulette.
            // Guarded by pass instead of active ensures that the correct events
            // are accounted for.
            sensor->accumulate(segment, si, mei, throughput_in, throughput,
                               sample_scale, pass);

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
                           "  min_depth = %u,\n"
                           "  max_depth = %i,\n"
                           "  rr_depth = %i\n"
                           "  periodic_box = %d\n"
                           "]",
                           m_min_depth, m_max_depth, m_rr_depth, m_pbox
                        );
    }

    MI_DECLARE_CLASS(ParticleAccumulatorIntegrator)
protected:
    ScalarBoundingBox3f m_pbox;

    MI_TRAVERSE_CB(Base, m_min_depth, m_max_depth)
};

MI_EXPORT_PLUGIN(ParticleAccumulatorIntegrator);
NAMESPACE_END(mitsuba)
