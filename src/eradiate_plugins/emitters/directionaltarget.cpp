#include <mitsuba/core/bsphere.h>
#include <mitsuba/core/properties.h>
#include <mitsuba/core/warp.h>
#include <mitsuba/render/emitter.h>
#include <mitsuba/render/scene.h>
#include <mitsuba/render/shape.h>
#include <mitsuba/render/texture.h>

NAMESPACE_BEGIN(mitsuba)

/**!

.. _emitter-directionaltarget:

Directional target emitter (:monosp:`directionaltarget`)
--------------------------------------------------------

.. pluginparameters::

 * - irradiance
   - |spectrum|
   - Spectral irradiance, which corresponds to the amount of spectral power
     per unit area received by a hypothetical surface normal to the specified
     direction.
   - |exposed|, |differentiable|

 * - target
   - :paramtype:`shape`
   - Flat shape (e.g. ``rectangle``) on which ray target points are
     sampled uniformly.
   - —

 * - ray_offset
   - |float|
   - *Optional.* Define the ray origin offsetting policy.
     If this parameter is unset, ray origins are positioned at a far distance
     from the target. If a value is set, rays are offset by the corresponding
     distance.
   - —

 * - to_world
   - |transform|
   - Emitter-to-world transformation matrix.
   - |exposed|

 * - direction
   - |vector|
   - Alternative (and exclusive) to `to_world`. Direction towards which the
     emitter is radiating in world coordinates.

This emitter plugin implements a distant directional source which radiates a
specified power per unit area along a fixed direction, restricted to a
``target``: ray target points are sampled uniformly on the target. By default,
the emitter radiates in the direction of the positive Z axis, i.e.
:math:`(0, 0, 1)`.

Ray origins are positioned outside of the scene's geometry. 

.. warning::

   * While setting ``target`` using any shape plugin is possible, only specific
     configurations will produce meaningful results. This is due to ray sampling
     method: a point is sampled at the target's surface, then shifted back along
     the ray direction by ``ray_offset`` (by default, the diameter of the scene's
     bounding sphere), effectively positioning the ray origin outside of the
     geometry. The ray's weight is set to
     :math:`\frac{|\mathbf{n} \cdot \mathbf{d}|}{p}`, where :math:`\mathbf{n}`
     is the target's normal, :math:`\mathbf{d}` the direction and :math:`p` the
     shape's position sampling PDF value. This weight definition is irrelevant
     when the sampled origin may corresponds to multiple points on the shape,
     *i.e.* when the sampled ray can intersect the target shape multiple times.
     From this follows that only flat surfaces should be used to set the
     ``target`` parameter. Typically, one will use a ``rectangle`` or ``disk``
     shape.

.. tabs::
    .. code-tab:: xml
        :name: directionaltarget-light

        <emitter type="directionaltarget">
            <vector name="direction" value="0.0, 0.0, -1.0"/>
            <rgb name="irradiance" value="1.0"/>
            <shape type="rectangle" name="target">
                <transform name="to_world">
                    <translate z="1.0"/>
                </transform>
            </shape>
        </emitter>

    .. code-tab:: python

        'emitter': {
            'type': 'directionaltarget',
            'direction': [0.0, 0.0, -1.0],
            'irradiance': {
                'type': 'rgb',
                'value': 1.0,
            },
            'target': {
                'type': 'rectangle',
                'to_world': mi.ScalarTransform4f().translate([0, 0, 1]),
            },
        }

*/

MI_VARIANT class DirectionalTargetEmitter final : public Emitter<Float, Spectrum> {
public:
    MI_IMPORT_BASE(Emitter, m_flags, m_to_world, m_needs_sample_3)
    MI_IMPORT_TYPES(Scene, Texture, Shape)

    DirectionalTargetEmitter(const Properties &props) : Base(props) {
        if (props.has_property("direction")) {
            if (props.has_property("to_world"))
                Throw("Only one of the parameters 'direction' and 'to_world' "
                      "can be specified at the same time!'");

            ScalarVector3f direction(dr::normalize(props.get<ScalarVector3f>("direction")));
            auto [up, unused] = coordinate_system(direction);

            m_to_world = ScalarAffineTransform4f::look_at(0.0f, ScalarPoint3f(direction), up);
            dr::make_opaque(m_to_world);
        }

        m_target_shape = dynamic_cast<Shape *>(props.get<ref<Object>>("target").get());
        if (!m_target_shape)
            Throw("Invalid parameter target, must be a Shape.");

        // Default is -1, overridden upon set_scene() call
        m_ray_offset = props.get<ScalarFloat>("ray_offset", -1.f);

        m_irradiance = props.get_emissive_texture<Texture>("irradiance", 1.f);
        if (m_irradiance->is_spatially_varying())
            Throw("Expected a non-spatially varying irradiance spectra!");

        m_needs_sample_3 = false;
        m_flags = +EmitterFlags::Infinite | +EmitterFlags::DeltaDirection;
    }

    void traverse(TraversalCallback *callback) override {
        Base::traverse(callback);
        callback->put("irradiance", m_irradiance.get(), +ParamFlags::Differentiable);
        callback->put("to_world", *m_to_world.ptr(), +ParamFlags::NonDifferentiable);
    }

    void set_scene(const Scene *scene) override {
        // An empty scene has an invalid bbox: nothing to start outside of
        ScalarFloat radius = scene->bbox().valid()
                                 ? scene->bbox().bounding_sphere().radius
                                 : 0.f;
        radius = dr::maximum(math::RayEpsilon<Float>,
                             radius * (1.f + math::RayEpsilon<Float>));

        if (m_ray_offset < 0.f)
            m_ray_offset = 2.f * radius;
    }

    Spectrum eval(const SurfaceInteraction3f & /*si*/,
                  Mask /*active*/) const override {
        return 0.f;
    }

    std::pair<Ray3f, Spectrum> sample_ray(Float time, Float wavelength_sample,
                                          const Point2f &spatial_sample,
                                          const Point2f & /*direction_sample*/,
                                          Mask active) const override {
        MI_MASKED_FUNCTION(ProfilerPhase::EndpointSampleRay, active);

        // 1. "Sample" directional component (fixed, no actual sampling required)
        Vector3f d = m_to_world.value() * Vector3f(0.f, 0.f, 1.f);

        // 2. Sample a target point, move the origin back along the direction
        PositionSample3f ps =
            m_target_shape->sample_position(time, spatial_sample, active);
        Point3f origin = ps.p - d * m_ray_offset;

        // 3. Sample spectral component
        SurfaceInteraction3f si = dr::zeros<SurfaceInteraction3f>();
        si.time = time;
        si.p    = ps.p;
        si.uv   = spatial_sample;
        auto [wavelengths, wav_weight] =
            sample_wavelengths(si, wavelength_sample, active);

        // Power through the target: irradiance x area projected normal to d
        Spectrum weight = wav_weight * dr::abs(dr::dot(ps.n, d)) / ps.pdf;

        return { Ray3f(origin, d, time, wavelengths),
                 depolarizer<Spectrum>(weight) };
    }

    std::pair<DirectionSample3f, Spectrum>
    sample_direction(const Interaction3f & /*it*/, const Point2f & /*sample*/,
                     Mask /*active*/) const override {
        return { dr::zeros<DirectionSample3f>(), dr::zeros<Spectrum>() };
    }

    Spectrum eval_direction(const Interaction3f &it,
                            const DirectionSample3f & /*ds*/,
                            Mask active) const override {
        SurfaceInteraction3f si = dr::zeros<SurfaceInteraction3f>();
        si.wavelengths = it.wavelengths;
        return depolarizer<Spectrum>(m_irradiance->eval(si, active));
    }

    Float pdf_direction(const Interaction3f & /*it*/,
                        const DirectionSample3f & /*ds*/,
                        Mask /*active*/) const override {
        return 0.f;
    }

    std::pair<Wavelength, Spectrum>
    sample_wavelengths(const SurfaceInteraction3f &si, Float sample,
                       Mask active) const override {
        return m_irradiance->sample_spectrum(
            si, math::sample_shifted<Wavelength>(sample), active);
    }

    std::pair<PositionSample3f, Float>
    sample_position(Float /*time*/, const Point2f & /*sample*/,
                    Mask /*active*/) const override {
        if constexpr (dr::is_jit_v<Float>) {
            // When vcalls are recorded in symbolic mode, we can't throw an exception,
            // even though this result will be unused.
            return { dr::zeros<PositionSample3f>(),
                     dr::full<Float>(dr::NaN<ScalarFloat>) };
        } else {
            NotImplementedError("sample_position");
        }
    }

    ScalarBoundingBox3f bbox() const override {
        /* This emitter does not occupy any particular region
           of space, return an invalid bounding box */
        return ScalarBoundingBox3f();
    }

    std::string to_string() const override {
        std::ostringstream oss;
        oss << "DirectionalTargetEmitter[" << std::endl
            << "  irradiance = " << string::indent(m_irradiance) << "," << std::endl
            << "  target = " << string::indent(m_target_shape) << "," << std::endl
            << "  ray_offset = " << m_ray_offset << std::endl
            << "]";
        return oss.str();
    }

    MI_DECLARE_CLASS(DirectionalTargetEmitter)

protected:
    ref<Texture> m_irradiance;
    ref<Shape> m_target_shape;
    ScalarFloat m_ray_offset;

    MI_TRAVERSE_CB(Base, m_irradiance, m_target_shape)
};

MI_EXPORT_PLUGIN(DirectionalTargetEmitter)
NAMESPACE_END(mitsuba)
