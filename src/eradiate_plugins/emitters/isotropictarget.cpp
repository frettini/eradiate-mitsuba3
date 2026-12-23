#include <mitsuba/core/bsphere.h>
#include <mitsuba/core/properties.h>
#include <mitsuba/core/warp.h>
#include <mitsuba/render/emitter.h>
#include <mitsuba/render/scene.h>
#include <mitsuba/render/shape.h>
#include <mitsuba/render/texture.h>

NAMESPACE_BEGIN(mitsuba)

/**!

.. _emitter-isotropictarget:

Isotropic target emitter (:monosp:`isotropictarget`)
----------------------------------------------------

.. pluginparameters::

 * - radiance
   - |spectrum|
   - Spectral radiance, the same in all directions of the hemisphere.
     The irradiance received by the target is :math:`\pi` times the radiance.
   - |exposed|, |differentiable|

 * - target
   - :paramtype:`shape`
   - Flat shape (e.g. ``rectangle``) on which ray target points are
     sampled uniformly. Rays travel in the direction opposite to the normal.
   - —

 * - ray_offset
   - |float|
   - *Optional.* Define the ray origin offsetting policy.
     If this parameter is unset, ray origins are positioned at a far distance
     from the target. If a value is set, rays are offset by the corresponding
     distance.
   - —

This emitter plugin implements an isotropic (Lambertian) source restricted to a
``target``: ray target points are sampled uniformly on the target, and ray
directions are cosine-distributed over the hemisphere around the target's normal, 
pointing towards the target. It is a Lambertian source of uniform radiance.

When ``ray_offset`` is unset, ray origins are positioned outside of the scene's
geometry.

.. warning::

   * While setting ``target`` using any shape plugin is possible, only specific
     configurations will produce meaningful results. This is due to ray sampling
     method: a point is sampled at the target's surface, then shifted back along
     the ray direction by ``ray_offset`` (by default, the diameter of the scene's
     bounding sphere), effectively positioning the ray origin outside of the
     geometry. The ray's weight is set to
     :math:`\frac{\pi}{p}`, where :math:`p` is the shape's position sampling
     PDF value. This weight definition is irrelevant
     when the sampled origin may corresponds to multiple points on the shape,
     *i.e.* when the sampled ray can intersect the target shape multiple times.
     From this follows that only flat surfaces should be used to set the
     ``target`` parameter. Typically, one will use a ``rectangle`` or ``disk``
     shape.

.. tabs::
    .. code-tab:: xml
        :name: isotropictarget-light

        <emitter type="isotropictarget">
            <rgb name="radiance" value="1.0"/>
            <shape type="rectangle" name="target">
                <transform name="to_world">
                    <translate z="1.0"/>
                </transform>
            </shape>
        </emitter>

    .. code-tab:: python

        'emitter': {
            'type': 'isotropictarget',
            'radiance': {
                'type': 'rgb',
                'value': 1.0,
            },
            'target': {
                'type': 'rectangle',
                'to_world': mi.ScalarTransform4f().translate([0, 0, 1]),
            },
        }

*/

MI_VARIANT class IsotropicTargetEmitter final : public Emitter<Float, Spectrum> {
public:
    MI_IMPORT_BASE(Emitter, m_flags, m_needs_sample_3)
    MI_IMPORT_TYPES(Scene, Texture, Shape)

    IsotropicTargetEmitter(const Properties &props) : Base(props) {
        if (props.has_property("to_world") || props.has_property("direction"))
            Throw("The isotropic target emitter does not accept 'to_world'."
                  "It emits around the opposite of the target's normal");

        m_target_shape = dynamic_cast<Shape *>(props.get<ref<Object>>("target").get());
        if (!m_target_shape)
            Throw("Invalid parameter target, must be a Shape.");

        // Default is -1, overridden upon set_scene() call
        m_ray_offset = props.get<ScalarFloat>("ray_offset", -1.f);

        m_radiance = props.get_emissive_texture<Texture>("radiance", 1.f);
        if (m_radiance->is_spatially_varying())
            Throw("Expected a non-spatially varying radiance spectra!");

        m_needs_sample_3 = false;
        m_flags = +EmitterFlags::Infinite;
    }

    void traverse(TraversalCallback *callback) override {
        Base::traverse(callback);
        callback->put("radiance", m_radiance.get(), +ParamFlags::Differentiable);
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
                                          const Point2f &direction_sample,
                                          Mask active) const override {
        MI_MASKED_FUNCTION(ProfilerPhase::EndpointSampleRay, active);

        // 1. Sample a target point
        PositionSample3f ps =
            m_target_shape->sample_position(time, spatial_sample, active);

        // 2. Cosine-distributed direction around -n, origin moved back along it
        Vector3f d = -Frame3f(ps.n).to_world(
            warp::square_to_cosine_hemisphere(direction_sample));
        Point3f origin = ps.p - d * m_ray_offset;

        // 3. Sample spectral component
        SurfaceInteraction3f si = dr::zeros<SurfaceInteraction3f>();
        si.time = time;
        si.p    = ps.p;
        si.uv   = spatial_sample;
        auto [wavelengths, wav_weight] =
            sample_wavelengths(si, wavelength_sample, active);

        // Lambertian source: power = pi x radiance x area
        Spectrum weight = wav_weight * dr::Pi<Float> / ps.pdf;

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
        return depolarizer<Spectrum>(m_radiance->eval(si, active));
    }

    Float pdf_direction(const Interaction3f & /*it*/,
                        const DirectionSample3f & /*ds*/,
                        Mask /*active*/) const override {
        return 0.f;
    }

    std::pair<Wavelength, Spectrum>
    sample_wavelengths(const SurfaceInteraction3f &si, Float sample,
                       Mask active) const override {
        return m_radiance->sample_spectrum(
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
        oss << "IsotropicTargetEmitter[" << std::endl
            << "  radiance = " << string::indent(m_radiance) << "," << std::endl
            << "  target = " << string::indent(m_target_shape) << "," << std::endl
            << "  ray_offset = " << m_ray_offset << std::endl
            << "]";
        return oss.str();
    }

    MI_DECLARE_CLASS(IsotropicTargetEmitter)

protected:
    ref<Texture> m_radiance;
    ref<Shape> m_target_shape;
    ScalarFloat m_ray_offset;

    MI_TRAVERSE_CB(Base, m_radiance, m_target_shape)
};

MI_EXPORT_PLUGIN(IsotropicTargetEmitter)
NAMESPACE_END(mitsuba)
