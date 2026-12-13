#include <mitsuba/core/bsphere.h>
#include <mitsuba/core/properties.h>
#include <mitsuba/core/warp.h>
#include <mitsuba/render/emitter.h>
#include <mitsuba/render/scene.h>
#include <mitsuba/render/shape.h>
#include <mitsuba/render/texture.h>

NAMESPACE_BEGIN(mitsuba)

/**!

.. _emitter-directionalpatch:

Directional patch emitter (:monosp:`directionalpatch`)
------------------------------------------------------

.. pluginparameters::

 * - irradiance
   - |spectrum|
   - Spectral irradiance, which corresponds to the amount of spectral power
     per unit area received by a hypothetical surface normal to the specified
     direction.
   - |exposed|, |differentiable|

 * - patch_min, patch_max
   - |point|
   - Corners of the source, a horizontal axis-aligned rectangle. Both points
     must have the same z: the emission altitude.

 * - to_world
   - |transform|
   - emitter_direction-to-world transformation matrix

 * - direction
   - |vector|
   - Alternative (and exclusive) to `to_world`. Direction towards which the
     emitter is radiating in world coordinates.

This emitter plugin implements a directional source restricted to a patch: rays
start uniformly on the rectangle ``patch_min``-``patch_max`` and travel along a
fixed direction. By default, the emitter radiates in the direction of the
positive Z axis, i.e. :math:`(0, 0, 1)`.

With the :ref:`paccumulator <integrator-paccumulator>` periodic box, the patch

.. tabs::
    .. code-tab:: xml
        :name: directionalpatch-light

        <emitter type="directionalpatch">
            <vector name="direction" value="0.0, 0.0, -1.0"/>
            <rgb name="irradiance" value="1.0"/>
            <point name="patch_min" value="-1.0, -1.0, 1.0"/>
            <point name="patch_max" value=" 1.0,  1.0, 1.0"/>
        </emitter>

    .. code-tab:: python

        'emitter':{
            'type': 'directionalpatch',
            'direction': [0.0, 0.0, -1.0],
            'irradiance': {
                'type': 'rgb',
                'value': 1.0,
            }
            'patch_min': [-1., -1., 1.],
            'patch_max': [ 1.,  1., 1.],
        }

*/

MI_VARIANT class DirectionalPatchEmitter final : public Emitter<Float, Spectrum> {
public:
    MI_IMPORT_BASE(Emitter, m_flags, m_to_world, m_needs_sample_3)
    MI_IMPORT_TYPES(Scene, Texture, Shape)

    DirectionalPatchEmitter(const Properties &props) : Base(props) {
        /* Until `set_scene` is called, we have no information
           about the scene and default to the unit bounding sphere. */
        if (props.has_property("direction")) {
            if (props.has_property("to_world"))
                Throw("Only one of the parameters 'direction' and 'to_world' "
                      "can be specified at the same time!'");

            ScalarVector3f direction(dr::normalize(props.get<ScalarVector3f>("direction")));
            auto [up, unused] = coordinate_system(direction);

            m_to_world = ScalarAffineTransform4f::look_at(0.0f, ScalarPoint3f(direction), up);
            dr::make_opaque(m_to_world);
        }

        m_patch = ScalarBoundingBox3f(props.get<ScalarPoint3f>("patch_min"),
                                      props.get<ScalarPoint3f>("patch_max"));
        if (m_patch.min.z() != m_patch.max.z())
            Throw("\"patch_min\" and \"patch_max\" must have the same z "
                  "(the emission altitude).");

        // Irradiance properties
        m_irradiance = props.get_emissive_texture<Texture>("irradiance", 1.f);

        if (m_irradiance->is_spatially_varying())
            Throw("Expected a non-spatially varying irradiance spectra!");

        m_needs_sample_3 = false;

        m_flags      = +EmitterFlags::Infinite | +EmitterFlags::DeltaDirection;
    }

    void traverse(TraversalCallback *callback) override {
        Base::traverse(callback);
        callback->put("irradiance",   m_irradiance.get(), +ParamFlags::Differentiable);
        callback->put("to_world", *m_to_world.ptr(),   +ParamFlags::NonDifferentiable);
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
        const auto trafo = m_to_world.value();
        Vector3f d_global = trafo * Vector3f{ 0.f, 0.f, 1.f };

        // 2. Sample the origin uniformly on the patch.
        Vector3f extent = m_patch.extents();
        Point3f origin(
            spatial_sample.x() * extent.x() + m_patch.min.x(),
            spatial_sample.y() * extent.y() + m_patch.min.y(),
            m_patch.min.z());

        // 3. Sample spectral component
        SurfaceInteraction3f si = dr::zeros<SurfaceInteraction3f>();
        si.t    = 0.f;
        si.time = time;
        si.p    = origin;
        si.uv   = spatial_sample;
        auto [wavelengths, wav_weight] =
            sample_wavelengths(si, wavelength_sample, active);

        Spectrum weight = wav_weight * extent.x() * extent.y() * dr::abs(Frame3f::cos_theta(d_global));

        return { Ray3f(origin, d_global, time, wavelengths),
                 depolarizer<Spectrum>(weight) };
    }

    std::pair<DirectionSample3f, Spectrum>
    sample_direction(const Interaction3f &/*it*/, const Point2f & /*sample*/,
                     Mask /*active*/) const override {
        return { dr::zeros<DirectionSample3f>(), dr::zeros<Spectrum>() };
    }

    Spectrum eval_direction(const Interaction3f & it,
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
        oss << "DirectionalPatchEmitter[" << std::endl
            << "  irradiance = " << string::indent(m_irradiance) << ","
            << "  patch = " << string::indent(m_patch) << ","
            << std::endl
            << "]";
        return oss.str();
    }

    MI_DECLARE_CLASS(DirectionalPatchEmitter)

protected:
    ref<Texture> m_irradiance;
    ScalarBoundingBox3f m_patch;

    MI_TRAVERSE_CB(Base, m_irradiance)
};

MI_EXPORT_PLUGIN(DirectionalPatchEmitter)
NAMESPACE_END(mitsuba)
