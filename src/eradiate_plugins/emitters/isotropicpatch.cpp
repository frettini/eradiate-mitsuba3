#include <mitsuba/core/bsphere.h>
#include <mitsuba/core/properties.h>
#include <mitsuba/core/warp.h>
#include <mitsuba/render/emitter.h>
#include <mitsuba/render/scene.h>
#include <mitsuba/render/shape.h>
#include <mitsuba/render/texture.h>

NAMESPACE_BEGIN(mitsuba)

/**!

.. _emitter-isotropicpatch:

Isotropic patch emitter (:monosp:`isotropicpatch`)
--------------------------------------------------

.. pluginparameters::

 * - radiance
   - |spectrum|
   - Emitted spectral radiance, the same in all directions of the lower
     hemisphere. The horizontal irradiance below the patch is
     :math:`\pi` times the radiance.
   - |exposed|, |differentiable|

 * - patch_min, patch_max
   - |point|
   - Corners of the source, a horizontal axis-aligned rectangle. Both points
     must have the same z: the emission altitude.

This emitter plugin implements an isotropic (Lambertian) source restricted to a
patch: rays start uniformly on the rectangle ``patch_min``-``patch_max`` and
are emitted downward, cosine-distributed over the hemisphere around
:math:`(0, 0, -1)`. It is a Lambertian source of uniform radiance.

.. tabs::
    .. code-tab:: xml
        :name: isotropicpatch-light

        <emitter type="isotropicpatch">
            <rgb name="radiance" value="1.0"/>
            <point name="patch_min" value="-1.0, -1.0, 1.0"/>
            <point name="patch_max" value=" 1.0,  1.0, 1.0"/>
        </emitter>

    .. code-tab:: python

        'emitter':{
            'type': 'isotropicpatch',
            'radiance': {
                'type': 'rgb',
                'value': 1.0,
            }
            'patch_min': [-1., -1., 1.],
            'patch_max': [ 1.,  1., 1.],
        }

*/

MI_VARIANT class IsotropicPatchEmitter final : public Emitter<Float, Spectrum> {
public:
    MI_IMPORT_BASE(Emitter, m_flags, m_to_world, m_needs_sample_3)
    MI_IMPORT_TYPES(Scene, Texture, Shape)

    IsotropicPatchEmitter(const Properties &props) : Base(props) {

        if( props.has_property("to_world"))
            Throw("Found a 'to_world' transformation -- this is not allowed. "
                  "The isotropic patch emitter only hemits in the hemispherice "
                  "described by normal [0., 0., -1.].");


        m_to_world = ScalarAffineTransform4f::look_at(
            0.f, ScalarPoint3f(0.f,0.f,-1.f), ScalarVector3f(0.f,1.f,0.f));

        m_patch = ScalarBoundingBox3f(props.get<ScalarPoint3f>("patch_min"),
                                      props.get<ScalarPoint3f>("patch_max"));
        if (m_patch.min.z() != m_patch.max.z())
            Throw("\"patch_min\" and \"patch_max\" must have the same z "
                  "(the emission altitude).");

        // Radiance properties
        m_radiance = props.get_emissive_texture<Texture>("radiance", 1.f);

        if (m_radiance->is_spatially_varying())
            Throw("Expected a non-spatially varying radiance spectra!");

        m_flags      = +EmitterFlags::Infinite;
    }

    void traverse(TraversalCallback *callback) override {
        Base::traverse(callback);
        callback->put("radiance",   m_radiance.get(), +ParamFlags::Differentiable);
        callback->put("to_world", *m_to_world.ptr(),   +ParamFlags::NonDifferentiable);
    }

    Spectrum eval(const SurfaceInteraction3f & /*si*/,
                  Mask /*active*/) const override {
        return 0.f;
    }

    std::pair<Ray3f, Spectrum> sample_ray(Float time, Float wavelength_sample,
                                          const Point2f &spatial_sample,
                                          const Point2f & direction_sample,
                                          Mask active) const override {
        MI_MASKED_FUNCTION(ProfilerPhase::EndpointSampleRay, active);

        // 1. "Sample" isotropic component (fixed, no actual sampling required)
        const auto trafo = m_to_world.value();
        Vector3f local = warp::square_to_cosine_hemisphere(direction_sample);
        Vector3f d_global = trafo * local;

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

        // Lambertian source: power = pi * radiance * area
        Spectrum weight = wav_weight * extent.x() * extent.y() * dr::Pi<Float>;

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
        oss << "IsotropicPatchEmitter[" << std::endl
            << "  radiance = " << string::indent(m_radiance) << ","
            << "  patch = " << string::indent(m_patch) << ","
            << std::endl
            << "]";
        return oss.str();
    }

    MI_DECLARE_CLASS(IsotropicPatchEmitter)

protected:
    ref<Texture> m_radiance;
    ScalarBoundingBox3f m_patch;

    MI_TRAVERSE_CB(Base, m_radiance)
};

MI_EXPORT_PLUGIN(IsotropicPatchEmitter)
NAMESPACE_END(mitsuba)
