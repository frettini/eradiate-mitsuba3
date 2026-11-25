#include <mitsuba/core/plugin.h>
#include <mitsuba/core/properties.h>
#include <mitsuba/render/film.h>
#include <mitsuba/render/sensor.h>

NAMESPACE_BEGIN(mitsuba)

/**!

.. _plugin-sensor-nullsensor:

Null sensor (:monosp:`nullsensor`)
----------------------------------

.. pluginparameters::

 * - sampler
   - |sampler|
   - Sampler providing the samples per path. (Default: :monosp:`independent`)

A sensor that records nothing. It supplies the sampler, sample count and
shutter settings to integrators that accumulate quantities without connecting
to a sensor, such as :ref:`paccumulator <integrator-paccumulator>`. It does
not take a film: it always uses an empty 1×1 :monosp:`hdrfilm`.

.. tabs::
    .. code-tab::  xml

        <sensor type="nullsensor">
            <sampler type="independent">
                <integer name="sample_count" value="1000"/>
            </sampler>
        </sensor>

    .. code-tab:: python

        'type': 'nullsensor',
        'sampler': {'type': 'independent', 'sample_count': 1000},
*/

template <typename Float, typename Spectrum>
class NullSensor final : public Sensor<Float, Spectrum> {
public:
    MI_IMPORT_BASE(Sensor, m_film, m_resolution, m_needs_sample_2, m_needs_sample_3)
    MI_IMPORT_TYPES(Film)

    NullSensor(const Properties &props) : Base(props) {
        bool has_film = false;
        for (auto &prop : props.objects())
            has_film |= prop.try_get<Film>() != nullptr;

        if (has_film)
            Throw("nullsensor does not take a film");

        Properties props_film("hdrfilm");
        props_film.set("width", 1);
        props_film.set("height", 1);
        if constexpr (is_monochromatic_v<Spectrum>)
            props_film.set("pixel_format", "luminance");
        m_film = PluginManager::instance()->create_object<Film>(props_film);
        m_resolution = ScalarVector2f(m_film->crop_size());

        m_needs_sample_2 = false;
        m_needs_sample_3 = false;
    }

    std::pair<Ray3f, Spectrum> sample_ray(Float time, Float /*wavelength_sample*/,
                                          const Point2f & /*sample2*/,
                                          const Point2f & /*sample3*/,
                                          Mask /*active*/) const override {
        Ray3f ray = dr::zeros<Ray3f>();
        ray.time = time;
        return { ray, dr::zeros<Spectrum>() };
    }

    ScalarBoundingBox3f bbox() const override { return ScalarBoundingBox3f(); }

    std::string to_string() const override {
        return tfm::format("NullSensor[\n  film = %s\n]", string::indent(m_film));
    }

    MI_DECLARE_CLASS(NullSensor)
};

MI_EXPORT_PLUGIN(NullSensor)
NAMESPACE_END(mitsuba)
