#include <mitsuba/core/properties.h>
#include <mitsuba/render/eradiate/accumulator.h>
#include <mitsuba/render/eradiate/voxel_grid.h>
#include <mitsuba/render/scene.h>

NAMESPACE_BEGIN(mitsuba)

/**!

.. _plugin-accumulator-absorbedflux:

Absorbed flux accumulator (:monosp:`absorbedflux`)
--------------------------------------------------

.. pluginparameters::

 * - bbox_min, bbox_max
   - |point|
   - Bounding box of the voxel grid. If not set, the scene's bounding box is
     used.

 * - pbox_min, pbox_max
   - |point|
   - Periodic box, positions are folded laterally into it, at every height
     (its z is not used). The grid must lie inside it laterally. Without
     ``bbox_min`` / ``bbox_max``, the grid is the scene's bounding box clipped
     laterally to it. (Default: none, no periodicity)

 * - res_x, res_y, res_z
   - |int|
   - Number of voxels per dimension. (Default: 1, 1, 1)

 * - min_depth, max_depth
   - |int|
   - Only events with ``min_depth <= depth < max_depth`` are recorded
     (``max_depth = -1`` is infinite). (Default: 0, -1)

 * - lpe
   - |string|
   - Light Path Expression of the events recorded, . (Default: ``.*L``)

Measures the flux absorbed by surface interactions in a voxel grid, as the
difference between the throughput arriving at and leaving each interaction.
Compatible with any BSDF, but BSDFs whose sampling is not proportional to the
cosine-weighted BSDF can produce negative values per sample. More samples are
then needed for a proper estimate. :meth:`develop` returns a tensor of shape
``[res_x, res_y, res_z, 1]``.

.. note::
    Compatible with light tracer :ref:`paccumulator <integrator-paccumulator>`.

.. tabs::
    .. code-tab::  xml

        <accumulator type="absorbedflux">
            <point name="bbox_min" value="-1, -1, -1"/>
            <point name="bbox_max" value="1, 1, 1"/>
        </accumulator>

    .. code-tab:: python

        'type': 'absorbedflux',
        'bbox_min': [-1, -1, -1],
        'bbox_max': [1, 1, 1],
*/

template <typename Float, typename Spectrum>
class AbsorbedFluxAccumulator final : public Accumulator<Float, Spectrum> {
public:
    MI_IMPORT_BASE(Accumulator, init_data, put)
    MI_IMPORT_TYPES(Scene)

    AbsorbedFluxAccumulator(const Properties &props) : Base(props), m_grid(props) {
        init_data({ (size_t) m_grid.res.x(), (size_t) m_grid.res.y(),
                    (size_t) m_grid.res.z(), 1 });
    }

    void set_scene(const Scene *scene) override { m_grid.init(scene->bbox()); }

    void accumulate_impl(const PathEvent &ev, const Spectrum &weight,
                         Mask active) override {
        // Only surface events: the segment may end on a medium interaction first
        active &= ev.si.is_valid() && ev.si.t < ev.mei.t;

        auto [idx, in_bounds] = m_grid.flat_index(ev.si.p);
        // Unbiased, can be negative for BSDFs with peaked lobes.
        UnpolarizedSpectrum absorbed =
            unpolarized_spectrum((ev.throughput_in - ev.throughput_out) * weight);
        put(absorbed[0], idx, active && in_bounds);
    }

    std::string to_string() const override {
        return tfm::format("AbsorbedFluxAccumulator[\n  bbox = %s,\n  res = %s\n]",
                           string::indent(m_grid.bbox), m_grid.res);
    }

    MI_DECLARE_CLASS(AbsorbedFluxAccumulator)

protected:
    VoxelGrid<Float, Spectrum> m_grid;
};

MI_EXPORT_PLUGIN(AbsorbedFluxAccumulator)
NAMESPACE_END(mitsuba)
