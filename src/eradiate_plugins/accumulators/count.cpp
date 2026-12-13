#include <mitsuba/core/properties.h>
#include <mitsuba/render/eradiate/accumulator.h>
#include <mitsuba/render/eradiate/voxel_grid.h>
#include <mitsuba/render/scene.h>

NAMESPACE_BEGIN(mitsuba)

/**!

.. _plugin-accumulator-count:

Count accumulator (:monosp:`count`)
-----------------------------------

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
   - Only events with ``min_depth <= depth < max_depth`` are counted
     (``max_depth = -1`` is infinite). (Default: 0, -1)

 * - lpe
   - |string|
   - Light path expression of the events recorded. (Default: ``.*L``)

Counts the non-null interactions in a voxel grid, weighted by the
accumulation weight (1 when not connected to a sensor). :meth:`develop` returns
a tensor of shape ``[res_x, res_y, res_z, 1]``.

.. note::
    Compatible with light tracer :ref:`paccumulator <integrator-paccumulator>`.

.. tabs::
    .. code-tab::  xml

        <accumulator type="count">
            <point name="bbox_min" value="-1, -1, -1"/>
            <point name="bbox_max" value="1, 1, 1"/>
            <integer name="res_x" value="2"/>
        </accumulator>

    .. code-tab:: python

        'type': 'count',
        'bbox_min': [-1, -1, -1],
        'bbox_max': [1, 1, 1],
        'res_x': 2,
*/

template <typename Float, typename Spectrum>
class CountAccumulator final : public Accumulator<Float, Spectrum> {
public:
    MI_IMPORT_BASE(Accumulator, init_data, put)
    MI_IMPORT_TYPES(Scene)

    CountAccumulator(const Properties &props) : Base(props), m_grid(props) {
        init_data({ (size_t) m_grid.res.x(), (size_t) m_grid.res.y(),
                    (size_t) m_grid.res.z(), 1 });
    }

    void set_scene(const Scene *scene) override { m_grid.init(scene->bbox()); }

    void accumulate_impl(const PathEvent &ev, const Spectrum &weight,
                         Mask active) override {
        const SurfaceInteraction3f &si = ev.si;
        const MediumInteraction3f &mei = ev.mei;
        active &= si.is_valid() || mei.is_valid();

        auto [idx, in_bounds] = m_grid.flat_index(dr::select(si.t < mei.t, si.p, mei.p));
        put(unpolarized_spectrum(weight)[0], idx, active && in_bounds);
    }

    std::string to_string() const override {
        return tfm::format("CountAccumulator[\n  bbox = %s,\n  res = %s\n]",
                           string::indent(m_grid.bbox), m_grid.res);
    }

    MI_DECLARE_CLASS(CountAccumulator)

protected:
    VoxelGrid<Float, Spectrum> m_grid;
};

MI_EXPORT_PLUGIN(CountAccumulator)
NAMESPACE_END(mitsuba)
