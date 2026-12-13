#include <mitsuba/core/properties.h>
#include <mitsuba/render/eradiate/accumulator.h>
#include <mitsuba/render/eradiate/voxel_grid.h>
#include <mitsuba/render/scene.h>
#include <drjit/while_loop.h>

NAMESPACE_BEGIN(mitsuba)

/**!

.. _plugin-accumulator-voxelflux:

Voxel flux accumulator (:monosp:`voxelflux`)
--------------------------------------------

.. pluginparameters::

 * - bbox_min, bbox_max
   - |point|
   - Bounding box of the voxel grid. If not set, the scene's bounding box is
     used.

 * - pbox_min, pbox_max
   - |point|
   - Periodic box, usually the integrator's: positions are folded laterally
     into it, at every height (its z is not used). The grid must lie inside
     it laterally. Without ``bbox_min`` / ``bbox_max``, the grid is the scene's
     bounding box clipped laterally to it. (Default: none, world positions)

 * - res_x, res_y, res_z
   - |int|
   - Number of voxels per dimension. (Default: 1, 1, 1)

 * - surface_flux
   - |bool|
   - Specifies if the measured quantity is a surface flux or a flux. For surface
     fluxes, the foreshortening factor is multiplied to the accumulated flux.
     (Default: false)

 * - min_depth, max_depth
   - |int|
   - Only segments with ``min_depth <= depth < max_depth`` are recorded
     (``max_depth = -1`` is infinite). (Default: 0, -1)

 * - lpe
   - |string|
   - Light path expression of the segments recorded. (Default: ``.*L``, all)

Measures the flux that traverses voxel faces, keeping track of its direction
and magnitude. With a periodic box, segments are split at its lateral faces
(only at the grid's heights) and each piece is folded into the box.
:meth:`develop` returns a tensor of shape
``[D, F, X, Y, Z, C] = [2, 3, res_x+1, res_y+1, res_z+1, 1]`` with:

- D : the flux direction relative to the axis; 0 for negative, 1 for positive.
- F : the axis of the faces.
- X,Y,Z : the index of the face. Those dimensions are padded so that there
  always is an extra element for axes that do not correspond to F. For
  example for F=0, the size of X is res_x+1 and the sizes of Y and Z are res_y
  and res_z.
- C : the number of channels.

.. note::
    Compatible with light tracer :ref:`paccumulator <integrator-paccumulator>`.

.. tabs::
    .. code-tab::  xml

        <accumulator type="voxelflux">
            <point name="bbox_min" value="-1, -1, -1"/>
            <point name="bbox_max" value="1, 1, 1"/>
            <integer name="res_x" value="1"/>
            <integer name="res_y" value="1"/>
            <integer name="res_z" value="1"/>
            <boolean name="surface_flux" value="false"/>
        </accumulator>

    .. code-tab:: python

        'type': 'voxelflux',
        'bbox_min': [-1, -1, -1],
        'bbox_max': [1, 1, 1],
        'res_x': 1,
        'res_y': 1,
        'res_z': 1,
        'surface_flux': False,
*/

template <typename Float, typename Spectrum>
class VoxelFluxAccumulator final : public Accumulator<Float, Spectrum> {
public:
    MI_IMPORT_BASE(Accumulator, m_flags, init_data, put)
    MI_IMPORT_TYPES(Scene)

    VoxelFluxAccumulator(const Properties &props) : Base(props), m_grid(props) {
        m_surface_flux = props.get<bool>("surface_flux", false);
        m_flags = +AccumulatorFlags::Segment;

        ScalarVector3u n = ScalarVector3u(m_grid.res) + 1u;
        init_data({ 2, 3, (size_t) n.x(), (size_t) n.y(), (size_t) n.z(), 1 });

        // Strides of [D, F, X, Y, Z, C], C = 1
        m_stride_y = n.z();
        m_stride_x = m_stride_y * n.y();
        m_stride_f = m_stride_x * n.x();
        m_stride_d = m_stride_f * 3;
    }

    void set_scene(const Scene *scene) override {
        m_grid.init(scene->bbox());
        if (m_grid.pbox.valid()) {
            const ScalarBoundingBox3f &bbox = m_grid.bbox, &pbox = m_grid.pbox;
            ScalarFloat inf = dr::Infinity<ScalarFloat>;
            m_slab = ScalarBoundingBox3f({ -inf, -inf, bbox.min.z() },
                                         { inf, inf, bbox.max.z() });
            ScalarVector2f pmin(pbox.min.x(), pbox.min.y()), pmax(pbox.max.x(), pbox.max.y());
            m_box_scale = dr::max(dr::maximum(dr::abs(pmin), dr::abs(pmax)));
        }
    }

    void accumulate_impl(const PathEvent &ev, const Spectrum &weight,
                         Mask active) override {
        Float flux = unpolarized_spectrum(ev.throughput_in * weight)[0];
        if (m_grid.pbox.valid())
            dda_periodic(ev.segment, flux, active);
        else
            dda(ev.segment, 0.f, ev.segment.maxt, flux, active);
    }

    /**
     * \brief Split the segment at the periodic box's lateral faces and run
     * \ref dda on each piece, only within the grid's heights.
     */
    void dda_periodic(const Ray3f &ray, Float flux, Mask active) {
        const ScalarBoundingBox3f &pbox = m_grid.pbox;
        const ScalarVector2f &period = m_grid.period;
        Float maxt = ray.maxt;

        // First cell, get intersection with the slab
        auto [hit, t_slab_in, t_slab_out] = m_slab.ray_intersect(ray);
        Float ta = dr::maximum(t_slab_in, 0.f);
        Vector2i cell = m_grid.cell(ray(ta));

        active &= hit && ta <= dr::minimum(t_slab_out, maxt);

        // Rounding of world positions far from the origin
        Vector2f o2(ray.o.x(), ray.o.y());
        Vector2f d2(ray.d.x(), ray.d.y());
        Float scale = dr::maximum(m_box_scale, dr::max(dr::abs(o2)));
        dr::masked(scale, dr::isfinite(maxt)) =
            dr::maximum(scale, dr::max(dr::abs(o2 + maxt * d2)));
        Float eps = 32.f * dr::Epsilon<Float> * scale;

        Vector3f d_rcp = dr::rcp(ray.d);
        Vector2f d_abs = dr::abs(d2);
        Vector2i step  = dr::select(d2 > 0.f, 1, -1);
        Mask finite    = dr::isfinite(maxt) || ray.d.z() != 0.f;

        struct LoopState {
            Mask active;
            Vector2i cell;

            DRJIT_STRUCT(LoopState, active, cell)
        } ls = { active, cell };

        dr::tie(ls) = dr::while_loop(dr::make_tuple(ls),
            [](const LoopState& ls) { return ls.active; },
            [this, ray, maxt, eps, flux, pbox, period, step, d_rcp, d_abs,
             finite](LoopState& ls) {

            Mask& active = ls.active;
            Vector2i& cell = ls.cell;

            Ray3f r = ray;
            r.o.x() -= Float(cell.x()) * period.x();
            r.o.y() -= Float(cell.y()) * period.y();

            auto [hit, t_in, t_out] = pbox.ray_intersect(r);
            Vector3f t_near = (dr::select(d_rcp >= 0.f, pbox.min, pbox.max) - r.o) * d_rcp,
                     t_far  = (dr::select(d_rcp >= 0.f, pbox.max, pbox.min) - r.o) * d_rcp;
            auto entry_axis = Vector2f(t_near.x(), t_near.y()) == t_in,
                 exit_axis  = Vector2f(t_far.x(), t_far.y()) == t_out;

            // Speed across the lateral face(s) crossed, 0 for a z face
            Float d_in  = dr::max(dr::select(entry_axis, d_abs, 0.f)),
                  d_out = dr::max(dr::select(exit_axis, d_abs, 0.f));

            // Segment ends within eps of a lateral face are on it
            Float lo = dr::select(d_in > 0.f && dr::abs(t_in) * d_in <= eps, t_in, 0.f);
            Mask end_on_face = d_out > 0.f && dr::abs(t_out - maxt) * d_out <= eps;
            Float hi = dr::select(end_on_face, t_out, maxt);

            // Start on this cell's exit face: nothing in this cell
            Mask skip = d_out > 0.f && t_out * d_out <= eps;

            dda(r, dr::maximum(t_in, lo), dr::minimum(t_out, hi), flux, active && hit && !skip);

            // Next cell through a lateral exit, before the segment's end
            active &= hit && dr::any(exit_axis) && t_far.z() != t_out && !end_on_face &&
                      t_out < maxt && finite;
            dr::masked(cell, active) += dr::select(exit_axis, step, 0);
        },
        "Periodic cells");
    }

    /// Record the face crossings of \c ray between \c tmin and \c tmax (3D DDA).
    void dda(const Ray3f &ray, Float tmin, Float tmax, Float flux, Mask active) {
        const ScalarBoundingBox3f &bbox = m_grid.bbox;
        const ScalarVector3f &voxel_size = m_grid.voxel_size;
        const ScalarVector3i &res = m_grid.res;

        // Find intersection with the bounding box of the volume grid
        auto [hit, t_enter, t_exit] = bbox.ray_intersect(ray);
        active &= hit && t_exit >= tmin;

        Vector3f d_rcp = dr::rcp(ray.d);
        Vector3i step = dr::select(ray.d > 0.f, 1, -1);
        Vector3f t_step = dr::abs(voxel_size * d_rcp);

        Point3f p = ray(dr::maximum(t_enter, tmin));
        Vector3i voxel = dr::clip(m_grid.voxel(p), 0, res - 1);

        Vector3f face = bbox.min + (voxel + dr::select(ray.d > 0.f, 1, 0)) * voxel_size;
        Vector3f t_next = dr::select(ray.d != 0.f, (face - ray.o) * d_rcp, dr::Infinity<Float>);

        // Start one voxel before the entry face
        Vector3f t_near = (dr::select(d_rcp >= 0.f, bbox.min, bbox.max) - ray.o) * d_rcp;
        auto entry = t_enter >= tmin && t_near == t_enter;
        dr::masked(voxel, entry) = dr::select(ray.d > 0.f, -1, res);
        dr::masked(t_next, entry) = t_enter;

        struct LoopState {
            Mask active;
            Vector3i voxel;
            Vector3f t_next;

            DRJIT_STRUCT(LoopState, active, voxel, t_next)
        } ls = { active, voxel, t_next };

        dr::tie(ls) = dr::while_loop(dr::make_tuple(ls),
            [](const LoopState& ls) { return ls.active; },
            [this, ray, tmax, t_exit = t_exit, t_step, step, flux, res](LoopState& ls) {

            Mask& active = ls.active;
            Vector3i& voxel = ls.voxel;
            Vector3f& t_next = ls.t_next;

            Float t_cross = dr::min(t_next);
            auto crossed = t_next == t_cross;
            Vector3i next_voxel = voxel + dr::select(crossed, step, 0);
            Mask leaving = !dr::all(next_voxel >= 0 && next_voxel < res);

            // The grid exit is taken from the box intersection, not the
            // accumulated steps, so it matches a segment ending on it.
            active &= dr::select(leaving, t_exit, t_cross) <= tmax;
            crossed &= active;

            for (size_t i = 0; i < 3; ++i) {
                Vector3i face_idx = voxel;
                face_idx[i] += dr::select(step[i] > 0, 1, 0);
                UInt32 index = UInt32(face_idx.z())
                               + UInt32(face_idx.y()) * m_stride_y
                               + UInt32(face_idx.x()) * m_stride_x
                               + UInt32(i) * m_stride_f
                               + dr::select(step[i] > 0, 1u, 0u) * m_stride_d;

                Float value = m_surface_flux ? flux * dr::abs(ray.d[i]) : flux;
                put(value, index, crossed[i]);
            }

            dr::masked(t_next, crossed) += t_step;
            dr::masked(voxel, active) = next_voxel;
            active &= !leaving;
        },
        "DDA");
    }

    std::string to_string() const override {
        return tfm::format("VoxelFluxAccumulator[\n  bbox = %s,\n  res = %s,\n"
                           "  surface_flux = %s\n]",
                           string::indent(m_grid.bbox), m_grid.res, m_surface_flux);
    }

    MI_DECLARE_CLASS(VoxelFluxAccumulator)

protected:
    VoxelGrid<Float, Spectrum> m_grid;
    bool m_surface_flux;

    ScalarUInt32 m_stride_y;
    ScalarUInt32 m_stride_x;
    ScalarUInt32 m_stride_f;
    ScalarUInt32 m_stride_d;

    /// With a periodic box: the grid's heights, unbounded laterally, and the
    /// box's largest lateral coordinate (see \ref walk_cells).
    ScalarBoundingBox3f m_slab;
    ScalarFloat m_box_scale;
};

MI_EXPORT_PLUGIN(VoxelFluxAccumulator)
NAMESPACE_END(mitsuba)
