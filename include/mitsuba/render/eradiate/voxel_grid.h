#pragma once

#include <mitsuba/core/bbox.h>
#include <mitsuba/core/properties.h>
#include <mitsuba/render/fwd.h>

NAMESPACE_BEGIN(mitsuba)

/**
 * \brief Regular voxel grid over a bounding box, shared by the accumulators.
 *
 * Reads \c bbox_min, \c bbox_max (both or neither) and \c res_x, \c res_y,
 * \c res_z (default 1). Without a bbox, \ref init falls back to the scene's.
 *
 * Optional periodic box \c pbox_min, \c pbox_max (both or neither): points
 * are folded laterally into it, at every height (\ref init sets its z to the
 * grid's). The grid must lie inside it laterally; the scene's bbox is clipped
 * to it.
 */
template <typename Float, typename Spectrum>
struct VoxelGrid {
    MI_IMPORT_CORE_TYPES()

    ScalarBoundingBox3f bbox;
    ScalarVector3i res;
    ScalarVector3f voxel_size;

    ScalarBoundingBox3f pbox;
    ScalarVector2f period;

    VoxelGrid(const Properties &props) {
        bbox = read_box(props, "bbox_min", "bbox_max");
        pbox = read_box(props, "pbox_min", "pbox_max");
        res = ScalarVector3i(props.get<int>("res_x", 1), props.get<int>("res_y", 1),
                             props.get<int>("res_z", 1));
        if (dr::any(res < 1))
            Throw("\"res_x\", \"res_y\" and \"res_z\" must be >= 1.");
    }

    /// Fall back to the scene bbox (± epsilon, clipped laterally to the
    /// periodic box) if none was given.
    void init(const ScalarBoundingBox3f &scene_bbox) {
        if (!bbox.valid()) {
            // Offset to avoid collapsed bounding boxes.
            bbox = ScalarBoundingBox3f(scene_bbox.min - dr::Epsilon<ScalarFloat>,
                                       scene_bbox.max + dr::Epsilon<ScalarFloat>);
            if (pbox.valid())
                for (int i = 0; i < 2; ++i) {
                    bbox.min[i] = dr::maximum(bbox.min[i], pbox.min[i]);
                    bbox.max[i] = dr::minimum(bbox.max[i], pbox.max[i]);
                }
            if (!bbox.valid())
                Throw("Neither the accumulator nor the scene (inside the "
                      "periodic box) have a valid extent.");
        }
        // Outside the box laterally, a grid would never be reached.
        if (pbox.valid() && (bbox.min.x() < pbox.min.x() || bbox.min.y() < pbox.min.y() ||
                             bbox.max.x() > pbox.max.x() || bbox.max.y() > pbox.max.y()))
            Throw("The accumulator's grid %s must lie inside its periodic box %s "
                  "laterally.", bbox, pbox);
        voxel_size = bbox.extents() / ScalarVector3f(res);

        // Only the lateral extent is periodic: a cell spans the grid's heights.
        if (pbox.valid()) {
            pbox.min.z() = bbox.min.z();
            pbox.max.z() = bbox.max.z();
            period = ScalarVector2f(pbox.max.x() - pbox.min.x(), pbox.max.y() - pbox.min.y());
        }
    }

    /// Lateral cell of the periodic box containing \c p.
    Vector2i cell(const Point3f &p) const {
        ScalarVector2f pbox2d( pbox.min.x(), pbox.min.y() );
        return Vector2i(dr::floor((Vector2f(p.x(), p.y()) - pbox2d) / period));
    }

    /// Fold \c p laterally into the periodic box (identity if none).
    Point3f fold(Point3f p) const {
        if (pbox.valid()) {
            Vector2f shift = Vector2f(cell(p)) * period;
            p.x() -= shift.x();
            p.y() -= shift.y();
        }
        return p;
    }

    /// Voxel containing \c p.
    Vector3i voxel(const Point3f &p) const {
        return Vector3i(dr::floor((p - bbox.min) / voxel_size));
    }

    /// Row-major [x, y, z] index of the voxel containing \c p (folded into
    /// the periodic box), and whether it is inside the grid.
    std::pair<UInt32, Mask> flat_index(const Point3f &p) const {
        Vector3i v = voxel(fold(p));
        Mask in_bounds = dr::all(v >= 0) && dr::all(v < res);
        UInt32 idx = UInt32(v.z() + res.z() * (v.y() + res.y() * v.x()));
        return { idx, in_bounds };
    }

private:
    static ScalarBoundingBox3f read_box(const Properties &props, const char *min,
                                        const char *max) {
        if (props.has_property(min) != props.has_property(max))
            Throw("\"%s\" and \"%s\" must be specified together.", min, max);
        if (!props.has_property(min))
            return ScalarBoundingBox3f();
        return ScalarBoundingBox3f(props.get<ScalarPoint3f>(min),
                                   props.get<ScalarPoint3f>(max));
    }
};

NAMESPACE_END(mitsuba)
