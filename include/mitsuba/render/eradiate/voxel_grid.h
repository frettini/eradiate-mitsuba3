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
 */
template <typename Float, typename Spectrum>
struct VoxelGrid {
    MI_IMPORT_CORE_TYPES()

    ScalarBoundingBox3f bbox;
    ScalarVector3i res;
    ScalarVector3f voxel_size;

    VoxelGrid(const Properties &props) {
        bool has_min = props.has_property("bbox_min"),
             has_max = props.has_property("bbox_max");
        if (has_min != has_max)
            Throw("\"bbox_min\" and \"bbox_max\" must be specified together.");
        if (has_min)
            bbox = ScalarBoundingBox3f(props.get<ScalarPoint3f>("bbox_min"),
                                       props.get<ScalarPoint3f>("bbox_max"));
        res = ScalarVector3i(props.get<int>("res_x", 1), props.get<int>("res_y", 1),
                             props.get<int>("res_z", 1));
        if (dr::any(res < 1))
            Throw("\"res_x\", \"res_y\" and \"res_z\" must be >= 1.");
    }

    /// Fall back to the scene bbox (± epsilon) if none was given.
    void init(const ScalarBoundingBox3f &scene_bbox) {
        if (!bbox.valid()) {
            if (!scene_bbox.valid())
                Throw("Neither the accumulator nor the scene have a valid extent.");
            // Offset to avoid collapsed bounding boxes.
            bbox = ScalarBoundingBox3f(scene_bbox.min - dr::Epsilon<ScalarFloat>,
                                       scene_bbox.max + dr::Epsilon<ScalarFloat>);
        }
        voxel_size = bbox.extents() / ScalarVector3f(res);
    }

    /// Voxel containing \c p.
    Vector3i voxel(const Point3f &p) const {
        return Vector3i(dr::floor((p - bbox.min) / voxel_size));
    }

    /// Row-major [x, y, z] index of the voxel containing \c p, and whether
    /// \c p is inside the grid.
    std::pair<UInt32, Mask> flat_index(const Point3f &p) const {
        Vector3i v = voxel(p);
        Mask in_bounds = dr::all(v >= 0) && dr::all(v < res);
        UInt32 idx = UInt32(v.z() + res.z() * (v.y() + res.y() * v.x()));
        return { idx, in_bounds };
    }
};

NAMESPACE_END(mitsuba)
