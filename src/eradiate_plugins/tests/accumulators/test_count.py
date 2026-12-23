import mitsuba as mi
import drjit as dr
import pytest

from ..tools import rectangle
from .utils import render_accumulator, render_accumulators


def light(lo=(-0.5, -0.5), hi=(0.5, 0.5), z=1, **kwargs):
    return {
        "type": "directionaltarget",
        "target": rectangle(lo, hi, z),
        "irradiance": 1.0,
        "direction": [0, 0, -1],
        **kwargs,
    }


def test_construct(variant_scalar_rgb):
    assert "CountAccumulator" in str(mi.load_dict({"type": "count"}))
    acc = mi.load_dict({"type": "count", "bbox_min": [-1] * 3, "bbox_max": [1] * 3,
                        "res_x": 2, "res_y": 3, "res_z": 4})
    assert acc.develop().shape == (2, 3, 4, 1)

    acc = mi.load_dict({"type": "count"})
    assert (acc.min_depth(), acc.max_depth(), acc.lpe()) == (0, 2**32 - 1, ".*L")
    acc = mi.load_dict({"type": "count", "min_depth": 1, "max_depth": 3, "lpe": "S.L"})
    assert (acc.min_depth(), acc.max_depth(), acc.lpe()) == (1, 3, "S.L")


def test_construct_bbox_pair(variant_scalar_rgb):
    with pytest.raises(RuntimeError, match="together"):
        mi.load_dict({"type": "count", "bbox_min": [-1, -1, -1]})


def test_count(variant_scalar_rgb):
    res = render_accumulator(
        {"type": "count", "bbox_min": [-1] * 3, "bbox_max": [1] * 3},
        {"surface": {"type": "rectangle"}, "light": light()},
        spp=10,
    )
    assert dr.allclose(res, 1)


def test_count_scene_bbox(variant_scalar_rgb):
    # Without a bbox, the scene's is used
    res = render_accumulator(
        {"type": "count"}, {"surface": {"type": "rectangle"}, "light": light()}, spp=10
    )
    assert dr.allclose(res, 1)


def test_count_bbox(variant_scalar_rgb):
    res = render_accumulators(
        {
            "out": {"type": "count", "bbox_min": [-0.5, -0.5, -0.5], "bbox_max": [0, 0.5, 0.5]},
            "in": {"type": "count", "bbox_min": [0, -0.5, -0.5], "bbox_max": [0.5, 0.5, 0.5]},
        },
        {"surface": {"type": "rectangle"}, "light": light((0, -0.5), (0.5, 0.5), 0.5)},
        spp=10,
    )
    assert dr.allclose(res["out"], 0)
    assert dr.allclose(res["in"], 1)


def test_count_depth(variant_scalar_rgb):
    # Two mirrors facing each other: the path bounces at depths 0, 1, 2, ...
    res = render_accumulators(
        {
            "all": {"type": "count", "bbox_min": [-1] * 3, "bbox_max": [1] * 3},
            "first": {"type": "count", "bbox_min": [-1] * 3, "bbox_max": [1] * 3,
                      "max_depth": 1},
            "later": {"type": "count", "bbox_min": [-1] * 3, "bbox_max": [1] * 3,
                      "min_depth": 1},
        },
        {
            "bottom": {"type": "rectangle", "bsdf": {"type": "conductor"}},
            "top": {"type": "disk", "bsdf": {"type": "conductor"}, "flip_normals": True,
                    "to_world": mi.ScalarTransform4f().translate([0, 0, 0.5])},
            # Rays start between the mirrors
            "light": light(z=0.25, ray_offset=0.0),
        },
        spp=10,
        integrator={"max_depth": 5, "pbox_min": [-0.5, -0.5, -0.1], "pbox_max": [0.5, 0.5, 0.6]},
    )
    assert dr.allclose(res["first"], 1)
    assert dr.allclose(res["later"], 4)
    assert dr.allclose(res["all"], 5)
