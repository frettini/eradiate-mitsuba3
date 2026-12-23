import mitsuba as mi
import drjit as dr

from ..tools import rectangle
from .utils import render_accumulator

ACC = {"type": "absorbedflux", "bbox_min": [-2, -2, -2], "bbox_max": [2, 2, 2]}


def light(z=1.0, direction=(0, 0, -1), lo=(-0.5, -0.5), hi=(0.5, 0.5), **kwargs):
    return {
        "type": "directionaltarget",
        "target": rectangle(lo, hi, z),
        "irradiance": 1.0,
        "direction": list(direction),
        **kwargs,
    }


def test_construct(variant_scalar_rgb):
    assert mi.load_dict({"type": "absorbedflux"}) is not None
    assert mi.load_dict(ACC).develop().shape == (1, 1, 1, 1)


def test_absorbedflux(variant_scalar_rgb):
    res = render_accumulator(
        ACC,
        {
            "surface": {"type": "rectangle", "bsdf": {"type": "diffuse", "reflectance": 0.3}},
            "light": light(),
        },
        spp=10,
    )
    assert dr.allclose(res, 0.7)


def closed_box(bsdf, direction):
    return {
        "surface": {"type": "cube", "flip_normals": True, "bsdf": bsdf},
        "light": light(0.1, direction, ray_offset=0.0),  # rays start inside
    }


NO_RR = {"max_depth": 1000, "rr_depth": 1000}


def test_closed_box(variant_scalar_rgb):
    diffuse = lambda r: {"type": "diffuse", "reflectance": r}
    res = render_accumulator(ACC, closed_box(diffuse(0.3), [0, 0, -1]), spp=1, integrator=NO_RR)
    assert dr.allclose(res, 1.0)

    cos45 = dr.cos(dr.deg2rad(45))
    res = render_accumulator(ACC, closed_box(diffuse(0.0), [-0.5, 0, -0.5]), spp=1, integrator=NO_RR)
    assert dr.allclose(res, cos45)

    res = render_accumulator(ACC, closed_box(diffuse(0.3), [-0.5, 0, -0.5]), spp=1, integrator=NO_RR)
    assert dr.allclose(res, cos45)


def test_closed_box_sampled_weights(variant_scalar_rgb):
    # roughplastic sample weights vary per sample (and can exceed 1), but the
    # absorption of each path telescopes to emitted - escaped = 1.
    bsdf = {"type": "roughplastic", "diffuse_reflectance": 0.5}
    res = render_accumulator(ACC, closed_box(bsdf, [0, 0, -1]), spp=4, integrator=NO_RR)
    assert dr.allclose(res, 1.0)


def test_back_face(variant_scalar_mono):
    # Paths hitting the back of a one-sided BSDF end there: fully absorbed,
    # not NaN. The leaf is lit from below by the ground.
    res = render_accumulator(
        {**ACC, "res_z": 4},
        {
            "ground": {"type": "rectangle", "bsdf": {"type": "diffuse", "reflectance": 1.0},
                       "to_world": mi.ScalarTransform4f().translate([0, 0, -1])
                       @ mi.ScalarTransform4f().scale(2)},
            "leaf": {"type": "rectangle", "bsdf": {"type": "diffuse", "reflectance": 0.5},
                     "to_world": mi.ScalarTransform4f().translate([0, 0, 0.5])
                     @ mi.ScalarTransform4f().scale(0.1)},
            "light": light(1.5, lo=(-2, -2), hi=(2, 2)),
        },
        spp=1000,
        integrator={"pbox_min": [-2, -2, -1.5], "pbox_max": [2, 2, 1.5]},
    )
    assert dr.all(dr.isfinite(res), axis=None)
    assert dr.all(res[0, 0, 2, 0] > 0, axis=None)  # leaf voxel


def test_absorbed_voxels(variant_scalar_rgb):
    res = render_accumulator(
        {"type": "absorbedflux", "bbox_min": [-1.0, -1, -0.1], "bbox_max": [1.0, 1.0, 1.0],
         "res_x": 2, "res_y": 1, "res_z": 3},
        {
            "surface": {"type": "rectangle", "bsdf": {"type": "diffuse", "reflectance": 0.7}},
            "light": light(lo=(0.0, -1), hi=(1.0, 1.0)),
        },
        spp=1,
        integrator={"max_depth": -1},
    )
    gt = dr.zeros(mi.TensorXf, (2, 1, 3, 1))
    gt[1, 0, 0] = 0.3 * 2
    assert dr.allclose(res, gt)
