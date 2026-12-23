import mitsuba as mi
import drjit as dr

from ..tools import rectangle
from .utils import render_accumulator

ACC = {
    "type": "voxelflux",
    "bbox_min": [-0.49, -0.49, -0.49],
    "bbox_max": [0.49, 0.49, 0.49],
}


def light(lo=(-0.5, -0.5), hi=(0.5, 0.5), z=1, **kwargs):
    return {
        "type": "directionaltarget",
        "target": rectangle(lo, hi, z),
        "irradiance": 1.0,
        "direction": [0, 0, -1],
        **kwargs,
    }


def flux_in_out(res):
    flux_in = dr.sum(res[1, :, 0, 0, 0, 0], axis=None) + res[0, 0, 1, 0, 0] + res[0, 1, 0, 1, 0] + res[0, 2, 0, 0, 1]
    flux_out = dr.sum(res[0, :, 0, 0, 0, 0], axis=None) + res[1, 0, 1, 0, 0] + res[1, 1, 0, 1, 0] + res[1, 2, 0, 0, 1]
    return flux_in, flux_out


def test_construct(variant_scalar_rgb):
    assert mi.load_dict({"type": "voxelflux"}) is not None
    acc = mi.load_dict({**ACC, "res_x": 1, "res_y": 2, "res_z": 3})
    assert acc.develop().shape == (2, 3, 2, 3, 4, 1)


def test_voxelflux(variant_scalar_rgb):
    res = render_accumulator(ACC, {"light": light()}, spp=1)
    gt = dr.zeros(mi.TensorXf, (2, 3, 2, 2, 2, 1))
    gt[0, 2, 0, 0, :] = 1.0
    assert dr.allclose(res, gt)

    mirror = {"type": "rectangle", "bsdf": {"type": "conductor"},
              "to_world": mi.ScalarTransform4f().scale([2, 2, 1])}
    res = render_accumulator(ACC, {"light": light(), "surface": mirror}, spp=1)
    gt = dr.zeros(mi.TensorXf, (2, 3, 2, 2, 2, 1))
    gt[:, 2, 0, 0, 1] = 1.0
    assert dr.allclose(res, gt)


def test_energy_conservation(variant_scalar_rgb):
    surface = {"type": "rectangle", "bsdf": {"type": "diffuse", "reflectance": 1.0},
               "to_world": mi.ScalarTransform4f().scale([2, 2, 1])}
    res = render_accumulator(ACC, {"light": light(), "surface": surface}, spp=100)
    flux_in, flux_out = flux_in_out(res)
    assert dr.allclose(flux_in, flux_out)
