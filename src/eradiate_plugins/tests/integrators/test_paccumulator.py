import mitsuba as mi
import drjit as dr
import pytest

from ..accumulators.utils import render_accumulator


def test_nullsensor(variant_scalar_rgb):
    scene = mi.load_dict({
        "type": "scene",
        "sensor": {"type": "nullsensor"},
        "integrator": {"type": "paccumulator"},
        "light": {"type": "directional", "direction": [0, 0, -1]},
    })
    assert tuple(scene.sensors()[0].film().size()) == (1, 1)
    assert dr.allclose(mi.render(scene, spp=4), 0)

    with pytest.raises(RuntimeError, match="does not take a film"):
        mi.load_dict({"type": "nullsensor", "film": {"type": "hdrfilm"}})


def test_n_paths(variants_all_rgb):
    acc = mi.load_dict({"type": "count"})
    assert acc.n_paths() == 0
    assert dr.all(acc.develop() == 0, axis=None)

    scene = mi.load_dict({
        "type": "scene",
        "sensor": {"type": "nullsensor"},
        "integrator": {"type": "paccumulator", "samples_per_pass": 4, "c": acc},
        "light": {"type": "directional", "direction": [0, 0, -1]},
        "floor": {"type": "rectangle"},
    })
    mi.render(scene, spp=12)
    assert acc.n_paths() == 12
    params = mi.traverse(scene.integrator())
    assert params["c.n_paths"] == 12
    assert dr.allclose(acc.develop(), params["c.data"] / 12)


def test_accumulator_pbox(variant_scalar_rgb):
    def render(periodic_box : bool):
        pbox = {"pbox_min": (-1, -1, -1), "pbox_max": (1, 1, 1)} if periodic_box else {}
        return render_accumulator({"type": "count"}, {
            "surface": {
                "type": "rectangle",
                'to_world': mi.ScalarTransform4f.look_at(
                    origin=(0, 0.05, 0),
                    target=(0, 1, 0),
                    up=(0, 0, 1),
                ),
                "bsdf":{
                    "type":"diffuse",
                    "reflectance":0.,
                },
            },
            "emitter": {
                'type': 'rectangle',
                'to_world': mi.ScalarTransform4f.look_at(
                    origin=(0, -0.05, 0),
                    target=(0, -1, 0),
                    up=(0, 0, 1),
                ),
                'area_emitter': {
                    'type': 'directionalarea',
                    'radiance': {'type': 'rgb', 'value': (1.0, 0.5, 0.2)},
                },
            },
        }, spp=10, integrator=pbox)

    assert dr.allclose(render(periodic_box=False), 0)
    assert dr.allclose(render(periodic_box=True), 1)


def test_accumulator_pbox_medium(variant_scalar_mono):
    """
    A non-absorbing medium wider than the periodic box, above an absorbing
    ground: the net flux entering the voxel must equal the flux absorbed by
    the ground inside it.
    """
    pbox_min, pbox_max = [-0.5, -0.5, -0.5], [0.5, 0.5, 1.0]
    bbox_min, bbox_max = [-0.49, -0.49, -0.49], [0.49, 0.49, 0.49]

    def render(accumulator):
        # No Russian roulette and no max depth: paths only end by escaping
        # or being absorbed, so the energy balance holds per path.
        integrator = {"max_depth": -1, "rr_depth": 1000,
                      "pbox_min": pbox_min, "pbox_max": pbox_max}
        return render_accumulator(accumulator, {
            "light": {
                "type": "directionalperiodic",
                "pbox_min": pbox_min,
                "pbox_max": pbox_max,
                "irradiance": 1.0,
                "direction": [0, 0, -1],
            },
            "ground": {
                "type": "rectangle",
                "bsdf": {"type": "diffuse", "reflectance": 0.5},
                "to_world": mi.ScalarTransform4f().scale([2, 2, 1]),
            },
            "layer": {
                "type": "cube",
                "bsdf": {"type": "null"},
                "interior": {"type": "homogeneous", "albedo": 1.0, "sigma_t": 3.0},
                "to_world": mi.ScalarTransform4f().translate([0, 0, 0.25])
                @ mi.ScalarTransform4f().scale([1, 1, 0.15]),
            },
        }, spp=1000, integrator=integrator)

    flux = render({"type": "voxelflux", "bbox_min": bbox_min, "bbox_max": bbox_max})
    absorbed = render({"type": "absorbedflux", "bbox_min": bbox_min, "bbox_max": bbox_max})

    flux_in = dr.sum(flux[1, :, 0, 0, 0, 0], axis=None) + flux[0, 0, 1, 0, 0] + flux[0, 1, 0, 1, 0] + flux[0, 2, 0, 0, 1]
    flux_out = dr.sum(flux[0, :, 0, 0, 0, 0], axis=None) + flux[1, 0, 1, 0, 0] + flux[1, 1, 0, 1, 0] + flux[1, 2, 0, 0, 1]
    absorbed = dr.sum(absorbed, axis=None)

    assert dr.all(absorbed > 0.1, axis=None)
    assert dr.allclose(flux_in - flux_out, absorbed, rtol=1e-4)