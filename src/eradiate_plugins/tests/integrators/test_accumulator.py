import mitsuba as mi
import numpy as np


def test_accumulator_pbox(variant_scalar_rgb):
    def scene_dict(periodic_box : bool):
        if  periodic_box:
            integrator = mi.load_dict({
                "type":"paccumulator",
                "max_depth":10,
                "pbox_min":(-1,-1,-1),
                "pbox_max":( 1, 1, 1),
            })
        else:
            integrator = mi.load_dict({ "type":"paccumulator", "max_depth":10 })

        return mi.load_dict({
            "type": "scene",
            "sensor": {
                "type":"count",
                "film": {
                    "type": "volfilm",
                    "res_x": 1, "res_y": 1, "res_z": 1,
                }
            },
            "integrator": integrator,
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
        })

    scene = scene_dict(periodic_box=False)
    res = mi.render(scene, spp=10)
    assert np.allclose(res.numpy().squeeze(), np.array(0))

    scene = scene_dict(periodic_box=True)
    res = mi.render(scene, spp=10)
    assert np.allclose(res.numpy().squeeze(), np.array(1))


def test_accumulator_pbox_medium(variant_scalar_mono):
    """
    A non-absorbing medium wider than the periodic box, above an absorbing
    ground: the net flux entering the voxel must equal the flux absorbed by
    the ground inside it.
    """
    pbox_min, pbox_max = [-0.5, -0.5, -0.5], [0.5, 0.5, 1.0]
    bbox_min, bbox_max = [-0.49, -0.49, -0.49], [0.49, 0.49, 0.49]

    def render(sensor):
        scene = mi.load_dict({
            "type": "scene",
            "sensor": sensor,
            # No Russian roulette and no max depth: paths only end by escaping
            # or being absorbed, so the energy balance holds per path.
            "integrator": {
                "type": "paccumulator",
                "rr_depth": 1000,
                "pbox_min": pbox_min,
                "pbox_max": pbox_max,
            },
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
        })
        return mi.render(scene, spp=1000).numpy()

    flux = render({
        "type": "voxelflux",
        "film": {"type": "tensorfilm", "ndims": 6, "sizes": "2, 3, 2, 2, 2, 1"},
        "bbox_min": bbox_min,
        "bbox_max": bbox_max,
    })
    absorbed = render({
        "type": "absorbedflux",
        "film": {"type": "volfilm", "res_x": 1, "res_y": 1, "res_z": 1},
        "bbox_min": bbox_min,
        "bbox_max": bbox_max,
    })

    flux_in = flux[1, :, 0, 0, 0, 0].sum() + flux[0, 0, 1, 0, 0] + flux[0, 1, 0, 1, 0] + flux[0, 2, 0, 0, 1]
    flux_out = flux[0, :, 0, 0, 0, 0].sum() + flux[1, 0, 1, 0, 0] + flux[1, 1, 0, 1, 0] + flux[1, 2, 0, 0, 1]

    assert absorbed.sum() > 0.1
    assert np.allclose(flux_in - flux_out, absorbed.sum(), rtol=1e-4)