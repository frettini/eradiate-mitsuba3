import drjit as dr
import mitsuba as mi
import pytest

from ..accumulators.utils import render_accumulator, render_accumulators
from ..tools import rectangle


def test_nullsensor(variant_scalar_rgb):
    scene = mi.load_dict(
        {
            "type": "scene",
            "sensor": {"type": "nullsensor"},
            "integrator": {"type": "paccumulator"},
            "light": {"type": "directional", "direction": [0, 0, -1]},
        }
    )
    assert tuple(scene.sensors()[0].film().size()) == (1, 1)
    assert dr.allclose(mi.render(scene, spp=4), 0)

    with pytest.raises(RuntimeError, match="does not take a film"):
        mi.load_dict({"type": "nullsensor", "film": {"type": "hdrfilm"}})


def test_n_paths(variants_all_rgb):
    acc = mi.load_dict({"type": "count"})
    assert acc.n_paths() == 0
    assert dr.all(acc.develop() == 0, axis=None)

    scene = mi.load_dict(
        {
            "type": "scene",
            "sensor": {"type": "nullsensor"},
            "integrator": {"type": "paccumulator", "samples_per_pass": 4},
            "c": acc,
            "light": {"type": "directional", "direction": [0, 0, -1]},
            "floor": {"type": "rectangle"},
        }
    )
    mi.render(scene, spp=12)
    assert acc.n_paths() == 12
    params = mi.traverse(scene)
    assert params["c.n_paths"] == 12
    assert dr.allclose(acc.develop(), params["c.data"] / 12)


def make_scene(**objects):
    return {
        "type": "scene",
        "sensor": {"type": "nullsensor"},
        "integrator": {"type": "paccumulator"},
        "light": {"type": "directional", "direction": [0, 0, -1]},
        "floor": {"type": "rectangle", "id": "floor"},
        **objects,
    }


def test_scene_accumulators(variants_all_rgb):
    # The scene lists its accumulators, in order
    scene = mi.load_dict(
        make_scene(a={"type": "count"}, b={"type": "voxelflux", "id": "foo"})
    )
    assert [type(x) for x in scene.accumulators()] == [mi.Accumulator] * 2
    assert [x.id() for x in scene.accumulators()] == ["a", "foo"]
    assert mi.load_dict(make_scene()).accumulators() == []

    # They are also used by an integrator the scene does not own
    mi.render(scene, spp=4)
    ref = [x.develop() for x in scene.accumulators()]
    assert dr.sum(ref[0], axis=None) > 0
    integrator = mi.load_dict({"type": "paccumulator", "max_depth": 0})
    mi.render(scene, integrator=integrator, spp=4)
    assert all(dr.all(x.develop() == 0, axis=None) for x in scene.accumulators())
    integrator = mi.load_dict({"type": "paccumulator"})
    mi.render(scene, integrator=integrator, spp=4)
    for x, r in zip(scene.accumulators(), ref):
        assert dr.allclose(x.develop(), r)


def test_accumulator_invalid_lpe(variant_scalar_rgb):
    for lpe in ["(S", "<S,a", "<L,a>", "", "S{2,1}L"]:
        with pytest.raises(RuntimeError, match="LPE"):
            mi.load_dict({"type": "count", "lpe": lpe})
    # Too large if read from the camera, small from the light
    mi.load_dict({"type": "count", "lpe": ".*S.{20}L"})


def test_lpe_recompile(variants_all_rgb):
    # One integrator follows the patterns and tags of the scene it renders
    def count(lpe):
        return {"type": "count", "lpe": lpe, "bbox_min": [-2] * 3, "bbox_max": [2] * 3}

    tagged, untagged, all_, medium = map(
        count, ["<S,t>.*L", "<S,^t>.*L", ".*L", "V.*L"]
    )
    # Never hit, below the floor
    hidden = {
        "type": "rectangle",
        "id": "hidden",
        "to_world": mi.ScalarTransform4f().translate([0, 0, -1]),
    }
    cases = [
        # (scene objects, whether each accumulator records something)
        ({"tags": "t:floor", "a": tagged, "b": untagged}, [True, False]),
        # Same patterns, other tags
        (
            {"tags": "t:hidden", "hidden": hidden, "a": tagged, "b": untagged},
            [False, True],
        ),
        # Other patterns
        ({"a": medium, "b": all_}, [False, True]),
        # Other number of accumulators
        ({"a": all_, "b": medium, "c": all_}, [True, False, True]),
        ({}, []),
    ]

    integrator = mi.load_dict({"type": "paccumulator"})
    scenes = [mi.load_dict(make_scene(**objects)) for objects, _ in cases]
    for _ in range(2):
        for scene, (_, expected) in zip(scenes, cases):
            mi.render(scene, integrator=integrator, spp=100)
            assert [
                bool(dr.any(x.develop() > 0, axis=None)) for x in scene.accumulators()
            ] == expected


def test_accumulator_pbox(variant_scalar_rgb):
    def render(periodic_box: bool):
        pbox = {"pbox_min": (-1, -1, -1), "pbox_max": (1, 1, 1)} if periodic_box else {}
        return render_accumulator(
            {"type": "count", **pbox},
            {
                "surface": {
                    "type": "rectangle",
                    "to_world": mi.ScalarTransform4f.look_at(
                        origin=(0, 0.05, 0),
                        target=(0, 1, 0),
                        up=(0, 0, 1),
                    ),
                    "bsdf": {
                        "type": "diffuse",
                        "reflectance": 0.0,
                    },
                },
                "emitter": {
                    "type": "rectangle",
                    "to_world": mi.ScalarTransform4f.look_at(
                        origin=(0, -0.05, 0),
                        target=(0, -1, 0),
                        up=(0, 0, 1),
                    ),
                    "area_emitter": {
                        "type": "directionalarea",
                        "radiance": {"type": "rgb", "value": (1.0, 0.5, 0.2)},
                    },
                },
            },
            spp=10,
            integrator=pbox,
        )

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
        integrator = {
            "max_depth": -1,
            "rr_depth": 1000,
            "pbox_min": pbox_min,
            "pbox_max": pbox_max,
        }
        return render_accumulator(
            accumulator,
            {
                "light": {
                    "type": "directionaltarget",
                    "target": rectangle(pbox_min[:2], pbox_max[:2], pbox_max[2]),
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
            },
            spp=1000,
            integrator=integrator,
        )

    grid = {"bbox_min": bbox_min, "bbox_max": bbox_max, "pbox_min": pbox_min,
            "pbox_max": pbox_max}
    flux = render({"type": "voxelflux", **grid})
    absorbed = render({"type": "absorbedflux", **grid})

    flux_in = (
        dr.sum(flux[1, :, 0, 0, 0, 0], axis=None)
        + flux[0, 0, 1, 0, 0]
        + flux[0, 1, 0, 1, 0]
        + flux[0, 2, 0, 0, 1]
    )
    flux_out = (
        dr.sum(flux[0, :, 0, 0, 0, 0], axis=None)
        + flux[1, 0, 1, 0, 0]
        + flux[1, 1, 0, 1, 0]
        + flux[1, 2, 0, 0, 1]
    )
    absorbed = dr.sum(absorbed, axis=None)

    assert dr.all(absorbed > 0.1, axis=None)
    assert dr.allclose(flux_in - flux_out, absorbed, rtol=1e-4)


def test_pbox_canopy_only(variant_scalar_mono):
    """
    A box over the canopy only gives the results of a box over the whole
    scene (scattering layer, tagged canopy, ground), with an oblique target
    emitter above the box.
    """
    T = mi.ScalarTransform4f
    th, ph = dr.deg2rad(60.0), dr.deg2rad(30.0)
    d = [-dr.sin(th) * dr.cos(ph), -dr.sin(th) * dr.sin(ph), -dr.cos(th)]
    lo, hi = [-0.5, -0.5], [0.5, 0.5]
    leaf = {"type": "ref", "id": "leaf_bsdf"}
    objects = {
        "light": {"type": "directionaltarget", "target": rectangle(lo, hi, 1.05),
                  "direction": d},
        "ground": {"type": "rectangle", "bsdf": {"type": "diffuse", "reflectance": 0.3},
                   "to_world": T().scale(10)},
        # Laterally infinite for the paths: never left through its sides
        "layer": {"type": "cube", "bsdf": {"type": "null"},
                  "interior": {"type": "homogeneous", "albedo": 0.8, "sigma_t": 1.5},
                  "to_world": T().translate([0, 0, 0.475]) @ T().scale([1000, 1000, 0.525])},
        "leaf_bsdf": {"type": "diffuse", "reflectance": 0.4},
        "l1": {"type": "rectangle", "bsdf": leaf,
               "to_world": T().translate([-0.2, 0.1, 0.1]) @ T().rotate([1, 0, 0], 30)
               @ T().scale(0.15)},
        "l2": {"type": "rectangle", "bsdf": leaf,
               "to_world": T().translate([0.2, -0.15, 0.2]) @ T().rotate([0, 1, 0], -40)
               @ T().scale(0.15)},
        "l3": {"type": "disk", "bsdf": leaf,
               "to_world": T().translate([0.05, 0.2, 0.28]) @ T().scale(0.12)},
    }

    def render(top):
        box = {"pbox_min": lo + [-0.1], "pbox_max": hi + [top]}
        canopy = {"bbox_min": lo + [0.0], "bbox_max": hi + [0.35],
                  "res_x": 2, "res_y": 2, "res_z": 2, **box}
        # Clear of the ground and the layer's top, where segments end
        column = {"bbox_min": lo + [0.02], "bbox_max": hi + [0.98], "res_z": 4, **box}
        accs = {
            "absorbed": {"type": "absorbedflux", "lpe": "<S,leaf>.*L", **canopy},
            "count": {"type": "count", "lpe": "<S,leaf>.*L", **canopy},
            "flux": {"type": "voxelflux", **column},
            "medium": {"type": "count", "lpe": "V.*L", **column},
        }
        return render_accumulators(accs, objects, spp=2_000_000, tags="leaf:leaf_bsdf",
                                   integrator={"max_depth": -1, **box})

    everything, canopy = render(1.05), render(0.35)
    for k, ref in everything.items():
        assert dr.sum(ref, axis=None) > 0
        atol = 1e-3 * dr.max(dr.abs(ref), axis=None)
        assert dr.allclose(canopy[k], ref, rtol=0.06, atol=atol), k


def test_pbox_world_media(variant_scalar_mono):
    """
    A path crossing cells in the slab (grazing, specular ground) leaves it
    through the top: above, media are met at world positions.
    """
    T = mi.ScalarTransform4f
    # Ground hit at x = 1.25, top of the slab at x = 2.92 (cell 3), then
    # z = 0.3 at x = 3.75 and z = 0.6 at x = 6.25.
    objects = {
        # Rays start inside the slab
        "light": {"type": "directionaltarget", "ray_offset": 0.0,
                  "target": rectangle([-0.01, -0.01], [0.01, 0.01], 0.15),
                  "direction": [1, 0, -0.12]},
        "ground": {"type": "rectangle", "bsdf": {"type": "conductor"},
                   "to_world": T().scale(20)},
    }

    def render(x_center):
        fog = {"type": "cube", "bsdf": {"type": "null"},
               "interior": {"type": "homogeneous", "albedo": 1.0, "sigma_t": 50.0},
               "to_world": T().translate([x_center, 0, 0.45]) @ T().scale([1.4, 0.2, 0.15])}
        return render_accumulator(
            {"type": "count", "lpe": "V.*L", "bbox_min": [-20] * 3, "bbox_max": [20] * 3},
            {**objects, "fog": fog}, spp=10,
            integrator={"pbox_min": [-0.5, -0.5, -0.1], "pbox_max": [0.5, 0.5, 0.2]},
        )

    assert dr.all(render(5.0) > 0, axis=None)  # on the world path
    assert dr.all(render(5.0 - 3) == 0, axis=None)  # on the folded one


def test_pbox_flights(variant_scalar_mono_double):
    """
    Plane-parallel scene, oblique light: flights crossing several cells record
    each face crossing once. A grid equal to the box laterally sums to a wide
    grid without a box, sees each lateral crossing as an exit and an entry,
    and the incoming flux once at its top, the box's.
    """
    T = mi.ScalarTransform4f
    th, ph = dr.deg2rad(60.0), dr.deg2rad(30.0)
    d = [-dr.sin(th) * dr.cos(ph), -dr.sin(th) * dr.sin(ph), -dr.cos(th)]
    box = {"pbox_min": [-0.5, -0.5, -0.1], "pbox_max": [0.5, 0.5, 1.0]}
    objects = {
        "light": {"type": "directionaltarget",
                  "target": rectangle([-0.5, -0.5], [0.5, 0.5], 1.05), "direction": d},
        "ground": {"type": "rectangle", "bsdf": {"type": "diffuse", "reflectance": 0.5},
                   "to_world": T().scale(10)},
        "layer": {"type": "cube", "bsdf": {"type": "null"},
                  "interior": {"type": "homogeneous", "albedo": 0.8, "sigma_t": 1.0},
                  "to_world": T().translate([0, 0, 0.425]) @ T().scale([1000, 1000, 0.475])},
    }
    # Bottom clear of the ground, where flights end
    wide = {"bbox_min": [-1000, -1000, 0.02], "bbox_max": [1000, 1000, 1.0], "res_z": 4}
    accs = {
        "box": {"type": "voxelflux", "bbox_min": [-0.5, -0.5, 0.02],
                "bbox_max": [0.5, 0.5, 1.0], "res_x": 2, "res_y": 2, "res_z": 4, **box},
        "wide": {"type": "voxelflux", **wide},
        "above": {"type": "voxelflux", **wide, "bbox_max": [1000, 1000, 1.02]},
    }
    r = render_accumulators(accs, objects, spp=20_000, integrator={"max_depth": -1, **box})
    flux, wide, above = r["box"], r["wide"], r["above"]

    assert dr.all(wide[0, 2, 0, 0, 4] > 0, axis=None)
    assert dr.allclose(wide[0, 2, 0, 0, 4], above[0, 2, 0, 0, 4], rtol=1e-9)
    for direction in range(2):
        for z in range(5):
            assert dr.allclose(dr.sum(flux[direction, 2, :2, :2, z], axis=None),
                               wide[direction, 2, 0, 0, z], rtol=1e-9)
        assert dr.allclose(flux[direction, 0, 2, :2, :4], flux[direction, 0, 0, :2, :4],
                           rtol=1e-9)
        assert dr.allclose(flux[direction, 1, :2, 2, :4], flux[direction, 1, :2, 0, :4],
                           rtol=1e-9)


def test_pbox_killed_flight(variant_scalar_rgb):
    """
    A path parallel to the box's y faces crosses them until the integrator
    kills it: its flight is still recorded, crossing each face once.
    """
    T = mi.ScalarTransform4f
    # Outside the box, emitting along -y
    emitter = {
        "type": "rectangle",
        "to_world": T().look_at(origin=[0, 5.3, 0], target=[0, 4.3, 0], up=[0, 0, 1])
        @ T().scale(0.5),
        "area_emitter": {"type": "directionalarea", "radiance": 1.0},
    }
    flux = render_accumulator(
        {"type": "voxelflux", "bbox_min": [-1, -10, -1], "bbox_max": [1, 5, 1], "res_y": 3},
        {"emitter": emitter}, spp=4,
        integrator={"pbox_min": [-1, -1, -1], "pbox_max": [1, 1, 1]},
    )
    y_faces = flux[0, 1, 0, :, 0, 0]
    assert dr.all(y_faces > 0, axis=None)
    assert dr.all(y_faces == y_faces[0], axis=None)


EXCLUDE_T = "(<S,^t>|<V,^t>).*L"


def error(e):
    # AD variants wrap render errors in a custom-op error
    return str(e.value.__cause__ or e.value)


def test_tags(variants_all_rgb):
    # Events excluded by the pattern are not recorded, segments ignore tags.
    objects = {
        "light": {"type": "directional", "direction": [0, 0, -1]},
        "floor": {"type": "rectangle", "bsdf": {"type": "diffuse", "id": "floor_bsdf"}},
    }

    def render(lpe=".*L", tags=None):
        accs = {"count": {"type": "count", "lpe": lpe}, "flux": {"type": "voxelflux"}}
        return render_accumulators(accs, objects, spp=100, tags=tags)

    ref = render()
    assert dr.sum(ref["count"], axis=None) > 0

    for tags in [
        "t:floor_bsdf",
        " t : floor ;",
        "\n  t:\n    floor_bsdf,\n  ;\n",
        "t:floor,floor_bsdf",
    ]:
        res = render(EXCLUDE_T, tags)
        assert dr.all(res["count"] == 0, axis=None)
        assert dr.allclose(res["flux"], ref["flux"])
        # A tag no pattern names changes nothing.
        res = render(tags=tags)
        assert dr.allclose(res["count"], ref["count"])
        res = render("<S,t>.*L", tags)
        assert dr.allclose(res["count"], ref["count"])

    # A pattern tag the scene doesn't declare is raised at render.
    for tags in [None, "u:floor"]:
        with pytest.raises(RuntimeError) as e:
            render(EXCLUDE_T, tags)
        assert 'LPE tag "t" is not declared' in error(e)


def test_phase_tags(variant_scalar_mono):
    # The null boundary pushes no event: tagging the phase function leaves nothing to count.
    objects = {
        "light": {"type": "directional", "direction": [0, 0, -1]},
        "fog": {
            "type": "cube",
            "bsdf": {"type": "null"},
            "interior": {
                "type": "homogeneous",
                "sigma_t": 1.0,
                "albedo": 0.5,
                "phase": {"type": "isotropic", "id": "fog_phase"},
            },
        },
    }
    ref = render_accumulator({"type": "count"}, objects, spp=100)
    res = render_accumulator(
        {"type": "count", "lpe": "<V,^fog>.*L"}, objects, spp=100, tags="fog:fog_phase"
    )
    assert dr.sum(ref, axis=None) > 0
    assert dr.all(res == 0, axis=None)


def test_shapegroup_tags(variants_all_rgb):
    # Tagging a shapegroup tags its children in every instance.
    objects = {
        "light": {"type": "directional", "direction": [0, 0, -1]},
        "group": {"type": "shapegroup", "leaf": {"type": "rectangle", "id": "leaf"}},
        "inst_a": {
            "type": "instance",
            "shapegroup": {"type": "ref", "id": "group"},
            "to_world": mi.ScalarTransform4f().translate([-0.5, 0, 0]).scale(0.4),
        },
        "inst_b": {
            "type": "instance",
            "shapegroup": {"type": "ref", "id": "group"},
            "to_world": mi.ScalarTransform4f().translate([0.5, 0, 0]).scale(0.4),
        },
    }

    def render(lpe=".*L", tags=None):
        return render_accumulator(
            {"type": "count", "lpe": lpe}, objects, spp=100, tags=tags
        )

    assert dr.sum(render(), axis=None) > 0
    for tags in ["t:group", "t:leaf"]:
        assert dr.all(render(EXCLUDE_T, tags) == 0, axis=None)

    with pytest.raises(RuntimeError, match="is an instance"):
        mi.load_dict({"type": "scene", "tags": "t:inst_a", **objects})


def test_shapegroup_shape_tag_wins(variants_all_rgb):
    # A shape tagged u in a shapegroup tagged t keeps u, the group's other
    # shapes take t.
    objects = {
        "light": {"type": "directional", "direction": [0, 0, -1]},
        "group": {
            "type": "shapegroup",
            "leaf": {
                "type": "rectangle",
                "id": "leaf",
                "to_world": mi.ScalarTransform4f().translate([-0.5, 0, 0]).scale(0.4),
            },
            "stem": {
                "type": "rectangle",
                "to_world": mi.ScalarTransform4f().translate([0.5, 0, 0]).scale(0.4),
            },
        },
        "inst": {"type": "instance", "shapegroup": {"type": "ref", "id": "group"}},
    }
    accs = {
        k: {"type": "count", "lpe": lpe}
        for k, lpe in [("t", "<S,t>.*L"), ("u", "<S,u>.*L"), ("all", "S.*L")]
    }
    res = render_accumulators(accs, objects, spp=1000, tags="t:group;u:leaf")
    assert dr.sum(res["t"], axis=None) > 0 and dr.sum(res["u"], axis=None) > 0
    assert dr.allclose(res["t"] + res["u"], res["all"])


def test_bsdf_tag_wins(variants_all_rgb):
    # A surface event carries its BSDF's tag if it has one, else its shape's.
    objects = {
        "light": {"type": "directional", "direction": [0, 0, -1]},
        "floor": {"type": "rectangle", "bsdf": {"type": "diffuse", "id": "floor_bsdf"}},
    }
    accs = {
        "a": {"type": "count", "lpe": "<S,a>.*L"},
        "b": {"type": "count", "lpe": "<S,b>.*L"},
        "all": {"type": "count"},
    }
    res = render_accumulators(accs, objects, spp=100, tags="a:floor_bsdf;b:floor")
    assert dr.sum(res["all"], axis=None) > 0
    assert dr.allclose(res["a"], res["all"])
    assert dr.all(res["b"] == 0, axis=None)
    # Chosen on scene tags: a BSDF tag no pattern names still hides the shape's.
    res = render_accumulators(
        {"b": accs["b"]}, objects, spp=100, tags="a:floor_bsdf;b:floor"
    )
    assert dr.all(res["b"] == 0, axis=None)
    # Shape tag only: used.
    res = render_accumulators(
        {k: accs[k] for k in ["b", "all"]}, objects, spp=100, tags="b:floor"
    )
    assert dr.allclose(res["b"], res["all"])


def test_unnamed_tags(variants_all_rgb):
    # A scene tag no pattern names changes nothing, and patterns find their
    # tags by name, whatever the scene's numbering.
    objects = {
        "box": {
            "type": "cube",
            "flip_normals": True,
            "bsdf": {"type": "diffuse", "reflectance": 0.8, "id": "box_bsdf"},
        },
        "block": {
            "type": "cube",
            "to_world": mi.ScalarTransform4f().translate([0.3, 0, -0.6]).scale(0.3),
            "bsdf": {"type": "diffuse", "reflectance": 0.5, "id": "block_bsdf"},
        },
        "light": {
            "type": "directionaltarget",
            "target": rectangle([-0.5, -0.5], [0.5, 0.5], 0.1),
            "ray_offset": 0.0,  # rays start inside the box
            "direction": [0.2, 0.1, -1],
        },
    }
    bbox = {"bbox_min": [-1, -1, -1], "bbox_max": [1, 1, 1], "res_x": 2, "res_z": 2}
    accs = {
        "a": {"type": "count", "lpe": "<S,a>.*L", **bbox},
        "na": {"type": "count", "lpe": "<S,a><S,^a>.*L", **bbox},
        "f": {"type": "voxelflux", "lpe": "(<S,a>|S){2}L", **bbox},
    }

    def render(tags):
        return render_accumulators(accs, objects, spp=1000, tags=tags)

    ref, res = render("a:box_bsdf"), render("u:block_bsdf;a:box_bsdf")
    for k in accs:
        assert dr.sum(ref[k], axis=None) > 0
        assert dr.allclose(res[k], ref[k], atol=0, rtol=1e-6)


def test_lpe_depth(variants_all_rgb):
    # Patterns counting events back to L select the same events as depth ranges.
    objects = {
        "box": {
            "type": "cube",
            "flip_normals": True,
            "bsdf": {"type": "diffuse", "reflectance": 0.8},
        },
        "light": {
            "type": "directionaltarget",
            "target": rectangle([-0.5, -0.5], [0.5, 0.5], 0.1),
            "ray_offset": 0.0,  # rays start inside the box
            "direction": [0, 0, -1],
        },
    }
    bbox = {"bbox_min": [-1, -1, -1], "bbox_max": [1, 1, 1], "res_x": 2, "res_z": 2}
    res = render_accumulators(
        {
            "d0": {"type": "count", "max_depth": 1, **bbox},
            "l0": {"type": "count", "lpe": ".L", **bbox},
            "d12": {"type": "count", "min_depth": 1, "max_depth": 3, **bbox},
            "l12": {"type": "count", "lpe": "S{2,3}L", **bbox},
            "none": {"type": "count", "min_depth": 1, "lpe": ".L", **bbox},
            "fd0": {"type": "voxelflux", "max_depth": 1, **bbox},
            "fl0": {"type": "voxelflux", "lpe": "L", **bbox},
        },
        objects,
        spp=1000,
        integrator={"max_depth": 10, "rr_depth": 1000},
    )

    assert dr.sum(res["d0"], axis=None) > 0 and dr.sum(res["d12"], axis=None) > 0
    assert dr.allclose(res["d0"], res["l0"])
    assert dr.allclose(res["d12"], res["l12"])
    assert dr.all(res["none"] == 0, axis=None)
    assert dr.allclose(res["fd0"], res["fl0"])
