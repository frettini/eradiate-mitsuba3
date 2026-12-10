import drjit as dr
import mitsuba as mi
import pytest


def test_tag_getter(variants_all_rgb):
    scene = mi.load_dict(
        {
            "type": "scene",
            "tags": "b:floor_bsdf;s:floor;b:wall_bsdf",
            "floor": {
                "type": "rectangle",
                "bsdf": {"type": "diffuse", "id": "floor_bsdf"},
            },
            "wall": {
                "type": "rectangle",
                "bsdf": {"type": "diffuse", "id": "wall_bsdf"},
                "to_world": mi.ScalarTransform4f().translate([0, 0, 1]),
            },
            "fog": {
                "type": "cube",
                "bsdf": {"type": "null"},
                "interior": {
                    "type": "homogeneous",
                    "sigma_t": 1.0,
                    "phase": {"type": "isotropic", "id": "fog_phase"},
                },
            },
        },
        optimize=False,
    )  # keeps the identical diffuse BSDFs apart
    assert scene.tag_names() == ["", "b", "s"]
    assert [scene.tag_name(t) for t in range(3)] == ["", "b", "s"]
    with pytest.raises(RuntimeError, match="invalid tag 3"):
        scene.tag_name(3)
    shapes = {s.id(): s for s in scene.shapes()}
    assert shapes["floor"].tag() == 2 and shapes["floor"].bsdf().tag() == 1
    assert shapes["wall"].tag() == 0 and shapes["wall"].bsdf().tag() == 1
    assert shapes["fog"].tag() == 0
    assert shapes["fog"].interior_medium().phase_function().tag() == 0

    if dr.is_jit_v(mi.Float):
        # Vectorized getters (DRJIT_CALL_GETTER)
        ptrs = scene.shapes_dr()
        tags = {shapes[k]: v for k, v in [("floor", 2), ("wall", 0), ("fog", 0)]}
        assert list(ptrs.tag()) == [tags[s] for s in scene.shapes()]
        assert list(ptrs.bsdf().tag()) == [s.bsdf().tag() for s in scene.shapes()]


def test_tags_load_errors(variants_all_rgb):
    # Scene errors are raised at load.
    objects = {
        "light": {"type": "directional", "direction": [0, 0, -1]},
        "floor": {"type": "rectangle", "bsdf": {"type": "diffuse", "id": "floor_bsdf"}},
    }
    for tags, msg in [
        ("t:nope", 'no object with id "nope"'),
        ("t:light", '"light" is not a BSDF'),
        ("t", "invalid entry"),
        ("t:floor;u:floor", "several tags"),
    ]:
        with pytest.raises(RuntimeError, match=msg):
            mi.load_dict({"type": "scene", "tags": tags, **objects})


def test_tags_shared_id(variant_scalar_rgb):
    # A nested object without an id takes its key as id: shape and BSDF are both "x".
    with pytest.raises(RuntimeError, match="different types"):
        mi.load_dict(
            {
                "type": "scene",
                "tags": "t:x",
                "x": {"type": "rectangle", "x": {"type": "diffuse"}},
            }
        )
