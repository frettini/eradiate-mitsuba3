import drjit as dr
import mitsuba as mi
import pytest

AOVS = {
    "all": "C.*L",
    "direct": "CL",
    "single": "C.L",
    "multi": "C..+L",
    "floor": "C.*<S,floor>.*L",
    "nofloor": "CV*L",
}


def make_scene(lpe, **integrator):
    return {
        "type": "scene",
        "tags": "floor:floor_bsdf",
        "integrator": {"type": "eovolpath", "lpe": lpe, **integrator},
        "sensor": {
            "type": "perspective",
            "fov": 30,
            "to_world": mi.ScalarTransform4f().look_at(
                origin=[0, 0, 4], target=[0, 0, 0], up=[0, 1, 0]
            ),
            "film": {
                "type": "hdrfilm",
                "width": 4,
                "height": 4,
                "pixel_format": "rgb",
                "rfilter": {"type": "box"},
            },
        },
        "light": {"type": "directional", "direction": [0.3, 0, -1]},
        "floor": {
            "type": "rectangle",
            "bsdf": {"type": "diffuse", "id": "floor_bsdf"},
        },
        "cloud": {
            "type": "cube",
            "to_world": mi.ScalarTransform4f()
            .translate([0, 0, 0.6])
            .scale(0.5),
            "bsdf": {"type": "null"},
            "interior": {
                "type": "homogeneous",
                "albedo": 0.8,
                "sigma_t": 2.0,
                "ddis_threshold": 0.1,
            },
        },
    }


def check_lpe_aovs(**integrator):
    lpe = "; ".join(f"{name}: {pattern}" for name, pattern in AOVS.items())
    scene = mi.load_dict(make_scene(lpe, **integrator), optimize=False)
    img = mi.render(scene, spp=256)

    # One channel per AOV in mono (luminance film), R, G, B otherwise
    n = 1 if mi.is_monochromatic else 3
    assert img.shape[2] == n * (1 + len(AOVS))
    aov = {name: img[:, :, n * (i + 1) : n * (i + 2)] for i, name in enumerate(AOVS)}
    image = img[:, :, 0:n]

    # Each AOV is its own layer of the film bitmap
    layers = [name for name, _ in scene.sensors()[0].film().bitmap().split()]
    assert sorted(layers) == sorted(["<root>", *AOVS])

    assert dr.sum(image, axis=None) > 0
    assert dr.sum(aov["floor"], axis=None) > 0
    assert dr.sum(aov["single"], axis=None) > 0
    assert dr.sum(aov["multi"], axis=None) > 0
    assert dr.allclose(aov["all"], image)
    assert dr.allclose(aov["direct"] + aov["single"] + aov["multi"], image)
    assert dr.allclose(aov["floor"] + aov["nofloor"], image)


def test_lpe_aovs(variants_all_rgb):
    check_lpe_aovs()


def test_lpe_aovs_vroom(variants_all_rgb):
    # Clones and split paths carry the automaton state through the stack
    check_lpe_aovs(
        use_ddis=True,
        use_pbs=True,
        use_nle=True,
        nle_first_clone_depth=2,
        nle_max_clone_depth=4,
        nle_nee_per_clone=2,
    )


def check_ray_weight(sensor):
    """
    AOVs get the ray weight of the sensor, squared for second moments. It is 0
    outside the image circle of 'fisheye', and different from 1 for
    'distantflux'.
    """
    scene_dict = make_scene("all: C.*L")
    film = {**scene_dict["sensor"]["film"], "width": 8, "height": 8}
    scene_dict["sensor"] = {"type": sensor, "film": film}
    if sensor == "fisheye":
        scene_dict["sensor"]["to_world"] = mi.ScalarTransform4f().look_at(
            origin=[0, 0, 4], target=[0, 0, 0], up=[0, 1, 0]
        )
        scene_dict["sensor"]["fov"] = 30
    scene_dict["integrator"] = {
        "type": "stokes_moment",
        "use_moment": True,
        "nested": scene_dict["integrator"],
    }
    # With one sample per pixel, second moments are the squared values
    img = mi.render(mi.load_dict(scene_dict, optimize=False), spp=1)

    # Layers: image, LPE, XYZ, then second moments of the LPE and XYZ
    n = 1 if mi.is_monochromatic else 3
    image, lpe, xyz = img[:, :, :n], img[:, :, n : 2 * n], img[:, :, 2 * n : 2 * n + 3]
    m2_lpe, m2_xyz = img[:, :, 2 * n + 3 : 3 * n + 3], img[:, :, 3 * n + 3 :]

    assert dr.sum(image, axis=None) > 0
    assert dr.allclose(lpe, image)
    assert dr.allclose(m2_lpe, dr.square(image))
    assert dr.allclose(m2_xyz, dr.square(xyz))
    if mi.is_monochromatic:
        assert dr.allclose(xyz[:, :, :1], image)
    if sensor == "fisheye":
        assert dr.all(img[0, 0] == 0, axis=None)


def test_lpe_nested_stokes_moment(variants_all_rgb):
    # Tagged patterns must be bound to the scene through the wrapper
    lpe = "all: C.*L; floor: C.*<S,floor>.*L; nofloor: CV*L"
    scene_dict = make_scene(lpe)
    ref = mi.render(mi.load_dict(scene_dict, optimize=False), spp=16)

    scene_dict["integrator"] = {
        "type": "stokes_moment",
        "use_moment": True,
        "nested": scene_dict["integrator"],
    }
    img = mi.render(mi.load_dict(scene_dict, optimize=False), spp=16)

    # Same samples: image and LPE AOVs match the unwrapped integrator
    n = ref.shape[2]
    assert dr.sum(ref[:, :, 6:9], axis=None) > 0
    assert dr.allclose(img[:, :, :n], ref)


@pytest.mark.parametrize("sensor", ["fisheye", "distantflux"])
def test_lpe_ray_weight(variants_all_rgb, sensor):
    check_ray_weight(sensor)


@pytest.mark.parametrize("sensor", ["fisheye", "distantflux"])
def test_lpe_ray_weight_mono(variant_scalar_mono, sensor):
    check_ray_weight(sensor)


@pytest.mark.parametrize("sensor", ["fisheye", "distantflux"])
def test_lpe_ray_weight_spectral(variant_scalar_spectral, sensor):
    check_ray_weight(sensor)


def test_lpe_aovs_mono(variant_scalar_mono):
    check_lpe_aovs()


def test_lpe_aovs_spectral(variant_scalar_spectral):
    check_lpe_aovs()


def test_lpe_invalid(variant_scalar_rgb):
    for lpe, match in [
        ("foo", "expected"),
        ("a: C.*L; a: CL", "Duplicate"),
        ("a: (C", None),
        ("a: C<S,nope>L", "not declared"),
    ]:
        with pytest.raises(RuntimeError, match=match):
            scene = mi.load_dict(make_scene(lpe), optimize=False)
            mi.render(scene, spp=1)
