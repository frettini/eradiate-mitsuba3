import drjit as dr
import mitsuba as mi
import pytest

from ..tools import rectangle

SCENE_OBJECT = {"type": "sphere", "radius": 3.0}  # bsphere radius ~3


def emitter(plugin, d, **kwargs):
    extra = {"direction": d} if plugin == "directionaltarget" else {"radiance": 0.5}
    scene = mi.load_dict(
        {
            "type": "scene",
            "shape": SCENE_OBJECT,
            # Target of area 2 at z = 2
            "light": {
                "type": plugin,
                "target": rectangle([-0.5, -1.0], [1.5, 0.0], 2.0),
                **extra,
                **kwargs,
            },
        }
    )
    return scene.emitters()[0]


def sample(emitter, n=5):
    rng = mi.PCG32(n)
    u = [rng.next_float32() for _ in range(5)]
    return emitter.sample_ray(0, u[0], mi.Point2f(u[1], u[2]), mi.Point2f(u[3], u[4]))


@pytest.mark.parametrize("plugin", ["directionaltarget", "isotropictarget"])
def test_sample_ray(variants_vec_rgb, plugin):
    d = dr.normalize(mi.ScalarVector3f(0.3, 0.2, -1))
    ray, weight = sample(emitter(plugin, d), 1000)

    # Origins outside the scene's bounding sphere, rays land on the target
    assert dr.all(dr.norm(ray.o) > 3.0)
    p = ray(dr.abs((ray.o.z - 2.0) / ray.d.z))
    assert dr.allclose(p.z, 2.0)
    assert dr.all((p.x >= -0.5) & (p.x <= 1.5) & (p.y >= -1.0) & (p.y <= 0.0))

    if plugin == "directionaltarget":
        assert dr.allclose(ray.d, mi.Vector3f(d))
        # Power through the target: irradiance x projected area
        assert dr.allclose(weight, 2 * dr.abs(d.z))
    else:
        assert dr.all(ray.d.z < 0)
        # Lambertian source: power = pi x radiance x area
        assert dr.allclose(weight, dr.pi * 0.5 * 2)


@pytest.mark.parametrize("plugin", ["directionaltarget", "isotropictarget"])
def test_ray_offset(variants_vec_rgb, plugin):
    d = dr.normalize(mi.ScalarVector3f(0.3, 0.2, -1))
    ray, _ = sample(emitter(plugin, d, ray_offset=0.25))
    # The target is 0.25 away from the origin along the ray
    assert dr.allclose(ray(0.25).z, 2.0)


def test_isotropic_tilted_target(variants_vec_rgb):
    # Directions are cosine-distributed around -n, whatever the target's tilt
    T = mi.ScalarTransform4f
    n = T().rotate([1, 0, 0], 60) @ mi.ScalarVector3f(0, 0, 1)
    light = {
        "type": "isotropictarget",
        "radiance": 0.5,
        "target": {"type": "rectangle", "to_world": T().rotate([1, 0, 0], 60)},
    }
    scene = mi.load_dict({"type": "scene", "shape": {"type": "sphere"}, "light": light})
    ray, weight = sample(scene.emitters()[0], 1000)

    assert dr.all(dr.dot(ray.d, mi.Vector3f(n)) < 0)
    # Mean cosine of a cosine-distributed direction: 2/3
    assert dr.allclose(dr.mean(-dr.dot(ray.d, mi.Vector3f(n))), 2 / 3, rtol=0.05)
    assert dr.allclose(weight, dr.pi * 0.5 * 4)  # area 4
