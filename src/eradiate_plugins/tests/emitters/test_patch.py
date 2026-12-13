import drjit as dr
import mitsuba as mi
import pytest

PATCH = {"patch_min": [-0.5, -1.0, 2.0], "patch_max": [1.5, 0.0, 2.0]}  # area 2


@pytest.mark.parametrize("plugin", ["directionalpatch", "isotropicpatch"])
def test_sample_ray(variants_vec_rgb, plugin):
    d = dr.normalize(mi.ScalarVector3f(0.3, 0.2, -1))
    extra = {"direction": d} if plugin == "directionalpatch" else {"radiance": 0.5}
    emitter = mi.load_dict({"type": plugin, **PATCH, **extra})

    rng = mi.PCG32(1000)
    u = [rng.next_float32() for _ in range(5)]
    ray, weight = emitter.sample_ray(
        0, u[0], mi.Point2f(u[1], u[2]), mi.Point2f(u[3], u[4])
    )

    # Origins on the patch, at its corner for a zero sample
    assert dr.allclose(ray.o, mi.Point3f(u[1] * 2 - 0.5, u[2] - 1.0, 2.0))
    if plugin == "directionalpatch":
        assert dr.allclose(ray.d, mi.Vector3f(d))
        assert dr.allclose(weight, 2 * dr.abs(d.z))
    else:
        assert dr.all(ray.d.z < 0)
        # Lambertian source: power = pi x radiance x area
        assert dr.allclose(weight, dr.pi * 0.5 * 2)


@pytest.mark.parametrize("plugin", ["directionalpatch", "isotropicpatch"])
def test_patch_not_flat(variant_scalar_rgb, plugin):
    with pytest.raises(RuntimeError, match="same z"):
        mi.load_dict({"type": plugin, "patch_min": [0, 0, 0], "patch_max": [1, 1, 1]})
