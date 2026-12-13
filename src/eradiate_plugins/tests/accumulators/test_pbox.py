"""Accumulators with their own periodic box (``pbox_min`` / ``pbox_max``)."""

import math

import drjit as dr
import mitsuba as mi
import pytest

# Not round, so that world positions are not exact
PBOX = {"pbox_min": [-0.37, 0.21, 0.0], "pbox_max": [0.76, 1.05, 1.0]}
GRID_EQUAL = {"bbox_min": [-0.37, 0.21, 0.0], "bbox_max": [0.76, 1.05, 1.0]}
GRID_MARGIN = {"bbox_min": [-0.27, 0.36, 0.2], "bbox_max": [0.61, 0.95, 0.8]}


def load(d):
    acc = mi.load_dict(d)
    acc.set_scene(mi.load_dict({"type": "scene"}))
    return acc


def data(acc):
    return mi.traverse(acc)["data"]


def event(o, d=(0, 0, -1), maxt=1.0, p=None):
    ev = mi.PathEvent()
    ev.segment = mi.Ray3f(mi.Point3f(o), dr.normalize(mi.Vector3f(d)), maxt, 0, [])
    si = dr.zeros(mi.SurfaceInteraction3f)
    if p is not None:
        si.p, si.t = mi.Point3f(p), 1.0
    ev.si = si
    mei = dr.zeros(mi.MediumInteraction3f)
    mei.t = dr.inf
    ev.mei = mei
    ev.throughput_in = mi.Spectrum(1.0)
    ev.throughput_out = mi.Spectrum(0.25)
    ev.depth = 0
    return ev


SEGMENTS = [
    # (origin, direction, length): from above the grid, inside it, below it,
    # far from the box, from a box edge.
    ([0.1, 0.5, 1.5], [0.7, 0.4, -0.3], 6.0),
    ([2.3, -1.7, 0.6], [-0.8, 0.5, -0.1], 9.0),
    ([-4.1, 3.3, -0.2], [0.3, -0.9, 0.2], 7.0),
    ([0.0, 0.3, 0.45], [1.0, 0.0, 0.0], 5.0),
    ([-0.37, 0.21, 1.2], [1.13, 0.5, -0.45], 4.0),
    ([0.2, 0.7, 2.0], [0.01, -0.02, -1.0], 3.0),
]


def crossings(grid, res):
    """
    Face crossings of SEGMENTS with the grid repeated with the box's period,
    in double precision: {(D, F, X, Y, Z): count}.
    """
    lo, hi = grid["bbox_min"], grid["bbox_max"]
    pmin = PBOX["pbox_min"]
    period = [PBOX["pbox_max"][i] - pmin[i] for i in range(2)] + [0.0]
    size = [(hi[i] - lo[i]) / res[i] for i in range(3)]
    count = {}
    for o, d, maxt in SEGMENTS:
        norm = math.hypot(*d)
        d = [x / norm for x in d]
        for a in range(3):
            if d[a] == 0:
                continue
            # Copies of the grid the segment reaches along a (z: one)
            ks = [0]
            if a < 2:
                ends = sorted([o[a], o[a] + maxt * d[a]])
                ks = range(math.floor((ends[0] - hi[a]) / period[a]),
                           math.ceil((ends[1] - lo[a]) / period[a]) + 1)
            for k in ks:
                for i in range(res[a] + 1):
                    t = (lo[a] + i * size[a] + k * period[a] - o[a]) / d[a]
                    if not 0 < t < maxt:
                        continue
                    p = [o[b] + t * d[b] for b in range(3)]
                    for b in range(2):
                        p[b] -= math.floor((p[b] - pmin[b]) / period[b]) * period[b]
                    idx = [math.floor((p[b] - lo[b]) / size[b]) for b in range(3)]
                    idx[a] = i
                    if all(0 <= idx[b] < res[b] for b in range(3) if b != a):
                        key = (int(d[a] > 0), a, *idx)
                        count[key] = count.get(key, 0) + 1
    return count


@pytest.mark.parametrize("variant", ["scalar_rgb", "scalar_mono_double", "llvm_ad_rgb"])
@pytest.mark.parametrize("grid", [GRID_EQUAL, GRID_MARGIN])
def test_voxelflux_walk(request, variant, grid):
    request.getfixturevalue("variant_" + variant)
    # Each crossing of a face of the repeated grid is recorded once, with no
    # tolerance, also where the grid's faces are the box's.
    res = [2, 3, 2]
    acc = load({"type": "voxelflux", **grid, **PBOX, "res_x": 2, "res_y": 3, "res_z": 2})
    for o, d, maxt in SEGMENTS:
        acc.accumulate(event(o, d, maxt), mi.Spectrum(1.0))

    ref = dr.zeros(mi.TensorXf, (2, 3, 3, 4, 3, 1))
    for key, n in crossings(grid, res).items():
        ref[key + (0,)] = n
    assert dr.sum(ref, axis=None) > 0
    assert dr.all(data(acc) == ref, axis=None)


def test_fold_points(variant_scalar_rgb):
    # count and absorbedflux fold event positions into the box
    period = mi.ScalarVector3f(PBOX["pbox_max"]) - mi.ScalarVector3f(PBOX["pbox_min"])
    for plugin in ["count", "absorbedflux"]:
        base = {"type": plugin, **GRID_MARGIN, "res_x": 2, "res_y": 2}
        ref, folded = load(base), load({**base, **PBOX})
        for p in [[0.0, 0.5, 0.5], [0.5, 0.9, 0.3]]:
            world = [p[0] + 3 * period.x, p[1] - 2 * period.y, p[2]]
            ref.accumulate(event(p, p=p), mi.Spectrum(1.0))
            folded.accumulate(event(world, p=world), mi.Spectrum(1.0))
            # No box: world positions, outside the grid
            base_acc = load(base)
            base_acc.accumulate(event(world, p=world), mi.Spectrum(1.0))
            assert dr.all(data(base_acc) == 0, axis=None)
        assert dr.sum(data(ref), axis=None) > 0
        assert dr.all(data(folded) == data(ref), axis=None)


def test_grid_outside_box(variant_scalar_rgb):
    grid = {"bbox_min": [-0.5, 0.21, 0.0], "bbox_max": [0.76, 1.05, 1.0]}
    acc = mi.load_dict({"type": "count", **grid, **PBOX})
    with pytest.raises(RuntimeError, match="inside its periodic box"):
        acc.set_scene(mi.load_dict({"type": "scene"}))
    with pytest.raises(RuntimeError, match="together"):
        mi.load_dict({"type": "count", "pbox_min": [0, 0, 0]})


def test_scene_bbox_clipped(variant_scalar_rgb):
    # Without a bbox, the grid is the scene's clipped laterally to the box.
    acc = mi.load_dict({"type": "count", "pbox_min": [-1, -1, 0], "pbox_max": [1, 1, 1],
                        "res_x": 4})
    scene = mi.load_dict({"type": "scene", "acc": acc, "floor": {
        "type": "rectangle", "to_world": mi.ScalarTransform4f().scale(10)}})
    p = [0.75, 0.0, 0.0]
    acc.accumulate(event(p, p=p), mi.Spectrum(1.0))
    gt = dr.zeros(mi.TensorXf, (4, 1, 1, 1))
    gt[3, 0, 0, 0] = 1
    assert dr.all(data(scene.accumulators()[0]) == gt, axis=None)
