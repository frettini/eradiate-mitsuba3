"""Accumulators with their own periodic box (``pbox_min`` / ``pbox_max``)."""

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


def scalar(x):
    return x[0] if dr.is_jit_v(x) else x


def cut(o, d, maxt):
    """
    Cut a world segment at the box's lateral faces as the integrator does:
    pieces in the box (re-entering exactly on the opposite face), their
    length and cell, and whether they end on a face.
    """
    lo, hi = PBOX["pbox_min"], PBOX["pbox_max"]
    period = mi.Vector3f(hi[0] - lo[0], hi[1] - lo[1], 0)
    d = dr.normalize(mi.Vector3f(d))
    o = mi.Point3f(o)
    cell = [scalar(dr.floor((o[i] - lo[i]) / period[i])) for i in range(2)]
    o = o - mi.Vector3f(cell[0], cell[1], 0) * period
    pieces = []
    while True:
        cell_v = mi.Vector3f(cell[0], cell[1], 0)
        t_far = [((hi[i] if scalar(d[i]) > 0 else lo[i]) - scalar(o[i])) / scalar(d[i])
                 if scalar(d[i]) != 0 else dr.inf for i in range(2)]
        i = 0 if t_far[0] < t_far[1] else 1  # no corner in SEGMENTS
        t = t_far[i]
        if t >= maxt:
            return pieces + [(o, maxt, cell_v, False)]
        pieces.append((o, t, cell_v, True))
        maxt -= t
        p = o + t * d
        p[1 - i] = dr.clip(p[1 - i], lo[1 - i], hi[1 - i])
        p[i] = lo[i] if scalar(d[i]) > 0 else hi[i]
        cell[i] += 1 if scalar(d[i]) > 0 else -1
        o = p


SEGMENTS = [
    # (origin, direction, length): from above the grid, inside it, below it,
    # far from the box, from a box edge.
    ([0.1, 0.5, 1.5], [0.7, 0.4, -0.3], 6.0),
    ([2.3, -1.7, 0.6], [-0.8, 0.5, -0.1], 9.0),
    ([-4.1, 3.3, -0.2], [0.3, -0.9, 0.2], 7.0),
    ([0.0, 0.3, 0.5], [1.0, 0.0, 0.0], 5.0),
    ([-0.37, 0.21, 1.2], [1.13, 0.5, -0.45], 4.0),
    ([0.2, 0.7, 2.0], [0.01, -0.02, -1.0], 3.0),
]


@pytest.mark.parametrize("variant", ["scalar_rgb", "scalar_mono_double", "llvm_ad_rgb"])
@pytest.mark.parametrize("grid", [GRID_EQUAL, GRID_MARGIN])
def test_voxelflux_walk(request, variant, grid):
    request.getfixturevalue("variant_" + variant)
    # The same face crossings as the integrator's pieces in the box, whether
    # the box accumulator gets the pieces in world coordinates or the whole
    # segment.
    base = {"type": "voxelflux", **grid, "res_x": 2, "res_y": 3, "res_z": 2}
    ref, pieces, whole = load(base), load({**base, **PBOX}), load({**base, **PBOX})
    lo, hi = PBOX["pbox_min"], PBOX["pbox_max"]
    period = mi.Vector3f(hi[0] - lo[0], hi[1] - lo[1], 0)

    for o, d, maxt in SEGMENTS:
        for p, t, cell, on_face in cut(o, d, maxt):
            # The grid is inside the box: past its face, the DDA stops at the
            # grid's exit, whatever the rounding of t.
            ref.accumulate(event(p, d, dr.inf if on_face else t), mi.Spectrum(1.0))
            pieces.accumulate(event(p + cell * period, d, t), mi.Spectrum(1.0))
        whole.accumulate(event(o, d, maxt), mi.Spectrum(1.0))

    assert dr.sum(data(ref), axis=None) > 0
    assert dr.all(data(pieces) == data(ref), axis=None)
    assert dr.all(data(whole) == data(ref), axis=None)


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
