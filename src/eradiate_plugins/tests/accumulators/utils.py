import mitsuba as mi


def render_accumulators(accumulators, objects, spp, integrator=None, seed=0, tags=None):
    """
    Render a scene with a null sensor and return each accumulator's developed
    tensor. ``tags`` is the scene's ``tags`` property.
    """
    accs = {name: mi.load_dict(d) for name, d in accumulators.items()}
    scene = mi.load_dict(
        {
            "type": "scene",
            "sensor": {"type": "nullsensor"},
            "integrator": {
                "type": "paccumulator",
                "max_depth": 10,
                **(integrator or {}),
                **accs,
            },
            **({"tags": tags} if tags is not None else {}),
            **objects,
        }
    )
    mi.render(scene, spp=spp, seed=seed)
    return {name: acc.develop() for name, acc in accs.items()}


def render_accumulator(accumulator, objects, spp, integrator=None, seed=0, tags=None):
    return render_accumulators(
        {"acc": accumulator}, objects, spp, integrator, seed, tags
    )["acc"]
