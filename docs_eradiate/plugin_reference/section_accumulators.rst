.. _sec-eradiate-accumulators:

Accumulators
============

Accumulators record a quantity along the light paths traced by the
:ref:`paccumulator <integrator-paccumulator>` integrator, e.g. interaction
counts, absorbed flux, etc. They are nested in the integrator, which calls each
of them on every path segment. Each accumulator owns its data, which is read
with ``develop()`` after rendering. The integrator records the number of paths
it traced, and ``develop()`` normalises by it:

.. code-block:: python

    acc = mi.load_dict({"type": "count", "res_z": 10})
    scene = mi.load_dict({
        "type": "scene",
        "sensor": {"type": "nullsensor"},
        "integrator": {"type": "paccumulator", "acc": acc},
        # ...
    })
    mi.render(scene, spp=1000)
    result = acc.develop()  # TensorXf

In scenes loaded from XML, ``mi.traverse(scene.integrator())`` exposes the raw
(unnormalised) data under ``<id>.data`` and the path count under
``<id>.n_paths``.

.. versionadded:: 0.7.0
