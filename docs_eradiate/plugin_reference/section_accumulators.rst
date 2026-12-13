.. _sec-eradiate-accumulators:

Accumulators
============

Accumulators record a quantity along the light paths traced by the
:ref:`paccumulator <integrator-paccumulator>` integrator, e.g. interaction
counts, absorbed flux, etc. The integrator calls each of the scene's
accumulators on every path segment: a free flight from one event (or the
path's start) to the next, in world coordinates, not split at periodic box
crossings. Each accumulator owns its data, which is
read with ``develop()`` after rendering. The integrator records the number of
paths it traced, and ``develop()`` normalises by it:

.. code-block:: python

    scene = mi.load_dict({
        "type": "scene",
        "sensor": {"type": "nullsensor"},
        "integrator": {"type": "paccumulator"},
        "acc": {"type": "count", "res_z": 10},
        # ...
    })
    mi.render(scene, spp=1000)
    result = scene.accumulators()[0].develop()  # TensorXf

``mi.traverse(scene)`` exposes the raw (unnormalised) data under ``<id>.data``
and the path count under ``<id>.n_paths``.

Some accumulators support periodicity. This should be used along with
integrators that rely on periodicity (e.g.
:ref:`paccumulator <integrator-paccumulator>`).

.. warning::

    Integrators other than :ref:`paccumulator <integrator-paccumulator>` ignore
    the scene's accumulators silently: they are then zero or hold the data of an
    earlier render.

.. versionadded:: 0.7.0
