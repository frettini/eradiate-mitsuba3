.. _sec-eradiate-integrators:

Integrators
===========

The Eradiate kernel provides volumetric path tracing integrators that extend
Mitsuba's ``volpath`` to address Earth observation use cases:

- ``eovolpath`` — a full-featured Earth observation volumetric path tracer. It
  extends ``volpath`` with EO-specific variance reduction methods and tracking
  estimators.

  .. versionadded:: 0.5.0

- ``paccumulator`` — a particle tracer that traces paths from the light sources
  and passes each path segment to the scene's
  :ref:`accumulators <sec-eradiate-accumulators>`.
