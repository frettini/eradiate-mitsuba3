.. _sec-user-guide-lpe:

Light path expressions
======================

A *light path expression* (LPE) is a regular expression over the events of a
light path. It selects paths by what happened along them: which kinds of
interactions, on which objects, in which order.

For example:
We would like to record the contribution of paths that start from the sensor,
bounce on at least two surfaces before reaching the emitter. The corresponding
LPE describing these paths would be ``CSS+L``. Paths that fullfill this
description will match the LPE.

Events
------

A light path is read as a string of events:

- ``L``: the emitter;
- ``S``: a non-null surface event (scattering or absorption);
- ``V``: a medium (volumetric) event;
- ``C``: the camera.

Null BSDF events are not recorded as events.

A pattern is written from the camera end of the path to the light (``C ...
L``), and must match the whole path. When the path is recorded at an
intermediate event rather than at a camera, the pattern starts at that event:

- ``CSL``: a path with camera and light endpoints that bounces once on a surface,
- ``CVL``: same as above with a volumetric interaction,
- ``CSVSL``: endpoints are the camera and light, with order of interaction being
  ``surface`` to ``volume`` to ``surface``,
- ``SL``: a path starting from the light whose first (and last) interaction is
  a surface event.

Tags
----

Tags distinguish specific objects by name, making LPEs more granular.
For example, it is possible to match all paths that only interact with surfaces
tagged as ``leaf``. Tags are declared by the **scene** property ``tags``,
by object id: ``"name:id1,id2;name2:id3"``. **BSDFs**, **shapes** and
**phase functions** can be tagged:

- an event carries at most one tag:

  - ``S`` the BSDF's tag if it has one, else the shape's,
  - ``V`` the phase function's,
- an object has at most one tag.
- Tagging a shapegroup tags its shapes, except for shapes that define their own
  tags. This automatically propagates to the instances. Note that tagging an
  instance throws an error,
- an id must not be shared by objects of different types. Although not enforced
  it is good practice to ensure that ids are unique across objects.

Errors are raised when the scene is loaded.

.. note::

  Load the scene with ``optimize=False``, otherwise the parser merges identical
  BSDFs and phase functions (keeping only the first id) and merges meshes sharing
  a BSDF into one mesh without an id.

.. warning::

   Events report the outer BSDF (``twosided``, ``blendbsdf``, ``selectbsdf``,
   ...) or phase function (``blendphase``, ``multiphase``): a tag on an object
   nested in another BSDF or phase function is accepted but never seen.

Once a scene is loaded, tags are listed in ``Scene.tag_names()`` and the
tag index is assigned to corresponding objects, which is accessible through the
``tag()`` method of the concerned objects. Tag index 0 corresponds to untagged
and is an empty string in ``tag_names``.

Syntax
------

.. list-table::
   :widths: 25 75

   * - ``S``, ``V``
     - one surface / medium event, matches any tag
   * - ``<S,tag>``, ``<V,tag>``
     - an event tagged ``tag``
   * - ``<S,^tag>``, ``<V,^tag>``
     - an event not tagged ``tag``, untagged included
   * - ``.``
     - any event
   * - ``L``, ``C``
     - the emitter, the camera
   * - ``[...]``
     - one event matching any of the listed events: ``[<S,leaf><S,trunk>]`` is a
       leaf or a trunk
   * - ``[^...]``
     - one event matching none of the listed events. excludes from **all**
       events, not only from those of the same type.

Events are combined with the operators below, where ``a`` and ``b`` stand for
any event or group of events.

.. list-table::
   :header-rows: 1
   :widths: 15 40 45

   * - Syntax
     - Meaning
     - Example
   * - ``ab``
     - concatenation: ``a`` then ``b``
     - ``<S,leaf><S,ground>L``: light reflected by the ground, then by a leaf
   * - ``a|b``
     - alternation: ``a`` or ``b``
     - ``<S,leaf>L|<S,trunk>L``: first event on a leaf or on a trunk
   * - ``(a)``
     - grouping: treats ``a`` as one element for the other operators
     - ``(<S,leaf>|<S,trunk>)L``

Repetition operators repeat the element just before them: ``<S,leaf>S*L``
repeats ``S`` only, ``(<S,leaf>S)*L`` repeats the pair. Counts are at most 32.

.. list-table::
   :header-rows: 1
   :widths: 15 40 45

   * - Syntax
     - Meaning
     - Example
   * - ``a*``
     - ``a`` zero or more times
     - ``.*L``: any path from an event to an emitter. ``S*L``: any number of
       surface events, no medium event
   * - ``a+``
     - ``a`` one or more times
     - ``V+L``: light that only interacted with the medium since emission, at
       least once
   * - ``a?``
     - ``a`` zero or one time
     - ``<S,leaf>S?L``: a leaf, directly or after one surface event
   * - ``a{m}``
     - ``a`` exactly ``m`` times
     - ``S{2}L``: same as ``SSL``
   * - ``a{m,}``
     - ``a`` at least ``m`` times
     - ``<S,leaf>.{2,}L``: a leaf after at least two events
   * - ``a{m,n}``
     - ``a`` between ``m`` and ``n`` times
     - ``S{1,3}L``: one to three surface events

Repetition has the highest operation priority, then concatenation, then alternation:
``<S,leaf>L|VL`` is ``(<S,leaf>L)|(VL)``.

A pattern must match the whole path, from the recorded event (or camera) to
the emitter. Nothing is skipped implicitly. ``<S,leaf>L`` only matches a leaf
hit directly by the emitter's light. ``<S,leaf>.*L`` matches paths whose last
event is a surface event tagged ``leaf``, after any number of events.

Patterns may only name tags declared in the scene's ``tags``.

Using LPEs
----------

Integrators
^^^^^^^^^^^

The :ref:`paccumulator <integrator-paccumulator>` integrator traces paths from
the light sources and passes each path segment to the accumulators. At
render, it compiles the patterns of all the accumulators (at most 32) into one
automaton of at most 65536 states, and checks their tag names against the
scene's. Syntax errors are raised when the accumulator is loaded.

As paths are traced from the light, patterns are still written towards the light:
``<S,leaf>VL`` starts at an emitter, interacts with a volume once and is
recorded at a leaf surface.
Because of how patterns are compiled, expression with large counting operators
on the last event, e.g. ``.{20}S.*L``, can exceed the state limit. Counting
from the emitter does not, e.g. ``.*S.{20}L``.

.. note::

  No path reaches a camera, so ``C`` never matches.

Accumulators
^^^^^^^^^^^^

Each :ref:`accumulator <sec-eradiate-accumulators>` records only the events or
segments whose path matches its ``lpe`` parameter (default ``.*L``:
everything):

- accumulators recording events (e.g. ``count``, ``absorbedflux``) match the
  recorded event first: ``<S,leaf>.*L`` records surface events on objects
  tagged ``leaf``, ``.L`` the first event of each path,
- accumulators recording segments (e.g. ``voxelflux``) match the segment's
  start first: ``L`` records the segments leaving the emitter, ``<V,^atm>*L``
  the segments of paths that did not scatter yet, except in ``atm``.

Accumulators also record only where ``min_depth <= depth < max_depth``, the
depth being the number of ``S`` and ``V`` events before the event or segment.

AOVs
^^^^

LPE-filtered AOVs are not supported yet.

Example
-------

Count the leaf hits of paths that reached the leaves directly, and those of
paths that bounced on the ground first:

.. code-block:: python

   import mitsuba as mi

   mi.set_variant("scalar_mono")

   bbox = {"bbox_min": [-1, -1, 0], "bbox_max": [1, 1, 1]}
   scene = mi.load_dict({
       "type": "scene",
       "tags": "leaf:leaf_bsdf; ground:ground",
       "sensor": {"type": "nullsensor"},
       "integrator": {"type": "paccumulator", "max_depth": 8},
       "direct": {"type": "count", "lpe": "<S,leaf>L", **bbox},
       "via_ground": {"type": "count", "lpe": "<S,leaf>.*<S,ground>L", **bbox},
       "ground": {"type": "rectangle", "id":"ground", "bsdf": {"type": "diffuse"}},
       "leaf": {
           "type": "rectangle",
           "to_world": mi.ScalarTransform4f().translate([0, 0, 0.5]).scale(0.3),
           "bsdf": {"type": "diffuse", "id": "leaf_bsdf"},
       },
       "sun": {"type": "directional", "direction": [0.2, 0.1, -1]},
   }, optimize=False)

   mi.render(scene, spp=10000)
   params = mi.traverse(scene)
   direct, via_ground = params["direct.data"], params["via_ground.data"]
   print(scene.tag_names())  # ['', 'leaf', 'ground']
