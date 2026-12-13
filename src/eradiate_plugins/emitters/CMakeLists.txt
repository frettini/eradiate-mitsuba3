set(MI_PLUGIN_PREFIX "emitters")

add_plugin(astroobject astroobject.cpp)
add_plugin(directionaltarget directionaltarget.cpp)
add_plugin(directionalpatch directionalpatch.cpp)
add_plugin(isotropicpatch isotropicpatch.cpp)

set(MI_PLUGIN_TARGETS "${MI_PLUGIN_TARGETS}" PARENT_SCOPE)
