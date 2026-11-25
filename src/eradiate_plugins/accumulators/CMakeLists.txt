set(MI_PLUGIN_PREFIX "accumulators")

add_plugin(count count.cpp)
add_plugin(absorbedflux absorbedflux.cpp)
add_plugin(voxelflux voxelflux.cpp)

set(MI_PLUGIN_TARGETS "${MI_PLUGIN_TARGETS}" PARENT_SCOPE)
