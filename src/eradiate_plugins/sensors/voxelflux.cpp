#include <drjit/tensor.h>
#include <mitsuba/core/bbox.h>
#include <mitsuba/core/bsphere.h>
#include <mitsuba/core/math.h>
#include <mitsuba/core/plugin.h>
#include <mitsuba/render/bsdf.h>
#include <mitsuba/core/properties.h>
#include <mitsuba/core/transform.h>
#include <mitsuba/core/warp.h>
#include <mitsuba/render/scene.h>
#include <mitsuba/render/sensor.h>
#include <mitsuba/render/shape.h>
#include <mitsuba/render/filter.h>

#include <string>
#include <format>

NAMESPACE_BEGIN(mitsuba)

/**!

.. _plugin-sensor-voxelflux:

VoxelFlux sensor (:monosp:`voxelflux`)
-------------------------------------------------

.. pluginparameters::

 * - bbox_min, bbox_max
   - |point|
   - Bounding box of the sensor. If not set, the sensor will use the scene's
     bounding box. Film resolution is set to the number of voxels in the bounding box.
   - —

 * - res_x, res_y, res_z
   - |int|
   - Number of voxels per dimension. Note that setting any of those parameters 
    will overwrite the film plugin passed to this sensor. (Default: 1, 1, 1)

 * - surface_flux
   - |bool|
   - Specifies if the measured quantity is a surface flux or a flux. For surface
     fluxes, the foreshortening factor is multiplied to the accumulated flux. 
     (Default: false)
   - —

 * - apply_sample_scale
   - |bool|
   - *Debug* Apply the sample scale to the recorded value. (Default: true)
   - —

This sensor measures the flux that traverses voxel faces. It keeps track of 
the direction and magnitude of the flux that traverses each voxel face. Note 
that the underlying film will have the following shape:
    [D, F, X, Y, Z, C ]
    [2, 3, res_x+1, res_y+1, res_z+z, n_channels]
with:
- D : the flux direction relative to the axis; 0 for negative, 1 for positive.
- F : the axis of the faces. 
- X,Y,Z : the index of the face. Note that those dimensions are padded so that
 there always is an extra element for axis that do not correspond to F. For 
 example for F=0, the size of X is res_x+1 and the size of Y and Z are res_y and 
 res_z.
- C : the number of channels.

.. tabs::
    .. code-tab::  xml

        <sensor type="voxelflux">
            <string name="bbmox_min" value="-1, -1, -1"/>
            <string name="bbmox_max" value="1, 1, 1"/>
            <integer name="resx" value="1"/>
            <integer name="resy" value="1"/>
            <integer name="resz" value="1"/>
            <boolean name="surface_flux" value="false"/>
            <integer name="apply_sample_scale" value="true"/>
        </sensor>

    .. code-tab:: python

        'type': 'voxelflux',
        'resx': 1,
        'resy': 1,
        'resz': 1,
        'bbmox_min':[-1,-1,-1],
        'bbmox_max':[ 1, 1, 1],
        'surface_flux':False,
        'apply_sample_scale':True,
*/

template <typename Float, typename Spectrum>
class VoxelFluxSensor final : public Sensor<Float, Spectrum> {
public:
    MI_IMPORT_BASE(Sensor, m_to_world, m_film, m_needs_sample_2,
                   m_needs_sample_3, m_sensor_filter)
    MI_IMPORT_TYPES(Scene, Shape, BSDF, BSDFPtr, Film)

    using Index = dr::int32_array_t<Float>;

    VoxelFluxSensor(const Properties &props) : Base(props) {
        // Collect directions and set transforms accordingly
        if (props.has_property("to_world")) {
            Throw("This sensor doesn't have a physical location and cannot "
                  "placed in the scene.");
        }

        if(props.has_property("bbox_min") && props.has_property("bbox_max")){
            ScalarPoint3f bbox_min = props.get<ScalarPoint3f>("bbox_min");
            ScalarPoint3f bbox_max = props.get<ScalarPoint3f>("bbox_max");
            m_bbox = ScalarBoundingBox3f(bbox_min, bbox_max);
        }

        auto pmgr = PluginManager::instance();
        if (props.has_property("res_x") 
            || props.has_property("res_y") 
            || props.has_property("res_z")) {
            ScalarUInt32 resx = props.get<ScalarUInt32>("res_x", 1);
            ScalarUInt32 resy = props.get<ScalarUInt32>("res_y", 1);
            ScalarUInt32 resz = props.get<ScalarUInt32>("res_z", 1);
            
            std::string sizes = "2, 3, " + std::to_string(resx + 1) + ", " +
                                std::to_string(resy + 1) + ", " +
                                std::to_string(resz + 1) + ", " + 
                                std::to_string(1);
            // Instantiate a tensor film with corresponding size
            Properties props_film("tensorfilm");
            props_film.set("ndims",6);
            props_film.set("sizes", sizes);
            m_film = static_cast<Film *>(pmgr->create_object<Film>(props_film));
        }

        m_surface_flux = props.get<bool>("surface_flux", false);
        m_apply_sample_scale = props.get<bool>("apply_sample_scale", true);

        m_needs_sample_2 = false;
        m_needs_sample_3 = false;

        m_sensor_filter = +SensorFilterFlags::Depth;


        // m_stride_d = 1;
        // m_stride_f = 1*2;
        // m_stride_x = m_stride_f * 3;
        // m_stride_y = m_stride_x * (m_grid_res.x() + 1);
        // m_stride_z = m_stride_y * (m_grid_res.y() + 1);
        // m_stride_c = m_stride_z * (m_grid_res.z() + 1);  
    }

    void set_scene(const Scene *scene) override {
        
        if( !m_bbox.valid() ) {
            // Initialize the bounding box to the scene's bounding box.
            ScalarBoundingBox3f s_bbox = scene->bbox();

            if(!s_bbox.valid()){
                Throw("Both the sensor and the scene don't have a valid extent "
                      "for the sensor to use.");
            }
            
            // Add offset to avoid collapsed bounding boxes.
            m_bbox = ScalarBoundingBox3f(s_bbox.min - dr::Epsilon<Point3f>, 
                                         s_bbox.max + dr::Epsilon<Point3f> );
        } 

        // expecting the film to be of shape 2x3xNxMxO.
        // TODO: add checks
        for(ScalarUInt32 i = 2; i < 5; ++i) {
            m_grid_res[i-2] = m_film->size(i)-1;
        } 
        m_voxel_size = m_bbox.extents() / ScalarVector3f(m_grid_res);

        // For shape [D, F, X, Y, Z, C] with D=2, F=3, X=(res_x+1), Y=(res_y+1), Z=(res_z+1), C=n_channels
        // For now assume n_channels to be equal to one.
        m_stride_z = m_film->base_channels_count();
        m_stride_y = m_stride_z * (m_grid_res.z() + 1);
        m_stride_x = m_stride_y * (m_grid_res.y() + 1);
        m_stride_f = m_stride_x * (m_grid_res.x() + 1);
        m_stride_d = m_stride_f * 3;

    }

    // This sensor does not occupy any particular region of space, return an
    // invalid bounding box
    ScalarBoundingBox3f bbox() const override { return ScalarBoundingBox3f(); }

    void accumulate(
        const Ray3f &ray,
        const SurfaceInteraction3f &/*si*/,
        const MediumInteraction3f &/*mei*/,
        const Spectrum &throughput,
        const Spectrum &/*throughput_out*/,
        ScalarFloat sample_scale,
        Mask active = true
    ) override {
        Float tmax = ray.maxt;

        // Find intersection with the bounding box of the volume grid
        auto [hit, t_enter, t_exit] = m_bbox.ray_intersect(ray);
        active &= hit && t_exit >= 0.f;

        Vector3f d_rcp = dr::rcp(ray.d);
        Vector3i step = dr::select(ray.d > 0.f, 1, -1);
        Vector3f t_step = dr::abs(m_voxel_size * d_rcp);

        Point3f p = ray(dr::maximum(t_enter, 0.f));
        Vector3i voxel = dr::clip(Vector3i(dr::floor((p - m_bbox.min) / m_voxel_size)),
                                  0, m_grid_res - 1);

        Vector3f face = m_bbox.min + (voxel + dr::select(ray.d > 0.f, 1, 0)) * m_voxel_size;
        Vector3f t_next = dr::select(ray.d != 0.f, (face - ray.o) * d_rcp, dr::Infinity<Float>);

        // Start one voxel before the entry face
        Vector3f t_near = (dr::select(d_rcp >= 0.f, m_bbox.min, m_bbox.max) - ray.o) * d_rcp;
        auto entry = t_enter >= 0.f && t_near == t_enter;
        dr::masked(voxel, entry) = dr::select(ray.d > 0.f, -1, m_grid_res);
        dr::masked(t_next, entry) = t_enter;

        Spectrum flux = throughput;
        flux *= m_apply_sample_scale ? sample_scale : Spectrum(1.f);

        struct LoopState {
            Mask active;
            Vector3i voxel;
            Vector3f t_next;

            DRJIT_STRUCT(LoopState, active, voxel, t_next)
        } ls = { active, voxel, t_next };

        dr::tie(ls) = dr::while_loop(dr::make_tuple(ls),
            [](const LoopState& ls) { return ls.active; },
            [this, ray, tmax, t_exit, t_step, step, flux](LoopState& ls) {

            Mask& active = ls.active;
            Vector3i& voxel = ls.voxel;
            Vector3f& t_next = ls.t_next;

            Float t_cross = dr::min(t_next);
            auto crossed = t_next == t_cross;
            Vector3i next_voxel = voxel + dr::select(crossed, step, 0);
            Mask leaving = !dr::all(next_voxel >= 0 && next_voxel < m_grid_res);

            // The grid exit is taken from the box intersection, not the
            // accumulated steps, so it matches a segment ending on it.
            active &= dr::select(leaving, t_exit, t_cross) <= tmax;
            crossed &= active;

            for (size_t i = 0; i < 3; ++i) {
                Vector3i face_idx = voxel;
                face_idx[i] += dr::select(step[i] > 0, 1, 0);
                UInt32 index = face_idx.z()
                               + face_idx.y() * m_stride_y
                               + face_idx.x() * m_stride_x
                               + UInt32(i) * m_stride_f
                               + dr::select(step[i] > 0, 1u, 0u) * m_stride_d;

                if constexpr (!is_polarized_v<Spectrum>) {
                    Float value = m_surface_flux ? flux[0] * dr::abs(ray.d[i]) : flux[0];
                    m_film->write_tensor(value, index, crossed[i]);
                } else {
                    DRJIT_MARK_USED(index);
                }
            }

            dr::masked(t_next, crossed) += t_step;
            dr::masked(voxel, active) = next_voxel;
            active &= !leaving;
        },
        "DDA");
    };

    std::string to_string() const override {
        std::ostringstream oss;
        oss << "VoxelFluxSensor[" << std::endl
            << "  film = " << string::indent(m_film) << "," << std::endl
            << "  bbox = " << string::indent(m_bbox) << "," << std::endl
            << "  surface_flux = " << string::indent(m_surface_flux) << "," << std::endl
            << "  apply_sample_scale = " << string::indent(m_apply_sample_scale) << "," << std::endl;

        return oss.str();
    }

    MI_DECLARE_CLASS(VoxelFluxSensor)

protected:
    // Sensor extent bbox
    ScalarBoundingBox3f m_bbox;
    ScalarVector3i m_grid_res;
    ScalarVector3f m_voxel_size;
    bool m_surface_flux;
    bool m_apply_sample_scale;

    UInt32 m_stride_c;
    UInt32 m_stride_z; 
    UInt32 m_stride_y; 
    UInt32 m_stride_x; 
    UInt32 m_stride_f; 
    UInt32 m_stride_d; 
};

MI_EXPORT_PLUGIN(VoxelFluxSensor)
NAMESPACE_END(mitsuba)
