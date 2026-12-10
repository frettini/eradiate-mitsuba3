// Scene tags (Eradiate): resolution of the scene's "tags" property, included
// by scene.cpp.

#include <mitsuba/core/string.h>
#include <mitsuba/render/phase.h>
#include <mitsuba/render/shapegroup.h>
#include <unordered_map>
#include <unordered_set>

NAMESPACE_BEGIN(mitsuba)

/**
 * Parse <tt>"tag:id1,id2;tag2:id3"</tt>, find the objects with those ids in
 * the scene and call their \c set_tag. Returns the tag names indexed by tag:
 * \c "" for 0 (untagged), then the tags in order of first appearance.
 */
MI_VARIANT std::vector<std::string>
resolve_scene_tags(Scene<Float, Spectrum> *scene, std::string_view tags) {
    MI_IMPORT_TYPES(BSDF, Shape, ShapeGroup, PhaseFunction)
    constexpr std::string_view ws = " \t\r\n";

    std::vector<std::string> names{ "" };
    std::unordered_map<std::string, uint32_t> index;     // name -> tag
    std::unordered_map<std::string, uint32_t> id_tags;   // id -> tag

    for (const std::string &token : string::tokenize(tags, ";")) {
        std::string group = string::trim(token, ws);
        if (group.empty())
            continue;
        size_t colon = group.find(':');

        // Retrieve tags and ids
        std::string tag = string::trim(group.substr(0, colon), ws);
        std::vector<std::string> ids;
        if (colon != std::string::npos)
            ids = string::tokenize(group.substr(colon + 1), ", \t\r\n");

        if (tag.empty() || ids.empty())
            Throw("tags: invalid entry \"%s\", expected \"tag:id1,id2,...\"", group);

        // Get the tag symbol if it exists, otherwise increment next_symbol
        auto [it, inserted] = index.try_emplace(tag, (uint32_t) names.size());
        if (inserted)
            names.push_back(tag);

        for (const std::string &id : ids)
            if (!id_tags.try_emplace(id, it->second).second && id_tags[id] != it->second)
                Throw("tags: id \"%s\" has several tags.", id);
    }

    if (id_tags.empty())
        return names;

    // string_view keys: C++17 has no heterogeneous lookup for obj->id().
    std::unordered_map<std::string_view, uint32_t> id_tags_sv(id_tags.begin(), id_tags.end());

    struct Collector final : TraversalCallback {
        const std::unordered_map<std::string_view, uint32_t> *id_tags_sv = nullptr;
        std::unordered_set<Object *> seen;
        std::vector<Object *> matches;

        void put_value(std::string_view, void *, uint32_t,
                       const std::type_info &) override { }

        void put_object(std::string_view, Object *obj, uint32_t) override {
            if (!obj || !seen.insert(obj).second)
                return;
            if (id_tags_sv->count(obj->id()))
                matches.push_back(obj);
            obj->traverse(this);
        }
    } collector;

    collector.id_tags_sv = &id_tags_sv;
    collector.seen.reserve(2 * scene->shapes().size());
    scene->traverse(&collector);

    // Set corresponding tags on objects.
    std::unordered_map<std::string_view, ObjectType> found;
    for (Object *obj : collector.matches) {
        std::string_view id = obj->id();
        uint32_t tag = id_tags_sv.at(id);
        ObjectType type = obj->type();

        if (   type != ObjectType::BSDF
            && type != ObjectType::Shape
            && type != ObjectType::PhaseFunction)
            Throw("tags: \"%s\" is not a BSDF, shape or phase function.", id);

        auto [it, inserted] = found.try_emplace(id, type);
        if (!inserted && it->second != type)
            Throw("tags: id \"%s\" is shared by objects of different types.", id);

        if (type == ObjectType::BSDF) {
            static_cast<BSDF *>(obj)->set_tag(tag);
        } else if (type == ObjectType::PhaseFunction) {
            static_cast<PhaseFunction *>(obj)->set_tag(tag);
        } else {
            Shape *shape = static_cast<Shape *>(obj);
            if (shape->is_instance())
                Throw("tags: \"%s\" is an instance, tag its shapegroup instead.", id);
            shape->set_tag(tag);

            // Hits on an instance report the group's child shape.
            // Children shapes take the group's tag, unless tagged by their own id.
            if (shape->is_shape_group())
                for (const auto &child : static_cast<ShapeGroup *>(shape)->shapes())
                    if (!id_tags_sv.count(child->id()))
                        const_cast<Shape *>(child.get())->set_tag(tag);
        }
    }

    for (const auto &[id, tag] : id_tags)
        if (!found.count(id))
            Throw("tags: no object with id \"%s\" in the scene.", id);

    return names;
}

NAMESPACE_END(mitsuba)
