/**
 * Copyright (c) 2021 Darius Rückert
 * Licensed under the MIT License.
 * See LICENSE file for more information.
 */

#include "saiga/engine/app/EntityInspector.h"

#include "saiga/core/imgui/imgui.h"
#include "saiga/core/imgui/imgui_stdlib.h"
#include "saiga/core/util/mcp/McpServer.h"
#include "saiga/engine/api/WorldApi.h"
#include "saiga/engine/app/DebugUi.h"
#include "saiga/engine/app/DebugUiStyle.h"
#include "saiga/engine/app/EngineApp.h"
#include "saiga/engine/core/Log.h"

#include <algorithm>
#include <array>
#include <cctype>
#include <cerrno>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <limits>

namespace Saiga
{
namespace Engine
{
namespace
{
using Json = json11::Json;

constexpr double kPi = 3.14159265358979323846;

std::string entityText(Entity e)
{
    return std::to_string(e.index) + ":" + std::to_string(e.generation);
}

Entity entityOf(const Json& j)
{
    Entity e;
    std::string error;
    if (!WorldApi::parseEntity(j, e, error)) return Entity();
    return e;
}

Json vec3Json(const Vec3& v)
{
    return Json::array{v(0), v(1), v(2)};
}

Vec3 vec3Of(const Json& j)
{
    return Vec3(j[0].number_value(), j[1].number_value(), j[2].number_value());
}

// The field with the leaf at path[i..] replaced by value
Json replaceLeaf(const Json& node, const std::vector<Json>& path, size_t i, const Json& value, std::string& error)
{
    if (i == path.size()) return value;
    if (path[i].is_string())
    {
        if (!node.is_object())
        {
            error = "not an object at \"" + path[i].string_value() + "\"";
            return node;
        }
        Json::object o            = node.object_items();
        o[path[i].string_value()] = replaceLeaf(node[path[i].string_value()], path, i + 1, value, error);
        return o;
    }
    const size_t k = size_t(path[i].number_value());
    if (!node.is_array() || k >= node.array_items().size())
    {
        error = "no element " + std::to_string(k) + " (the array changed)";
        return node;
    }
    Json::array a = node.array_items();
    a[k]          = replaceLeaf(node[k], path, i + 1, value, error);
    return a;
}

// "vector<T>" / "array<T,N>" -> T; "" otherwise
std::string elementType(const std::string& type)
{
    if (type.rfind("vector<", 0) == 0) return type.substr(7, type.size() - 8);
    if (type.rfind("array<", 0) == 0)
    {
        // The last ',' at depth 0 separates the count
        int depth = 0;
        for (size_t k = type.size() - 1; k > 6; --k)
        {
            const char c = type[k];
            if (c == '>') depth++;
            if (c == '<') depth--;
            if (c == ',' && depth == 1) return type.substr(6, k - 6);
        }
    }
    return std::string();
}

int vectorSize(const std::string& type)
{
    // vec2d .. vec4f, quatd / quatf (4)
    if (type.size() == 5 && type.rfind("vec", 0) == 0 && (type[4] == 'd' || type[4] == 'f')) return type[3] - '0';
    if (type == "quatd" || type == "quatf") return 4;
    return 0;
}

bool isIntegerType(const std::string& type, int& bits, bool& isSigned)
{
    if (type.rfind("int", 0) == 0)
        isSigned = true;
    else if (type.rfind("uint", 0) == 0)
        isSigned = false;
    else
        return false;
    bits = std::atoi(type.c_str() + (isSigned ? 3 : 4));
    return bits > 0;
}

bool finiteNumber(const Json& j)
{
    return j.is_number() && std::isfinite(j.number_value());
}

// An integer leaf's value, exact: a JSON number below 2^53 or a decimal string (VisitJson's form of larger 64-bit
// integers), in the range of its type (signed: s, unsigned: u)
bool exactInteger(const Json& j, bool isSigned, int bits, int64_t& s, uint64_t& u)
{
    if (j.is_number())
    {
        const double d = j.number_value();
        if (!std::isfinite(d) || d != std::floor(d) || std::abs(d) >= 9007199254740992.0) return false;
        if (isSigned)
            s = int64_t(d);
        else if (d < 0)
            return false;
        else
            u = uint64_t(d);
    }
    else if (j.is_string())
    {
        const std::string& t = j.string_value();
        if (t.empty() || std::isspace((unsigned char)t[0]) || t[0] == '+') return false;
        char* end = nullptr;
        errno     = 0;
        if (isSigned)
            s = std::strtoll(t.c_str(), &end, 10);
        else if (t[0] == '-')
            return false;
        else
            u = std::strtoull(t.c_str(), &end, 10);
        if (*end != 0 || errno == ERANGE) return false;
    }
    else
        return false;
    if (bits < 64)
    {
        if (isSigned) return s >= -(int64_t(1) << (bits - 1)) && s <= (int64_t(1) << (bits - 1)) - 1;
        return u <= (uint64_t(1) << bits) - 1;
    }
    return true;
}

// The JSON the API takes for an integer: a number below 2^53, else the exact decimal string
Json integerJson(bool isSigned, int64_t s, uint64_t u)
{
    const int64_t k = int64_t(1) << 53;
    if (isSigned) return s > -k && s < k ? Json(double(s)) : Json(std::to_string(s));
    return u < uint64_t(k) ? Json(double(u)) : Json(std::to_string(u));
}

// Quaternion [w, x, y, z] <-> yaw (about +y), pitch (about +x), roll (about +z) in degrees: q = qy * qx * qz
std::array<double, 4> quatMul(const std::array<double, 4>& a, const std::array<double, 4>& b)
{
    return {
        a[0] * b[0] - a[1] * b[1] - a[2] * b[2] - a[3] * b[3], a[0] * b[1] + a[1] * b[0] + a[2] * b[3] - a[3] * b[2],
        a[0] * b[2] - a[1] * b[3] + a[2] * b[0] + a[3] * b[1], a[0] * b[3] + a[1] * b[2] - a[2] * b[1] + a[3] * b[0]};
}

std::array<double, 4> quatFromEuler(double yawDeg, double pitchDeg, double rollDeg)
{
    const double y = yawDeg * kPi / 360, p = pitchDeg * kPi / 360, r = rollDeg * kPi / 360;
    const std::array<double, 4> qy{std::cos(y), 0, std::sin(y), 0}, qx{std::cos(p), std::sin(p), 0, 0},
        qz{std::cos(r), 0, 0, std::sin(r)};
    return quatMul(quatMul(qy, qx), qz);
}

void eulerFromQuat(const std::array<double, 4>& q, double& yawDeg, double& pitchDeg, double& rollDeg)
{
    const double w = q[0], x = q[1], y = q[2], z = q[3];
    // The rotation matrix's elements of R = Ry Rx Rz
    const double r02 = 2 * (x * z + w * y), r22 = 1 - 2 * (x * x + y * y);
    const double r12 = 2 * (y * z - w * x);
    const double r10 = 2 * (x * y + w * z), r11 = 1 - 2 * (x * x + z * z);
    pitchDeg = std::asin(std::clamp(-r12, -1.0, 1.0)) * 180 / kPi;
    if (std::abs(r12) > 1 - 1e-9)
    {
        // Pitch +-90: yaw and roll turn about the same axis; roll 0 and the combined angle as yaw (from the
        // elements that keep it: r00 = cos(yaw -+ roll), r20 = -sin(yaw -+ roll) for roll 0)
        const double r00 = 1 - 2 * (y * y + z * z), r20 = 2 * (x * z - w * y);
        yawDeg  = std::atan2(-r20, r00) * 180 / kPi;
        rollDeg = 0;
        return;
    }
    yawDeg  = std::atan2(r02, r22) * 180 / kPi;
    rollDeg = std::atan2(r10, r11) * 180 / kPi;
}

std::string pathKey(const std::string& component, const std::vector<Json>& path)
{
    std::string key = component;
    for (const Json& p : path)
        key += p.is_string() ? "." + p.string_value() : "[" + std::to_string(int(p.number_value())) + "]";
    return key;
}

std::string shortValue(const Json& v)
{
    if (v.is_string()) return v.string_value();
    char text[64];
    if (v.is_number())
    {
        std::snprintf(text, sizeof(text), "%.6g", v.number_value());
        return text;
    }
    std::string s = v.dump();
    if (s.size() > 80) s = s.substr(0, 77) + "...";
    return s;
}
}  // namespace

EntityInspector::EntityInspector(WorldApi& api, std::function<void(std::function<void()>)> queue)
    : api(api), queue(std::move(queue)), self(std::make_shared<EntityInspector*>(this))
{
}

EntityInspector::~EntityInspector()
{
    *self = nullptr;
}

void EntityInspector::queueCall(uint64_t gen, std::function<void()> fn)
{
    std::shared_ptr<EntityInspector*> ref = self;
    queue(
        [ref, gen, fn]()
        {
            if (!*ref) return;
            // MCP runs before the queue: a load_snapshot in between may restore an entity with the same handle
            if ((*ref)->api.worldGeneration() != gen)
            {
                (*ref)->lastErrorText = "the world was loaded: the queued edit was dropped";
                (*ref)->lastErrorOn.clear();
                return;
            }
            fn();
        });
}

// ---- describe_world, world_status
// ------------------------------------------------------------------------------------

void EntityInspector::describe()
{
    const ApiResult r = api.call("describe_world", Json::object{});
    if (!r.ok) return;
    described = true;
    classes.clear();
    components.clear();
    spaces.clear();
    componentFields.clear();
    structFields.clear();
    for (const Json& c : r.value["classes"].array_items()) classes.push_back(c["name"].string_value());
    std::sort(classes.begin(), classes.end());
    auto fields = [](const Json& list)
    {
        std::vector<FieldType> out;
        for (const Json& f : list.array_items())
        {
            FieldType t{f["name"].string_value(), f["type"].string_value(), {}};
            for (const Json& v : f["values"].array_items()) t.values.push_back(v.string_value());
            out.push_back(t);
        }
        return out;
    };
    for (const Json& c : r.value["components"].array_items())
    {
        components.push_back(c["name"].string_value());
        componentFields[c["name"].string_value()] = fields(c["fields"]);
    }
    std::sort(components.begin(), components.end());
    for (const auto& kv : r.value["structs"].object_items()) structFields[kv.first] = fields(kv.second);
    for (const Json& s : r.value["spaces"].array_items()) spaces.push_back(s["name"].string_value());
}

bool EntityInspector::checkGeneration()
{
    // A light read (world_status would hash the world): the generation and the alive count only
    aliveEntities      = api.aliveEntities();
    const int64_t gen  = int64_t(api.worldGeneration());
    const bool changed = generation >= 0 && gen != generation;
    generation         = gen;
    if (!changed) return false;
    // A load: the handles may name other entities now; the list is refreshed by the next draw (also when select()
    // noticed the load first)
    listedOnce    = false;
    selection     = Entity();
    state         = Selection::None;
    inspectAnswer = Json();
    goneText.clear();
    journalCursor.clear();
    undoStack.clear();
    afterStack.clear();
    currentAfter = 0;
    lastErrorText.clear();
    // The classes and spaces may differ after a load
    described = false;
    describe();
    return true;
}

// ---- The list
// --------------------------------------------------------------------------------------------------------

void EntityInspector::setFilter(const Filter& f)
{
    currentFilter = f;
    afterStack.clear();
    currentAfter = 0;
    list();
}

Json EntityInspector::listArguments() const
{
    Json::object a{{"limit", kPageSize}};
    if (currentAfter > 0) a["after"] = currentAfter;
    if (!currentFilter.className.empty()) a["class"] = currentFilter.className;
    if (!currentFilter.components.empty())
    {
        Json::array names;
        for (const std::string& c : currentFilter.components) names.push_back(c);
        a["components"] = names;
    }
    if (currentFilter.nearCamera && haveCamera)
        a["near"] = Json::object{
            {"space", cameraSpace}, {"position", vec3Json(cameraPosition)}, {"radius", currentFilter.radius}};
    else if (currentFilter.space >= 0)
        a["space"] = currentFilter.space;
    return a;
}

namespace
{
// The components every entity (or most) has: not shown as a row's name
bool genericComponent(const std::string& c)
{
    static const char* kGeneric[] = {"Transform", "Parent",     "LocalTransform", "Persistent",    "Behaviour",
                                     "NetOwner",  "RenderPose", "Simulated",      "RenderInstance"};
    for (const char* g : kGeneric)
        if (c == g) return true;
    return false;
}
}  // namespace

std::string EntityInspector::rowName(const Json& e)
{
    // The class, else the rendered mesh, else the specific components (e.g. "LightSource", "WorldTime, Weather")
    if (!e["class"].string_value().empty()) return e["class"].string_value();
    const std::string& mesh = e["values"]["RenderInstance"]["mesh"].string_value();
    if (!mesh.empty()) return mesh;
    std::string name;
    for (const Json& c : e["components"].array_items())
    {
        if (genericComponent(c.string_value())) continue;
        if (!name.empty()) name += ", ";
        name += c.string_value();
    }
    return name;
}

void EntityInspector::list()
{
    // The mesh of RenderInstance for the rows' names (an entity without a class)
    Json args = listArguments();
    if (std::find(components.begin(), components.end(), "RenderInstance") != components.end())
    {
        Json::object o = args.object_items();
        o["include"]   = Json::array{"RenderInstance"};
        args           = o;
    }
    const ApiResult r = api.call("list_entities", args);
    listRows.clear();
    hasNext      = false;
    lastGridStep = -1;
    if (!r.ok)
    {
        listErrorText = r.error;
        return;
    }
    listErrorText.clear();
    for (const Json& e : r.value["entities"].array_items())
    {
        Row row;
        row.entity     = entityOf(e["entity"]);
        row.className  = e["class"].string_value();
        row.position   = vec3Of(e["position"]);
        row.distance   = e["distance"].is_number() ? e["distance"].number_value() : -1.0;
        row.components = int(e["components"].array_items().size());
        row.name       = rowName(e);
        listRows.push_back(row);
    }
    hasNext   = r.value["next"].is_number();
    nextAfter = r.value["next"].number_value();
    if (r.value["grid_step"].is_number()) lastGridStep = r.value["grid_step"].number_value();
}

void EntityInspector::refresh(const ViewCamera& camera)
{
    haveCamera     = true;
    cameraSpace    = int(camera.space);
    cameraPosition = camera.position;
    if (!described) describe();
    checkGeneration();
    list();
    if (selection.valid()) refreshSelection();
}

void EntityInspector::nextPage()
{
    if (!hasNext) return;
    afterStack.push_back(currentAfter);
    currentAfter = nextAfter;
    list();
}

void EntityInspector::previousPage()
{
    if (afterStack.empty()) return;
    currentAfter = afterStack.back();
    afterStack.pop_back();
    list();
}

// ---- The selection -----------------------------------------------------------------------------------------------

void EntityInspector::select(Entity e)
{
    // A load since the last check clears the old selection and undo stack first, not the newly requested entity
    checkGeneration();
    if (e != selection)
    {
        // The edit buffers belong to the old entity's widgets
        editBuffers.clear();
        editStarts.clear();
        textBuffers.clear();
    }
    selection           = e;
    selectionGeneration = api.worldGeneration();
    state               = Selection::None;
    inspectAnswer       = Json();
    goneText.clear();
    journalCursor.clear();
    lastErrorText.clear();
    if (!described) describe();
    refreshSelection();
}

bool EntityInspector::goTo(const std::string& text, std::string& error)
{
    std::string t = text;
    t.erase(std::remove_if(t.begin(), t.end(), [](char c) { return std::isspace((unsigned char)c); }), t.end());
    if (t.empty())
    {
        error = "go to: an entity index i or i:g";
        return false;
    }
    if (t.find(':') != std::string::npos)
    {
        Entity e;
        if (!WorldApi::parseEntity(Json(t), e, error)) return false;
        const ApiResult r = api.call("inspect", Json::object{{"entity", WorldApi::entityJson(e)}});
        if (!r.ok)
        {
            error = r.error;
            return false;
        }
        select(e);
        return true;
    }
    char* end             = nullptr;
    const long long index = std::strtoll(t.c_str(), &end, 10);
    if (*end != 0 || index <= 0 || index > 0xFFFFFFFFll)
    {
        error = "go to: an entity index i (> 0) or i:g";
        return false;
    }
    // The live entity at that slot: the first entity after i-1, if its index is i (no registry lookup, R-MCP-1)
    const ApiResult r = api.call("list_entities", Json::object{{"after", double(index - 1)}, {"limit", 1}});
    if (r.ok && !r.value["entities"].array_items().empty())
    {
        const Entity e = entityOf(r.value["entities"][0]["entity"]);
        if (e.index == uint32_t(index))
        {
            select(e);
            return true;
        }
    }
    error = "no live entity at " + std::to_string(index);
    return false;
}

void EntityInspector::refreshSelection()
{
    if (!selection.valid() || state == Selection::Destroyed || state == Selection::Unloaded) return;
    const ApiResult r = api.call("inspect", Json::object{{"entity", WorldApi::entityJson(selection)}});
    if (!r.ok)
    {
        markGone();
        return;
    }
    inspectAnswer = r.value;
    state         = Selection::Live;
    // The journal from now on: read only when the selection is gone
    const ApiResult c = api.call("changes_since", Json::object{{"cursor", "now"}});
    if (c.ok) journalCursor = c.value["cursor"].string_value();
}

void EntityInspector::markGone()
{
    // Destroyed or unloaded: one journal query from the last good answer for the kind and the step
    state       = Selection::Destroyed;
    goneText    = "gone (destroyed or unloaded)";
    Json cursor = journalCursor.empty() ? Json(0) : Json(journalCursor);
    for (int page = 0; page < 20; ++page)
    {
        const ApiResult r = api.call("changes_since", Json::object{{"cursor", cursor}, {"limit", 1000}});
        if (!r.ok) break;
        for (const Json& ch : r.value["changes"].array_items())
        {
            const std::string& kind = ch["kind"].string_value();
            if ((kind != "destroyed" && kind != "unloaded") || entityOf(ch["entity"]) != selection) continue;
            const std::string step = std::to_string(uint64_t(ch["step"].number_value()));
            if (kind == "unloaded")
            {
                state    = Selection::Unloaded;
                goneText = "unloaded in step " + step + "; it reloads with a new handle";
            }
            else
                goneText = "destroyed in step " + step;
            return;
        }
        if (r.value["truncated"].bool_value() || !r.value["more"].bool_value()) break;
        cursor = r.value["cursor"];
    }
}

// ---- Field types ---------------------------------------------------------------------------------------------------

const std::vector<EntityInspector::FieldType>* EntityInspector::fieldsOf(const std::string& component) const
{
    auto it = componentFields.find(component);
    return it == componentFields.end() ? nullptr : &it->second;
}

std::string EntityInspector::leafType(const std::string& component, const std::vector<Json>& path) const
{
    const std::vector<FieldType>* fields = fieldsOf(component);
    if (!fields || path.empty() || !path[0].is_string()) return std::string();
    std::string type;
    for (const FieldType& f : *fields)
        if (f.name == path[0].string_value()) type = f.type;
    for (size_t i = 1; i < path.size() && !type.empty(); ++i)
    {
        const std::string element = elementType(type);
        if (!element.empty())
        {
            if (!path[i].is_number()) return std::string();
            type = element;
            continue;
        }
        if (vectorSize(type) > 0)
        {
            if (!path[i].is_number()) return std::string();
            type = type.back() == 'd' ? "double" : "float";
            continue;
        }
        auto st = structFields.find(type);
        if (st == structFields.end() || !path[i].is_string()) return std::string();
        std::string next;
        for (const FieldType& f : st->second)
            if (f.name == path[i].string_value()) next = f.type;
        type = next;
    }
    return type;
}

std::vector<std::string> EntityInspector::leafEnumValues(const std::string& component,
                                                         const std::vector<Json>& path) const
{
    const std::vector<FieldType>* fields = fieldsOf(component);
    if (!fields || path.empty()) return {};
    // The enum's values are in the field entry of its parent (a component or a struct)
    const std::vector<FieldType>* parent = fields;
    for (size_t i = 1; i < path.size(); ++i)
    {
        const std::vector<Json> prefix(path.begin(), path.begin() + long(i));
        std::string t = leafType(component, prefix);
        while (!elementType(t).empty() && i < path.size() && path[i].is_number())
        {
            t = elementType(t);
            ++i;
        }
        auto st = structFields.find(t);
        if (st == structFields.end()) return {};
        parent = &st->second;
    }
    const Json& last = path.back();
    if (!last.is_string()) return {};
    for (const FieldType& f : *parent)
        if (f.name == last.string_value()) return f.values;
    return {};
}

std::string EntityInspector::readOnlyReason(const std::string& component, const std::string& field) const
{
    if (!api.editsAllowed()) return "the world API was made without edits (allowEdits = false)";
    if (component == "Persistent") return "Persistent: assigned by makePersistent (the API refuses writes)";
    if (component == "NetOwner") return "NetOwner: set by the replication (the API refuses writes)";
    if (component == "Behaviour" && field != "alwaysSimulate" && field != "alwaysTickEveryStep")
        return "Behaviour: only the tick flags (alwaysSimulate, alwaysTickEveryStep) are written; classId is fixed, "
               "the tick times are derived";
    if (component == "Transform")
    {
        if (!inspectAnswer["parent"].is_null())
            return "the entity is a child: its Transform follows its parent (edit LocalTransform)";
        if (field == "space") return "Transform.space: spaces change through move_to_space";
    }
    return std::string();
}

// ---- Edits ---------------------------------------------------------------------------------------------------------

bool EntityInspector::editLeaf(const std::string& component, const std::vector<Json>& path, const Json& value,
                               std::string& error)
{
    if (!selection.valid() || state != Selection::Live)
    {
        error = "no live selection";
        return false;
    }
    if (path.empty() || !path[0].is_string())
    {
        error = "the path starts with a field name";
        return false;
    }
    const std::string field = path[0].string_value();
    if (const std::string reason = readOnlyReason(component, field); !reason.empty())
    {
        error = reason;
        return false;
    }
    const std::string type = leafType(component, path);
    if (type.empty())
    {
        error = "unknown field " + pathKey(component, path);
        return false;
    }
    // The value must fit the leaf's type (the API checks again)
    Json sent     = value;
    int bits      = 0;
    bool isSigned = false;
    bool ok       = true;
    if (type == "bool")
        ok = value.is_bool();
    else if (isIntegerType(type, bits, isSigned))
    {
        // Exact through the edit: 64-bit values beyond 2^53 travel as decimal strings
        int64_t s  = 0;
        uint64_t u = 0;
        if (!exactInteger(value, isSigned, bits, s, u))
        {
            error = pathKey(component, path) + ": an integer of type " + type + " (a number, or a decimal string)";
            return false;
        }
        sent = integerJson(isSigned, s, u);
    }
    else if (type == "double" || type == "float")
        ok = finiteNumber(value);
    else if (type == "string")
        ok = value.is_string();
    else if (type == "enum")
    {
        const std::vector<std::string> values = leafEnumValues(component, path);
        ok                                    = value.is_string() &&
             (values.empty() || std::find(values.begin(), values.end(), value.string_value()) != values.end());
    }
    else if (type == "Entity")
    {
        Entity e;
        std::string err;
        ok = (value.is_object() || value.is_string()) && WorldApi::parseEntity(value, e, err);
        if (ok) sent = WorldApi::entityJson(e);
    }
    else if (type == "PersistentId" || type.rfind("mat", 0) == 0)
    {
        error = pathKey(component, path) + " (" + type + ") is read-only here";
        return false;
    }
    else if (const int n = vectorSize(type); n > 0)
    {
        ok = value.is_array() && int(value.array_items().size()) == n;
        for (int i = 0; ok && i < n; ++i) ok = finiteNumber(value[size_t(i)]);
        if (ok && n == 4 && type.rfind("quat", 0) == 0)
        {
            // Normalized (the API normalizes as well; zero length is an error)
            double len = 0;
            for (int i = 0; i < 4; ++i) len += value[size_t(i)].number_value() * value[size_t(i)].number_value();
            len = std::sqrt(len);
            if (!(len > 1e-12))
            {
                error = pathKey(component, path) + ": a rotation needs a quaternion of length > 0";
                return false;
            }
            Json::array q;
            for (int i = 0; i < 4; ++i) q.push_back(value[size_t(i)].number_value() / len);
            sent = q;
        }
    }
    else if (!elementType(type).empty())
        ok = value.is_array();
    else
        ok = value.is_object();  // a nested struct as a whole
    if (!ok)
    {
        error = pathKey(component, path) + ": expected a value of type " + type;
        return false;
    }
    const Entity e     = selection;
    const uint64_t gen = selectionGeneration;
    queueCall(
        gen,
        [this, e, gen, component, path, sent, field]()
        {
            // Read-modify-write between steps: the current field, only the edited leaf replaced
            const ApiResult r = api.call(
                "inspect", Json::object{{"entity", WorldApi::entityJson(e)}, {"components", Json::array{component}}});
            if (!r.ok)
            {
                lastErrorText = r.error;
                lastErrorOn   = component;
                return;
            }
            const Json current = r.value["components"][component][field];
            std::string err;
            const Json updated = replaceLeaf(current, path, 1, sent, err);
            if (!err.empty())
            {
                lastErrorText = pathKey(component, path) + ": " + err;
                lastErrorOn   = component;
                return;
            }
            const ApiResult s = api.call("set_component", Json::object{{"entity", WorldApi::entityJson(e)},
                                                                       {"component", component},
                                                                       {"values", Json::object{{field, updated}}}});
            if (!s.ok)
            {
                // Also an api line (WorldApi logs failed edits); the widget reverts to the current value
                lastErrorText = s.error;
                lastErrorOn   = component;
                return;
            }
            lastErrorText.clear();
            lastErrorOn.clear();
            const Json& previous = s.value["previous"][field];
            if (!previous.is_null())
            {
                undoStack.push_back(UndoEntry{e, component, field, previous, gen});
                if (undoStack.size() > kMaxUndo) undoStack.pop_front();
            }
            if (e == selection) refreshSelection();
        });
    return true;
}

bool EntityInspector::undo()
{
    auto alive = [this](Entity e)
    {
        return api.call("inspect", Json::object{{"entity", WorldApi::entityJson(e)}, {"components", Json::array{}}}).ok;
    };
    while (!undoStack.empty() && !alive(undoStack.back().entity)) undoStack.pop_back();
    if (undoStack.empty()) return false;
    const UndoEntry u = undoStack.back();
    undoStack.pop_back();
    queueCall(u.generation,
              [this, u]()
              {
                  const ApiResult s =
                      api.call("set_component", Json::object{{"entity", WorldApi::entityJson(u.entity)},
                                                             {"component", u.component},
                                                             {"values", Json::object{{u.field, u.previous}}}});
                  if (!s.ok)
                  {
                      lastErrorText = "undo: " + s.error;
                      lastErrorOn   = u.component;
                      return;
                  }
                  lastErrorText.clear();
                  if (u.entity == selection) refreshSelection();
              });
    return true;
}

void EntityInspector::destroySelected()
{
    destroyEntity(selection);
}

void EntityInspector::destroyEntity(Entity e)
{
    if (!e.valid()) return;
    queueCall(selectionGeneration,
              [this, e]()
              {
                  const ApiResult r = api.call("destroy", Json::object{{"entity", WorldApi::entityJson(e)}});
                  if (!r.ok)
                  {
                      lastErrorText = r.error;
                      lastErrorOn.clear();
                  }
                  if (e == selection) refreshSelection();
              });
}

// ---- ImGui ---------------------------------------------------------------------------------------------------------

void EntityInspector::mark(const std::string& name)
{
    if (debugUi) debugUi->markItem(name);
}

void EntityInspector::draw(const ViewCamera& camera)
{
    haveCamera     = true;
    cameraSpace    = int(camera.space);
    cameraPosition = camera.position;
    const auto now = std::chrono::steady_clock::now();
    auto since     = [&](std::chrono::steady_clock::time_point t)
    { return std::chrono::duration<double>(now - t).count(); };
    if (!described) describe();
    bool loaded = false;
    if (!listedOnce || since(lastGeneration) >= kListRefresh)
    {
        loaded         = checkGeneration();
        lastGeneration = now;
    }
    // The list: every 0.5 s while shown (not above 10^5 entities: list_entities walks every slot); after a load always
    // (the old rows and page cursor belong to the old world)
    if (!listedOnce || loaded || (since(lastList) >= kListRefresh && aliveEntities <= kPeriodicLimit))
    {
        list();
        lastList   = now;
        listedOnce = true;
    }
    if (selection.valid() && since(lastInspect) >= kInspectRefresh)
    {
        refreshSelection();
        lastInspect = now;
    }
    drawFilterRow(camera);
    // The list (12 rows) above the tree of the selection: the panel stays narrow
    drawList(camera);
    ImGui::Separator();
    if (ImGui::BeginChild("##entities tree", ImVec2(0, 0), ImGuiChildFlags_None)) drawTree(camera);
    ImGui::EndChild();
    // A link clicked in the tree (select() clears the answer the tree iterated)
    if (pendingSelect.valid())
    {
        const Entity e = pendingSelect;
        pendingSelect  = Entity();
        select(e);
    }
}

void EntityInspector::drawFilterRow(const ViewCamera&)
{
    const float em      = ImGui::GetFontSize();
    Filter f            = currentFilter;
    bool changed        = false;
    auto sameLineIfFits = [](float next)
    {
        if (ImGui::GetContentRegionAvail().x > next + ImGui::GetStyle().ItemSpacing.x) ImGui::SameLine();
    };
    // The class
    ImGui::SetNextItemWidth(9 * em);
    if (ImGui::BeginCombo("##class", f.className.empty() ? "any class" : f.className.c_str()))
    {
        if (ImGui::Selectable("any class", f.className.empty()))
        {
            f.className.clear();
            changed = true;
        }
        for (const std::string& c : classes)
            if (ImGui::Selectable(c.c_str(), c == f.className))
            {
                f.className = c;
                changed     = true;
            }
        ImGui::EndCombo();
    }
    if (ImGui::IsItemHovered()) ImGui::SetTooltip("Only entities of this class (list_entities class)");
    // The components (all of them)
    sameLineIfFits(9 * em);
    const std::string compLabel =
        f.components.empty() ? std::string("any components") : std::to_string(f.components.size()) + " components";
    if (ImGui::Button((compLabel + "##components").c_str(), ImVec2(9 * em, 0))) ImGui::OpenPopup("##component filter");
    if (ImGui::IsItemHovered())
    {
        std::string tip = "Only entities with all of these components";
        for (const std::string& c : f.components) tip += "\n  " + c;
        ImGui::SetTooltip("%s", tip.c_str());
    }
    if (ImGui::BeginPopup("##component filter"))
    {
        if (ImGui::SmallButton("none"))
        {
            f.components.clear();
            changed = true;
        }
        for (const std::string& c : components)
        {
            bool on = std::find(f.components.begin(), f.components.end(), c) != f.components.end();
            if (ImGui::Checkbox(c.c_str(), &on))
            {
                if (on)
                    f.components.push_back(c);
                else
                    f.components.erase(std::remove(f.components.begin(), f.components.end(), c), f.components.end());
                changed = true;
            }
        }
        ImGui::EndPopup();
    }
    // The space (ignored with near camera)
    sameLineIfFits(8 * em);
    ImGui::SetNextItemWidth(8 * em);
    ImGui::BeginDisabled(f.nearCamera);
    const std::string spaceLabel = f.space < 0 || f.space >= int(spaces.size())
                                       ? std::string("any space")
                                       : std::to_string(f.space) + " " + spaces[size_t(f.space)];
    if (ImGui::BeginCombo("##space", spaceLabel.c_str()))
    {
        if (ImGui::Selectable("any space", f.space < 0))
        {
            f.space = -1;
            changed = true;
        }
        for (int s = 0; s < int(spaces.size()); ++s)
            if (ImGui::Selectable((std::to_string(s) + " " + spaces[size_t(s)]).c_str(), s == f.space))
            {
                f.space = s;
                changed = true;
            }
        ImGui::EndCombo();
    }
    ImGui::EndDisabled();
    // Near the camera
    sameLineIfFits(13 * em);
    changed |= ImGui::Checkbox("near camera", &f.nearCamera);
    if (ImGui::IsItemHovered())
        ImGui::SetTooltip(
            "Entities within the radius of the view camera, by the spatial grid of the last step (entities spawned "
            "while paused appear after the next step)%s",
            lastGridStep >= 0 ? (", now step " + std::to_string(int64_t(lastGridStep))).c_str() : "");
    ImGui::SameLine();
    ImGui::SetNextItemWidth(5 * em);
    ImGui::BeginDisabled(!f.nearCamera);
    double radius = f.radius;
    if (ImGui::DragScalar("##radius", ImGuiDataType_Double, &radius, 1.0f, nullptr, nullptr, "%.0f m"))
    {
        f.radius = std::clamp(radius, 0.0, 1e6);
        changed  = true;
    }
    ImGui::EndDisabled();
    if (f.nearCamera && lastGridStep >= 0)
    {
        ImGui::SameLine();
        ImGui::TextDisabled("grid of step %lld", (long long)lastGridStep);
    }
    // Go to an entity
    sameLineIfFits(10 * em);
    ImGui::SetNextItemWidth(8 * em);
    if (ImGui::InputTextWithHint("##goto", "go to i or i:g", &goToText, ImGuiInputTextFlags_EnterReturnsTrue))
    {
        goToError.clear();
        if (goTo(goToText, goToError)) goToText.clear();
    }
    mark("entities/go to");
    if (!goToError.empty())
    {
        ImGui::SameLine();
        DebugUiStyle::coloredText(DebugUiStyle::kError, goToError.c_str());
    }
    if (changed)
    {
        setFilter(f);
        lastList = std::chrono::steady_clock::now();
    }
}

void EntityInspector::drawList(const ViewCamera& camera)
{
    const float em = ImGui::GetFontSize();
    if (debugUi && !debugUi->section("entities/List", "Entities")) return;
    if (!listErrorText.empty()) DebugUiStyle::coloredText(DebugUiStyle::kError, listErrorText.c_str());
    // 12 rows, scrolled inside
    const float rowH   = ImGui::GetTextLineHeightWithSpacing();
    const float height = rowH * 13 + ImGui::GetStyle().CellPadding.y * 2;
    const bool near    = currentFilter.nearCamera;
    if (ImGui::BeginTable("##entity rows", 4,
                          ImGuiTableFlags_RowBg | ImGuiTableFlags_ScrollY | ImGuiTableFlags_SizingStretchProp |
                              ImGuiTableFlags_BordersOuter,
                          ImVec2(0, height)))
    {
        ImGui::TableSetupScrollFreeze(0, 1);
        ImGui::TableSetupColumn("entity", ImGuiTableColumnFlags_WidthStretch, 0.8f);
        ImGui::TableSetupColumn("name", ImGuiTableColumnFlags_WidthStretch, 1.8f);
        ImGui::TableSetupColumn(near ? "distance" : "position", ImGuiTableColumnFlags_WidthStretch, near ? 1.0f : 2.2f);
        ImGui::TableSetupColumn("comp.", ImGuiTableColumnFlags_WidthStretch, 0.6f);
        ImGui::TableHeadersRow();
        for (size_t i = 0; i < listRows.size(); ++i)
        {
            const Row& r = listRows[i];
            ImGui::TableNextRow();
            ImGui::TableNextColumn();
            ImGui::PushID(int(i));
            const bool sel = r.entity == selection;
            if (ImGui::Selectable(entityText(r.entity).c_str(), sel,
                                  ImGuiSelectableFlags_SpanAllColumns | ImGuiSelectableFlags_AllowDoubleClick))
            {
                select(r.entity);
                lastInspect = std::chrono::steady_clock::now();
                // A double click jumps the camera to the entity (select inspected it: its Transform is known)
                if (ImGui::IsMouseDoubleClicked(ImGuiMouseButton_Left)) lookAtSelection(camera);
            }
            if (ImGui::IsItemHovered()) ImGui::SetTooltip("Double click: jump the camera to the entity");
            mark("entities/row " + std::to_string(i));
            ImGui::PopID();
            ImGui::TableNextColumn();
            if (r.name.empty())
                ImGui::TextDisabled("-");
            else
            {
                ImGui::TextUnformatted(r.name.c_str());
                if (ImGui::IsItemHovered())
                    ImGui::SetTooltip("%s", r.className.empty() ? r.name.c_str() : ("class " + r.className).c_str());
            }
            ImGui::TableNextColumn();
            char text[96];
            if (near)
                std::snprintf(text, sizeof(text), "%.1f m", r.distance);
            else
                std::snprintf(text, sizeof(text), "%.1f %.1f %.1f", r.position(0), r.position(1), r.position(2));
            ImGui::TextUnformatted(text);
            ImGui::TableNextColumn();
            ImGui::Text("%d", r.components);
        }
        ImGui::EndTable();
    }
    if (listRows.empty() && listErrorText.empty()) ImGui::TextDisabled("no entity matches the filter");
    // Paging (50 a page) and the refresh
    ImGui::BeginDisabled(afterStack.empty());
    if (ImGui::SmallButton("< previous")) previousPage();
    ImGui::EndDisabled();
    ImGui::SameLine();
    ImGui::Text("page %d", page());
    ImGui::SameLine();
    ImGui::BeginDisabled(!hasNext);
    if (ImGui::SmallButton("next >")) nextPage();
    ImGui::EndDisabled();
    ImGui::SameLine(0, em);
    if (ImGui::SmallButton("refresh"))
    {
        list();
        lastList = std::chrono::steady_clock::now();
    }
    if (aliveEntities > kPeriodicLimit)
    {
        ImGui::SameLine();
        ImGui::TextDisabled("(no periodic refresh above %u entities)", kPeriodicLimit);
    }
    ImGui::TextDisabled("%u entities alive", aliveEntities);
}

void EntityInspector::lookAtSelection(const ViewCamera& camera)
{
    const Json& t = inspectAnswer["components"]["Transform"];
    if (state != Selection::Live || !callTool || !t.is_object()) return;
    // 3 m behind and 2 m above the entity in the current heading, looking at it, in its space. Without the hold (the
    // free camera keeps control after the jump) unless the game drives the camera (jumpHolds)
    const Vec3 p = vec3Of(t["position"]);
    Vec3 heading = camera.rotation * Vec3(0, 0, -1);
    heading(1)   = 0;
    if (heading.norm() < 1e-6) heading = Vec3(0, 0, -1);
    heading.normalize();
    const Vec3 eye  = p - heading * 3 + Vec3(0, 2, 0);
    const int space = int(t["space"].number_value());
    callTool(
        "set_camera",
        Json::object{{"space", space}, {"position", vec3Json(eye)}, {"look_at", vec3Json(p)}, {"hold", jumpHolds}});
}

void EntityInspector::drawToolbar(const ViewCamera& camera)
{
    const Json& a   = inspectAnswer;
    const bool live = state == Selection::Live;
    ImGui::BeginDisabled(!live || !callTool);
    if (ImGui::SmallButton("look at")) lookAtSelection(camera);
    mark("entities/look at");
    ImGui::EndDisabled();
    if (ImGui::IsItemHovered(ImGuiHoveredFlags_AllowWhenDisabled))
        ImGui::SetTooltip("%s", jumpHolds ? "set_camera 3 m behind and 2 m above the entity (a console call; takes the "
                                            "camera hold from the game's camera; also a double click on a list row)"
                                          : "set_camera 3 m behind and 2 m above the entity (a console call; hold: "
                                            "false, so the camera stays free; also a double click on a list row)");
    ImGui::SameLine();
    if (ImGui::SmallButton("copy JSON")) ImGui::SetClipboardText(McpServer::FormatJson(a, true).c_str());
    if (ImGui::IsItemHovered()) ImGui::SetTooltip("Copies the inspect answer");
    ImGui::SameLine();
    if (ImGui::SmallButton("copy id")) ImGui::SetClipboardText(entityText(selection).c_str());
    ImGui::SameLine();
    ImGui::Checkbox("highlight", &highlight);
    if (ImGui::IsItemHovered()) ImGui::SetTooltip("An axis cross at the entity in the 3D view");
    ImGui::SameLine();
    ImGui::BeginDisabled(undoStack.empty());
    if (ImGui::SmallButton("undo")) undo();
    ImGui::EndDisabled();
    if (!undoStack.empty() && ImGui::IsItemHovered())
    {
        const UndoEntry& u = undoStack.back();
        ImGui::SetTooltip("Sets %s.%s of %s back to %s (%d edits)", u.component.c_str(), u.field.c_str(),
                          entityText(u.entity).c_str(), shortValue(u.previous).c_str(), int(undoStack.size()));
    }
    ImGui::SameLine();
    ImGui::BeginDisabled(!live || !api.editsAllowed());
    if (ImGui::SmallButton("destroy"))
    {
        destroyTarget     = selection;
        destroyGeneration = selectionGeneration;
        ImGui::OpenPopup("##confirm destroy");
    }
    ImGui::EndDisabled();
    if (ImGui::BeginPopup("##confirm destroy"))
    {
        // Bound to the entity and the world generation it was opened for: a selection change (e.g. set_ui_tab) or a
        // load cancels it (a restored entity with the same handle was not confirmed)
        const bool same = selection == destroyTarget && selectionGeneration == destroyGeneration;
        if (!same) ImGui::CloseCurrentPopup();
        ImGui::Text("Destroy %s and its children?", entityText(destroyTarget).c_str());
        if (ImGui::Button("destroy") && same)
        {
            destroyEntity(destroyTarget);
            ImGui::CloseCurrentPopup();
        }
        ImGui::SameLine();
        if (ImGui::Button("cancel")) ImGui::CloseCurrentPopup();
        ImGui::EndPopup();
    }
}

void EntityInspector::drawTree(const ViewCamera& camera)
{
    if (debugUi && !debugUi->section("entities/Tree", "Selection")) return;
    if (!selection.valid())
    {
        ImGui::TextDisabled("Select an entity in the list (or go to i / i:g)");
        return;
    }
    const Json& a   = inspectAnswer;
    const bool live = state == Selection::Live;
    // The header: entity, class, flags, space, position, held
    {
        std::string header = entityText(selection);
        if (!a["class"].string_value().empty()) header += "  " + a["class"].string_value();
        ImGui::TextUnformatted(header.c_str());
        if (!live)
        {
            ImGui::SameLine();
            DebugUiStyle::coloredText(DebugUiStyle::kWarn, goneText.empty() ? "not inspected" : goneText.c_str());
        }
        const Json& t = a["components"]["Transform"];
        std::string flags;
        for (const char* k : {"simulated", "world_state", "space_state"})
            if (a["flags"][k].bool_value()) flags += std::string(flags.empty() ? "" : ", ") + k;
        if (a["held"].bool_value()) flags += std::string(flags.empty() ? "" : ", ") + "held (arrival)";
        if (t.is_object())
            ImGui::TextDisabled("space %d   position %.2f %.2f %.2f%s%s", int(t["space"].number_value()),
                                t["position"][0].number_value(), t["position"][1].number_value(),
                                t["position"][2].number_value(), flags.empty() ? "" : "   ", flags.c_str());
    }
    drawToolbar(camera);
    if (!lastErrorText.empty() && lastErrorOn.empty())
        DebugUiStyle::coloredText(DebugUiStyle::kError, lastErrorText.c_str());
    if (a.is_null()) return;
    ImGui::BeginDisabled(!live);
    // The widget IDs are scoped to the entity: an active edit never moves to another selection
    // and to the world generation: after a load the same handle starts new widgets (an edit begun before the load is
    // dropped, not committed to the restored entity)
    ImGui::PushID((entityText(selection) + " " + std::to_string(selectionGeneration)).c_str());
    // The hierarchy: the parent and the children (links that select them)
    const auto& children = a["children"].array_items();
    if (!a["parent"].is_null() || !children.empty())
    {
        if (ImGui::TreeNodeEx("Hierarchy", ImGuiTreeNodeFlags_DefaultOpen))
        {
            Entity pick;
            if (!a["parent"].is_null())
            {
                const Entity p = entityOf(a["parent"]);
                ImGui::TextDisabled("parent");
                ImGui::SameLine();
                if (ImGui::SmallButton((entityText(p) + "##parent").c_str())) pick = p;
            }
            if (!children.empty())
            {
                ImGui::TextDisabled("children (%d)", int(children.size()));
                for (size_t i = 0; i < children.size() && i < 50; ++i)
                {
                    ImGui::SameLine();
                    if (ImGui::GetContentRegionAvail().x < 4 * ImGui::GetFontSize()) ImGui::NewLine();
                    const Entity c = entityOf(children[i]);
                    if (ImGui::SmallButton((entityText(c) + "##child").c_str())) pick = c;
                }
                if (children.size() > 50) ImGui::TextDisabled("%d more", int(children.size() - 50));
            }
            ImGui::TreePop();
            if (pick.valid()) pendingSelect = pick;
        }
    }
    // The components: one tree node each (alphabetical, the answer's order); Transform open at first
    for (const auto& [name, values] : a["components"].object_items())
    {
        ImGui::PushID(name.c_str());
        const bool open = ImGui::TreeNodeEx(
            name.c_str(), name == "Transform" ? ImGuiTreeNodeFlags_DefaultOpen : ImGuiTreeNodeFlags_None);
        mark("entities/component " + name);
        if (open)
        {
            if (lastErrorOn == name && !lastErrorText.empty())
            {
                ImGui::PushTextWrapPos(0);
                DebugUiStyle::coloredText(DebugUiStyle::kError, lastErrorText.c_str());
                ImGui::PopTextWrapPos();
            }
            const std::vector<FieldType>* fields = fieldsOf(name);
            if (ImGui::BeginTable("##fields", 2, ImGuiTableFlags_SizingStretchProp | ImGuiTableFlags_RowBg))
            {
                ImGui::TableSetupColumn("field", ImGuiTableColumnFlags_WidthStretch, 1.0f);
                ImGui::TableSetupColumn("value", ImGuiTableColumnFlags_WidthStretch, 2.0f);
                // The fields in their declaration order (describe_world), else the answer's
                std::vector<std::pair<std::string, std::string>> order;
                if (fields)
                    for (const FieldType& f : *fields) order.push_back({f.name, f.type});
                else
                    for (const auto& kv : values.object_items()) order.push_back({kv.first, ""});
                for (const auto& [field, type] : order)
                {
                    if (values[field].is_null() && type.empty()) continue;
                    std::vector<Json> path{Json(field)};
                    drawValue(name, path, values[field], type,
                              live ? readOnlyReason(name, field) : "the entity is gone");
                }
                ImGui::EndTable();
            }
            ImGui::TreePop();
        }
        ImGui::PopID();
    }
    ImGui::PopID();
    ImGui::EndDisabled();
}

void EntityInspector::drawValue(const std::string& component, std::vector<Json>& path, const Json& value,
                                const std::string& type, const std::string& readOnly)
{
    const std::string key = pathKey(component, path);
    const Json& last      = path.back();
    const std::string label =
        last.is_string() ? last.string_value() : "[" + std::to_string(int(last.number_value())) + "]";
    const std::string element = elementType(type);
    auto structIt             = structFields.find(type);
    ImGui::TableNextRow();
    ImGui::TableNextColumn();
    ImGui::PushID(key.c_str());
    // Compound values: a tree node down to the scalar leaves
    if (!element.empty() || structIt != structFields.end() || type.rfind("mat", 0) == 0 ||
        (type.empty() && (value.is_array() || value.is_object()) && vectorSize(type) == 0))
    {
        if (type.rfind("mat", 0) == 0)
        {
            ImGui::TextDisabled("%s", label.c_str());
            ImGui::TableNextColumn();
            for (const Json& row : value.array_items()) ImGui::TextDisabled("%s", row.dump().c_str());
            if (ImGui::IsItemHovered()) ImGui::SetTooltip("%s (read-only)", type.c_str());
            ImGui::PopID();
            return;
        }
        const bool open = ImGui::TreeNodeEx(label.c_str(), ImGuiTreeNodeFlags_SpanFullWidth);
        ImGui::TableNextColumn();
        ImGui::TextDisabled("%s%s", type.empty() ? "" : type.c_str(),
                            value.is_array() ? (" (" + std::to_string(value.array_items().size()) + ")").c_str() : "");
        if (open)
        {
            if (value.is_array())
            {
                for (size_t i = 0; i < value.array_items().size(); ++i)
                {
                    path.push_back(Json(int(i)));
                    drawValue(component, path, value[i], element, readOnly);
                    path.pop_back();
                }
            }
            else if (structIt != structFields.end())
            {
                for (const FieldType& f : structIt->second)
                {
                    path.push_back(Json(f.name));
                    drawValue(component, path, value[f.name], f.type, readOnly);
                    path.pop_back();
                }
            }
            else
                for (const auto& kv : value.object_items())
                {
                    path.push_back(Json(kv.first));
                    drawValue(component, path, kv.second, "", readOnly);
                    path.pop_back();
                }
            ImGui::TreePop();
        }
        ImGui::PopID();
        return;
    }
    ImGui::AlignTextToFramePadding();
    ImGui::TextUnformatted(label.c_str());
    if (ImGui::IsItemHovered() && !type.empty()) ImGui::SetTooltip("%s", type.c_str());
    ImGui::TableNextColumn();
    ImGui::SetNextItemWidth(-1);
    const std::string widgetName = "entities/field " + key;
    std::string error;
    auto send = [&](const Json& v)
    {
        if (!editLeaf(component, path, v, error))
        {
            lastErrorText = error;
            lastErrorOn   = component;
        }
    };
    // Read-only: the value without a widget, the reason in a tooltip
    const bool readOnlyType = type == "PersistentId";
    if (!readOnly.empty() || readOnlyType)
    {
        ImGui::TextDisabled("%s", shortValue(value).c_str());
        mark(widgetName);
        if (ImGui::IsItemHovered(ImGuiHoveredFlags_AllowWhenDisabled))
            ImGui::SetTooltip("%s", readOnlyType ? "read-only" : readOnly.c_str());
        ImGui::PopID();
        return;
    }
    int bits      = 0;
    bool isSigned = false;
    // The edit buffer of an active widget is kept (the refresh must not overwrite it)
    auto buffered = [&](const Json& current) -> Json
    {
        auto it = editBuffers.find(key);
        return it != editBuffers.end() ? it->second : current;
    };
    auto keep = [&](const Json& v)
    {
        if (ImGui::IsItemActive())
            editBuffers[key] = v;
        else
            editBuffers.erase(key);
    };
    if (type == "bool")
    {
        bool v = value.bool_value();
        if (ImGui::Checkbox("##v", &v)) send(Json(v));
        mark(widgetName);
    }
    else if (isIntegerType(type, bits, isSigned))
    {
        // Exact 64-bit values (the answer gives values beyond 2^53 as decimal strings)
        int64_t s  = 0;
        uint64_t u = 0;
        exactInteger(buffered(value), isSigned, 64, s, u);
        if (isSigned)
            ImGui::InputScalar("##v", ImGuiDataType_S64, &s);
        else
            ImGui::InputScalar("##v", ImGuiDataType_U64, &u);
        mark(widgetName);
        const Json v = integerJson(isSigned, s, u);
        keep(v);
        if (ImGui::IsItemDeactivatedAfterEdit())
        {
            editBuffers.erase(key);
            send(v);
        }
    }
    else if (type == "double" || type == "float" || (type.empty() && value.is_number()))
    {
        double v          = buffered(value).number_value();
        const float speed = float(std::max(std::abs(value.number_value()) * 0.01, 0.01));
        ImGui::DragScalar("##v", ImGuiDataType_Double, &v, speed, nullptr, nullptr, "%.4g");
        mark(widgetName);
        keep(Json(v));
        if (ImGui::IsItemDeactivatedAfterEdit())
        {
            editBuffers.erase(key);
            send(Json(v));
        }
    }
    else if (type == "quatd" || type == "quatf")
    {
        // Yaw, pitch and roll in degrees; the raw w x y z in the tooltip
        std::array<double, 4> q{value[0].number_value(), value[1].number_value(), value[2].number_value(),
                                value[3].number_value()};
        double angles[3];
        eulerFromQuat(q, angles[0], angles[1], angles[2]);
        const Json b = buffered(Json::array{angles[0], angles[1], angles[2]});
        for (int i = 0; i < 3; ++i) angles[i] = b[size_t(i)].number_value();
        ImGui::DragScalarN("##v", ImGuiDataType_Double, angles, 3, 0.5f, nullptr, nullptr, "%.1f");
        mark(widgetName);
        if (ImGui::IsItemHovered())
            ImGui::SetTooltip("yaw, pitch, roll (deg)\nw x y z: %.5f %.5f %.5f %.5f", q[0], q[1], q[2], q[3]);
        keep(Json::array{angles[0], angles[1], angles[2]});
        if (ImGui::IsItemDeactivatedAfterEdit())
        {
            editBuffers.erase(key);
            const std::array<double, 4> r = quatFromEuler(angles[0], angles[1], angles[2]);
            send(Json::array{r[0], r[1], r[2], r[3]});
        }
    }
    else if (const int n = vectorSize(type); n > 0)
    {
        // Transform.scale of a rendered entity: one uniform scalar (the API refuses a non-uniform scale there)
        const bool uniform = component == "Transform" && path.size() == 1 && last.string_value() == "scale" &&
                             !inspectAnswer["components"]["RenderInstance"].is_null();
        if (uniform)
        {
            double s = buffered(Json(value[0].number_value())).number_value();
            ImGui::DragScalar("##v", ImGuiDataType_Double, &s, float(std::max(std::abs(s) * 0.01, 0.001)), nullptr,
                              nullptr, "%.4g (uniform)");
            mark(widgetName);
            keep(Json(s));
            if (ImGui::IsItemDeactivatedAfterEdit())
            {
                editBuffers.erase(key);
                send(Json::array{s, s, s});
            }
        }
        else
        {
            double v[4]      = {0, 0, 0, 0};
            const Json b     = buffered(value);
            double magnitude = 0;
            for (int i = 0; i < n; ++i)
            {
                v[i]      = b[size_t(i)].number_value();
                magnitude = std::max(magnitude, std::abs(value[size_t(i)].number_value()));
            }
            ImGui::DragScalarN("##v", ImGuiDataType_Double, v, n, float(std::max(magnitude * 0.01, 0.01)), nullptr,
                               nullptr, "%.3f");
            mark(widgetName);
            // The value when the edit began: only the coordinates the user changed are sent (each as its own leaf,
            // so a coordinate a step moves meanwhile is not written back stale)
            // Tab from x to y can report y's activation and x's deactivation in one frame: the finished edit is sent
            // against its own start first, then the next edit starts from the values after it
            const bool activated   = ImGui::IsItemActivated();
            const bool deactivated = ImGui::IsItemDeactivatedAfterEdit();
            Json::array out;
            for (int i = 0; i < n; ++i) out.push_back(v[i]);
            if (deactivated)
            {
                editBuffers.erase(key);
                auto st          = editStarts.find(key);
                const Json start = st != editStarts.end() ? st->second : value;
                if (st != editStarts.end()) editStarts.erase(st);
                for (int i = 0; i < n; ++i)
                {
                    if (v[i] == start[size_t(i)].number_value()) continue;
                    path.push_back(Json(i));
                    send(Json(v[i]));
                    path.pop_back();
                }
            }
            if (activated) editStarts[key] = deactivated ? Json(out) : b;
            keep(out);
            if (!activated && !deactivated && !ImGui::IsItemActive()) editStarts.erase(key);
        }
    }
    else if (type == "enum")
    {
        const std::vector<std::string> values = leafEnumValues(component, path);
        if (ImGui::BeginCombo("##v", value.string_value().c_str()))
        {
            for (const std::string& v : values)
                if (ImGui::Selectable(v.c_str(), v == value.string_value())) send(Json(v));
            ImGui::EndCombo();
        }
        mark(widgetName);
    }
    else if (type == "Entity")
    {
        const Entity e = entityOf(value);
        if (e.valid())
        {
            if (ImGui::SmallButton((entityText(e) + "##link").c_str())) pendingSelect = e;
            if (ImGui::IsItemHovered()) ImGui::SetTooltip("Selects %s", entityText(e).c_str());
            ImGui::SameLine();
        }
        auto it         = textBuffers.find(key);
        std::string buf = it != textBuffers.end() ? it->second : (e.valid() ? entityText(e) : std::string("0:0"));
        ImGui::SetNextItemWidth(-1);
        const bool enter = ImGui::InputText("##v", &buf, ImGuiInputTextFlags_EnterReturnsTrue);
        mark(widgetName);
        if (ImGui::IsItemActive())
            textBuffers[key] = buf;
        else
            textBuffers.erase(key);
        if (enter || ImGui::IsItemDeactivatedAfterEdit())
        {
            textBuffers.erase(key);
            send(Json(buf));
        }
    }
    else if (type == "string" || value.is_string())
    {
        auto it          = textBuffers.find(key);
        std::string buf  = it != textBuffers.end() ? it->second : value.string_value();
        const bool enter = ImGui::InputText("##v", &buf, ImGuiInputTextFlags_EnterReturnsTrue);
        mark(widgetName);
        if (ImGui::IsItemActive())
            textBuffers[key] = buf;
        else
            textBuffers.erase(key);
        if (enter || ImGui::IsItemDeactivatedAfterEdit())
        {
            textBuffers.erase(key);
            send(Json(buf));
        }
    }
    else
    {
        ImGui::TextDisabled("%s", shortValue(value).c_str());
        mark(widgetName);
    }
    ImGui::PopID();
}

}  // namespace Engine
}  // namespace Saiga
