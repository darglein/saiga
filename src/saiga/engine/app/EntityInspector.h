/**
 * Copyright (c) 2021 Darius Rückert
 * Licensed under the MIT License.
 * See LICENSE file for more information.
 */

#pragma once

#include "saiga/core/math/math.h"
#include "saiga/core/util/json11.hpp"
#include "saiga/engine/ecs/Entity.h"
#include "saiga/export.h"

#include <chrono>
#include <deque>
#include <functional>
#include <map>
#include <memory>
#include <string>
#include <vector>

namespace Saiga
{
namespace Engine
{
class WorldApi;
class DebugUi;
struct ViewCamera;

/**
 * The entity inspector and editor of the debug UI's Entities tab (docs/engine_design.md §17.1; S19d). It reads and
 * writes the world only through its WorldApi (the tools' world; the client world with --coop): list_entities with
 * filters and paging, inspect of the selection, set_component for a leaf edit (whole top-level fields, read again
 * between steps and only the edited leaf replaced), destroy, changes_since for the end of a selection. Reads run where
 * they are called (the gui callback); edits, undo and destroy are queued between steps. The logic needs no ImGui (the
 * tests use a World and a WorldApi alone); draw() is the ImGui part. Main thread.
 */
class SAIGA_ENGINE_API EntityInspector
{
   public:
    // queue: runs a function between steps (EngineApp::queueBetweenSteps); edits, undo and destroy go through it
    EntityInspector(WorldApi& api, std::function<void(std::function<void()>)> queue);
    ~EntityInspector();
    EntityInspector(const EntityInspector&)            = delete;
    EntityInspector& operator=(const EntityInspector&) = delete;

    struct Filter
    {
        std::string className;                // "" = any
        std::vector<std::string> components;  // all of them
        int space       = -1;                 // -1 = any; ignored with near
        bool nearCamera = false;              // near: {space, position, radius} of the view camera
        double radius   = 50;
    };
    void setFilter(const Filter& f);  // back to page 1
    const Filter& filter() const { return currentFilter; }
    // The list_entities arguments of the current page (near: the camera of the last refresh)
    json11::Json listArguments() const;
    // Runs list_entities (and inspect for the selection); a load (world_generation changed) clears the selection and
    // the undo stack first
    void refresh(const ViewCamera& camera);
    void nextPage();
    void previousPage();
    struct Row
    {
        Entity entity;
        std::string className;
        // The shown name: the class, else the RenderInstance mesh, else the specific components
        std::string name;
        Vec3 position   = Vec3::Zero();
        double distance = -1;
        int components  = 0;
    };
    const std::vector<Row>& rows() const { return listRows; }
    bool hasNextPage() const { return hasNext; }
    int page() const { return int(afterStack.size()) + 1; }
    // The error of the last list_entities ("" if it succeeded)
    const std::string& listError() const { return listErrorText; }
    // The grid step of the last list with near (-1: none)
    double gridStep() const { return lastGridStep; }

    void select(Entity e);  // also from set_ui_tab(entity) and the console
    Entity selected() const { return selection; }
    // "i" (the live entity at slot i: list_entities {after: i-1, limit: 1}) or "i:g"; false and an error otherwise
    bool goTo(const std::string& text, std::string& error);
    // The selection's state: Live, Destroyed or Unloaded (the last values stay, greyed), None
    enum class Selection
    {
        None,
        Live,
        Destroyed,
        Unloaded
    };
    Selection selectionState() const { return state; }
    // "destroyed in step N", "unloaded in step N; it reloads with a new handle", "gone (destroyed or unloaded)"
    const std::string& selectionText() const { return goneText; }
    const json11::Json& inspected() const { return inspectAnswer; }
    // Runs inspect for the selection (marks it gone when it fails)
    void refreshSelection();

    // A leaf edit: path from the component's top-level field down (object keys and array indices), the new leaf value.
    // Queues a read-modify-write: between steps, inspect {entity, components: [component]}, replace the leaf in the
    // current top-level field, set_component {entity, component, values: {field: value}}. The field is never built
    // from the shown answer, so the other parts of a moving entity's field are not written back stale.
    // false: refused before queueing (read-only API or field, no selection, a type mismatch)
    bool editLeaf(const std::string& component, const std::vector<json11::Json>& path, const json11::Json& value,
                  std::string& error);
    // Undo of the newest applied edit: set_component with the edited top-level key of its previous values (queued);
    // entries whose entity is dead are dropped; false: nothing to undo
    bool undo();
    size_t undoDepth() const { return undoStack.size(); }
    struct UndoEntry
    {
        Entity entity;
        std::string component, field;
        json11::Json previous;    // the field's value before the edit
        uint64_t generation = 0;  // the world generation of the edit (a load drops the entry)
    };
    const std::deque<UndoEntry>& undoEntries() const { return undoStack; }
    static constexpr size_t kMaxUndo = 50;
    // The result of the last queued call ("" after a success; shown in red under the component)
    const std::string& lastError() const { return lastErrorText; }
    // The component of the last error
    const std::string& lastErrorComponent() const { return lastErrorOn; }
    void destroySelected();        // queued destroy (the UI asks first)
    void destroyEntity(Entity e);  // queued destroy of e (the confirmation's target)

    // Why a field cannot be edited ("" if it can): the API's reason (read-only API, Persistent, NetOwner, Behaviour
    // except its tick flags, a child's Transform, Transform.space)
    std::string readOnlyReason(const std::string& component, const std::string& field) const;
    // The field type (FieldList.h names) of a leaf, from describe_world (components and structs); "" if unknown
    std::string leafType(const std::string& component, const std::vector<json11::Json>& path) const;
    // The enum values of a leaf of type "enum"
    std::vector<std::string> leafEnumValues(const std::string& component, const std::vector<json11::Json>& path) const;
    // describe_world's names (the filter combos, the console's completion)
    const std::vector<std::string>& classNames() const { return classes; }
    const std::vector<std::string>& componentNames() const { return components; }
    int spaceCount() const { return int(spaces.size()); }
    const std::string& spaceName(int s) const { return spaces[size_t(s)]; }

    // ---- The ImGui part
    // A set_camera call (the toolbar's "look at" through McpServer::callLocal, so it is logged as a console call)
    void setToolCaller(std::function<void(const std::string& tool, const json11::Json& args)> f)
    {
        callTool = std::move(f);
    }
    // markItem for the tests' clicks (entities/row 0, entities/field <Component>.<field>, ...)
    void setDebugUi(DebugUi* ui) { debugUi = ui; }
    // The axis cross of the selection in the 3D view (the toolbar's "highlight")
    bool highlight = true;
    // look at / a row's double click take the camera hold (games that drive the camera; false: the free camera keeps
    // control after the jump)
    bool jumpHolds = false;
    // The tab: the filter row, the list (left) and the tree (right); refreshes as described in §17.1
    void draw(const ViewCamera& camera);

    static constexpr int kPageSize           = 50;
    static constexpr double kListRefresh     = 0.5;
    static constexpr double kInspectRefresh  = 0.1;
    static constexpr uint32_t kPeriodicLimit = 100000;  // no periodic list refresh above this many alive entities

   private:
    struct FieldType
    {
        std::string name, type;
        std::vector<std::string> values;
    };
    void describe();
    bool checkGeneration();
    void list();
    static std::string rowName(const json11::Json& listEntry);
    void markGone();
    // Queued between steps; dropped (with an error) when the world was loaded since generation `gen` or the inspector
    // is gone: a queued edit must not change a restored world whose handles may name other entities
    void queueCall(uint64_t gen, std::function<void()> fn);
    const std::vector<FieldType>* fieldsOf(const std::string& component) const;
    void drawFilterRow(const ViewCamera& camera);
    void drawList(const ViewCamera& camera);
    // set_camera {hold: false} 3 m behind and 2 m above the selection (the toolbar's look at, a row's double click)
    void lookAtSelection(const ViewCamera& camera);
    void drawTree(const ViewCamera& camera);
    void drawToolbar(const ViewCamera& camera);
    void drawValue(const std::string& component, std::vector<json11::Json>& path, const json11::Json& value,
                   const std::string& type, const std::string& readOnly);
    void mark(const std::string& name);

    WorldApi& api;
    std::function<void(std::function<void()>)> queue;
    std::function<void(const std::string&, const json11::Json&)> callTool;
    DebugUi* debugUi = nullptr;
    // describe_world
    bool described = false;
    std::vector<std::string> classes, components, spaces;
    std::map<std::string, std::vector<FieldType>> componentFields, structFields;
    int64_t generation     = -1;  // WorldApi::worldGeneration (world_status.world_generation)
    uint32_t aliveEntities = 0;
    // The list
    Filter currentFilter;
    std::vector<double> afterStack;  // the after values of the earlier pages
    double currentAfter = 0, nextAfter = 0;
    bool hasNext = false;
    std::vector<Row> listRows;
    std::string listErrorText;
    double lastGridStep = -1;
    bool haveCamera     = false;
    int cameraSpace     = 0;
    Vec3 cameraPosition = Vec3::Zero();
    // The selection
    Entity selection;
    uint64_t selectionGeneration = 0;  // the world generation the selection belongs to
    Selection state              = Selection::None;
    json11::Json inspectAnswer;
    std::string goneText;
    std::string journalCursor;  // changes_since cursor of the last good inspect
    // Edits
    std::deque<UndoEntry> undoStack;
    std::string lastErrorText, lastErrorOn;
    // The calls queued by this inspector check that it still exists
    std::shared_ptr<EntityInspector*> self;
    // draw() state
    std::chrono::steady_clock::time_point lastList, lastInspect, lastGeneration;
    bool listedOnce = false;
    std::string goToText, goToError;
    // The edit buffers of active widgets: kept while active (the refresh does not overwrite them)
    std::map<std::string, std::string> textBuffers;
    std::map<std::string, json11::Json> editBuffers;
    std::map<std::string, json11::Json> editStarts;  // a vector widget's value when it became active
    // Applied after the tree is drawn (select() clears the answer the tree iterates)
    Entity pendingSelect;
    // The entity the open destroy confirmation was opened for (a selection change cancels it)
    Entity destroyTarget;
    uint64_t destroyGeneration = 0;
};

}  // namespace Engine
}  // namespace Saiga
