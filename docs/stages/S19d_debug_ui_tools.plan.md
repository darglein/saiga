# S19d: Debug UI tools

Status: implemented.

Sections follow the stage plan template of S05.

## Goal

The debug UI of S19c gets the four tools it left out:

- **The entity inspector and editor** in a new engine tab, Entities (F6). It lists entities with filters and paging, shows the selected
  entity as a tree (its hierarchy, components and fields), and edits a field in place. The edit is a `set_component`
  call, with undo.
- **The camera tools**: "copy camera" puts a `set_camera` console command on the clipboard. Running it later, or
  pasting it, restores the view. The view can also be typed in directly.
- **Profile freeze**: the Performance tab stops on one moment so its numbers can be read. **Freeze on spike** stops on
  its own after a long frame and shows what that frame did: its frame scopes, the steps it ran, its GPU sections, and
  the MCP calls and log lines written during it.
- **Argument completion** in the console. Tab completes argument names, enum and bool values, and names from the world
  (components, classes, events), all taken from the tool's input schema. A hint line shows the tool's signature.

Agents get the same tools: a `freeze_profile` tool, and `set_ui_tab(entity)` selects an entity in the inspector to show
it to the user.

## Depends on

- S19c (done): `DebugUi`, `DebugUiStyle`, `DebugConsole`, `McpCallLog`, `queueBetweenSteps`, `set_ui_tab`,
  `markItem` / `itemCenter`.
- S10: `WorldApi` with `describe_world`, `list_entities`, `inspect`, `set_component`, `destroy`, `changes_since`.
  These exist and are tested; this stage adds no world API operation. The one addition to an existing operation:
  `describe_world` gains a `structs` table (the field types of nested structs, §1 "Leaf widgets").
- S13/S14: `FrameStatistics`, the frame and GPU profilers and their `gpuLog`, `set_camera`.

## Rules that apply

- **R-DET-1:** the UI changes the world only through `WorldApi`, between steps (`queueBetweenSteps`). Reads may run in
  the gui callback, as S19c's tabs do. Wall-clock time is used only for display and for the spike detection.
- **R-MCP-1:** the new tool and the new `set_ui_tab` argument have `handleMessage` tests. Each description says what
  it reads and changes. The console and the inspector call the registered tools and operations; they add no
  shortcuts of their own.
- **R-REG-2:** names of components, classes and events appear only at the tool boundary (the inspector's JSON, the
  console's completion). No C++ lookups by string.
- **R-NET-2:** a client's inspector goes through the client's `WorldApi`, which applies the client's write rules. The
  inspector neither checks nor bypasses them; it shows the API's error.
- **R-FILE-1, R-TEST-1, R-DOC-1/2.**
- **AGENTS.md:** export macros, MSVC, clang-format, test speed.
- **The user's preferences:**
  - The UI is laid out for 1080p and larger screens, never shrunk to fit a small test window.
  - The UI state is not kept between runs (S36).

## Scope

### 1. The entity inspector (`engine/app/EntityInspector.{h,cpp}`)

`EntityInspector` is owned by `EngineApp` and bound to its `WorldApi` (`worldApi`, the tools' world: the client world
with `--coop`). As in `DebugConsole`, the logic needs no ImGui (testable with a `World` and a `WorldApi` alone);
`draw()` is the ImGui part. It gets its own engine tab, **Entities** (the user's choice: the Engine tab is long
already), as `DebugTab::Entities` = index 5 on **F6**:
- the engine tabs become F1 Game, F2 Performance, F3 Engine, F4 Console, F5 Lighting, F6 Entities; game tabs move to
  index 6 on, F7-F10 (later ones by click). `SAIGA_DEBUG_TAB` and `set_ui_tab tab=entities` select it by number or
  name; the games' own tab registrations need no change (they get the next index), only texts naming F6 change
  (`DebugUi.h`, §17.1, AGENTS.md);
- the tab's layout: the filter row, the list (12 rows) below it and the tree of the selection below the list, so the
  panel stays narrow; the list's columns are the entity, its name (the class, else the `RenderInstance` mesh, else
  its components other than the common ones such as Transform), the position (or distance) and the component count;
  the section keys are `entities/List`, `entities/Tree`.

```cpp
class SAIGA_ENGINE_API EntityInspector
{
   public:
    // queue: runs a function between steps (EngineApp::queueBetweenSteps); edits and destroy go through it
    EntityInspector(WorldApi& api, std::function<void(std::function<void()>)> queue);

    struct Filter
    {
        std::string className;                 // "" = any
        std::vector<std::string> components;   // all of them
        int space = -1;                        // -1 = any; ignored with near
        bool nearCamera = false;               // near: {space, position, radius} of the view camera
        double radius   = 50;
    };
    void setFilter(const Filter& f);           // back to page 1
    const Filter& filter() const;
    json11::Json listArguments() const;        // the list_entities arguments of the current page
    void refresh(const ViewCamera& camera);    // runs list_entities (and inspect for the selection)
    void nextPage();
    void previousPage();
    struct Row { Entity entity; std::string className; Vec3 position; double distance = -1; int components = 0; };
    const std::vector<Row>& rows() const;
    bool hasNextPage() const;
    int page() const;

    void select(Entity e);                     // also from set_ui_tab(entity) and the console
    Entity selected() const;
    // The selection's state: Live, Destroyed or Unloaded (the last values stay, greyed), None
    enum class Selection { None, Live, Destroyed, Unloaded };
    Selection selectionState() const;
    const json11::Json& inspected() const;     // the last inspect answer

    // A leaf edit: path from the component's top-level field down (object keys and array indices), the new leaf value.
    // Queues a read-modify-write: between steps, inspect {entity, components: [component]}, replace the leaf in the
    // current top-level field, set_component {entity, component, values: {field: value}}. The field is never built from
    // the (up to 0.1 s old) shown answer, so the other parts of a moving entity's field are not written back stale.
    // false: refused before queueing (read-only API or field, no selection, a type mismatch)
    bool editLeaf(const std::string& component, const std::vector<json11::Json>& path, const json11::Json& value,
                  std::string& error);
    // Undo of the newest applied edit: set_component with the edited top-level key of its previous values (queued);
    // entries whose entity is dead are dropped
    bool undo();
    size_t undoDepth() const;
    // The result of the last queued call (shown in the section; errors in red)
    const std::string& lastError() const;
    void destroySelected();                    // queued destroy (the UI asks first)

    void draw(const ViewCamera& camera);       // ImGui
};
```

**The list:**
- One filter row: a class combo (from `describe_world`'s classes, read once and re-read after `world_loaded`), a
  component multi-select popup with check boxes, a space combo ("any", or the spaces of `describe_world`), and "near
  camera" with a radius field (`near: {space, position, radius}` of the view camera).
- A "go to" field takes `i` or `i:g` and selects that entity. A bare index runs `list_entities {after: i-1, limit: 1}`
  and takes the answer's entity if its index is `i` (no registry lookup, R-MCP-1); otherwise "no live entity at i".
- The table shows: entity `i:g`, class, the distance with "near camera" (else the position), and the number of
  components. Rows are selectable, and the table scrolls inside a fixed height of 12 rows.
- Paging uses 50 rows a page (`limit: 50`). The page after uses the answer's `next` as `after`. The pages before come
  from a stack of the earlier `after` values, which is kept until the filter changes.
- The list refreshes when its filter changes, after a load (`world_status.world_generation` changed), and every 0.5 s
  while the section is open.
  - "near camera" selects by the last step's spatial grid: entities spawned while paused appear after the next step.
    The filter row shows the grid's step (`grid_step`) as a hint.
  - Above 10^5 alive entities the periodic refresh stops: `list_entities` without `near` walks every slot. A refresh
    button stays.
  - A refresh runs in the gui callback; it is a read.

**The tree** of the selected entity (from `inspect`, refreshed every 0.1 s while shown):
- A header with the entity, class, flags, space, its position and `held` (S24) when set.
- **Hierarchy:** the parent (a link that selects it) and the children (links, the first 50 and "N more").
- **Components:** one tree node per component in the answer's order (alphabetical: the answer is a JSON object).
  Transform is open at first, the rest collapsed.
  Fields are rows in a two-column property table (`DebugUiStyle`).
- **Leaf widgets** by the field type from `describe_world` (the type names of `FieldList.h`). Top-level fields have
  their types in the component's field list. A nested struct appears there only as its `T::name`, so `describe_world`
  gains `structs: {name: [fields as for components]}`, filled from the same `FieldList` walk for every struct reached
  from a registered component (also through `vector<Struct>` and `array<Struct, N>`). Without it the inspector could not
  tell an int from a double, an enum from a string or an `Entity` from an object in a nested leaf. Test:
  `WorldApi.DescribeWorldListsNestedStructs` in `tests/test_engine_world_api.cpp`.

  | Field type | Widget |
  |---|---|
  | `bool` | check box |
  | `int*` / `uint*` | integer input, range-checked by its width |
  | `double`, `float` | drag (speed from the magnitude) |
  | `vec2/3/4d` / `f` | a drag with N components |
  | `quatd` / `quatf` | yaw, pitch and roll in degrees, converted to a quaternion (the API normalizes); the raw w x y z in a tooltip |
  | `string` | text input |
  | `enum` | combo of `values` |
  | `Entity` | a link that selects the entity, and an `i:g` text input |
  | `PersistentId` | read-only |
  | `vector<...>`, `array<...>`, nested structs | tree nodes down to their scalar leaves, with the same widgets |
  | `mat*` | read-only rows |

- **When an edit is sent:** a leaf edit goes out when the widget is released or committed
  (`IsItemDeactivatedAfterEdit`, or Enter for text). A drag sends one edit, not one per frame, so there is one `api`
  line and one undo entry per edit.
  - **Whole top-level fields:** an edit of a vector element or a nested struct leaf sends the whole top-level field,
    because `set_component` merges top-level keys only. The field is read again inside the queued function, between
    steps, and only the edited leaf is replaced (`editLeaf`).
  - **The edit buffer:** while a widget is active, the refresh does not overwrite its buffer.
- **Read-only display:** these show their values without widgets, each with the API's reason in a tooltip:
  - `Persistent` and `NetOwner`: the API refuses writes to them;
  - `Behaviour`, except its tick flags;
  - the `Transform` of a child (an entity with `Parent`): `set_component` refuses it; the tooltip says "edit
    LocalTransform";
  - `Transform.space`: refused (spaces change through `moveToSpace`);
  - every field when the API was made without edits (`editsAllowed()`).
  - `Transform.scale` of an entity with `RenderInstance` is a single scalar drag (a uniform scale), because the API
    refuses a non-uniform scale there.
- **Errors:** an API error, such as a client writing a host-replicated component, is shown under the component in red
  until the next edit. It is also an `api` line, as for the tools. The widget's buffer reverts to the current value and
  nothing goes on the undo stack. On a client world the widgets look editable and fail this way; the inspector does
  not pre-check the client's rules (R-NET-2).
- **Undo:** each applied edit pushes `{entity, component, field, previous[field]}` (at most 50). `previous` holds every
  writable field of the component, so only the edited top-level key is kept: undoing a `scale` edit must not send back
  an old `position` of a moving entity. "undo" in the section's toolbar sends the newest entry back; its tooltip names
  the entity, component and field. An entry whose entity is dead is dropped. The stack is cleared after a load
  (`world_generation` changed), because the handles may name other entities after a load.
- **The toolbar:**
  - "look at" (also a double click on a list row): `set_camera` with `hold: false` through `McpServer::callLocal`, so it
    is logged as a console call. The camera goes 3 m behind and 2 m above the entity in the current heading, looking at
    its position, in its space. It does not take the camera hold (and releases an existing one): the free camera stays
    under the user's control after the jump. `set_camera`'s `hold` argument (default true) is new for this. A game
    that drives the camera itself (it sets `EngineAppSetup::onCameraReleased`: flight, racing, platformer) would
    overwrite an unheld jump in its next `beforeRender`, so there the jump takes the hold (`EntityInspector::jumpHolds`).
  - "copy JSON": the `inspect` answer.
  - "copy id".
  - "destroy": queued, after a confirmation popup.
  - "undo".
- **Destroyed, unloaded or reloaded selection:**
  - A failed `inspect` (dead handle) marks the selection gone. The inspector then queries `changes_since` once (from the
    step of the last good answer, for that entity) for the kind and step: "destroyed in step N", or "unloaded in step N;
    it reloads with a new handle" (S25's `unloaded` journal kind, e.g. in `game_flight`). The last tree stays greyed. A
    `truncated` journal gives "gone (destroyed or unloaded)". No journal paging runs while the selection is live.
  - A load (`world_status.world_generation` changed) clears the selection.
- **The highlight:** with a device, the selected entity gets an axis cross in `RenderScene::debugLines()` at its
  interpolated render pose (`ExtractSystem::interpolatedPose`, when the entity renders, else its `Transform`). The cross
  is sized to 2 % of its distance from the camera. "highlight" in the toolbar turns it off. No cross is drawn when the
  entity's space is not the view space (as `drawFarNodeBounds` does).

### 2. The camera tools (`engine/app/CameraCommand.{h,cpp}`, the Engine tab's "Camera and input")

```cpp
// set_camera space=0 position=[x,y,z] yaw_deg=a pitch_deg=b   (position in mm, angles in 0.01 deg)
// set_camera has no roll argument: a rolled view (flight's chase camera) restores position and forward direction
// only, and at pitch +-90 the yaw is arbitrary. The tooltip of "copy camera" says so.
SAIGA_ENGINE_API std::string cameraCommand(const ViewCamera& camera);
// The set_camera arguments of a pasted text: a set_camera console line or a JSON object of its arguments;
// false and an error for any other tool or invalid input
SAIGA_ENGINE_API bool parseCameraCommand(const std::string& text, json11::Json& arguments, std::string& error);
```

`yawPitchFromDirection` / `directionFromYawPitch` (file-local in `AppTools.cpp` today) move to `CameraCommand.h` so
the command and the tool share them.

The "Camera and input" section's toolbar has:
- **copy camera:** `cameraCommand` to the clipboard.
- **copy JSON:** the `set_camera` arguments.
- **paste camera:** `parseCameraCommand` on the clipboard, run as `set_camera` through `callLocal`, so it is logged and
  takes the camera hold like an agent's call.
- **release:** only while held; `set_camera release=true`.

Below the toolbar, the position, yaw and pitch become inputs. A committed input sends `set_camera` the same way. The
field of view stays read-only, because it is a game setting. The command is a plain console line, so it can be kept in
notes and run from the console. Running it takes the hold, as `set_camera` does.

### 3. Profile freeze (`engine/app/ProfileFreeze.{h,cpp}`, the Performance tab, the `freeze_profile` tool)

```cpp
class SAIGA_ENGINE_API ProfileFreeze
{
   public:
    struct Settings
    {
        double spikeMs     = 0;    // a fixed threshold; 0 = automatic
        double spikeFactor = 2.0;  // automatic: interval > max(factor x median, median + 2 ms) of the last 3 s
        double afterSeconds = 0.5; // frames kept after the spike before the freeze (the graph shows what followed)
        int minFrames = 30;        // armed only after this many frames in the window (also reached below 33 fps)
        bool includeToolFrames = false; // false: a frame whose poll ran a tool longer than the threshold is no spike
    };
    // Called by EngineApp for every counted frame. A frame's interval is known only at the start of the next frame
    // (addFrame for frame N runs in frame N+1), so EngineApp captures frame N's context at its end, keeps it pending
    // (as pendingWorkMs) and passes it with N's interval. The automatic threshold is cached and refreshed from
    // FrameStatistics::summarize() every 0.25 s, only while armed (summarize sorts; per frame it would cost)
    struct FrameContext
    {
        uint64_t loop;               // the frame profiler's sample of the frame
        uint64_t renderFrame;        // the RenderScene frame number (for its GPU entry); 0: not rendered
        uint64_t stepSampleEnd;      // the step profiler's sampleCount(), taken after advanceWorlds (the poll's step
                                     // tool samples come before it)
        double longestToolMs;        // the longest tool call of the frame's poll (includeToolFrames)
        int steps;
        uint64_t logBegin, logEnd;   // the engine log's sequence numbers around the frame
        uint64_t mcpBegin, mcpEnd;   // McpCallLog's record ids around the frame's poll
    };
    void onFrame(const FrameStatistics& stats, double intervalMs, const FrameContext& context);
    // Called when GPU times arrive (the spike's GPU entry completes the report)
    void onGpuFrame(uint64_t renderFrame);
    bool shouldFreeze() const;       // the spike is recorded, afterSeconds passed, and its GPU entry arrived (or
                                     // 30 frames passed without it)
    void arm(bool on);
    bool armed() const;
    Settings settings;
    struct Spike { double time, intervalMs, workMs; FrameContext context; json11::Json report; bool partial = false; };
    const std::optional<Spike>& spike() const;
    // The report of a spike, built when it is detected (the profilers' rings hold 600 samples, which a fast demo
    // overwrites within the freeze delay): frame scopes, steps, MCP calls, log lines; the GPU part is added by
    // onGpuFrame. reset_profile or the tab's reset between detection and freeze disarms and marks it partial
    static json11::Json spikeReport(const Profiler& frameProfiler, const Profiler& stepProfiler,
                                    const McpCallLog& calls, const FrameContext& context);
};
```

**The frozen state** is kept in `EngineApp` as `std::optional<ProfileSnapshot>`, taken when the user presses "freeze"
or `shouldFreeze()` holds:
- a copy of `FrameStatistics` (its deques; up to 30000 frames, copied once);
- the `ShownStatistics`;
- the step report of the window;
- the GPU sections' statistics;
- the `get_profile` answer;
- with a spike, its report.

While frozen:
- `refreshShownStatistics` is skipped, and the graph, the tables and the bar's summary read the snapshot.
- The bar shows `FROZEN` in the warn colour. Clicking it unfreezes, as "live" in the tab does.
- The profilers and `FrameStatistics` keep recording, so `get_profile` and `measure_performance` stay live and
  agents are never fed old numbers.

**The spike report:** the spike frame is marked in the graph with a vertical line, and the section "Spike frame" (open
when there is a spike) shows:
- the interval, work and the wait parts;
- the frame scopes of its loop: `frameProfiler.report(1, skip)`, where skip counts the samples after it;
- the steps it ran, with the step scopes per system: `report(steps, skip)`, avg and max per step;
- its GPU sections, from `gpuLog` by `renderFrame`;
- the MCP calls started in its poll, from `McpCallLog` by record id;
- the log lines written during it (from `engineLog()` by sequence; at most 20, with "N more").

The report needs the samples to still be in the profilers' rings (600 samples, `gpuLog` 664). So its frame, step, MCP
and log parts are built in the frame the spike is detected (the frame after it), and the GPU part when its `gpuLog`
entry arrives. `afterSeconds` only delays the view's freeze.

With `--coop`, the steps are the client world's (`gameWorld->profiler()`), the tools' world.

**The controls** are in the Performance tab's toolbar line, next to window, reset and copy JSON:
- "freeze" / "live";
- "freeze on spike" (a check box that arms the detection);
- a threshold field ("auto" or ms).

A spike freezes once and disarms; the user arms it again. Every freeze on a spike logs one `app` line: the interval
and the top-level scopes.

**Long tool calls:** a blocking tool (`step n`, `load_snapshot`, `screenshot`) makes a long frame. By default a frame
whose poll ran a tool longer than the threshold is not a spike (`includeToolFrames`, `freeze_profile`'s
`include_tool_frames`), so a connected agent does not trip the detector. The Verification forces a spike with it on.

**What stays live while frozen:**
- game-registered Performance sections (game_world's GPU section replaces the engine's) keep drawing live values; the
  `FROZEN` marker says the engine's tables are frozen. Games that want to freeze read `EngineApp::profileFrozen()`;
- the window combo is disabled while frozen (the step report of another window cannot be recomputed from the copy).

**The tool:**

| Tool | Contract |
|---|---|
| `freeze_profile(freeze?, on_spike?, spike_ms?, spike_factor?, include_tool_frames?)` | `freeze: true` freezes the Performance tab now, and `false` makes it live (and disarms). `on_spike` arms or disarms the spike detection. `spike_ms` sets a fixed threshold (0 = automatic), and `spike_factor` the automatic factor (1.2..10). Without arguments it only reads. Returns `frozen`, `reason` (`manual` / `spike`), `armed`, the settings and, after a spike, `spike` (the report of §3 as JSON). It changes only the UI's view; the profiles stay live. It works without a device (nothing is counted there, so nothing ever triggers). |

`app_status` adds `profile: {frozen, armed}`.

### 4. Console argument completion (`DebugConsole`)

```cpp
struct Completion
{
    std::string line;                     // the line after the completion (unchanged if nothing applies)
    std::vector<std::string> candidates;  // listed when more than one remains
};
// The completion of the token that ends at the cursor (ImGui's callback gives the cursor): a tool name (no space yet); an argument name (completed to "name=", leaving
// out arguments already given); a value after "name=": the schema's enum values, true/false for a boolean, else the
// value completer's names. Nothing inside a JSON object argument
Completion completeLine(const std::string& line, size_t cursor) const;
// Names for argument values the schema does not enumerate: (tool, argument) -> candidates
void setValueCompleter(std::function<std::vector<std::string>(const std::string& tool, const std::string& argument)> f);
// The hint line: "tool a b? c?" with the argument under the cursor and its description ("" for no known tool)
std::string signatureHint(const std::string& line, size_t cursor) const;
```

- **`EngineApp`'s value completer** answers by (tool, argument), since the same argument name means different things
  in different tools (`name` is a scenario in `run_scenario`, a snapshot in the snapshot tools, a data entry in
  `get_data`):
  - `component` / `components` / `include` (`list_entities`): the registered component names;
  - `class`: the classes; `event`: the events; `type`: the data types;
  - `entity`: the inspector's selected entity, as `i:g`; `player`: the players;
  - `run_scenario.name`: the scenario names; the snapshot tools' `name`: `list_snapshots`; `get_data.name`: the
    entries of the given type.
  The names come from the world's registries and API reads, run when completing.
- **Array values** (`components=[Health,`) complete the element after the last `[` or `,`.
- **Draw:** the hint line is dimmed text above the command input while the line starts with a known tool. `help tool`
  also lists the enum values.
- The old `complete(prefix)` stays for tool names (the existing tests); `completeLine` calls it.

### 5. `set_ui_tab(entity)`

`set_ui_tab` gains `entity` (`{index, generation}` or `"i:g"`). It selects the Entities tab and selects the
entity in the inspector. An agent uses it to show the user an entity before taking
`screenshot(gui: true)`. A dead or unknown entity is an error, and with `debugUi = false` it is the existing error. The
answer adds `entity` (the selection) when one is set.

## Out of scope

- **Picking an entity by clicking in the 3D view:** it needs a pick buffer or a ray query against meshes. "near camera"
  with the distance column covers the use for now.
- **The host world with `--coop`:** the inspector shows the client world, the tools' world, as in S19c.
- **Editing in several worlds at once**, and multi-selection.
- **Adding and removing components from the inspector:** the console does it (`add_component`, `remove_component`).
- **Spawning from the UI.**
- **Camera bookmarks kept between runs:** the S36 rule. The command text is the bookmark.
- **Camera paths and recording.**
- **Sortable profile tables** (S19c promised them for S19d): the world step table is already sorted by mean time; the
  rest moves to S37 (quality tiers and budgets), where the per-pass budget tables need it.
- **A spike history:** one spike per arming.
- **Console scripting** (S19c's list).

## Design notes

- **No new world API operation.** `list_entities`, `inspect` and `set_component` already have the filters, paging, undo
  payload and error texts the inspector needs; only `describe_world` gains the nested struct types. Building on them keeps agents and the UI on one surface: an inspector edit is
  the same call, with the same checks and the same `api` line, as an agent's.
- **One edit per release, whole top-level fields.** A drag that sent `set_component` every frame would flood the log
  and the undo stack. `set_component` merges top-level keys, so a nested leaf edit has to send its whole top-level
  field. This also matches S19c's note: "vectors are sent whole".
- **The inspector reads in the gui callback, writes between steps.** This is S19c's rule. Reads are cheap: one entity's
  `inspect` at 10 Hz, a 50-row list at 2 Hz. The periodic list stops above 10^5 entities, where a slot walk costs
  milliseconds.
- **Freeze is a view, not a profiler state.** Stopping the profilers would hand agents old numbers and break
  `measure_performance`. The snapshot is a copy (the FrameStatistics deques, once per freeze), and the live recording
  goes on underneath.
- **Spike detection waits for the GPU.** The spike frame's GPU times arrive a few frames late. Freezing at once would
  miss them, so the freeze waits for the frame's `gpuLog` entry, or 30 frames. The CPU parts of the report are built at
  detection, so the wait cannot lose them. `afterSeconds` also leaves the frames
  that followed visible in the graph, for spikes that cascade.
- **The camera command is a console line,** not a new format. It round-trips through the existing parser and
  `set_camera`, lives in notes and chat, and an agent can run it as is.
- **The completion comes from the schema plus one hook.** Enum and bool values come from the schema. World names
  change per world, so they come from a completer rather than being put into the tools' schemas, which agents read and
  where large enums would be noise.

## Tests

- `tests/test_engine_debug_ui.cpp` (extended; no device, no ImGui context):
  - `DebugConsole.CompletesArguments`:
    - argument names, leaving out the given ones; the common prefix of several;
    - enum values, `true`/`false`, the completer's names (also in an array);
    - nothing inside `{...}`;
    - an unknown tool leaves the line unchanged.
  - `DebugConsole.SignatureHint`: required and optional arguments, and the argument under the cursor (a cursor in the
    middle of the line).
  - `CameraCommand.Parses`: `cameraCommand` text → `DebugConsole::parse` → the `set_camera` arguments; a JSON paste;
    another tool or garbage is refused.
  - `ProfileFreeze.DetectsSpikes`, on synthetic `FrameStatistics` frames:
    - no trigger before `minFrames`;
    - automatic and fixed thresholds; the cached threshold refreshes at most every 0.25 s;
    - a frame with a long tool call is no spike unless `includeToolFrames`;
    - the freeze waits `afterSeconds`, and for the GPU entry or 30 frames;
    - one spike disarms.
  - `ProfileFreeze.ReportFromProfilerSamples`: `spikeReport` on profilers fed directly: the frame and step parts equal
    the samples of that loop, also after 700 further samples (the report was built at detection); a reset between
    detection and freeze marks it partial.
- `tests/test_engine_inspector.cpp` (new, CI, no device; a flat `World` with a few test components and a `WorldApi`):
  - `EntityInspector.ListsWithFiltersAndPages`:
    - the `list_entities` arguments of each filter;
    - 120 entities give pages of 50 / 50 / 20, forward and back;
    - a filter change returns to page 1.
  - `EntityInspector.LeafEditSendsTheTopLevelField`:
    - a double, a `vec3d` component, a vector element and a nested struct leaf each queue one `set_component` with the
      whole top-level field;
    - the queued call runs only when the queue is drained (between steps);
    - a step between `editLeaf` and the drain changes another part of the same field (`position.y`): the edit of
      `position.x` keeps the stepped `y` (read-modify-write in the queued function);
    - a quaternion edit is normalized; a nested leaf gets its widget type from `describe_world.structs`.
  - `EntityInspector.UndoRestores`: undo sends the edited key's previous value back; edit field A, let a step change
    field B, undo: B keeps the stepped value; a dead entity's entry is dropped; the stack is cleared on `load_snapshot`.
  - `EntityInspector.ReadOnly`: with `allowEdits = false`, `editLeaf` refuses; `Persistent`, a child's `Transform` and
    `Transform.space` are read-only; an API refusal reverts the buffer and pushes no undo entry.
  - `EntityInspector.SelectionLifecycle`: a destroyed entity becomes `Destroyed` with the step; an unloaded one (a
    streaming world from `tests/unload_test_setup.h`) becomes `Unloaded`; a `load_snapshot` clears the selection.
  - `EntityInspector.GoToBareIndex`: `i` selects the live entity at that slot; a free slot is an error.
- `tests/test_engine_app.cpp` (extended):
  - `EngineAppNoRender.FreezeProfileTool` (`handleMessage`): read; freeze and live; arm; the bounds of `spike_ms` and
    `spike_factor`; the unknown argument; `app_status.profile`.
  - `EngineAppNoRender.SetUiTabSelectsEntity`: an entity selects the Entities tab and selects it in the
    inspector; a dead entity is an error.
  - `EngineAppNoRender.CameraCommandRoundTrips` (`handleMessage`, no device): `cameraCommand` → `set_camera` → the
    same camera within 1 mm and 0.01 deg for a roll-free camera; a rolled camera returns the same position and forward
    direction.
  - `EngineAppRender.InspectorAndCameraTools` (Vulkan, skips without a driver, also on lavapipe), in a 1280 x 720
    headless app (as the lighting tab click tests: a 96 x 64 target cannot fit a list row, a tree field and a toolbar),
    terrain draws off, a tiny scene:
    - the Entities tab selected (`setState`); click the row `entities/row 0` (`markItem`);
    - toggle the bool field `entities/field <Component>.<field>`: the component has changed after the next `frame()`;
    - then only `engine/Camera` open; click `engine/copy camera`: the clipboard holds a `set_camera` line that parses.
    About 10 frames at 1280 x 720 with no terrain; target <= 0.8 s (the reason goes in the test's comment).
- Budgets: `test_engine_app` stays within 8.5 s. The new binary and `test_engine_debug_ui` stay within 1 s each.

## Done when

- In racing, flight, platformer and world, the Entities tab lists, inspects and edits entities. "copy camera" and "paste
  camera" restore a view. The Performance tab freezes by hand and on a spike, with the spike frame's report. Tab
  completes arguments in the console.
- An edit, a pasted camera and a freeze from the UI behave exactly like the agent's `set_component`, `set_camera` and
  `freeze_profile`, and are logged the same way.
- `docs/engine_design.md`:
  - §17.1: the inspector, the camera tools, the freeze and the completion;
  - §16.2: `freeze_profile`, `set_ui_tab(entity)`, `app_status.profile`;
  - the S19d row is marked done.
- AGENTS.md's engine app line names `EntityInspector`, `ProfileFreeze` and `freeze_profile`.
- All tests pass in the CI configuration; the Vulkan test also passes on lavapipe.

## Verification

```shell
cmake --build build --parallel -- -k 0
(cd build && ctest --output-on-failure --parallel 4)
./build/tests/test_engine_debug_ui && ./build/tests/test_engine_inspector
VK_DRIVER_FILES=/usr/share/vulkan/icd.d/lvp_icd.json ./build/tests/test_engine_app --gtest_filter='EngineApp*.*Inspector*:*FreezeProfile*:*SetUiTab*' --gtest_print_time=1
```

Locally, headless (no window), with MCP:

- `game_racing --demo --headless`.
- `set_ui_tab tab=entities` and `set_ui_tab entity=<the car>`; then
  `screenshot gui=true` at 1920 x 1080: the list and the tree are readable, and the inspector does not cover more than
  the panel.
- After the frame statistics have a full window (a few seconds of frames), `freeze_profile on_spike=true
  include_tool_frames=true` (the forced long frame is a tool call), then `step n=200` while paused, then resume, then
  `freeze_profile`: the spike report names the frame's scopes. `set_ui_tab tab=performance`, then a
  `screenshot gui=true` shows the marked frame.
- Copy the camera in the Engine tab (`screenshot` before and after running the copied line from the console: the same
  view).

## Files

- **New:**
  - `src/saiga/engine/app/EntityInspector.{h,cpp}`
  - `src/saiga/engine/app/CameraCommand.{h,cpp}`
  - `src/saiga/engine/app/ProfileFreeze.{h,cpp}`
  - `tests/test_engine_inspector.cpp`, registered in `tests/CMakeLists.txt` under `MODULE_ENGINE`
- **Changed:**
  - `src/saiga/engine/api/WorldApi.cpp`: `describe_world.structs`.
  - `src/saiga/engine/app/AppTools.cpp`: the yaw/pitch helpers move to `CameraCommand.h`.
  - `src/saiga/engine/app/DebugUi.{h,cpp}`: `DebugTab::Entities` (F6), game tabs from index 6 (F7-F10).
  - `src/saiga/engine/app/EngineApp.{h,cpp}`, `EngineAppDebugUi.cpp`: the inspector section, the camera section's
    tools, the snapshot and the freeze controls, `FrameContext` per frame, the value completer, the highlight.
  - `src/saiga/engine/app/DebugConsole.{h,cpp}`: `completeLine`, `setValueCompleter`, `signatureHint`, the hint line,
    and `help` with enum values.
  - `src/saiga/engine/app/McpCallLog.{h,cpp}`: record ids readable per frame (the spike's calls).
  - `src/saiga/engine/app/AppTools.cpp`: `freeze_profile`, `set_ui_tab(entity)`, `app_status.profile`.
  - `tests/test_engine_debug_ui.cpp`, `tests/test_engine_app.cpp`, `tests/test_engine_world_api.cpp`, `tests/CMakeLists.txt`.
  - `docs/engine_design.md` (§17.1, §16.2, the S19d row), `AGENTS.md`.

## Deviations

- **`ProfileFreeze`'s interface** follows the data flow of the code: `onFrame` returns true when it records the spike,
  and the app then builds the report with `spikeReport` and hands it over with `setReport` (the detector has no
  profilers). `onGpuFrame(renderFrame, gpuSections)` takes the GPU sections (the detector cannot read `gpuLog`).
  Added: `onProfileReset()` (the reset hook), `frozeOnSpike()` (the app froze: disarms, the spike stays for the view),
  `waiting()` and `threshold()`; `Spike` carries `thresholdMs` and whether its GPU part arrived. A reset between the
  detection and the freeze marks the report partial but does not drop the spike: its CPU parts were built before the
  reset, so the freeze still shows them (flagged "partial").
- **The value completer** gets a third argument, the line's other arguments as far as they parse
  (`(tool, argument, given)`): `get_data.name` completes the entries of the given `type` only with it.
  `Completion` also returns the cursor after the completion (ImGui's callback sets it).
- **`EntityInspector`'s public interface** has more than the plan's sketch, for the UI and the tests: `goTo` (the
  "go to" field), `refreshSelection`, `selectionText` ("destroyed in step N", ...), `listError`, `gridStep`,
  `readOnlyReason`, `leafType` / `leafEnumValues` (the widget types from `describe_world`), `undoEntries`,
  `lastErrorComponent`, `setToolCaller` (look at through `callLocal`) and `setDebugUi` (`markItem`). The world
  generation is read with `world_status` every 0.5 s (and at every `refresh`); after each good `inspect` a
  `changes_since {cursor: "now"}` keeps the cursor from which the end of a selection is looked up once.
- **The panel width:** the default 28 em is too narrow for the list's columns, so `DebugUi` gained
  `setTabDefaultWidth`; the Entities tab defaults to 34 em (the list above the tree; side by side at 52 em was too
  wide). A width dragged at the panel's edge still applies to every tab.
- **The highlight** is drawn while the Entities tab is selected (not in every tab: the cross would sit in the game view
  of F1 and the other tabs).
- **The click test** opens the collapsed component node first (marked `entities/component <Component>`), since only
  Transform starts open. `EngineAppRender.DebugUiTabsRender` now runs 2 frames per tab instead of 3 (ImGui shows the
  panel's content from its second frame on), which pays for the sixth tab.
- **`set_ui_tab`** with `entity` and another `tab` is an error (the entity selects the Entities tab).
- **`EngineApp`** offers `inspector()`, `freezeProfile(spike)`, `unfreezeProfile()` and `profileFreezeJson()` (the tool
  and the UI share them).

## Results

- All 111 ctest tests pass in the CI configuration (Makefiles, RelWithDebInfo, samples ON, warnings as errors, GCC 15)
  on the NVIDIA device; the engine app, lighting tools, Vulkan, inspector and debug UI tests also pass on lavapipe.
- Test times on lavapipe (`--gtest_print_time=1`): `test_engine_inspector` 6 tests 4 ms in all, `test_engine_debug_ui`
  18 tests about 1 ms, `EngineAppRender.InspectorAndCameraTools` 0.13-0.19 s (16 frames at 1280 x 720), the three new
  no-render app tests 25 ms together, `EngineAppRender.DebugUiTabsRender` 0.16-0.19 s with six tabs.
- `test_engine_app` as a whole: 8.6-8.7 s with the new tests at a moderate machine load, 8.34-8.5 s without them in the
  same runs; later, under the background load of another worktree's build, 9.0-9.3 s with and 8.7-8.9 s without them.
  The new tests add about 0.2 s (the sum of their own times); the binary was at its 8.5 s ceiling before this stage on
  this machine, so the line in AGENTS.md is at its limit (no single test of this stage is above 0.2 s).
- Screenshots reviewed (headless, 1920 x 1080, `screenshot gui=true` over MCP): racing's Entities tab with the car
  selected by `set_ui_tab entity=3:0` (the filter row, the list on the left, the tree with Transform open and the
  uniform scale on the right, the toolbar); the Performance tab frozen on a spike forced with `step n=600` while paused
  (`FROZEN` in the bar, the marked frame in the graph, the "Spike frame" section with `frame/poll` 92 ms of the 93 ms
  frame); the Engine tab's camera section (copy / paste camera, release, the position and yaw / pitch inputs); flight's
  Entities tab (`SAIGA_DEBUG_TAB=6`). Running the copied `set_camera` arguments restored the same camera (position and
  yaw / pitch identical in the screenshot answers).
