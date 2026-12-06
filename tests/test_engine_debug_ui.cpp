/**
 * Copyright (c) 2021 Darius Rückert
 * Licensed under the MIT License.
 * See LICENSE file for more information.
 */

// The debug UI's logic without ImGui or a device (docs/engine_design.md §17.1; S19c): the console's commands, the tab
// keys, the saved state and the MCP call log

#include "saiga/core/util/env.h"
#include "saiga/core/util/mcp/McpServer.h"
#include "saiga/engine/app/CameraCommand.h"
#include "saiga/engine/app/DebugConsole.h"
#include "saiga/engine/app/DebugUi.h"
#include "saiga/engine/app/EngineApp.h"
#include "saiga/engine/app/FrameStatistics.h"
#include "saiga/engine/app/McpCallLog.h"
#include "saiga/engine/app/ProfileFreeze.h"
#include "saiga/engine/core/Log.h"
#include "saiga/engine/core/Profiler.h"

#include "gtest/gtest.h"


using namespace Saiga;
using namespace Saiga::Engine;
using Json = json11::Json;

namespace
{
const bool g_noEcho = (setLogEcho(false), true);

DebugConsole::Command parse(const std::string& line)
{
    DebugConsole::Command c;
    std::string error;
    EXPECT_TRUE(DebugConsole::parse(line, c, error)) << line << ": " << error;
    return c;
}

std::string parseError(const std::string& line)
{
    DebugConsole::Command c;
    std::string error;
    EXPECT_FALSE(DebugConsole::parse(line, c, error)) << line;
    return error;
}

// A server with an answering tool, a failing tool and a tool that answers later (deferred)
struct TestServer
{
    McpServer server{"test"};
    McpServer::Respond later;
    TestServer()
    {
        server.addTool("echo", "Returns its arguments.",
                       McpServer::ObjectSchema({{"x", McpServer::NumberProperty("a number")}}),
                       [](const Json& a, McpServer::Respond r) { r(McpServer::ToolResult::Text(a.dump())); });
        server.addTool("fail", "Fails.", McpServer::ObjectSchema({}),
                       [](const Json&, McpServer::Respond r) { r(McpServer::ToolResult::Error("it failed")); });
        server.addTool("later", "Answers later.", McpServer::ObjectSchema({}),
                       [this](const Json&, McpServer::Respond r) { later = std::move(r); });
        server.addTool("set_component", "Sets.", McpServer::ObjectSchema({}),
                       [](const Json&, McpServer::Respond r) { r(McpServer::ToolResult::Text("ok")); });
    }
};

InputState keys(std::initializer_list<int> down)
{
    InputState s;
    for (int k : down) s.keys[size_t(k)] = true;
    return s;
}
}  // namespace

TEST(DebugConsole, ParsesCommands)
{
    EXPECT_EQ(parseError("   "), "empty command");
    DebugConsole::Command c = parse("world_status");
    EXPECT_EQ(c.name, "world_status");
    EXPECT_FALSE(c.builtin);
    EXPECT_EQ(c.arguments, Json(Json::object{}));

    c = parse(R"(spawn {"class": "car", "position": [0, 1, 2]})");
    EXPECT_EQ(c.name, "spawn");
    EXPECT_EQ(c.arguments["class"], Json("car"));
    EXPECT_EQ(c.arguments["position"][2], Json(2));

    // key=value: JSON when it parses, else a string; quotes and brackets keep their spaces
    c = parse(R"(spawn class=car n=3 on=true position=[0, 1, 2] label="a b" dt=0.5)");
    EXPECT_EQ(c.arguments["class"], Json("car"));
    EXPECT_EQ(c.arguments["n"], Json(3));
    EXPECT_EQ(c.arguments["on"], Json(true));
    EXPECT_EQ(c.arguments["position"].array_items().size(), 3u);
    EXPECT_EQ(c.arguments["label"], Json("a b"));
    EXPECT_EQ(c.arguments["dt"], Json(0.5));

    EXPECT_NE(parseError("spawn {\"class\": "), "");
    EXPECT_NE(parseError("spawn {} extra").find("not a JSON object"), std::string::npos);
    EXPECT_NE(parseError("spawn [1, 2]").find("key=value"), std::string::npos);
    EXPECT_NE(parseError("spawn class").find("key=value"), std::string::npos);
    EXPECT_NE(parseError("spawn =3").find("key=value"), std::string::npos);
    EXPECT_NE(parseError("spawn label=\"open"), "");
    EXPECT_NE(parseError("spawn p=[1, 2"), "");

    c = parse("help spawn");
    EXPECT_TRUE(c.builtin);
    EXPECT_EQ(c.builtinArgument, "spawn");
    EXPECT_TRUE(parse("tools").builtin);
    EXPECT_TRUE(parse("clear").builtin);
}

TEST(DebugConsole, CompletesToolNames)
{
    TestServer t;
    LogRing ring;
    DebugConsole console(&t.server, ring);
    EXPECT_EQ(console.complete("ec"), (std::vector<std::string>{"echo"}));
    EXPECT_EQ(console.complete("set"), (std::vector<std::string>{"set_component"}));
    // Tools and built-ins, sorted
    EXPECT_EQ(console.complete("l"), (std::vector<std::string>{"later"}));
    EXPECT_EQ(console.complete("c"), (std::vector<std::string>{"clear"}));
    EXPECT_EQ(console.complete("xyz"), std::vector<std::string>{});
    EXPECT_EQ(console.complete("").size(), 7u);
}

TEST(DebugConsole, RunsToolsThroughThePoll)
{
    TestServer t;
    LogRing ring;
    ring.add("app", "started");
    DebugConsole console(&t.server, ring);
    // The log lines that exist already
    ASSERT_EQ(console.entries().size(), 1u);
    EXPECT_EQ(console.entries()[0].text, "started");

    console.submit("echo x=2");
    // Queued: runs only in poll()
    ASSERT_EQ(console.entries().size(), 2u);
    EXPECT_TRUE(console.entries()[1].pending);
    EXPECT_EQ(console.pendingCalls(), 1);
    t.server.poll();
    ASSERT_EQ(console.entries().size(), 3u);
    EXPECT_FALSE(console.entries()[1].pending);
    EXPECT_EQ(console.entries()[2].kind, DebugConsole::Entry::Kind::Output);
    EXPECT_EQ(console.entries()[2].text, R"({"x": 2})");
    EXPECT_EQ(console.pendingCalls(), 0);

    console.submit("fail");
    t.server.poll();
    EXPECT_EQ(console.entries().back().kind, DebugConsole::Entry::Kind::Error);
    EXPECT_EQ(console.entries().back().text, "it failed");

    // Unknown tools and parse errors
    console.submit("nope");
    t.server.poll();
    EXPECT_EQ(console.entries().back().kind, DebugConsole::Entry::Kind::Error);
    EXPECT_NE(console.entries().back().text.find("Unknown tool"), std::string::npos);
    console.submit("echo x");
    EXPECT_EQ(console.entries().back().kind, DebugConsole::Entry::Kind::Error);

    // A deferred answer arrives in a later poll; lines logged meanwhile come first
    console.submit("later");
    t.server.poll();
    EXPECT_EQ(console.pendingCalls(), 1);
    ASSERT_TRUE(t.later);
    ring.add("app", "meanwhile");
    console.update();
    t.later(McpServer::ToolResult::Text("done"));
    EXPECT_EQ(console.entries().back().text, "meanwhile");
    t.server.poll();
    EXPECT_EQ(console.entries().back().text, "done");
    EXPECT_EQ(console.pendingCalls(), 0);

    // The answers are in the console only, not in the log ring
    for (const auto& l : ring.since(0)) EXPECT_EQ(l.category, "app") << l.message;
    // The history (no repeated entries)
    console.submit("later");
    EXPECT_EQ(console.history, (std::vector<std::string>{"echo x=2", "fail", "nope", "echo x", "later"}));
    t.server.poll();
    t.later(McpServer::ToolResult::Text("done"));
    t.server.poll();
}

TEST(DebugConsole, BuiltinsAndFilters)
{
    TestServer t;
    LogRing ring;
    DebugConsole console(&t.server, ring);
    console.submit("tools");
    EXPECT_NE(console.entries().back().text.find("echo  fail  later"), std::string::npos);
    console.submit("help echo");
    EXPECT_NE(console.entries().back().text.find("x? (number): a number"), std::string::npos);
    console.submit("help nope");
    EXPECT_EQ(console.entries().back().kind, DebugConsole::Entry::Kind::Error);
    console.submit("clear");
    EXPECT_TRUE(console.entries().empty());

    ring.add("mcp", "echo -> ok");
    ring.add("app", "Error: something");
    console.update();
    ASSERT_EQ(console.entries().size(), 2u);
    EXPECT_EQ(console.categories(), (std::set<std::string>{"app", "mcp"}));
    console.mcpOnly = true;
    EXPECT_TRUE(console.visible(console.entries()[0]));
    EXPECT_FALSE(console.visible(console.entries()[1]));
    console.mcpOnly = false;
    console.hiddenCategories.insert("mcp");
    EXPECT_FALSE(console.visible(console.entries()[0]));
    console.hiddenCategories.clear();
    console.search = "SOMETHING";
    EXPECT_FALSE(console.visible(console.entries()[0]));
    EXPECT_TRUE(console.visible(console.entries()[1]));
}

// Regression guard: an answer that arrives after the console is gone must not touch it
TEST(DebugConsole, AnswerAfterTheConsoleIsGone)
{
    TestServer t;
    LogRing ring;
    {
        DebugConsole console(&t.server, ring);
        console.submit("later");
        t.server.poll();
    }
    ASSERT_TRUE(t.later);
    t.later(McpServer::ToolResult::Text("late"));
    t.server.poll();
}

TEST(DebugUi, KeysSelectTabs)
{
    DebugUi ui;
    const int F1 = DebugUi::kKeyF1, grave = DebugUi::kKeyGrave;
    EXPECT_EQ(ui.selected(), int(DebugTab::Game));
    // A press selects; held is one press; the selected tab's key changes nothing (tabs, not toggles)
    InputState out = ui.handleKeys(keys({F1 + 1}), keys({}), false);
    EXPECT_TRUE(ui.isSelected(DebugTab::Performance));
    EXPECT_FALSE(out.keys[size_t(F1 + 1)]);  // the input map never sees F1..F10
    ui.select(DebugTab::Engine);
    ui.handleKeys(keys({F1 + 1}), keys({F1 + 1}), false);
    EXPECT_TRUE(ui.isSelected(DebugTab::Engine));
    ui.handleKeys(keys({F1 + 2}), keys({}), false);
    ui.handleKeys(keys({F1 + 2}), keys({F1 + 2}), false);
    EXPECT_TRUE(ui.isSelected(DebugTab::Engine));
    // Also while ImGui has the keyboard (a focused console line)
    ui.handleKeys(keys({F1}), keys({}), true);
    EXPECT_TRUE(ui.isSelected(DebugTab::Game));
    // The grave key: the console, only while not captured (it types into a focused line)
    ui.handleKeys(keys({grave}), keys({}), true);
    EXPECT_TRUE(ui.isSelected(DebugTab::Game));
    out = ui.handleKeys(keys({grave, 'W'}), keys({}), false);
    EXPECT_TRUE(ui.isSelected(DebugTab::Console));
    EXPECT_TRUE(out.keys[size_t('W')]);
    // S36: F5 selects the Lighting tab (engine tabs F1-F5)
    ui.handleKeys(keys({F1 + 4}), keys({}), false);
    EXPECT_TRUE(ui.isSelected(DebugTab::Lighting));
    EXPECT_EQ(ui.findTab("lighting"), int(DebugTab::Lighting));
    // S19d: F6 selects the Entities tab (engine tabs F1-F6)
    ui.handleKeys(keys({F1 + 5}), keys({}), false);
    EXPECT_TRUE(ui.isSelected(DebugTab::Entities));
    EXPECT_EQ(ui.findTab("entities"), int(DebugTab::Entities));
    // A game tab gets the next key (F7); keys without a tab do nothing
    EXPECT_EQ(ui.addTab("AI", {}), 6);
    EXPECT_EQ(ui.tabKey(6), 7);
    ui.handleKeys(keys({F1 + 6}), keys({}), false);
    EXPECT_EQ(ui.selected(), 6);
    ui.handleKeys(keys({F1 + 9}), keys({}), false);
    EXPECT_EQ(ui.selected(), 6);
    EXPECT_EQ(ui.findTab("ai"), 6);
    EXPECT_EQ(ui.findTab("PERFORMANCE"), 1);
    EXPECT_EQ(ui.findTab("nope"), -1);
    // Disabled: the keys pass through
    ui.setEnabled(false);
    out = ui.handleKeys(keys({F1 + 1}), keys({}), false);
    EXPECT_EQ(ui.selected(), 6);
    EXPECT_TRUE(out.keys[size_t(F1 + 1)]);
}

// The state as JSON (set_ui_tab, tests): setState restores what state() returns; nothing is kept between runs (S36: no
// state file)
TEST(DebugUi, StateRoundTrips)
{
    DebugUi ui;
    EXPECT_TRUE(ui.isSelected(DebugTab::Game));
    ui.select(DebugTab::Console);
    Json::object o   = ui.state().object_items();
    o["panel_width"] = 480;
    o["sections"]    = Json::object{{"engine/Systems", true}, {"performance/Graph", false}};
    ui.setState(o);
    ui.console().history = {"world_status", "spawn class=car"};
    ui.console().hiddenCategories.insert("api");
    ui.console().mcpOnly = true;
    DebugUi restored;
    restored.setState(ui.state());
    EXPECT_TRUE(restored.isSelected(DebugTab::Console));
    const Json s = restored.state();
    EXPECT_EQ(s["panel_width"].number_value(), 480);
    EXPECT_EQ(s["sections"]["engine/Systems"], Json(true));
    EXPECT_EQ(s["sections"]["performance/Graph"], Json(false));
    EXPECT_EQ(restored.console().history, (std::vector<std::string>{"world_status", "spawn class=car"}));
    EXPECT_EQ(restored.console().hiddenCategories, (std::set<std::string>{"api"}));
    EXPECT_TRUE(restored.console().mcpOnly);
}

TEST(McpCallLog, LinesAndThrottling)
{
    double now = 0;
    std::vector<std::string> lines;
    McpCallLog log([&]() { return now; }, [&](const std::string& l) { lines.push_back(l); });
    using R     = McpServer::CallRecord;
    auto record = [&](uint64_t id, const std::string& tool, R::Phase phase, R::Source source = R::Source::Remote,
                      bool error = false)
    {
        R r;
        r.id         = id;
        r.tool       = tool;
        r.arguments  = tool == "spawn" ? Json(Json::object{{"class", "car"}}) : Json(Json::object{});
        r.phase      = phase;
        r.source     = source;
        r.isError    = error;
        r.durationMs = 1.25;
        r.answer     = error ? "no such class" : "{\"entity\": 3}";
        log.record(r);
    };
    record(1, "spawn", R::Phase::Started);
    record(1, "spawn", R::Phase::Answered);
    ASSERT_EQ(lines.size(), 1u);
    EXPECT_EQ(lines[0], R"(spawn -> ok 1.2 ms: {"entity": 3}  args {"class": "car"})");
    record(2, "spawn", R::Phase::Answered, R::Source::Local, true);
    EXPECT_EQ(lines.back(), R"((console) spawn -> error 1.2 ms: no such class  args {"class": "car"})");

    // Polling tools: at most one line per 2 s, the calls in between counted
    lines.clear();
    record(3, "world_status", R::Phase::Answered);
    now = 0.5;
    record(4, "world_status", R::Phase::Answered);
    now = 1.0;
    record(5, "world_status", R::Phase::Answered);
    EXPECT_EQ(lines.size(), 1u);
    log.tick();
    EXPECT_EQ(lines.size(), 1u);
    now = 2.1;
    log.tick();
    ASSERT_EQ(lines.size(), 2u);
    EXPECT_EQ(lines[1], "world_status: +2 calls");
    now = 2.5;
    record(6, "world_status", R::Phase::Answered);
    now = 4.2;
    record(7, "world_status", R::Phase::Answered);
    ASSERT_EQ(lines.size(), 3u);
    EXPECT_NE(lines[2].find("(+1 calls)"), std::string::npos) << lines[2];
    // The console's polling calls are not throttled
    record(8, "world_status", R::Phase::Answered, R::Source::Local);
    EXPECT_EQ(lines.size(), 4u);

    // A long call: a running line after 0.5 s, and the longest running call for the bar (not screenshot)
    lines.clear();
    now = 10;
    record(9, "run_scenario", R::Phase::Started);
    record(10, "screenshot", R::Phase::Started);
    now = 10.3;
    log.tick();
    EXPECT_TRUE(lines.empty());
    now = 10.6;
    log.tick();
    log.tick();
    // Once per call
    EXPECT_EQ(lines, (std::vector<std::string>{"run_scenario ... running", "screenshot ... running"}));
    double seconds = 0;
    EXPECT_EQ(log.longestRunning(&seconds), "run_scenario");
    EXPECT_NEAR(seconds, 0.6, 1e-9);
    record(9, "run_scenario", R::Phase::Answered);
    EXPECT_EQ(log.longestRunning(), "");
}

TEST(McpCallLog, NotEchoedByDefault)
{
    // SAIGA_MCP_ECHO=1 turns the echo of the "mcp" lines on; the tests run without it
    if (GetEnvIfSet("SAIGA_MCP_ECHO")) GTEST_SKIP() << "SAIGA_MCP_ECHO is set";
    EXPECT_FALSE(mcpLogEcho());
    // Through the default sink into the engine log, category mcp
    const uint64_t before = engineLog().lastSequence();
    McpCallLog log;
    McpServer::CallRecord r;
    r.tool  = "quit";
    r.phase = McpServer::CallRecord::Phase::Answered;
    log.record(r);
    const auto lines = engineLog().since(before);
    ASSERT_EQ(lines.size(), 1u);
    EXPECT_EQ(lines[0].category, "mcp");
    EXPECT_EQ(lines[0].message, "quit -> ok 0.0 ms");
}

// Regression (review): the saved tab or SAIGA_DEBUG_TAB naming a game tab was ignored, because the state is read before
// the game adds its tabs (and the file was then saved with "Game")
TEST(DebugUi, GameTabSelectedWhenItIsAdded)
{
    DebugUi ui;
    ui.setState(Json::object{{"tab", "AI"}});
    EXPECT_TRUE(ui.isSelected(DebugTab::Game));
    EXPECT_EQ(ui.state()["tab"], Json("AI"));
    ui.addTab("Physics", {});
    EXPECT_TRUE(ui.isSelected(DebugTab::Game));
    EXPECT_EQ(ui.addTab("AI", {}), 7);
    EXPECT_EQ(ui.selected(), 7);
    EXPECT_EQ(ui.state()["tab"], Json("AI"));

    DebugUi byKey;
    byKey.select(6);  // SAIGA_DEBUG_TAB=7
    byKey.addTab("AI", {});
    EXPECT_EQ(byKey.selected(), 6);
}

// Regression (CodeRabbit): a saved tab name and SAIGA_DEBUG_TAB naming a later game tab: the explicit index wins
// S36: the game tabs follow the engine tabs; S19d: after the Entities tab (index 6, F7)
TEST(DebugUi, GameTabIndexAfterLighting)
{
    DebugUi ui;
    EXPECT_EQ(ui.tabCount(), kEngineTabCount);
    EXPECT_EQ(ui.tabName(int(DebugTab::Lighting)), "Lighting");
    EXPECT_EQ(ui.tabKey(int(DebugTab::Lighting)), 5);
    EXPECT_EQ(ui.tabName(int(DebugTab::Entities)), "Entities");
    EXPECT_EQ(ui.tabKey(int(DebugTab::Entities)), 6);
    const int tab = ui.addTab("Game tab", {});
    EXPECT_EQ(tab, 6);
    EXPECT_EQ(ui.tabKey(tab), 7);
}

TEST(DebugUi, RequestedTabIndexReplacesTheSavedName)
{
    DebugUi ui;
    ui.setState(Json::object{{"tab", "First"}});
    ui.select(7);  // SAIGA_DEBUG_TAB=8
    ui.addTab("First", {});
    EXPECT_TRUE(ui.isSelected(DebugTab::Game));
    EXPECT_EQ(ui.addTab("Second", {}), 7);
    EXPECT_EQ(ui.selected(), 7);
}

// ---------------------------------------------------------------------------------------------------------------------
// S19d: argument completion, the camera command, the profile freeze

namespace
{
// Tools with enum, boolean, array and free arguments
struct CompletionServer
{
    McpServer server{"test"};
    CompletionServer()
    {
        auto noop = [](const Json&, McpServer::Respond r) { r(McpServer::ToolResult::Text("ok")); };
        server.addTool(
            "set_mode", "Sets a mode.",
            McpServer::ObjectSchema({{"mode", McpServer::StringProperty("The mode", {"fast", "slow", "off"})},
                                     {"loud", McpServer::BooleanProperty("Loud")},
                                     {"level", McpServer::NumberProperty("The level")}},
                                    {"mode"}),
            noop);
        server.addTool(
            "list_entities", "Lists.",
            McpServer::ObjectSchema(
                {{"components", Json::object{{"type", "array"}, {"items", Json::object{{"type", "string"}}}}},
                 {"class", McpServer::StringProperty("A class")},
                 {"limit", McpServer::IntegerProperty("At most")}}),
            noop);
    }
};

DebugConsole::Completion complete(DebugConsole& c, const std::string& line)
{
    return c.completeLine(line, line.size());
}
}  // namespace

TEST(DebugConsole, CompletesArguments)
{
    CompletionServer t;
    DebugConsole con(&t.server, engineLog());
    con.setValueCompleter(
        [](const std::string& tool, const std::string& argument, const Json&)
        {
            if (argument == "components" || argument == "class")
                return std::vector<std::string>{"Health", "Hitbox", "Transform"};
            return std::vector<std::string>{tool + "_" + argument};
        });
    // The tool name (no space yet)
    EXPECT_EQ(complete(con, "set_m").line, "set_mode ");
    // Argument names: completed to "name="; the given ones left out; the common prefix of several
    EXPECT_EQ(complete(con, "set_mode m").line, "set_mode mode=");
    auto c = complete(con, "set_mode l");
    EXPECT_EQ(c.line, "set_mode l");
    EXPECT_EQ(c.candidates, (std::vector<std::string>{"level", "loud"}));
    EXPECT_EQ(complete(con, "set_mode loud=true l").line, "set_mode loud=true level=");
    EXPECT_EQ(complete(con, "list_entities c").line, "list_entities c");
    EXPECT_EQ(complete(con, "list_entities cl").line, "list_entities class=");
    // Enum values, true/false, the completer's names (also in an array)
    EXPECT_EQ(complete(con, "set_mode mode=s").line, "set_mode mode=slow ");
    c = complete(con, "set_mode mode=");
    EXPECT_EQ(c.candidates, (std::vector<std::string>{"fast", "off", "slow"}));
    EXPECT_EQ(complete(con, "set_mode loud=t").line, "set_mode loud=true ");
    EXPECT_EQ(complete(con, "list_entities class=Hi").line, "list_entities class=Hitbox ");
    // Array elements are inserted as JSON strings (CodeRabbit #113: a bare [red] parsed as one string, not an array),
    // also after an opening quote the user typed
    EXPECT_EQ(complete(con, "list_entities components=[\"Health\",Tr").line,
              "list_entities components=[\"Health\",\"Transform\"");
    EXPECT_EQ(complete(con, "list_entities components=[\"Tr").line, "list_entities components=[\"Transform\"");
    c = complete(con, "list_entities components=[H");
    EXPECT_EQ(c.line, "list_entities components=[\"H");
    EXPECT_EQ(c.candidates, (std::vector<std::string>{"Health", "Hitbox"}));
    {
        DebugConsole::Command cmd;
        std::string err;
        ASSERT_TRUE(DebugConsole::parse("list_entities components=[\"Health\",\"Transform\"]", cmd, err)) << err;
        EXPECT_TRUE(cmd.arguments["components"].is_array());
    }
    // The rest of a name after the cursor is replaced, the value stays (CodeRabbit #113: "tab=b=engine")
    EXPECT_EQ(con.completeLine("set_mode mode=fast", 11).line, "set_mode mode=fast");
    EXPECT_EQ(con.completeLine("set_mode loud=true", 11).line, "set_mode loud=true");
    EXPECT_EQ(con.completeLine("set_mode lox", 11).line, "set_mode loud=");
    // Round 2: an existing closing quote is consumed; between two tokens nothing after the cursor is replaced
    EXPECT_EQ(con.completeLine("list_entities components=[\"Tr\"]", 29).line,
              "list_entities components=[\"Transform\"]");
    EXPECT_EQ(con.completeLine("set_mode  loud=true", 9).line.substr(0, 9), "set_mode ");
    EXPECT_NE(con.completeLine("set_mode  loud=true", 9).line.find("loud=true"), std::string::npos);
    EXPECT_EQ(complete(con, "set_mode level=").line, "set_mode level=set_mode_level ");
    // A cursor in the middle: the token that ends at the cursor; the rest of the line stays
    const std::string mid = "set_mode mo loud=true";
    c                     = con.completeLine(mid, 11);
    EXPECT_EQ(c.line, "set_mode mode= loud=true");
    EXPECT_EQ(c.cursor, 14u);
    // Nothing inside {...}; an unknown tool leaves the line unchanged
    EXPECT_EQ(complete(con, R"(set_mode {"mo)").line, R"(set_mode {"mo)");
    EXPECT_EQ(complete(con, "set_mode level={\"a\": t").line, "set_mode level={\"a\": t");
    EXPECT_EQ(complete(con, "nope m").line, "nope m");
    EXPECT_TRUE(complete(con, "nope m").candidates.empty());
    // Round 3 (CodeRabbit #113): the whole tool name is replaced ("set_m|lp" -> "set_mode ", not "set_mode lp"); the
    // rest of a value after the cursor too, a scalar to its token's end, an element to the next ','
    EXPECT_EQ(con.completeLine("set_mlp", 5).line, "set_mode ");
    EXPECT_EQ(con.completeLine("set_mode mode=slx loud=true", 15).line, "set_mode mode=slow loud=true");
    EXPECT_EQ(con.completeLine("list_entities components=[Tra,\"Health\"]", 28).line,
              "list_entities components=[\"Transform\",\"Health\"]");
    // help lists the enum values
    con.submit("help set_mode");
    EXPECT_NE(con.entries().back().text.find("[fast|slow|off]"), std::string::npos) << con.entries().back().text;
}

// Round 3 (CodeRabbit #113): a scalar string value the console would not read back as that string is quoted (a
// snapshot "my save" became name=my save; "true" became a boolean); booleans stay literals
TEST(DebugConsole, CompletionQuotesStrings)
{
    CompletionServer t;
    DebugConsole con(&t.server, engineLog());
    con.setValueCompleter([](const std::string&, const std::string&, const Json&)
                          { return std::vector<std::string>{"my save", "true"}; });
    EXPECT_EQ(complete(con, "list_entities class=m").line, "list_entities class=\"my save\" ");
    EXPECT_EQ(complete(con, "list_entities class=t").line, "list_entities class=\"true\" ");
    EXPECT_EQ(complete(con, "list_entities class=\"m").line, "list_entities class=\"my save\" ");
    DebugConsole::Command cmd;
    std::string err;
    ASSERT_TRUE(DebugConsole::parse(complete(con, "list_entities class=m").line, cmd, err)) << err;
    EXPECT_EQ(cmd.arguments["class"], Json("my save"));
    EXPECT_EQ(complete(con, "set_mode loud=t").line, "set_mode loud=true ");
}

TEST(DebugConsole, SignatureHint)
{
    CompletionServer t;
    DebugConsole con(&t.server, engineLog());
    // Required arguments without "?", optional ones with (the schema's order: alphabetical)
    EXPECT_EQ(con.signatureHint("set_mode", 8), "set_mode level? loud? mode");
    EXPECT_EQ(con.signatureHint("nope x=1", 8), "");
    EXPECT_EQ(con.signatureHint("", 0), "");
    // The argument under the cursor, also in the middle of the line
    const std::string line = "set_mode mode=fast level=3";
    const std::string hint = con.signatureHint(line, 11);
    EXPECT_NE(hint.find("mode (string): The mode [fast|slow|off]"), std::string::npos) << hint;
    EXPECT_NE(con.signatureHint(line, line.size()).find("level (number): The level"), std::string::npos);
    // A unique prefix names its argument
    EXPECT_NE(con.signatureHint("set_mode lo", 11).find("loud (boolean)"), std::string::npos);
}

TEST(CameraCommand, Parses)
{
    ViewCamera cam;
    cam.space              = 1;
    cam.position           = Vec3(1.23456, -2, 300.5);
    cam.rotation           = cameraLookRotation(directionFromYawPitch(30, -10));
    const std::string text = cameraCommand(cam);
    EXPECT_EQ(text, "set_camera space=1 position=[1.235,-2.000,300.500] yaw_deg=30.00 pitch_deg=-10.00");
    // The console's parser reads it as the set_camera arguments
    DebugConsole::Command c = parse(text);
    EXPECT_EQ(c.name, "set_camera");
    EXPECT_EQ(c.arguments["space"], Json(1));
    EXPECT_NEAR(c.arguments["position"][0].number_value(), 1.235, 1e-9);
    EXPECT_NEAR(c.arguments["yaw_deg"].number_value(), 30, 1e-9);
    Json args;
    std::string error;
    ASSERT_TRUE(parseCameraCommand("  " + text + "\n", args, error)) << error;
    EXPECT_EQ(args, c.arguments);
    // The JSON form (copy JSON) and a JSON paste
    ASSERT_TRUE(parseCameraCommand(cameraArguments(cam).dump(), args, error)) << error;
    EXPECT_NEAR(args["pitch_deg"].number_value(), -10, 1e-9);
    // Another tool, an unknown argument, garbage and nothing are refused
    EXPECT_FALSE(parseCameraCommand("move_camera forward=3", args, error));
    EXPECT_FALSE(parseCameraCommand("set_camera fov=3", args, error));
    EXPECT_FALSE(parseCameraCommand("set_camera position=[1,2", args, error));
    EXPECT_FALSE(parseCameraCommand("{not json", args, error));
    EXPECT_FALSE(parseCameraCommand("", args, error));
    EXPECT_FALSE(parseCameraCommand("help set_camera", args, error));
}

TEST(ProfileFreeze, DetectsSpikes)
{
    FrameStatistics fs;
    ProfileFreeze f;
    ProfileFreeze::FrameContext ctx;
    auto frame = [&](double ms, double toolMs = 0, uint64_t renderFrame = 0)
    {
        fs.addFrame(ms, ms / 2);
        ctx.longestToolMs = toolMs;
        ctx.renderFrame   = renderFrame;
        return f.onFrame(fs, ms, ctx);
    };
    // Not armed: nothing
    for (int i = 0; i < 40; ++i) EXPECT_FALSE(frame(10));
    fs.clear();
    f.arm(true);
    // No trigger before minFrames (30 in the window)
    for (int i = 0; i < 20; ++i) EXPECT_FALSE(frame(10));
    EXPECT_FALSE(frame(100));
    for (int i = 0; i < 40; ++i) EXPECT_FALSE(frame(10));
    // Automatic: max(2 x 10, 10 + 2) = 20 ms
    EXPECT_NEAR(f.threshold(), 20, 1e-9);
    EXPECT_FALSE(frame(19));
    // A long tool call is no spike, unless includeToolFrames
    EXPECT_FALSE(frame(50, 45));
    EXPECT_FALSE(f.spike().has_value());
    f.settings.includeToolFrames = true;
    EXPECT_TRUE(frame(50, 45, 7));
    ASSERT_TRUE(f.spike().has_value());
    EXPECT_EQ(f.spike()->intervalMs, 50);
    EXPECT_EQ(f.spike()->workMs, 25);
    EXPECT_TRUE(f.waiting());
    // The freeze waits afterSeconds (0.5 s), and for the GPU entry or 30 frames
    for (int i = 0; i < 45; ++i)
    {
        EXPECT_FALSE(frame(10));
        EXPECT_FALSE(f.shouldFreeze()) << i;
    }
    for (int i = 0; i < 10; ++i) frame(10);  // 0.55 s, 55 frames: >= 30 frames without the GPU entry
    EXPECT_TRUE(f.shouldFreeze());
    // One spike disarms
    f.frozeOnSpike();
    EXPECT_FALSE(f.armed());
    EXPECT_FALSE(f.shouldFreeze());
    EXPECT_FALSE(frame(500));
    EXPECT_EQ(f.spike()->intervalMs, 50);  // kept for the view

    // A fixed threshold; the GPU entry completes the wait before 30 frames
    f.arm(true);
    EXPECT_FALSE(f.spike().has_value());
    f.settings.spikeMs      = 30;
    f.settings.afterSeconds = 0.05;
    EXPECT_FALSE(frame(29));
    EXPECT_TRUE(frame(31, 0, 42));
    for (int i = 0; i < 10; ++i) frame(10);
    EXPECT_FALSE(f.shouldFreeze());  // 0.1 s later, 10 frames, no GPU entry yet
    f.onGpuFrame(41, Json::array{});
    EXPECT_FALSE(f.shouldFreeze());
    f.onGpuFrame(42, Json::array{Json::object{{"section", "gpu"}, {"ms", 3.0}}});
    EXPECT_TRUE(f.shouldFreeze());
    EXPECT_EQ(f.spike()->report["gpu"][0]["ms"], Json(3.0));
    // Disarming drops a spike that waits for its freeze
    f.arm(false);
    EXPECT_FALSE(f.spike().has_value());
}

// The automatic threshold follows the median, refreshed at most every 0.25 s of the time base (summarize sorts)
TEST(ProfileFreeze, AutomaticThresholdRefresh)
{
    FrameStatistics fs;
    ProfileFreeze f;
    f.arm(true);
    ProfileFreeze::FrameContext ctx;
    std::vector<double> changes;
    double last = -1;
    for (int i = 0; i < 300; ++i)
    {
        const double ms = 5 + 0.1 * i;  // a median that changes every frame
        fs.addFrame(ms, 1);
        f.onFrame(fs, ms, ctx);
        if (f.threshold() != last) changes.push_back(fs.now());
        last = f.threshold();
    }
    ASSERT_GE(changes.size(), 4u);
    for (size_t i = 1; i < changes.size(); ++i) EXPECT_GE(changes[i] - changes[i - 1], 0.25 - 1e-9);
}

TEST(ProfileFreeze, ReportFromProfilerSamples)
{
    Profiler frame, step;
    const int scopeFrame = frame.scope("frame"), scopePoll = frame.scope("frame/poll");
    const int scopeStep = step.scope("step"), scopeSys = step.scope("step/phase:gameplay/system:ai");
    McpCallLog calls([]() { return 0.0; }, [](const std::string&) {});
    auto loop = [&](double ms, int steps)
    {
        frame.add(scopeFrame, ms);
        frame.add(scopePoll, ms / 4);
        frame.endSample();
        for (int i = 0; i < steps; ++i)
        {
            step.add(scopeStep, 2.0 + i);
            step.add(scopeSys, 1.0);
            step.endSample();
        }
    };
    for (int i = 0; i < 10; ++i) loop(10, 1);
    // The spike's loop: 3 steps, a tool call in its poll, two log lines
    ProfileFreeze::FrameContext ctx;
    ctx.loop     = frame.sampleCount();
    ctx.logBegin = engineLog().lastSequence();
    ctx.mcpBegin = calls.lastSequence();
    McpServer::CallRecord r;
    r.id   = 5;
    r.tool = "step";
    calls.record(r);
    r.phase      = McpServer::CallRecord::Phase::Answered;
    r.durationMs = 12;
    calls.record(r);
    ctx.mcpEnd = calls.lastSequence();
    loop(80, 3);
    ctx.steps         = 3;
    ctx.stepSampleEnd = step.sampleCount();
    SAIGA_LOG("test", "first line");
    SAIGA_LOG("test", "second line");
    ctx.logEnd = engineLog().lastSequence();
    // Built in the next frame (the spike's interval is known then)
    loop(10, 1);
    const Json report = ProfileFreeze::spikeReport(frame, step, calls, ctx);
    EXPECT_FALSE(report["partial"].bool_value());
    auto scope = [](const Json& rep, const std::string& name)
    {
        for (const auto& s : rep["scopes"].array_items())
            if (s["scope"].string_value() == name) return s;
        return Json();
    };
    EXPECT_EQ(scope(report["frame"], "frame")["avg"], Json(80.0));
    EXPECT_EQ(scope(report["frame"], "frame/poll")["avg"], Json(20.0));
    EXPECT_EQ(report["steps"]["samples"], Json(3));
    EXPECT_EQ(scope(report["steps"], "step")["avg"], Json(3.0));  // 2, 3, 4
    EXPECT_EQ(scope(report["steps"], "step")["max"], Json(4.0));
    ASSERT_EQ(report["mcp"].array_items().size(), 1u);
    EXPECT_EQ(report["mcp"][0]["tool"], Json("step"));
    EXPECT_EQ(report["mcp"][0]["ms"], Json(12.0));
    ASSERT_EQ(report["log"].array_items().size(), 2u);
    EXPECT_EQ(report["log"][1]["message"], Json("second line"));
    // The report was built at detection: 700 further samples overwrite the rings, the kept report is unchanged
    ProfileFreeze f;
    FrameStatistics fs;
    f.arm(true);
    for (int i = 0; i < 60; ++i)
    {
        fs.addFrame(10, 5);
        f.onFrame(fs, 10, ProfileFreeze::FrameContext());
    }
    fs.addFrame(80, 40);
    ASSERT_TRUE(f.onFrame(fs, 80, ctx));
    f.setReport(report);
    for (int i = 0; i < 700; ++i) loop(10, 1);
    EXPECT_EQ(scope(f.spike()->report["frame"], "frame")["avg"], Json(80.0));
    // Now too old to be built again
    EXPECT_TRUE(ProfileFreeze::spikeReport(frame, step, calls, ctx)["partial"].bool_value());
    // A reset between detection and freeze marks it partial
    f.onProfileReset();
    EXPECT_TRUE(f.spike()->partial);
    EXPECT_TRUE(f.spike()->report["partial"].bool_value());
}
