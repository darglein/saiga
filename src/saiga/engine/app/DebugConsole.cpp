/**
 * Copyright (c) 2021 Darius Rückert
 * Licensed under the MIT License.
 * See LICENSE file for more information.
 */

#include "saiga/engine/app/DebugConsole.h"

#include "saiga/core/imgui/imgui.h"
#include "saiga/core/imgui/imgui_stdlib.h"
#include "saiga/core/util/mcp/McpServer.h"
#include "saiga/engine/app/DebugUiStyle.h"

#include <algorithm>
#include <cctype>
#include <cstdio>
#include <sstream>

namespace Saiga
{
namespace Engine
{
namespace
{
const char* const kBuiltins[] = {"clear", "help", "tools"};

std::string trim(const std::string& s)
{
    size_t a = 0, b = s.size();
    while (a < b && std::isspace((unsigned char)s[a])) a++;
    while (b > a && std::isspace((unsigned char)s[b - 1])) b--;
    return s.substr(a, b - a);
}

bool isBuiltin(const std::string& name)
{
    return std::find(std::begin(kBuiltins), std::end(kBuiltins), name) != std::end(kBuiltins);
}

// The same clock as the log lines' time
double secondsSinceStart()
{
    return LogRing::clockSeconds();
}

// key=value tokens separated by whitespace outside quotes and brackets
bool splitArguments(const std::string& s, std::vector<std::string>& tokens, std::string& error)
{
    std::string cur;
    int depth     = 0;
    bool inString = false, escape = false;
    for (char c : s)
    {
        if (inString)
        {
            cur += c;
            if (escape)
                escape = false;
            else if (c == '\\')
                escape = true;
            else if (c == '"')
                inString = false;
            continue;
        }
        if (c == '"')
            inString = true;
        else if (c == '[' || c == '{')
            depth++;
        else if (c == ']' || c == '}')
            depth--;
        if (depth == 0 && std::isspace((unsigned char)c))
        {
            if (!cur.empty()) tokens.push_back(cur);
            cur.clear();
            continue;
        }
        cur += c;
    }
    if (inString || depth != 0)
    {
        error = inString ? "unterminated string" : "unbalanced brackets";
        return false;
    }
    if (!cur.empty()) tokens.push_back(cur);
    return true;
}
}  // namespace

bool DebugConsole::parse(const std::string& line, Command& out, std::string& error)
{
    out                   = Command();
    const std::string all = trim(line);
    if (all.empty())
    {
        error = "empty command";
        return false;
    }
    size_t space = 0;
    while (space < all.size() && !std::isspace((unsigned char)all[space])) space++;
    out.name               = all.substr(0, space);
    const std::string rest = trim(all.substr(space));
    if (isBuiltin(out.name))
    {
        out.builtin         = true;
        out.builtinArgument = rest;
        return true;
    }
    if (rest.empty()) return true;
    if (rest[0] == '{')
    {
        std::string err;
        json11::Json j = json11::Json::parse(rest, err);
        if (!err.empty() || !j.is_object())
        {
            error = "the arguments are not a JSON object" + (err.empty() ? std::string() : ": " + err);
            return false;
        }
        out.arguments = j;
        return true;
    }
    std::vector<std::string> tokens;
    if (!splitArguments(rest, tokens, error)) return false;
    json11::Json::object args;
    for (const std::string& t : tokens)
    {
        const size_t eq = t.find('=');
        if (eq == std::string::npos || eq == 0)
        {
            error = "expected key=value, got \"" + t + "\"";
            return false;
        }
        const std::string key = t.substr(0, eq), value = t.substr(eq + 1);
        std::string err;
        json11::Json j = json11::Json::parse(value, err);
        args[key]      = err.empty() && !value.empty() ? j : json11::Json(value);
    }
    out.arguments = args;
    return true;
}

DebugConsole::DebugConsole(McpServer* server, LogRing& ring)
    : server(server), ring(ring), self(std::make_shared<DebugConsole*>(this))
{
    update();
}

DebugConsole::~DebugConsole()
{
    // Answers that still arrive find no console
    *self = nullptr;
}

void DebugConsole::add(Entry e)
{
    if (e.kind == Entry::Kind::Log) seenCategories.insert(e.category);
    view.push_back(std::move(e));
    addedEntries++;
    if (view.size() > kMaxEntries)
    {
        view.pop_front();
        if (seenEntries > 0) seenEntries--;
    }
}

void DebugConsole::output(Entry::Kind kind, const std::string& text)
{
    Entry e;
    e.kind     = kind;
    e.time     = secondsSinceStart();
    e.category = "console";
    e.text     = text;
    add(std::move(e));
}

void DebugConsole::update()
{
    for (LogRing::Line& l : ring.since(lastSequence))
    {
        lastSequence = l.sequence;
        Entry e;
        e.kind     = Entry::Kind::Log;
        e.time     = l.time;
        e.category = std::move(l.category);
        e.text     = std::move(l.message);
        add(std::move(e));
    }
}

void DebugConsole::clear()
{
    view.clear();
    seenEntries = 0;
}

std::vector<std::string> DebugConsole::complete(const std::string& prefix) const
{
    std::vector<std::string> names;
    if (server) names = server->toolNames();
    for (const char* b : kBuiltins) names.push_back(b);
    std::vector<std::string> out;
    for (const std::string& n : names)
        if (n.compare(0, prefix.size(), prefix) == 0) out.push_back(n);
    std::sort(out.begin(), out.end());
    out.erase(std::unique(out.begin(), out.end()), out.end());
    return out;
}

namespace
{
std::string commonPrefix(const std::vector<std::string>& names)
{
    if (names.empty()) return std::string();
    std::string common = names.front();
    for (const std::string& n : names)
    {
        size_t k = 0;
        while (k < common.size() && k < n.size() && common[k] == n[k]) k++;
        common.resize(k);
    }
    return common;
}

// The argument part of a command line after the tool name: the start of the token that ends at the cursor, whether the
// cursor is inside a JSON object ({...}), and every top-level token of the line (key=value)
struct LineScan
{
    size_t toolEnd    = 0;  // the end of the tool name
    size_t tokenStart = 0;  // the start of the token at the cursor
    bool inObject     = false;
    std::vector<std::pair<size_t, size_t>> tokens;  // [begin, end) of the top-level tokens after the tool
};

LineScan scanLine(const std::string& line, size_t cursor)
{
    LineScan s;
    size_t i = 0;
    while (i < line.size() && std::isspace((unsigned char)line[i])) i++;
    while (i < line.size() && !std::isspace((unsigned char)line[i])) i++;
    s.toolEnd    = i;
    s.tokenStart = std::min(cursor, line.size());
    std::vector<char> stack;
    bool inString = false, escape = false;
    size_t begin = std::string::npos;
    for (size_t k = i; k <= line.size(); ++k)
    {
        if (k == cursor)
        {
            s.inObject   = std::find(stack.begin(), stack.end(), '{') != stack.end();
            s.tokenStart = begin == std::string::npos ? cursor : begin;
        }
        if (k == line.size()) break;
        const char c = line[k];
        if (inString)
        {
            if (escape)
                escape = false;
            else if (c == '\\')
                escape = true;
            else if (c == '"')
                inString = false;
            continue;
        }
        if (stack.empty() && std::isspace((unsigned char)c))
        {
            if (begin != std::string::npos) s.tokens.push_back({begin, k});
            begin = std::string::npos;
            continue;
        }
        if (begin == std::string::npos) begin = k;
        if (c == '"')
            inString = true;
        else if (c == '[' || c == '{')
            stack.push_back(c);
        else if ((c == ']' || c == '}') && !stack.empty())
            stack.pop_back();
    }
    if (begin != std::string::npos) s.tokens.push_back({begin, line.size()});
    return s;
}

std::string toolOf(const std::string& line)
{
    size_t a = 0;
    while (a < line.size() && std::isspace((unsigned char)line[a])) a++;
    size_t b = a;
    while (b < line.size() && !std::isspace((unsigned char)line[b])) b++;
    return line.substr(a, b - a);
}

std::string propertyType(const json11::Json& p)
{
    return p["type"].is_string() ? p["type"].string_value() : p["type"].dump();
}

std::vector<std::string> enumValues(const json11::Json& p)
{
    std::vector<std::string> out;
    const json11::Json& e = p["enum"].is_array() ? p["enum"] : p["items"]["enum"];
    for (const auto& v : e.array_items())
        if (v.is_string()) out.push_back(v.string_value());
    return out;
}
}  // namespace

DebugConsole::Completion DebugConsole::completeLine(const std::string& line, size_t cursor) const
{
    Completion out;
    cursor              = std::min(cursor, line.size());
    out.line            = line;
    out.cursor          = cursor;
    const LineScan scan = scanLine(line, cursor);
    // Replaces [from, end) (end: the cursor, or the end of the name the cursor is inside) with the single candidate
    // (+ suffix) or the candidates' common prefix; quote: as a JSON string (array elements of strings)
    auto apply = [&](size_t from, const std::vector<std::string>& candidates, const std::string& suffix,
                     size_t end = std::string::npos, bool quote = false)
    {
        if (candidates.empty()) return;
        if (end == std::string::npos) end = cursor;
        std::string text = commonPrefix(candidates);
        if (quote)
        {
            std::string q = "\"";
            for (char c : text)
            {
                if (c == '"' || c == '\\') q += '\\';
                q += c;
            }
            text = q + (candidates.size() == 1 ? "\"" : "");
            // A closing quote already there (["Transform|"]) is consumed, not doubled
            if (candidates.size() == 1 && end < line.size() && line[end] == '"') end++;
        }
        if (candidates.size() == 1)
        {
            text += suffix;
            // A suffix that is already there (e.g. "name=" completed inside "name=3") is not doubled
            if (!suffix.empty() && line.compare(end, suffix.size(), suffix) == 0)
                text.resize(text.size() - suffix.size());
        }
        else
            out.candidates = candidates;
        if (text.size() < cursor - from) return;  // never shorter than typed
        out.line   = line.substr(0, from) + text + line.substr(end);
        out.cursor = from + text.size();
    };
    auto filter = [](std::vector<std::string> names, const std::string& prefix)
    {
        std::vector<std::string> kept;
        for (const std::string& n : names)
            if (n.compare(0, prefix.size(), prefix) == 0) kept.push_back(n);
        std::sort(kept.begin(), kept.end());
        kept.erase(std::unique(kept.begin(), kept.end()), kept.end());
        return kept;
    };
    // The tool name: no space before the cursor yet
    if (cursor <= scan.toolEnd)
    {
        size_t a = 0;
        while (a < line.size() && std::isspace((unsigned char)line[a])) a++;
        if (cursor < a) return out;
        // The whole name is replaced: "he|lp" -> "help ", not "help lp"
        apply(a, complete(line.substr(a, cursor - a)), " ", scan.toolEnd);
        return out;
    }
    const std::string tool = toolOf(line);
    std::string description;
    json11::Json schema;
    if (!server || !server->toolInfo(tool, description, schema) || scan.inObject) return out;
    // A JSON object as the arguments: nothing
    for (size_t k = scan.toolEnd; k < line.size(); ++k)
    {
        if (std::isspace((unsigned char)line[k])) continue;
        if (line[k] == '{') return out;
        break;
    }
    const std::string token = line.substr(scan.tokenStart, cursor - scan.tokenStart);
    // The end of the token at the cursor (only that token: between two tokens nothing after the cursor is replaced)
    size_t tokenEnd = cursor;
    for (const auto& t : scan.tokens)
        if (t.first == scan.tokenStart && t.second > cursor) tokenEnd = t.second;
    const size_t eq                = token.find('=');
    const json11::Json& properties = schema["properties"];
    if (eq == std::string::npos)
    {
        // An argument name, leaving out the ones already given (anywhere else on the line)
        std::vector<std::string> names;
        for (const auto& kv : properties.object_items())
        {
            bool given = false;
            for (const auto& t : scan.tokens)
            {
                if (t.first == scan.tokenStart) continue;
                const std::string other = line.substr(t.first, t.second - t.first);
                given                   = given || other.compare(0, kv.first.size() + 1, kv.first + "=") == 0;
            }
            if (!given) names.push_back(kv.first);
        }
        // The rest of the name after the cursor is replaced too ("ta|b=engine" -> "tab=engine", not "tab=b=engine");
        // the value and the later arguments stay
        size_t nameEnd = cursor;
        while (nameEnd < tokenEnd && line[nameEnd] != '=') nameEnd++;
        apply(scan.tokenStart, filter(names, token), "=", nameEnd);
        return out;
    }
    // A value: the schema's enum values, true/false, else the completer's names; in an array the element
    const std::string name  = token.substr(0, eq);
    const json11::Json& p   = properties[name];
    const std::string value = token.substr(eq + 1);
    size_t valueStart       = scan.tokenStart + eq + 1;
    bool element            = false;
    if (!value.empty() && value[0] == '[')
    {
        const size_t sep = value.find_last_of("[,");
        valueStart += sep + 1;
        while (valueStart < cursor && line[valueStart] == ' ') valueStart++;
        element = true;
    }
    if (!value.empty() && value[0] == '{') return out;
    // An opening quote the user typed is part of the replaced text, not the prefix
    std::string prefix = line.substr(valueStart, cursor - valueStart);
    const bool quoted  = !prefix.empty() && prefix[0] == '"';
    if (quoted) prefix.erase(0, 1);
    // The rest of the value after the cursor is replaced too ("format=p|ng gui=true" -> "format=png gui=true"): a
    // scalar to the end of its token, an element to its closing quote (consumed by apply) or to the next ',' / ']'
    size_t valueEnd = tokenEnd;
    if (element)
    {
        valueEnd = cursor;
        if (quoted)
        {
            bool escape = false;
            while (valueEnd < tokenEnd && (escape || line[valueEnd] != '"'))
            {
                escape = !escape && line[valueEnd] == '\\';
                valueEnd++;
            }
        }
        else
            while (valueEnd < tokenEnd && line[valueEnd] != ',' && line[valueEnd] != ']' &&
                   !std::isspace((unsigned char)line[valueEnd]))
                valueEnd++;
    }
    else if (quoted)
        valueEnd = tokenEnd > cursor && line[tokenEnd - 1] == '"' ? tokenEnd - 1 : tokenEnd;
    const bool booleanValue        = propertyType(p) == "boolean";
    std::vector<std::string> names = enumValues(p);
    if (names.empty() && booleanValue) names = {"false", "true"};
    if (names.empty() && valueCompleter)
    {
        // The other arguments of the line (those that parse)
        json11::Json::object given;
        for (const auto& t : scan.tokens)
        {
            if (t.first == scan.tokenStart) continue;
            Command c;
            std::string err;
            if (parse(tool + " " + line.substr(t.first, t.second - t.first), c, err))
                for (const auto& kv : c.arguments.object_items()) given[kv.first] = kv.second;
        }
        names = valueCompleter(tool, name, given);
    }
    const std::vector<std::string> candidates = filter(names, prefix);
    // A scalar string is quoted when the console would not read it back as that string: a JSON literal ("true", a
    // number), spaces, a leading bracket or quote (a snapshot "my save"); booleans stay literals
    bool quote = element || quoted;
    if (!booleanValue)
        for (const std::string& c : candidates)
        {
            std::string err;
            json11::Json::parse(c, err);
            quote = quote || c.empty() || err.empty() || c[0] == '[' || c[0] == '{' || c[0] == '"' ||
                    std::any_of(c.begin(), c.end(), [](char ch) { return std::isspace((unsigned char)ch); });
        }
    apply(valueStart, candidates, element ? "" : " ", valueEnd, quote);
    return out;
}

std::string DebugConsole::signatureHint(const std::string& line, size_t cursor) const
{
    const std::string tool = toolOf(line);
    std::string description;
    json11::Json schema;
    if (tool.empty() || !server || !server->toolInfo(tool, description, schema)) return std::string();
    std::set<std::string> required;
    for (const auto& r : schema["required"].array_items()) required.insert(r.string_value());
    std::string hint = tool;
    for (const auto& kv : schema["properties"].object_items())
        hint += " " + kv.first + (required.count(kv.first) ? "" : "?");
    // The argument under the cursor (by its name before '=', or a unique name it starts)
    cursor              = std::min(cursor, line.size());
    const LineScan scan = scanLine(line, cursor);
    if (cursor <= scan.toolEnd) return hint;
    std::string current;
    for (const auto& t : scan.tokens)
        if (cursor >= t.first && cursor <= t.second)
        {
            const std::string token = line.substr(t.first, t.second - t.first);
            current                 = token.substr(0, token.find('='));
        }
    const json11::Json& properties = schema["properties"];
    if (!current.empty() && properties[current].is_null())
    {
        std::string match;
        int matches = 0;
        for (const auto& kv : properties.object_items())
            if (kv.first.compare(0, current.size(), current) == 0)
            {
                match = kv.first;
                matches++;
            }
        current = matches == 1 ? match : std::string();
    }
    if (!current.empty())
    {
        const json11::Json& p = properties[current];
        hint += "   |   " + current + " (" + propertyType(p) + ")";
        if (!p["description"].string_value().empty()) hint += ": " + p["description"].string_value();
        const std::vector<std::string> values = enumValues(p);
        if (!values.empty())
        {
            std::string list;
            for (const std::string& v : values) list += (list.empty() ? "" : "|") + v;
            hint += " [" + list + "]";
        }
    }
    return hint;
}

bool DebugConsole::visible(const Entry& e) const
{
    if (e.kind == Entry::Kind::Log)
    {
        if (mcpOnly && e.category != "mcp") return false;
        if (hiddenCategories.count(e.category)) return false;
    }
    else if (mcpOnly)
        return false;
    if (search.empty()) return true;
    auto lower = [](std::string s)
    {
        for (char& c : s) c = char(std::tolower((unsigned char)c));
        return s;
    };
    // The lowercase forms are kept (the filter runs over every entry each frame)
    if (searchLower.first != search) searchLower = {search, lower(search)};
    if (e.lower.empty()) e.lower = lower("[" + e.category + "] " + e.text);
    return e.lower.find(searchLower.second) != std::string::npos;
}

void DebugConsole::builtin(const Command& c)
{
    if (c.name == "clear")
    {
        clear();
        return;
    }
    if (c.name == "tools")
    {
        std::string text;
        if (server)
            for (const std::string& n : server->toolNames()) text += (text.empty() ? "" : "  ") + n;
        output(Entry::Kind::Output, text.empty() ? "no tools" : text);
        return;
    }
    // help [tool]
    if (c.builtinArgument.empty())
    {
        output(Entry::Kind::Output,
               "Commands are the MCP tools: tool, tool {json}, tool key=value ... (values parse as JSON, else a "
               "string).\nBuilt-ins: help [tool], tools, clear. Tab completes tool names, argument names and values, "
               "Up/Down the "
               "history.");
        return;
    }
    std::string description;
    json11::Json schema;
    if (!server || !server->toolInfo(c.builtinArgument, description, schema))
    {
        output(Entry::Kind::Error, "unknown tool: " + c.builtinArgument);
        return;
    }
    std::ostringstream text;
    text << c.builtinArgument << ": " << description;
    std::set<std::string> required;
    for (const auto& r : schema["required"].array_items()) required.insert(r.string_value());
    for (const auto& [name, p] : schema["properties"].object_items())
    {
        std::string type = p["type"].is_string() ? p["type"].string_value() : p["type"].dump();
        text << "\n  " << name << (required.count(name) ? "" : "?") << " (" << type
             << "): " << p["description"].string_value();
        // S19d: the enum values
        const std::vector<std::string> values = enumValues(p);
        if (!values.empty())
        {
            std::string list;
            for (const std::string& v : values) list += (list.empty() ? "" : "|") + v;
            text << " [" << list << "]";
        }
    }
    output(Entry::Kind::Output, text.str());
}

void DebugConsole::submit(const std::string& line)
{
    const std::string cmd = trim(line);
    if (cmd.empty()) return;
    if (history.empty() || history.back() != cmd) history.push_back(cmd);
    if (history.size() > kHistorySize) history.erase(history.begin());
    Entry input;
    input.kind     = Entry::Kind::Input;
    input.time     = secondsSinceStart();
    input.category = "console";
    input.text     = cmd;
    Command c;
    std::string error;
    if (!parse(cmd, c, error))
    {
        add(std::move(input));
        output(Entry::Kind::Error, error);
        return;
    }
    if (c.builtin)
    {
        add(std::move(input));
        builtin(c);
        return;
    }
    if (!server)
    {
        add(std::move(input));
        output(Entry::Kind::Error, "no MCP server");
        return;
    }
    input.pending = true;
    add(std::move(input));
    pending++;
    // The entry is found again by its position from the end (later entries may be added before the answer)
    const uint64_t inputIndex          = addedEntries - 1;
    std::shared_ptr<DebugConsole*> ref = self;
    server->callLocal(c.name, c.arguments,
                      [ref, inputIndex](McpServer::ToolResult result)
                      {
                          DebugConsole* con = *ref;
                          if (!con) return;
                          con->pending--;
                          // Mark the input line answered (if it is still in the view)
                          const uint64_t back = con->addedEntries - 1 - inputIndex;
                          if (back < con->view.size()) con->view[con->view.size() - 1 - size_t(back)].pending = false;
                          std::string text;
                          for (const auto& part : result.content)
                          {
                              if (!text.empty()) text += "\n";
                              if (part["type"].string_value() == "image")
                                  text += "[image, " + part["mimeType"].string_value() + ", " +
                                          std::to_string(part["data"].string_value().size() * 3 / 4 / 1024) + " KB]";
                              else
                                  text += part["text"].string_value();
                          }
                          con->output(result.isError ? Entry::Kind::Error : Entry::Kind::Output,
                                      text.empty() ? "(no content)" : text);
                      });
}

// ----------------------------------------------------------------------------------------------------- ImGui

namespace
{
struct InputCallbackData
{
    DebugConsole* console;
    int* historyPos;
};
}  // namespace

void DebugConsole::draw(bool focusInput)
{
    update();
    // The toolbar: search, MCP only, categories, clear
    const float em = ImGui::GetFontSize();
    ImGui::SetNextItemWidth(std::max(ImGui::GetContentRegionAvail().x - 19 * em, 6 * em));
    ImGui::InputTextWithHint("##search", "search", &search);
    ImGui::SameLine();
    ImGui::Checkbox("MCP only", &mcpOnly);
    ImGui::SameLine();
    if (ImGui::Button("categories")) ImGui::OpenPopup("##categories");
    if (ImGui::BeginPopup("##categories"))
    {
        for (const std::string& c : seenCategories)
        {
            bool shown = hiddenCategories.count(c) == 0;
            if (ImGui::Checkbox(c.c_str(), &shown))
            {
                if (shown)
                    hiddenCategories.erase(c);
                else
                    hiddenCategories.insert(c);
            }
        }
        if (seenCategories.empty()) ImGui::TextDisabled("no lines yet");
        ImGui::EndPopup();
    }
    ImGui::SameLine();
    if (ImGui::Button("clear")) clear();

    // The log view; below it the hint line (S19d: the tool's signature while the line starts with a known tool) and
    // the command line
    const std::string hint = signatureHint(inputLine, std::min(inputCursor, inputLine.size()));
    const float inputHeight =
        ImGui::GetFrameHeightWithSpacing() + (hint.empty() ? 0.0f : ImGui::GetTextLineHeightWithSpacing());
    if (ImGui::BeginChild("##log", ImVec2(0, -inputHeight), ImGuiChildFlags_Borders))
    {
        std::vector<int> shown;
        shown.reserve(view.size());
        for (int i = 0; i < int(view.size()); ++i)
            if (visible(view[size_t(i)])) shown.push_back(i);
        const bool atBottom   = ImGui::GetScrollY() >= ImGui::GetScrollMaxY() - 1;
        const float timeWidth = ImGui::CalcTextSize("0000.00").x;
        if (shown.empty())
            DebugUiStyle::emptyState(view.empty() ? "No log lines yet. Type help below; MCP tool calls appear here."
                                                  : "No line matches the filters");
        char prefix[64];
        // The entries have different heights (answers of several lines): the ones outside the view are skipped with
        // a placeholder of their height (ImGuiListClipper needs equal heights)
        const float lineH = ImGui::GetTextLineHeight();
        {
            for (int r = 0; r < int(shown.size()); ++r)
            {
                Entry& e = view[size_t(shown[size_t(r)])];
                {
                    // Every kind may have several lines (a log message too); only answers are folded
                    int lines   = 1 + int(std::count(e.text.begin(), e.text.end(), '\n'));
                    bool folded = false;
                    if (e.kind == Entry::Kind::Output || e.kind == Entry::Kind::Error)
                    {
                        if (!e.expanded && lines > kFoldLines)
                        {
                            lines  = kFoldLines;
                            folded = true;
                        }
                    }
                    const float h = float(lines) * lineH + (folded ? ImGui::GetFrameHeightWithSpacing() : 0.0f);
                    if (!ImGui::IsRectVisible(ImVec2(1, h)))
                    {
                        ImGui::Dummy(ImVec2(1, h));
                        continue;
                    }
                }
                ImGui::PushID(shown[size_t(r)]);
                // The time right-aligned in a fixed column (the font is proportional)
                std::snprintf(prefix, sizeof(prefix), "%.2f", e.time);
                const float startX = ImGui::GetCursorPosX();
                ImGui::SetCursorPosX(startX + timeWidth - ImGui::CalcTextSize(prefix).x);
                ImGui::TextDisabled("%s", prefix);
                ImGui::SameLine(startX + timeWidth + 0.6f * em);
                ImU32 color = ImGui::GetColorU32(ImGuiCol_Text);
                std::string text;
                switch (e.kind)
                {
                    case Entry::Kind::Log:
                    {
                        color = DebugUiStyle::categoryColor(e.category, e.text);
                        text  = "[" + e.category + "] " + e.text;
                        break;
                    }
                    case Entry::Kind::Input:
                        color = DebugUiStyle::kConsole;
                        text  = "> " + e.text + (e.pending ? "   ... running" : "");
                        break;
                    case Entry::Kind::Output:
                    case Entry::Kind::Error:
                    {
                        color = e.kind == Entry::Kind::Error ? DebugUiStyle::kError : DebugUiStyle::kOutput;
                        text  = e.text;
                        // Long answers folded after kFoldLines lines
                        size_t pos = 0;
                        int lines  = 0;
                        while (!e.expanded && lines < kFoldLines && (pos = text.find('\n', pos)) != std::string::npos)
                        {
                            lines++;
                            pos++;
                        }
                        if (!e.expanded && lines == kFoldLines && pos != std::string::npos)
                        {
                            text = text.substr(0, pos);
                            ImGui::PushStyleColor(ImGuiCol_Text, color);
                            ImGui::TextUnformatted(text.c_str());
                            ImGui::PopStyleColor();
                            if (ImGui::SmallButton("show all")) e.expanded = true;
                            ImGui::PopID();
                            continue;
                        }
                        break;
                    }
                }
                // A line wider than the view is cut with "..." (the whole line in the tooltip); multi-line answers
                // keep their lines
                const float avail  = ImGui::GetContentRegionAvail().x;
                const bool oneLine = text.find('\n') == std::string::npos;
                // The cut line is kept per entry for its width (not searched again every frame)
                if (e.clipWidth != avail || e.clipSource != text)
                {
                    e.clipWidth  = avail;
                    e.clipSource = text;
                    e.clipped    = text;
                    if (oneLine && ImGui::CalcTextSize(text.c_str()).x > avail)
                    {
                        size_t lo = 0, hi = text.size();
                        while (lo + 1 < hi)
                        {
                            const size_t mid = (lo + hi) / 2;
                            if (ImGui::CalcTextSize((text.substr(0, mid) + "...").c_str()).x <= avail)
                                lo = mid;
                            else
                                hi = mid;
                        }
                        e.clipped = text.substr(0, lo) + "...";
                    }
                }
                const std::string& shown = e.clipped;
                // Cut, or a multi-line text with a line wider than the view (its tail only in the tooltip)
                const bool clipped = shown.size() != text.size() || shown != text ||
                                     (!oneLine && ImGui::CalcTextSize(text.c_str()).x > avail);
                // An MCP line: the tool name in the MCP color, the rest in the text color (a failed call all red)
                const size_t arrow = e.kind == Entry::Kind::Log && e.category == "mcp" && color == DebugUiStyle::kMcp
                                         ? shown.find(" -> ")
                                         : std::string::npos;
                ImGui::BeginGroup();
                if (arrow != std::string::npos)
                {
                    DebugUiStyle::coloredText(color, shown.substr(0, arrow).c_str());
                    ImGui::SameLine(0, 0);
                    ImGui::TextUnformatted(shown.c_str() + arrow);
                }
                else
                {
                    ImGui::PushStyleColor(ImGuiCol_Text, color);
                    ImGui::TextUnformatted(shown.c_str());
                    ImGui::PopStyleColor();
                }
                ImGui::EndGroup();
                if (ImGui::IsItemClicked(ImGuiMouseButton_Right)) ImGui::SetClipboardText(text.c_str());
                if (ImGui::IsItemHovered())
                {
                    ImGui::BeginTooltip();
                    if (clipped)
                    {
                        ImGui::PushTextWrapPos(40 * em);
                        ImGui::TextUnformatted(text.c_str());
                        ImGui::PopTextWrapPos();
                        ImGui::Separator();
                    }
                    ImGui::TextDisabled("right-click: copy");
                    ImGui::EndTooltip();
                }
                ImGui::PopID();
            }
        }
        if (scrollToBottom || (atBottom && view.size() != seenEntries))
        {
            ImGui::SetScrollHereY(1.0f);
            scrollToBottom = false;
        }
        if (atBottom || scrollToBottom) seenEntries = view.size();
        // New lines below while scrolled up
        if (!atBottom && view.size() > seenEntries)
        {
            const ImVec2 keep = ImGui::GetCursorPos();
            char label[48];
            std::snprintf(label, sizeof(label), "v %d new", int(view.size() - seenEntries));
            ImGui::SetCursorPos(ImVec2(
                ImGui::GetScrollX() + ImGui::GetWindowContentRegionMax().x - ImGui::CalcTextSize(label).x - 2 * em,
                ImGui::GetScrollY() + ImGui::GetWindowContentRegionMax().y - 1.6f * em));
            if (ImGui::SmallButton(label)) scrollToBottom = true;
            ImGui::SetCursorPos(keep);
        }
    }
    ImGui::EndChild();

    if (!hint.empty())
    {
        // Cut to the width (the whole hint in the tooltip)
        std::string shown = hint;
        const float avail = ImGui::GetContentRegionAvail().x;
        while (shown.size() > 4 && ImGui::CalcTextSize(shown.c_str()).x > avail) shown.resize(shown.size() - 4);
        if (shown.size() < hint.size()) shown += "...";
        ImGui::TextDisabled("%s", shown.c_str());
        if (shown.size() != hint.size() && ImGui::IsItemHovered())
        {
            ImGui::BeginTooltip();
            ImGui::PushTextWrapPos(40 * em);
            ImGui::TextUnformatted(hint.c_str());
            ImGui::PopTextWrapPos();
            ImGui::EndTooltip();
        }
    }
    // The command line
    InputCallbackData data{this, &historyPos};
    auto callback = [](ImGuiInputTextCallbackData* d) -> int
    {
        auto* cd           = static_cast<InputCallbackData*>(d->UserData);
        DebugConsole& con  = *cd->console;
        int& pos           = *cd->historyPos;
        const auto replace = [&](const std::string& s)
        {
            d->DeleteChars(0, d->BufTextLen);
            d->InsertChars(0, s.c_str());
        };
        if (d->EventFlag == ImGuiInputTextFlags_CallbackHistory && !con.history.empty())
        {
            const int n = int(con.history.size());
            if (d->EventKey == ImGuiKey_UpArrow)
                pos = pos < 0 ? n - 1 : std::max(pos - 1, 0);
            else if (d->EventKey == ImGuiKey_DownArrow && pos >= 0)
                pos = pos + 1 < n ? pos + 1 : -1;
            replace(pos >= 0 ? con.history[size_t(pos)] : std::string());
        }
        if (d->EventFlag == ImGuiInputTextFlags_CallbackCompletion)
        {
            // S19d: tool names, argument names and values (completeLine)
            const std::string text(d->Buf, size_t(d->BufTextLen));
            const Completion c = con.completeLine(text, size_t(d->CursorPos));
            if (c.line != text)
            {
                replace(c.line);
                d->CursorPos      = int(c.cursor);
                d->SelectionStart = d->SelectionEnd = d->CursorPos;
            }
            if (c.candidates.size() > 1)
            {
                std::string list;
                for (const std::string& n : c.candidates) list += (list.empty() ? "" : "  ") + n;
                con.output(Entry::Kind::Output, list);
                con.scrollToBottom = true;
            }
        }
        // The cursor for the hint line
        if (d->EventFlag == ImGuiInputTextFlags_CallbackAlways) con.inputCursor = size_t(d->CursorPos);
        return 0;
    };
    ImGui::SetNextItemWidth(-1);
    if (focusInput) ImGui::SetKeyboardFocusHere();
    const ImGuiInputTextFlags flags = ImGuiInputTextFlags_EnterReturnsTrue | ImGuiInputTextFlags_CallbackHistory |
                                      ImGuiInputTextFlags_CallbackCompletion | ImGuiInputTextFlags_CallbackAlways;
    if (ImGui::InputTextWithHint("##command", "command - help, tools; Tab completes, Up/Down history", &inputLine,
                                 flags, callback, &data))
    {
        submit(inputLine);
        inputLine.clear();
        historyPos     = -1;
        scrollToBottom = true;
        // Keep typing after Enter
        ImGui::SetKeyboardFocusHere(-1);
    }
}

}  // namespace Engine
}  // namespace Saiga
