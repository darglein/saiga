/**
 * Copyright (c) 2021 Darius Rückert
 * Licensed under the MIT License.
 * See LICENSE file for more information.
 */

#pragma once

#include "saiga/core/util/mcp/McpServer.h"
#include "saiga/export.h"

#include <deque>
#include <functional>
#include <map>
#include <string>
#include <vector>

namespace Saiga
{
namespace Engine
{
/**
 * The MCP call log (docs/engine_design.md §17.1; S19c): the call observer of the app's McpServer writes one line per
 * answered tool call into the engine log, category "mcp" (shown by the debug UI's console; the logs tool returns them
 * only when asked for category "mcp"):
 *
 *   spawn -> ok 1.2 ms: {"entity": ...}  args {"class": "car"}
 *   (console) screenshot -> error 0.1 ms: No device
 *
 * A call still running after 0.5 s gets a "<tool> ... running" line. The read-only tools agents poll in loops (logs,
 * app_status, world_status, get_profile) are logged at most once per 2 s per tool: the calls in between are counted
 * and named on the next line ("(+N calls)"), or on a line of their own once 2 s have passed (tick()). Local calls (the
 * console) are never throttled. Main thread (the observer runs in McpServer::poll).
 */
class SAIGA_ENGINE_API McpCallLog
{
   public:
    using Clock = std::function<double()>;  // seconds
    using Sink  = std::function<void(const std::string& line)>;

    // Default clock: steady clock; default sink: SAIGA_LOG("mcp", ...)
    explicit McpCallLog(Clock clock = Clock(), Sink sink = Sink());

    // The observer (McpServer::setCallObserver)
    void record(const McpServer::CallRecord& r);
    // Running lines and the flush of counted polling calls (called every frame, also from a poll listener)
    void tick();

    // The longest running call (not screenshot: it would show in its own image), or empty; and since when (s)
    std::string longestRunning(double* seconds = nullptr) const;

    // S19d: the kept calls by record id (the spike report of ProfileFreeze: the calls started in a frame's poll)
    struct CallEntry
    {
        uint64_t id       = 0;
        uint64_t sequence = 0;  // the order in which the log first saw the call (its start in a poll)
        std::string tool;
        bool local = false, answered = false, isError = false;
        double durationMs = 0;  // answered: the call's duration
        std::string answer;     // answered: the start of the answer
    };
    // The sequence number of the newest call the log has seen (0: none). Poll boundaries use it, not the call id:
    // McpServer allocates ids before its queue, so two connections may run id 2 in one poll and id 1 in the next
    uint64_t lastSequence() const { return nextSequence; }
    // The kept calls first seen with a sequence in (afterSeq, upToSeq], in that order (the newest kKeptCalls by id)
    std::vector<CallEntry> calls(uint64_t afterSeq, uint64_t upToSeq) const;
    // The longest duration of the answered calls first seen after afterSeq (0: none)
    double longestAnswered(uint64_t afterSeq) const;
    static constexpr size_t kKeptCalls = 256;

    static constexpr double kThrottleSeconds = 2.0;
    static constexpr double kRunningSeconds  = 0.5;
    static bool isPollingTool(const std::string& tool);

   private:
    struct Running
    {
        std::string tool;
        double start = 0;
        bool logged  = false;
    };
    struct Throttle
    {
        double lastLine = -1e30;
        int counted     = 0;
    };
    Clock now;
    Sink sink;
    std::map<uint64_t, Running> running;
    std::map<std::string, Throttle> throttles;
    std::deque<uint64_t> recentlyAnswered;  // the ids of the last answered calls
    std::deque<CallEntry> kept;             // id order
    uint64_t newestId     = 0;
    uint64_t nextSequence = 0;
    CallEntry dropped;
    CallEntry& keptEntry(const McpServer::CallRecord& r);
};

}  // namespace Engine
}  // namespace Saiga
