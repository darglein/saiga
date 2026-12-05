/**
 * Copyright (c) 2021 Darius Rückert
 * Licensed under the MIT License.
 * See LICENSE file for more information.
 */

#pragma once

#include "saiga/core/util/json11.hpp"
#include "saiga/export.h"

#include <cstdint>
#include <optional>

namespace Saiga
{
namespace Engine
{
class FrameStatistics;
class McpCallLog;
class Profiler;

/**
 * The spike detection of the Performance tab's freeze (docs/engine_design.md §17.1; S19d). Armed, it watches the
 * counted frames' intervals and records the first long frame (a spike): an interval above a fixed threshold, or above
 * max(factor x median, median + 2 ms) of the last 3 s. The spike's report (its frame scopes, steps, MCP calls and log
 * lines) is built by the app at detection, while the profilers' rings still hold its samples; its GPU sections when
 * they arrive. The view freezes afterSeconds later, once the GPU part arrived (or 30 frames passed without it): the
 * graph then shows what followed. A spike freezes once and disarms. The time base is FrameStatistics::now() (the sum of
 * the intervals; deterministic in tests). Main thread.
 */
class SAIGA_ENGINE_API ProfileFreeze
{
   public:
    struct Settings
    {
        double spikeMs         = 0;    // a fixed threshold; 0 = automatic
        double spikeFactor     = 2.0;  // automatic: interval > max(factor x median, median + 2 ms) of the last 3 s
        double afterSeconds    = 0.5;  // frames kept after the spike before the freeze (the graph shows what followed)
        int minFrames          = 30;   // armed only after this many frames in the window (also reached below 33 fps)
        bool includeToolFrames = false;  // false: a frame whose poll ran a tool longer than the threshold is no spike
    };
    // The context of one frame, captured by EngineApp at the frame's end (its interval is known only at the start of
    // the next frame, so onFrame for frame N runs in frame N+1)
    struct FrameContext
    {
        uint64_t loop          = 0;  // the frame profiler's sample of the frame
        uint64_t renderFrame   = 0;  // the RenderScene frame number (for its GPU entry); 0: not rendered
        uint64_t stepSampleEnd = 0;  // the step profiler's sampleCount() after advanceWorlds (the poll's step tool
                                     // samples come before it)
        double longestToolMs = 0;    // the longest tool call of the frame's poll (includeToolFrames)
        int steps            = 0;
        uint64_t logBegin = 0, logEnd = 0;  // the engine log's sequence numbers around the frame
        uint64_t mcpBegin = 0, mcpEnd = 0;  // McpCallLog's sequence numbers around the frame's poll
    };
    struct Spike
    {
        double time = 0, intervalMs = 0, workMs = 0, thresholdMs = 0;
        FrameContext context;
        json11::Json report;
        bool partial = false;  // a profile reset between the detection and the freeze
        bool gpu     = false;  // its GPU part arrived
    };

    // A counted frame (stats already holds it). Returns true when this frame is recorded as the spike: the caller then
    // builds its report (setReport). The automatic threshold is cached and refreshed from FrameStatistics::summarize()
    // every 0.25 s of the time base, only while armed (summarize sorts)
    bool onFrame(const FrameStatistics& stats, double intervalMs, const FrameContext& context);
    void setReport(json11::Json report);
    // An uncounted frame (rendering suspended, warm-up): a recorded spike's freeze delay still runs on the time base
    void advanceClock(double now)
    {
        if (pending) lastTime = now;
    }
    // GPU times of a RenderScene frame arrived; gpuSections: its sections (added to the spike's report when it is the
    // spike's frame)
    void onGpuFrame(uint64_t renderFrame, const json11::Json& gpuSections);
    // A profile reset (reset_profile, the tab's reset) between the detection and the freeze: the report is partial
    void onProfileReset();
    // The spike is recorded, afterSeconds passed and its GPU entry arrived (or 30 frames passed without it)
    bool shouldFreeze() const;
    // The app froze on the spike: disarms (the spike stays for the view)
    void frozeOnSpike();
    // On: a new arming (drops an earlier spike); off: disarms (a spike waiting for its freeze is dropped)
    void arm(bool on);
    bool armed() const { return isArmed; }
    // The current threshold (ms; 0 while the automatic one is not known yet)
    double threshold() const { return thresholdMs; }
    Settings settings;
    const std::optional<Spike>& spike() const { return recorded; }
    // The spike is recorded and the view has not frozen on it yet
    bool waiting() const { return pending; }

    // The report of a spike (frame scopes, steps, MCP calls, log lines; "gpu" null until onGpuFrame), built when it is
    // detected: the profilers' rings hold 600 samples, which a fast demo overwrites within the freeze delay
    static json11::Json spikeReport(const Profiler& frameProfiler, const Profiler& stepProfiler,
                                    const McpCallLog& calls, const FrameContext& context);
    static constexpr double kWindowSeconds  = 3.0;
    static constexpr double kRefreshSeconds = 0.25;
    static constexpr int kGpuWaitFrames     = 30;
    static constexpr int kMaxLogLines       = 20;

   private:
    bool isArmed = false, pending = false;
    std::optional<Spike> recorded;
    double thresholdMs = 0, medianMs = 0, refreshedAt = -1e30;
    int windowFrames = 0;
    int framesSince  = 0;  // counted frames since the spike
    double lastTime  = 0;  // the time base of the last frame
};

}  // namespace Engine
}  // namespace Saiga
