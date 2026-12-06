/**
 * Copyright (c) 2021 Darius Rückert
 * Licensed under the MIT License.
 * See LICENSE file for more information.
 */

#include "saiga/engine/app/ProfileFreeze.h"

#include "saiga/engine/app/FrameStatistics.h"
#include "saiga/engine/app/McpCallLog.h"
#include "saiga/engine/core/Log.h"
#include "saiga/engine/core/Profiler.h"

#include <algorithm>

namespace Saiga
{
namespace Engine
{
using Json = json11::Json;

bool ProfileFreeze::onFrame(const FrameStatistics& stats, double intervalMs, const FrameContext& context)
{
    if (!isArmed) return false;
    lastTime = stats.now();
    if (pending)
    {
        framesSince++;
        return false;
    }
    // The automatic threshold from the window's median, refreshed every 0.25 s (summarize sorts the window)
    if (lastTime - refreshedAt >= kRefreshSeconds)
    {
        refreshedAt                           = lastTime;
        const FrameStatistics::Summary window = stats.summarize(kWindowSeconds);
        medianMs                              = window.interval.median;
        windowFrames                          = window.interval.samples;
        thresholdMs =
            settings.spikeMs > 0 ? settings.spikeMs : std::max(settings.spikeFactor * medianMs, medianMs + 2.0);
    }
    if (settings.spikeMs > 0) thresholdMs = settings.spikeMs;
    if (windowFrames < settings.minFrames || thresholdMs <= 0) return false;
    if (!(intervalMs > thresholdMs)) return false;
    // A blocking tool call (step n, load_snapshot, screenshot) makes a long frame: no spike unless asked for
    if (!settings.includeToolFrames && context.longestToolMs > thresholdMs) return false;
    Spike s;
    s.time        = lastTime;
    s.intervalMs  = intervalMs;
    s.thresholdMs = thresholdMs;
    s.workMs      = stats.frameSamples().empty() ? 0.0 : stats.frameSamples().back().work;
    s.context     = context;
    s.gpu         = context.renderFrame == 0;
    recorded      = std::move(s);
    pending       = true;
    framesSince   = 0;
    return true;
}

void ProfileFreeze::setReport(Json report)
{
    if (!recorded) return;
    recorded->report = std::move(report);
}

void ProfileFreeze::onGpuFrame(uint64_t renderFrame, const Json& gpuSections)
{
    if (!recorded || recorded->gpu || renderFrame != recorded->context.renderFrame) return;
    recorded->gpu    = true;
    Json::object o   = recorded->report.object_items();
    o["gpu"]         = gpuSections;
    recorded->report = o;
}

void ProfileFreeze::onProfileReset()
{
    if (!recorded || !pending) return;
    recorded->partial = true;
    Json::object o    = recorded->report.object_items();
    o["partial"]      = true;
    recorded->report  = o;
}

bool ProfileFreeze::shouldFreeze() const
{
    if (!pending || !recorded) return false;
    if (lastTime - recorded->time < settings.afterSeconds) return false;
    return recorded->gpu || framesSince >= kGpuWaitFrames;
}

void ProfileFreeze::frozeOnSpike()
{
    pending = false;
    isArmed = false;
}

void ProfileFreeze::arm(bool on)
{
    if (on && !isArmed)
    {
        recorded.reset();
        refreshedAt = -1e30;
        thresholdMs = 0;
    }
    if (!on)
    {
        if (pending) recorded.reset();
        pending = false;
    }
    isArmed = on;
}

Json ProfileFreeze::spikeReport(const Profiler& frameProfiler, const Profiler& stepProfiler, const McpCallLog& calls,
                                const FrameContext& context)
{
    Json::object o;
    bool partial = false;
    // The frame scopes of its loop: one sample, skipping the samples after it. Checked against the samples the rings
    // still hold (a reset_profile keeps sampleCount but drops the history)
    const uint64_t frameSamples = frameProfiler.sampleCount();
    if (context.loop < frameSamples && frameSamples - context.loop <= uint64_t(frameProfiler.keptSamples()))
        o["frame"] = frameProfiler.report(1, int(frameSamples - context.loop - 1));
    else
    {
        o["frame"] = Json();
        partial    = true;
    }
    // The steps it ran with the step scopes per system (avg and max per step)
    const uint64_t stepSamples = stepProfiler.sampleCount();
    o["step_count"]            = context.steps;
    if (context.steps > 0 && context.stepSampleEnd <= stepSamples &&
        stepSamples - context.stepSampleEnd + uint64_t(context.steps) <= uint64_t(stepProfiler.keptSamples()))
        o["steps"] = stepProfiler.report(context.steps, int(stepSamples - context.stepSampleEnd));
    else
    {
        o["steps"] = Json();
        if (context.steps > 0) partial = true;
    }
    // The MCP calls started in its poll
    Json::array mcp;
    for (const McpCallLog::CallEntry& c : calls.calls(context.mcpBegin, context.mcpEnd))
    {
        Json::object call{{"id", double(c.id)}, {"tool", c.tool}, {"local", c.local}, {"answered", c.answered}};
        if (c.answered)
        {
            call["ms"]    = c.durationMs;
            call["error"] = c.isError;
        }
        mcp.push_back(call);
    }
    o["mcp"] = mcp;
    // The log lines written during it (at most kMaxLogLines; the rest counted from the sequence range, also the lines
    // the ring dropped already: then the report is partial)
    Json::array lines;
    bool first = true;
    for (const LogRing::Line& l : engineLog().since(context.logBegin))
    {
        if (l.sequence > context.logEnd) break;
        if (first && l.sequence > context.logBegin + 1) partial = true;  // the frame's first lines were evicted
        first = false;
        if (int(lines.size()) < kMaxLogLines)
            lines.push_back(
                Json::object{{"seq", double(l.sequence)}, {"category", l.category}, {"message", l.message}});
    }
    const uint64_t written = context.logEnd > context.logBegin ? context.logEnd - context.logBegin : 0;
    if (first && written > 0) partial = true;  // none of them is retained
    o["log"]          = lines;
    o["log_more"]     = double(written > lines.size() ? written - lines.size() : 0);
    o["gpu"]          = Json();
    o["partial"]      = partial;
    o["loop"]         = double(context.loop);
    o["render_frame"] = double(context.renderFrame);
    return o;
}

}  // namespace Engine
}  // namespace Saiga
