/**
 * Copyright (c) 2021 Darius Rückert
 * Licensed under the MIT License.
 * See LICENSE file for more information.
 */

// EngineApp's debug UI (docs/engine_design.md §17.1; S19c): the frame statistics, the Performance and Engine tabs, the
// bar's summary and the MCP call log

#include "saiga/core/imgui/imgui.h"
#include "saiga/engine/app/CameraCommand.h"
#include "saiga/engine/app/DebugUiStyle.h"
#include "saiga/engine/app/EngineApp.h"
#include "saiga/engine/app/EntityInspector.h"
#include "saiga/engine/app/LightingTab.h"
#include "saiga/engine/core/Log.h"
#include "saiga/engine/streaming/ChunkResidency.h"
#include "saiga/engine/streaming/SimulationSet.h"
#include "saiga/engine/sync/ExtractSystem.h"
#include "saiga/engine/sync/VulkanRenderSink.h"
#include "saiga/engine/terrain/TerrainSystem.h"
#include "saiga/engine/tools/ScenarioList.h"
#include "saiga/vulkan/scene/DebugLines.h"
#include "saiga/vulkan/scene/RenderScene.h"
#include "saiga/vulkan/window/Window.h"

#include <algorithm>
#include <array>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <map>

namespace Saiga
{
namespace Engine
{
namespace
{
constexpr ImU32 kCpuColor   = DebugUiStyle::kCpu;
constexpr ImU32 kGpuColor   = DebugUiStyle::kGpu;
constexpr ImU32 kFrameColor = DebugUiStyle::kFrame;
constexpr ImU32 kRefColor   = DebugUiStyle::kRef;
constexpr ImU32 kWarnColor  = DebugUiStyle::kWarn;
constexpr ImU32 kWhite      = DebugUiStyle::kWhite;
using DebugUiStyle::cellRight;
using DebugUiStyle::coloredText;

// A time in ms for the tables: 2 decimals, 3 below 0.1 ms (the GPU sections and systems are often that short)
std::string msText(double ms)
{
    char text[32];
    std::snprintf(text, sizeof(text), ms >= 0.1 || ms == 0 ? "%.2f" : "%.3f", ms);
    return text;
}

struct GraphLine
{
    float value;
    ImU32 color;
    const char* label;
};

// The frame time graph of the statistics window over the frames of the window (the same frames as the numbers; until
// the window is full, the time since the statistics started): per pixel column the longest frame interval (a single
// long frame stays visible) on a scale that shows the refresh; below it a strip of the CPU busy time (area) and the
// GPU busy time (line) scaled to them, so their size shows also when they are tiny against the refresh. Reference
// lines with their labels in a gutter on the right; intervals above the scale are clipped and marked red at the top.
// markTime >= 0: a vertical line at that frame (the spike of a freeze, S19d)
void frameGraph(const FrameStatistics& fs, double span, float frameScale, const std::vector<GraphLine>& lines,
                float busyScale, float budgetMs, float height, double markTime = -1)
{
    const float gutter = 62;
    const float width  = std::max(ImGui::GetContentRegionAvail().x, 140.0f);
    const float lineH0 = ImGui::GetTextLineHeight();
    // The plots share the height (without the time axis): 62% the frame intervals, 38% the busy times
    const float plots = std::max(height - lineH0 - 4, 100.0f);
    const float gap = 4, frameH = (plots - gap) * 0.55f, busyH = plots - gap - frameH;
    const float lineH   = ImGui::GetTextLineHeight();
    const ImVec2 origin = ImGui::GetCursorScreenPos();
    ImGui::InvisibleButton("##frameGraph", ImVec2(width, frameH + gap + busyH + lineH0));
    const bool hovered = ImGui::IsItemHovered();
    const float plotW  = width - gutter;
    ImDrawList* dl     = ImGui::GetWindowDrawList();
    const ImU32 dim    = ImGui::GetColorU32(ImGuiCol_TextDisabled);

    // Per pixel column: the longest interval and the largest CPU and GPU busy times (-1: no frame in the column)
    const int columns = std::max(int(plotW), 1);
    std::vector<float> frameMax(size_t(columns), -1), workMax(size_t(columns), -1), gpuMax(size_t(columns), -1);
    const double from = fs.now() - span;
    auto column       = [&](double t) { return std::clamp(int((t - from) / span * columns), 0, columns - 1); };
    for (const auto& f : fs.frameSamples())
    {
        if (f.time <= from) continue;
        const size_t c = size_t(column(f.time));
        frameMax[c]    = std::max(frameMax[c], float(f.interval));
        workMax[c]     = std::max(workMax[c], float(f.work));
    }
    for (const auto& g : fs.gpuSamples())
    {
        if (g.time <= from) continue;
        const size_t c = size_t(column(g.time));
        gpuMax[c]      = std::max(gpuMax[c], float(g.ms));
    }
    auto plot = [&](float top, float height, float scale, auto&& draw)
    {
        const ImVec2 p0(origin.x, top), p1(origin.x + plotW, top + height);
        dl->AddRectFilled(p0, p1, ImGui::GetColorU32(ImGuiCol_FrameBg));
        auto y = [=](double v) { return p1.y - float(std::min(v, double(scale)) / scale) * (height - 2) - 1; };
        draw(p0, p1, y);
    };
    auto polyline = [&](const std::vector<float>& v, ImU32 color, auto&& y)
    {
        int last = -1;
        for (int c = 0; c < columns; ++c)
        {
            if (v[size_t(c)] < 0) continue;
            if (last >= 0)
                dl->AddLine(ImVec2(origin.x + float(last), y(v[size_t(last)])),
                            ImVec2(origin.x + float(c), y(v[size_t(c)])), color, 1.5f);
            last = c;
        }
    };
    // The frame intervals
    plot(origin.y, frameH, frameScale,
         [&](ImVec2 p0, ImVec2 p1, auto&& y)
         {
             polyline(frameMax, kFrameColor, y);
             for (int c = 0; c < columns; ++c)
                 if (frameMax[size_t(c)] > frameScale)
                     dl->AddRectFilled(ImVec2(p0.x + float(c) - 1.5f, p0.y), ImVec2(p0.x + float(c) + 1.5f, p0.y + 6),
                                       kWarnColor);
             for (const GraphLine& l : lines)
             {
                 if (l.value <= 0 || l.value > frameScale) continue;
                 const float ly = y(l.value);
                 dl->AddLine(ImVec2(p0.x, ly), ImVec2(p1.x, ly), l.color, 1.5f);
                 // Below the scale and the legend at the top of the gutter
                 if (ly - lineH / 2 > p0.y + 2 * lineH) dl->AddText(ImVec2(p1.x + 4, ly - lineH / 2), l.color, l.label);
             }
         });
    // The busy times on their own scale
    const float busyTop = origin.y + frameH + gap;
    plot(busyTop, busyH, busyScale,
         [&](ImVec2 p0, ImVec2 p1, auto&& y)
         {
             for (int c = 0; c < columns; ++c)
                 if (workMax[size_t(c)] > 0)
                     dl->AddLine(ImVec2(p0.x + float(c) + 0.5f, p1.y),
                                 ImVec2(p0.x + float(c) + 0.5f, y(workMax[size_t(c)])),
                                 (kCpuColor & 0x00FFFFFF) | 0xA0000000);
             polyline(gpuMax, kGpuColor, y);
             // Busy times above the scale: marked at the top as in the frame plot
             for (int c = 0; c < columns; ++c)
                 if (workMax[size_t(c)] > busyScale || gpuMax[size_t(c)] > busyScale)
                     dl->AddRectFilled(ImVec2(p0.x + float(c) - 1.5f, p0.y), ImVec2(p0.x + float(c) + 1.5f, p0.y + 6),
                                       kWarnColor);
             // The scale and the legend at the top of the gutter; the budget line (the frame) when it is on the scale
             char scaleText[32];
             std::snprintf(scaleText, sizeof(scaleText), "%.3g ms", busyScale);
             dl->AddText(ImVec2(p1.x + 4, p0.y), dim, scaleText);
             dl->AddText(ImVec2(p1.x + 4, p0.y + lineH), kCpuColor, "CPU");
             dl->AddText(ImVec2(p1.x + 4, p0.y + 2 * lineH), kGpuColor, "GPU");
             if (budgetMs > 0 && budgetMs <= busyScale)
             {
                 const float ly = y(budgetMs);
                 dl->AddLine(ImVec2(p0.x, ly), ImVec2(p1.x, ly), kRefColor, 1.0f);
                 if (ly > p0.y + 3 * lineH) dl->AddText(ImVec2(p1.x + 4, ly - lineH / 2), kRefColor, "budget");
             }
         });
    // The spike's frame (S19d): a vertical line over both plots, its label on the side with room (not over the legend)
    if (markTime >= 0 && markTime > from)
    {
        const float x  = origin.x + float(column(markTime)) + 0.5f;
        const float tw = ImGui::CalcTextSize("spike").x;
        dl->AddLine(ImVec2(x, origin.y), ImVec2(x, busyTop + busyH), kWarnColor, 2.0f);
        const float tx = x + 4 + tw <= origin.x + plotW ? x + 4 : x - 4 - tw;
        dl->AddText(ImVec2(tx, origin.y + 2), kWarnColor, "spike");
    }
    // The frame plot's scale and legend at the top of its gutter (the reference lines below them)
    char text[96];
    std::snprintf(text, sizeof(text), "%.3g ms", frameScale);
    dl->AddText(ImVec2(origin.x + plotW + 4, origin.y), dim, text);
    dl->AddText(ImVec2(origin.x + plotW + 4, origin.y + lineH), kFrameColor, "frame");
    // The time axis
    std::snprintf(text, sizeof(text), "-%.0f s", span);
    dl->AddText(ImVec2(origin.x, busyTop + busyH), dim, text);
    dl->AddText(ImVec2(origin.x + plotW - ImGui::CalcTextSize("now").x, busyTop + busyH), dim, "now");
    if (hovered)
    {
        const int c = int(ImGui::GetIO().MousePos.x - origin.x);
        if (c >= 0 && c < columns && frameMax[size_t(c)] >= 0)
        {
            char gpu[32] = "-";
            if (gpuMax[size_t(c)] >= 0) std::snprintf(gpu, sizeof(gpu), "%.2f ms", gpuMax[size_t(c)]);
            ImGui::SetTooltip(
                "%.1f s ago\nframe interval %.2f ms (the longest in this pixel column)\nCPU busy %.2f ms\nGPU busy %s",
                span * (1.0 - (c + 0.5) / columns), frameMax[size_t(c)], workMax[size_t(c)], gpu);
        }
    }
}
}  // namespace

void EngineApp::checkStatisticsReset()
{
    // A profile reset (reset_profile) also starts the frame statistics anew
    if (frameProfiler.resetCount() == statisticsResets) return;
    statisticsResets = frameProfiler.resetCount();
    clearFrameStatistics();
}

void EngineApp::clearFrameStatistics()
{
    // S19d: a reset between a spike's detection and the freeze makes its report partial
    freezeDetector.onProfileReset();
    frameStats.clear();
    renderedFrameTimes.clear();
    sessionPeriodMs       = 0;
    shownStatistics.valid = false;
}

void EngineApp::refreshShownStatistics()
{
    checkStatisticsReset();
    ShownStatistics& s = shownStatistics;
    s.at               = std::chrono::steady_clock::now();
    s.valid            = true;
    // The display's refresh rate as reported (the window may have moved to another monitor)
    s.refreshHz = appWindow ? appWindow->refreshRateHz() : 0.0;
    // A display with another refresh rate (the window moved): its period does not apply to the old frames
    if (s.refreshHz != lastRefreshHz)
    {
        if (lastRefreshHz > 0 && s.refreshHz > 0) clearFrameStatistics();
        lastRefreshHz = s.refreshHz;
    }
    const double window = kStatisticsWindows[size_t(statisticsWindowIndex)];
    const bool vsync    = renderScene && renderScene->vsync();
    s.summary           = frameStats.summarize(window);
    if (vsync)
    {
        // The refresh period from the frames that made a refresh (FrameStatistics::refreshPeriod). The display rarely
        // changes: the shortest period of the session is kept, and used while the window has no frame that made a
        // refresh (every frame misses one: the window's estimate is a multiple of it)
        double period = 0;
        if (s.refreshHz > 0)
            period = FrameStatistics::sessionRefreshPeriod(FrameStatistics::refreshPeriod(s.summary, s.refreshHz),
                                                           s.refreshHz, sessionPeriodMs);
        else
        {
            // An unknown rate (a window on Wayland): only this window's frames, no period kept from earlier (it may
            // be of another display: regression, a 120 Hz period made every 60 Hz frame a missed refresh)
            sessionPeriodMs = 0;
            period          = FrameStatistics::refreshPeriod(s.summary, 0);
            if (period <= 0) period = s.summary.interval.median;
        }
        s.periodMs = period;
        s.summary  = frameStats.summarize(window, period);
    }
    else
        s.periodMs = s.summary.interval.median;
    // The time the graph covers: the window, or the time since the statistics started until it is full
    s.graphSpan = std::max(std::min(window, frameStats.now() - frameStats.firstTime()), 1.0);
    // The newest steps, as many as the window's frames ran: about the window's time (the steps of a frame that was not
    // presented are among them; none while the world is paused), without the current loop's steps (pendingSteps: their
    // frame is not in the window yet)
    s.stepReport = s.summary.steps > 0 ? gameWorld->profiler().report(s.summary.steps, pendingSteps) : json11::Json();
    // Once per refresh (the tab and the bar read them every frame)
    shownVerdict   = statisticsVerdict();
    s.stepMs       = gameWorld->profiler().scopeStats(gameWorld->profiler().scope("step"), 120).p50;
    s.droppedSteps = frameProfiler.counterStats(counterDropped, 120).max > 0;
}

EngineApp::Verdict EngineApp::statisticsVerdict() const
{
    const ShownStatistics& s            = shownStatistics;
    const FrameStatistics::Summary& sum = s.summary;
    const bool vsync                    = renderScene && renderScene->vsync();
    const double period                 = s.periodMs;
    const double busy                   = std::max(sum.work.median, sum.gpu.median);
    const char* limit                   = sum.gpu.median >= sum.work.median ? "GPU" : "CPU";
    Verdict v;
    v.period = period;
    char text[400];
    // The largest of the CPU's waits (frame slot, image acquire, present): what a frame waits for when neither the
    // CPU nor the GPU fills it
    const char* waitNames[] = {"the frame slot (an earlier GPU frame)", "the swap chain image acquire", "the present"};
    const size_t waitMax = size_t(std::max_element(sum.waitParts.begin(), sum.waitParts.end()) - sum.waitParts.begin());
    if (!renderScene || !renderingEnabled || renderScene->headless())
    {
        std::snprintf(text, sizeof(text), "Not presenting: paced to the step rate (%.0f steps/s)",
                      1.0 / gameWorld->dt());
        v.tag = "NOT PRESENTING";
    }
    else if (sum.interval.samples == 0)
    {
        std::snprintf(text, sizeof(text), "Measuring (the first second is left out)");
        v.tag = "MEASURING";
    }
    else if (vsync && sum.missedRefreshes > 0 && busy >= 0.85 * period)
    {
        std::snprintf(text, sizeof(text), "Limited by the %s: frames miss refreshes (%.0f Hz display)", limit,
                      1000.0 / period);
        v.warn = true;
        v.tag  = std::string(limit) + "-BOUND";
    }
    else if (vsync && sum.seconds > 0 && sum.missedRefreshes / sum.seconds > kStutterWarnPerSecond &&
             busy < 0.85 * period)
    {
        // Frames miss refreshes although neither the CPU nor the GPU fills the frame: hitches (a blocking call, a
        // load, the window system), not a steady load
        std::snprintf(text, sizeof(text),
                      "Stutter: %.1f missed refreshes/s while the CPU and the GPU are mostly idle (%.0f%% of the "
                      "refresh). Look for hitches: blocking calls (e.g. MCP screenshots), loads, the largest wait: %s",
                      sum.missedRefreshes / sum.seconds, 100 * busy / period, waitNames[waitMax]);
        v.tag  = "STUTTER";
        v.warn = true;
    }
    else if (vsync && busy >= 0.85 * period)
    {
        std::snprintf(text, sizeof(text), "Limited by the display, the %s near its limit (%.0f%% of the refresh)",
                      limit, 100 * busy / period);
        v.tag  = std::string("VSYNC, ") + limit + " NEAR LIMIT";
        v.warn = true;
    }
    else if (vsync)
    {
        std::snprintf(text, sizeof(text), "Limited by the display: vsync at %.0f Hz (%.2f ms per refresh)",
                      1000.0 / period, period);
        v.displayLimited = true;
        v.tag            = "VSYNC-BOUND";
    }
    else if (busy >= 0.85 * period)
    {
        std::snprintf(text, sizeof(text), "Limited by the %s (no vsync)", limit);
        v.tag = std::string(limit) + "-BOUND";
    }
    else if (sum.waitParts[waitMax] >= 0.05)
    {
        std::snprintf(text, sizeof(text), "Limited by waits for %s (%.2f ms per frame; no vsync)", waitNames[waitMax],
                      sum.waitParts[waitMax]);
        v.tag = "WAIT-BOUND";
    }
    else
    {
        std::snprintf(text, sizeof(text), "Limit undetermined: neither the CPU, the GPU nor a wait fills the frame");
        v.tag = "UNDETERMINED";
    }
    v.text = text;
    return v;
}


void EngineApp::perfSummary()
{
    // The headline: what limits the frame rate as a short tag (the sentence in its tooltip), fps and stutter, the CPU's
    // and the GPU's busy time against the frame (of the refresh with vsync)
    const FrameStatistics::Summary& sum = shown().summary;
    const bool vsync                    = renderScene && renderScene->vsync();
    const Verdict& verdict              = verdictShown();
    const double period                 = verdict.period;
    char text[160];
    coloredText(verdict.warn ? kWarnColor : kWhite, verdict.tag.c_str());
    if (ImGui::IsItemHovered())
        ImGui::SetTooltip(
            "%s\n\nVSYNC: the CPU and the GPU finish early and wait for the next refresh.\n"
            "GPU / CPU: its busy time fills the frame (with vsync: frames miss refreshes).",
            verdict.text.c_str());
    if (period > 0)
    {
        ImGui::SameLine();
        if (vsync)
            ImGui::TextDisabled("%.0f Hz, %.2f ms per refresh", 1000.0 / period, period);
        else
            ImGui::TextDisabled("no vsync, median frame %.2f ms", period);
    }

    // fps, 1% low, the longest frame, stutter (with vsync of the shown frames: what the player sees)
    const FrameStatistics::Series& frames = vsync && sum.shown.samples > 0 ? sum.shown : sum.interval;
    if (frames.samples > 0)
        std::snprintf(text, sizeof(text), "%.0f fps", frames.mean > 0 ? 1000.0 / frames.mean : 0.0);
    else
        std::snprintf(text, sizeof(text), "-- fps");
    coloredText(kFrameColor, text);
    ImGui::SameLine(0, ImGui::GetFontSize());
    if (frames.lowValid)
        std::snprintf(text, sizeof(text), "1%% low %.0f", 1000.0 / frames.worst1Percent);
    else
        std::snprintf(text, sizeof(text), "1%% low --");
    ImGui::TextUnformatted(text);
    if (ImGui::IsItemHovered())
        ImGui::SetTooltip("1000 / the mean of the slowest 1%% of the frames (here %d of %d; from 100 frames on).%s",
                          frames.worstCount, frames.samples,
                          vsync ? "\nWith vsync of the shown frames: each interval rounded to whole refreshes." : "");
    ImGui::SameLine(0, ImGui::GetFontSize());
    std::snprintf(text, sizeof(text), "max %.1f ms", frames.max);
    ImGui::TextUnformatted(text);
    if (ImGui::IsItemHovered()) ImGui::SetTooltip("The longest frame in the window");
    ImGui::SameLine(0, ImGui::GetFontSize());
    if (!vsync && sum.alternating)
    {
        std::snprintf(text, sizeof(text), "uneven pacing %.1f / %.1f ms", sum.shortMs, sum.longMs);
        coloredText(kWarnColor, text);
        if (ImGui::IsItemHovered())
            ImGui::SetTooltip(
                "The frame intervals alternate between short and long (p99 change between neighbouring\n"
                "frames %.2f ms): the motion is uneven although the mean and the median look fine.",
                sum.pacingP99);
    }
    else
    {
        const int stutters = vsync ? sum.missedRefreshes : sum.longFrames;
        const double rate  = sum.seconds > 0 ? stutters / sum.seconds : 0.0;
        std::snprintf(text, sizeof(text), "%s %.1f/s", vsync ? "missed" : "long", rate);
        coloredText(rate > kStutterWarnPerSecond ? kWarnColor : ImGui::GetColorU32(ImGuiCol_TextDisabled), text);
        if (ImGui::IsItemHovered())
            ImGui::SetTooltip(
                "%d in the window: stutter the player notices. With vsync: the refreshes the frames missed\n"
                "(an interval of 2 refreshes is one). Without vsync: frames longer than 1.5 x the median\n"
                "(and the median + 1 ms). Frame pacing, the p99 change between neighbouring frames: %.2f ms.",
                stutters, sum.pacingP99);
    }

    // CPU and GPU busy: the name, a bar of the share of the frame, the value beside it (never over the fill)
    if (ImGui::BeginTable("##busy", 3, ImGuiTableFlags_SizingFixedFit))
    {
        const float em = ImGui::GetFontSize();
        ImGui::TableSetupColumn("name", ImGuiTableColumnFlags_WidthFixed, 2.6f * em);
        ImGui::TableSetupColumn("bar", ImGuiTableColumnFlags_WidthStretch);
        ImGui::TableSetupColumn("value", ImGuiTableColumnFlags_WidthFixed, 7.5f * em);
        auto row = [&](const char* name, double ms, ImU32 color, const char* tooltip)
        {
            ImGui::TableNextRow();
            ImGui::TableNextColumn();
            coloredText(color, name);
            if (ImGui::IsItemHovered()) ImGui::SetTooltip("%s", tooltip);
            ImGui::TableNextColumn();
            const float share = period > 0 ? float(ms / period) : 0.0f;
            const ImVec2 p0   = ImGui::GetCursorScreenPos();
            const float w = ImGui::GetContentRegionAvail().x, h = ImGui::GetTextLineHeight() * 0.6f;
            const float y  = p0.y + (ImGui::GetTextLineHeight() - h) / 2;
            ImDrawList* dl = ImGui::GetWindowDrawList();
            dl->AddRectFilled(ImVec2(p0.x, y), ImVec2(p0.x + w, y + h), ImGui::GetColorU32(ImGuiCol_FrameBg));
            dl->AddRectFilled(ImVec2(p0.x, y), ImVec2(p0.x + w * std::clamp(share, 0.0f, 1.0f), y + h), color);
            ImGui::Dummy(ImVec2(w, ImGui::GetTextLineHeight()));
            if (ImGui::IsItemHovered())
                ImGui::SetTooltip("%.0f%% of the %.2f ms %s", 100 * share, period, vsync ? "refresh" : "frame");
            ImGui::TableNextColumn();
            // Next to its bar (left-aligned)
            std::snprintf(text, sizeof(text), "%.2f ms  %.0f%%", ms, 100 * share);
            ImGui::TextUnformatted(text);
        };
        row("CPU", sum.work.median, kCpuColor,
            "CPU busy (median): input, world steps, extract, recording and submit.\n"
            "Without the waits for the GPU and the display.");
        row("GPU", sum.gpu.median, kGpuColor, "GPU busy (median, timestamps)");
        ImGui::EndTable();
    }
}

void EngineApp::perfTable()
{
    const FrameStatistics::Summary& sum = shown().summary;
    const bool vsync                    = renderScene && renderScene->vsync();
    char text[400];
    // ------------------------------------------------------------------------------------ The table
    if (ImGui::BeginTable("frame times", 5, ImGuiTableFlags_RowBg | ImGuiTableFlags_SizingStretchProp))
    {
        ImGui::TableSetupColumn("per frame (ms)", ImGuiTableColumnFlags_WidthStretch, 1.8f);
        for (const char* c : {"mean", "median", "p99", "max"})
            ImGui::TableSetupColumn(c, ImGuiTableColumnFlags_WidthStretch, 1.0f);
        ImGui::TableNextRow(ImGuiTableRowFlags_Headers);
        ImGui::TableNextColumn();
        ImGui::TableHeader("per frame (ms)");
        for (const char* c : {"mean", "median", "p99", "max"}) cellRight(c);
        auto row = [&](const char* name, ImU32 color, const FrameStatistics::Series& st, const char* tooltip)
        {
            ImGui::TableNextRow();
            ImGui::TableNextColumn();
            coloredText(color, name);
            if (ImGui::IsItemHovered()) ImGui::SetTooltip("%s", tooltip);
            for (double v : {st.mean, st.median, st.p99, st.max})
            {
                std::snprintf(text, sizeof(text), "%.2f", v);
                cellRight(text);
            }
        };
        if (vsync && sum.shown.samples > 0)
            row("shown frame", kFrameColor, sum.shown,
                "The frames as the display shows them: each for whole refreshes (a late frame and the\n"
                "catch-up frame after it, absorbed by the swap chain queue, miss no refresh). fps, 1% low and\n"
                "max above are of these.");
        row(vsync ? "frame interval (CPU)" : "frame interval", kFrameColor, sum.interval,
            "From one frame's start to the next one's on the CPU. With vsync it jitters around the\n"
            "refresh; the display shows every frame for whole refreshes (fps and 1% low above).");
        row("CPU busy", kCpuColor, sum.work, "The CPU time of the frame without the waits for the GPU and the display");
        std::snprintf(text, sizeof(text),
                      "The frame interval without the CPU busy time: idle time, not work. Its parts (means):\n"
                      "frame slot %.2f ms (the GPU still runs an earlier frame), image acquire %.2f ms,\n"
                      "present %.2f ms (with vsync the display paces the acquire or the present).",
                      sum.waitParts[0], sum.waitParts[1], sum.waitParts[2]);
        row("CPU wait", ImGui::GetColorU32(ImGuiCol_TextDisabled), sum.idle, text);
        row("GPU busy", kGpuColor, sum.gpu, "The GPU time of the frame (timestamps)");
        ImGui::EndTable();
    }
}

void EngineApp::perfGraph(float height)
{
    // Every frame of the window: the frame intervals above, the busy times below (own scale); the legend and the
    // reference lines in the gutter on the right, the scales on the time axis (nothing over the data)
    const FrameStatistics::Summary& sum = shown().summary;
    const bool vsync                    = renderScene && renderScene->vsync();
    const double period                 = verdictShown().period;
    const float frameScale              = float(std::max(2.2 * period, sum.interval.p99 * 1.2));
    std::vector<GraphLine> lines        = {{float(period), kRefColor, vsync ? "refresh" : "median"}};
    if (vsync) lines.push_back({float(2 * period), kWarnColor, "missed"});
    const float busyScale = float(std::max({sum.work.p99, sum.gpu.p99, 0.05}) * 1.5);
    // The spike of a freeze on a spike: marked
    const double mark = snapshot && snapshot->spike && freezeDetector.spike() ? freezeDetector.spike()->time : -1.0;
    frameGraph(shownFrames(), shown().graphSpan, frameScale, lines, busyScale, float(period), height, mark);
}

void EngineApp::perfSimulation()
{
    // The world step: its time, then the systems sorted by their mean time (where a slow system shows), the counters
    const FrameStatistics::Summary& sum = shown().summary;
    const json11::Json& report          = shown().stepReport;
    if (report.is_null())
    {
        ImGui::TextDisabled("no world steps in the window (paused)");
        return;
    }
    const int shownSteps = report["samples"].int_value();
    for (const auto& sc : report["scopes"].array_items())
        if (sc["scope"].string_value() == "step")
            ImGui::Text("step %s ms mean, %s ms p99", msText(sc["avg"].number_value()).c_str(),
                        msText(sc["p99"].number_value()).c_str());
    ImGui::SameLine();
    ImGui::TextDisabled("(%d steps at %.0f/s%s)", shownSteps, 1.0 / gameWorld->dt(),
                        shownSteps < sum.steps ? ", all the profile keeps" : "");
    struct Row
    {
        std::string phase, system;
        double avg, p99;
    };
    std::vector<Row> rows;
    for (const auto& sc : report["scopes"].array_items())
    {
        const std::string& path = sc["scope"].string_value();
        const size_t sys        = path.find("/system:");
        if (path.rfind("step/phase:", 0) != 0 || sys == std::string::npos) continue;
        rows.push_back(
            {path.substr(11, sys - 11), path.substr(sys + 8), sc["avg"].number_value(), sc["p99"].number_value()});
    }
    std::sort(rows.begin(), rows.end(), [](const Row& a, const Row& b) { return a.avg > b.avg; });
    if (rows.empty())
        ImGui::TextDisabled("no systems timed (WorldSetup::profiling off)");
    else if (ImGui::BeginTable("##systems", 4, ImGuiTableFlags_RowBg | ImGuiTableFlags_SizingStretchProp))
    {
        ImGui::TableSetupColumn("system", ImGuiTableColumnFlags_WidthStretch, 2.4f);
        ImGui::TableSetupColumn("phase", ImGuiTableColumnFlags_WidthStretch, 1.4f);
        ImGui::TableSetupColumn("mean ms", ImGuiTableColumnFlags_WidthStretch, 1.0f);
        ImGui::TableSetupColumn("p99 ms", ImGuiTableColumnFlags_WidthStretch, 1.0f);
        DebugUiStyle::headerRow({"system (slowest first)", "phase", "mean ms", "p99 ms"});
        for (const Row& r : rows)
        {
            ImGui::TableNextRow();
            ImGui::TableNextColumn();
            ImGui::TextUnformatted(r.system.c_str());
            ImGui::TableNextColumn();
            ImGui::TextDisabled("%s", r.phase.c_str());
            cellRight(msText(r.avg).c_str());
            cellRight(msText(r.p99).c_str());
        }
        ImGui::EndTable();
    }
    std::string counters;
    for (const auto& c : report["counters"].array_items())
    {
        char text[96];
        std::snprintf(text, sizeof(text), "%s%s %.0f", counters.empty() ? "" : ",  ",
                      c["counter"].string_value().c_str(), c["avg"].number_value());
        counters += text;
    }
    if (!counters.empty()) ImGui::TextWrapped("%s", counters.c_str());
}

void EngineApp::ensureShownStatistics()
{
    // Frozen (S19d): the snapshot is shown, the live numbers are not refreshed
    if (snapshot) return;
    if (!shownStatistics.valid || std::chrono::steady_clock::now() - shownStatistics.at >=
                                      std::chrono::duration<double>(kStatisticsRefreshSeconds))
        refreshShownStatistics();
}

void EngineApp::perfGpu()
{
    // The GPU sections of the frame (RenderScene's timestamps): median and p95 over the last 2 s of GPU frames
    if (!renderScene)
    {
        ImGui::TextDisabled("no device");
        return;
    }
    if (!ImGui::BeginTable("gpu sections", 3, ImGuiTableFlags_RowBg | ImGuiTableFlags_SizingStretchProp)) return;
    ImGui::TableSetupColumn("GPU section", ImGuiTableColumnFlags_WidthStretch, 2.0f);
    ImGui::TableSetupColumn("median ms", ImGuiTableColumnFlags_WidthStretch, 1.0f);
    ImGui::TableSetupColumn("p95 ms", ImGuiTableColumnFlags_WidthStretch, 1.0f);
    DebugUiStyle::headerRow({"GPU section", "median ms", "p95 ms"});
    // Frozen: the snapshot's rows
    for (const GpuRow& r : snapshot ? snapshot->gpu : gpuRows())
    {
        ImGui::TableNextRow();
        ImGui::TableNextColumn();
        coloredText(r.frame ? kGpuColor : ImGui::GetColorU32(ImGuiCol_Text), r.frame ? "GPU frame" : r.name.c_str());
        cellRight(msText(r.p50).c_str());
        cellRight(msText(r.p95).c_str());
    }
    ImGui::EndTable();
}

std::vector<EngineApp::GpuRow> EngineApp::gpuRows() const
{
    std::vector<GpuRow> rows;
    if (!renderScene) return rows;
    const int samples = 120;
    std::vector<int> ids{scopeGpuFrame};
    ids.insert(ids.end(), scopeGpuSections.begin(), scopeGpuSections.end());
    for (int id : ids)
    {
        const Profiler::Stats st = gpuProfiler.scopeStats(id, samples);
        rows.push_back(GpuRow{gpuScopeNames[size_t(id)], st.p50, st.p95, id == scopeGpuFrame});
    }
    return rows;
}

void EngineApp::performanceTab()
{
    // docs/engine_design.md §17.1: what matters at a glance first (what limits the frame rate, fps and stutter, CPU and
    // GPU busy, the graph of every frame of the window), statistics over a time window refreshed every
    // kStatisticsRefreshSeconds (numbers that change every frame cannot be read). The details start collapsed
    ensureShownStatistics();
    perfSummary();
    ImGui::Spacing();
    // The graph gets the height the collapsed sections leave (measured before them: expanding one scrolls the panel,
    // the graph keeps its size), at most 18 lines (the user's request after the S36 demo: on a tall panel each plot
    // took almost half the screen)
    {
        const float em      = ImGui::GetFontSize();
        const int sections  = 2 + ui->sectionCount(DebugTab::Performance) + (showEngineGpuSections() ? 1 : 0);
        const float reserve = float(sections + 2) * ImGui::GetFrameHeightWithSpacing();
        perfGraph(std::clamp(ImGui::GetContentRegionAvail().y - reserve, 9 * em, 18 * em));
    }
    // The window, copy and reset in one line under the graph (wrapped when the panel is narrow); S19d: the freeze
    const FrameStatistics::Summary& sum = shown().summary;
    auto sameLineIfFits                 = [](const char* next)
    {
        const float w = ImGui::CalcTextSize(next).x + 2 * ImGui::GetStyle().FramePadding.x;
        if (ImGui::GetContentRegionAvail().x > w + ImGui::GetStyle().ItemSpacing.x) ImGui::SameLine();
    };
    ImGui::AlignTextToFramePadding();
    ImGui::TextDisabled("window");
    ImGui::SameLine();
    ImGui::SetNextItemWidth(4.5f * ImGui::GetFontSize());
    const char* windows[] = {"3 s", "10 s", "30 s"};
    // Disabled while frozen: the step report of another window cannot be recomputed from the copy
    ImGui::BeginDisabled(profileFrozen());
    if (ImGui::Combo("##window", &statisticsWindowIndex, windows, 3)) shownStatistics.valid = false;
    ImGui::EndDisabled();
    if (ImGui::IsItemHovered(ImGuiHoveredFlags_AllowWhenDisabled))
        ImGui::SetTooltip("The time window of the numbers and the graph (now %.1f s, %d frames)%s", sum.seconds,
                          sum.interval.samples, profileFrozen() ? "\nFixed while frozen" : "");
    sameLineIfFits("reset");
    if (ImGui::SmallButton("reset")) clearFrameStatistics();
    if (ImGui::IsItemHovered()) ImGui::SetTooltip("Starts the statistics anew");
    sameLineIfFits("copy JSON");
    if (ImGui::SmallButton("copy JSON"))
    {
        if (snapshot)
            ImGui::SetClipboardText(McpServer::FormatJson(snapshot->profile, true).c_str());
        else
        {
            const ApiResult r = worldApi->call("get_profile", json11::Json::object{});
            ImGui::SetClipboardText((r.ok ? McpServer::FormatJson(r.value, true) : r.error).c_str());
        }
    }
    if (ImGui::IsItemHovered())
        ImGui::SetTooltip("Copies the get_profile answer (step, frame and GPU profiles) to the clipboard%s",
                          profileFrozen() ? "\n(frozen: the answer at the freeze)" : "");
    freezeControls();

    // The spike frame's report (open when there is one)
    if (freezeDetector.spike() && ui->section("performance/Spike", "Spike frame", true)) perfSpike();
    if (ui->section("performance/Frame times", "Frame timings", false)) perfTable();
    if (ui->section("performance/Simulation", "World step (systems)", false)) perfSimulation();
    // The engine's GPU sections only when no game section breaks the GPU down itself (the world prototype does)
    if (showEngineGpuSections() && ui->section("performance/GPU", "GPU sections", false)) perfGpu();
}

bool EngineApp::showEngineGpuSections() const
{
    return ui->sectionCount(DebugTab::Performance) == 0;
}

void EngineApp::barSummary(float width)
{
    // The bar's line (replaces PR #66's overlay): fps, frame, CPU and GPU busy, step; warnings; dropped from the right
    // when the bar is narrow (fps and the warnings stay)
    ensureShownStatistics();
    const FrameStatistics::Summary& sum   = shown().summary;
    const bool vsync                      = renderScene && renderScene->vsync();
    const FrameStatistics::Series& frames = vsync && sum.shown.samples > 0 ? sum.shown : sum.interval;
    const double stepMs                   = shown().stepMs;
    struct Item
    {
        std::string text;
        ImU32 color;
        int drop;  // drop order (higher: dropped first), 0: never
    };
    std::vector<Item> items;
    char text[96];
    const ImU32 normal = ImGui::GetColorU32(ImGuiCol_Text);
    if (frames.samples > 0)
        std::snprintf(text, sizeof(text), "%.0f fps", frames.mean > 0 ? 1000.0 / frames.mean : 0.0);
    else
        std::snprintf(text, sizeof(text), "-- fps");
    items.push_back({text, kFrameColor, 0});
    std::snprintf(text, sizeof(text), "CPU %.2f ms", sum.work.median);
    items.push_back({text, kCpuColor, 2});
    std::snprintf(text, sizeof(text), "GPU %.2f ms", sum.gpu.median);
    items.push_back({text, kGpuColor, 3});
    std::snprintf(text, sizeof(text), "step %.2f ms", stepMs);
    items.push_back({text, normal, 4});
    const int stutters = vsync ? sum.missedRefreshes : sum.longFrames;
    if (sum.seconds > 0 && stutters / sum.seconds > kStutterWarnPerSecond)
    {
        std::snprintf(text, sizeof(text), "%s %.1f/s", vsync ? "missed" : "long", stutters / sum.seconds);
        items.push_back({text, kWarnColor, 0});
    }
    if (shown().droppedSteps) items.push_back({"dropped steps", kWarnColor, 0});
    double runningFor     = 0;
    const std::string mcp = callLog ? callLog->longestRunning(&runningFor) : std::string();
    if (!mcp.empty() && runningFor > McpCallLog::kRunningSeconds)
        items.push_back({"MCP: " + mcp, DebugUiStyle::kMcp, 0});

    // Each number item at least as wide as its widest value, so the right-aligned items do not move
    const float gap = ImGui::GetFontSize();
    auto itemWidth  = [](const Item& i)
    {
        float w = ImGui::CalcTextSize(i.text.c_str()).x;
        if (i.drop > 0 || i.color == kFrameColor) w = std::max(w, ImGui::CalcTextSize("GPU 00.00 ms").x * 0.8f);
        return w;
    };
    auto total = [&]()
    {
        float w = 0;
        for (const Item& i : items) w += itemWidth(i) + gap;
        return w - gap;
    };
    // The pause button before the numbers, in every tab (the user's request after the S36 demo; before, only a PAUSED
    // button while paused): "pause" while running, the red "PAUSED (Pause)" while paused (a click resumes)
    const bool paused         = gameWorld->isPaused();
    const char* pausedL       = paused ? "PAUSED (Pause)" : "pause";
    const float pausedW       = ImGui::CalcTextSize(pausedL).x + 2 * ImGui::GetStyle().FramePadding.x + gap;
    const float frozenReserve = profileFrozen() ? 6 * ImGui::GetFontSize() : 0.0f;
    for (int drop = 4; drop >= 1 && total() + pausedW + frozenReserve > width; --drop)
        items.erase(std::remove_if(items.begin(), items.end(), [&](const Item& i) { return i.drop == drop; }),
                    items.end());
    // S19d: FROZEN (the Performance tab shows a snapshot); a click makes it live
    const char* frozenL = "FROZEN";
    const float frozenW =
        profileFrozen() ? ImGui::CalcTextSize(frozenL).x + 2 * ImGui::GetStyle().FramePadding.x + gap : 0.0f;
    const float w = total() + pausedW + frozenW;
    ImGui::SetCursorPosX(ImGui::GetCursorPosX() + std::max(width - w, 0.0f));
    // The click unfreezes at the end of the bar: the tooltip and the summary below still read the snapshot (sum and
    // frames may refer into it)
    bool unfreezeClicked = false;
    if (profileFrozen())
    {
        ImGui::PushStyleColor(ImGuiCol_Button, IM_COL32(150, 60, 50, 255));
        if (ImGui::Button(frozenL)) unfreezeClicked = true;
        ImGui::PopStyleColor();
        if (ui) ui->markItem("bar/frozen");
        if (ImGui::IsItemHovered())
            ImGui::SetTooltip(
                "The Performance tab's numbers are frozen%s (the profiles keep recording): click for live",
                snapshot->spike ? " on a spike" : "");
        ImGui::SameLine(0, gap);
    }
    if (paused) ImGui::PushStyleColor(ImGuiCol_Button, IM_COL32(150, 60, 50, 255));
    if (ImGui::Button(pausedL))
    {
        const char* tool = paused ? "resume" : "pause";
        queueBetweenSteps([this, tool]() { worldApi->call(tool, json11::Json::object{}); });
    }
    if (paused) ImGui::PopStyleColor();
    if (ui) ui->markItem("bar/pause");
    if (ImGui::IsItemHovered())
        ImGui::SetTooltip(paused ? "The world is paused: click or press Pause to resume"
                                 : "Pauses the world (the Pause key does the same)");
    ImGui::SameLine(0, gap);
    ImGui::BeginGroup();
    for (size_t i = 0; i < items.size(); ++i)
    {
        if (i > 0) ImGui::SameLine(0, gap);
        ImGui::AlignTextToFramePadding();
        // Right-aligned in its fixed width
        const float pad = itemWidth(items[i]) - ImGui::CalcTextSize(items[i].text.c_str()).x;
        if (pad > 0) ImGui::SetCursorPosX(ImGui::GetCursorPosX() + pad);
        coloredText(items[i].color, items[i].text.c_str());
    }
    ImGui::EndGroup();
    if (ImGui::IsItemHovered())
    {
        std::string tip = vsync && shown().periodMs > 0
                              ? "vsync " + std::to_string(int(1000.0 / shown().periodMs + 0.5)) + " Hz\n"
                              : std::string("no vsync\n");
        if (frames.lowValid)
        {
            std::snprintf(text, sizeof(text), "1%% low %.0f fps\n", 1000.0 / frames.worst1Percent);
            tip += text;
        }
        std::snprintf(text, sizeof(text), "max frame %.1f ms\nmedians over %.0f s; click: Performance (F2)", frames.max,
                      kStatisticsWindows[size_t(statisticsWindowIndex)]);
        tip += text;
        ImGui::SetTooltip("%s", tip.c_str());
    }
    if (ImGui::IsItemClicked()) ui->select(DebugUi::kSummaryTab);
    if (unfreezeClicked) unfreezeProfile();
}

void EngineApp::togglePause()
{
    // The state when it runs (two toggles in one frame cancel out)
    queueBetweenSteps([this]() { worldApi->call(gameWorld->isPaused() ? "resume" : "pause", json11::Json::object{}); });
}

void EngineApp::streamingSection()
{
    const World& w = *gameWorld;
    if (!w.streaming())
    {
        ImGui::TextDisabled("streaming is off (WorldConfig::streaming): every entity is simulated");
        return;
    }
    gameWorld->simulationSet().countSimulated();
    const ChunkResidency& r = w.residency();
    const StreamingStats& s = r.stats();
    if (DebugUiStyle::beginProperties("##streaming"))
    {
        DebugUiStyle::property("mode");
        ImGui::Text("%s, %d jobs at most", w.streamingSettings().synchronous ? "synchronous" : "asynchronous",
                    w.streamingSettings().maxInFlight);
        DebugUiStyle::property("chunks");
        ImGui::Text("%d resident, %d requested, %d jobs, %d queued", s.residentChunks, s.requestedChunks, s.pendingJobs,
                    s.queuedChunks);
        DebugUiStyle::property("stalls");
        ImGui::Text("%llu steps (%d of the last 600), %d players now", (unsigned long long)s.streamingStalls,
                    r.recentStalls(), r.stalledPlayers());
        if (ImGui::IsItemHovered())
            ImGui::SetTooltip("Steps in which a player stood on a chunk that was not resident (its mover held)");
        DebugUiStyle::property("islands");
        if (w.isHost())
            ImGui::Text("%d (limit %d%s)", s.islands, w.worldConfig().maxSimulationIslands,
                        w.worldConfig().hardIslandLimit ? ", hard" : "");
        else
            ImGui::TextDisabled("host only");
        DebugUiStyle::property("simulated");
        ImGui::Text("%d of %u entities", s.simulated, w.registry().aliveCount());
        DebugUiStyle::property("time");
        ImGui::Text("streaming %.2f ms, simulation %.2f ms", s.lastStreamingMs, s.lastSimulationMs);
        DebugUiStyle::property("resident bytes");
        ImGui::Text("%.1f MB", double(s.residentBytes) / (1 << 20));
        DebugUiStyle::property("results");
        ImGui::Text("%llu applied, %llu dropped, %llu after an edit", (unsigned long long)s.applied,
                    (unsigned long long)s.resultsDropped, (unsigned long long)s.appliedAfterModification);
        DebugUiStyle::endProperties();
    }
    // Per space with a centre: the requested / resident / pending chunks
    std::map<SpaceId, std::array<int, 4>> perSpace;  // centres, requested, resident, pending
    for (const StreamingCentre& c : r.centres()) perSpace[c.space][0]++;
    for (const ChunkStatus& c : r.chunkStatuses())
    {
        if (!perSpace.count(c.chunk.space)) continue;
        std::array<int, 4>& n = perSpace[c.chunk.space];
        n[1] += c.requested ? 1 : 0;
        n[2] += c.state == ChunkState::Resident ? 1 : 0;
        n[3] += c.state == ChunkState::Requested ? 1 : 0;
    }
    if (!perSpace.empty() &&
        ImGui::BeginTable("##streamingSpaces", 5, ImGuiTableFlags_SizingFixedFit | ImGuiTableFlags_RowBg))
    {
        for (const char* h : {"space", "centres", "requested", "resident", "pending"}) ImGui::TableSetupColumn(h);
        ImGui::TableHeadersRow();
        for (const auto& [space, n] : perSpace)
        {
            ImGui::TableNextRow();
            ImGui::TableNextColumn();
            ImGui::Text("%d '%s'", int(space), w.spaceTemplate(space).name.c_str());
            for (int v : n)
            {
                ImGui::TableNextColumn();
                ImGui::Text("%d", v);
            }
        }
        ImGui::EndTable();
    }
}

void EngineApp::farContentSection()
{
    World& w                        = *gameWorld;
    const FarContentSystem& f       = w.farContent();
    const FarContentSystem::Stats s = f.stats();
    const bool served               = view.space < w.spaceCount() && f.servesSpace(view.space);
    if (!served) ImGui::TextDisabled("not drawn in the camera's space (farLevels 0, a streaming client or disabled)");
    if (DebugUiStyle::beginProperties("##far"))
    {
        DebugUiStyle::property("nodes");
        std::string levels;
        for (int l = 0; l < kMaxFarLevels; ++l)
            if (s.nodesPerLevel[size_t(l)] > 0)
                levels += (levels.empty() ? "" : ", ") + std::string("L") + std::to_string(l) + " " +
                          std::to_string(s.nodesPerLevel[size_t(l)]);
        ImGui::Text("%s", levels.empty() ? "none" : levels.c_str());
        DebugUiStyle::property("resident instances");
        ImGui::Text("%.2f M (cap %.2f M)", double(s.residentInstances) / 1e6, double(f.effectiveCap()) / 1e6);
        DebugUiStyle::property("desired / pending");
        ImGui::Text("%llu desired, %d pending (max %d)", (unsigned long long)s.desiredNodes, f.pendingRequests(),
                    s.maxPending);
        DebugUiStyle::property("builds");
        ImGui::Text("%llu (%.0f ms of pool time), %llu memory hits, %llu disk hits", (unsigned long long)s.builds,
                    s.buildMs, (unsigned long long)s.memoryHits, (unsigned long long)s.diskHits);
        DebugUiStyle::property("swaps");
        ImGui::Text("%llu (%llu late), %llu rebuilds, %llu dropped", (unsigned long long)s.swaps,
                    (unsigned long long)s.lateSwaps, (unsigned long long)s.rebuilds,
                    (unsigned long long)s.resultsDropped);
        if (renderScene)
        {
            const Vulkan::RenderStatistics& r = renderScene->statistics();
            DebugUiStyle::property("drawn far instances");
            ImGui::Text("%u (%u in a fade band)", r.farInstances, r.farFaded);
        }
        DebugUiStyle::endProperties();
    }
    // The settings (runtime, not saved): a change selects every node again
    const FarContentSettings before = f.settings();
    FarContentSettings settings     = before;
    bool changed                    = false;
    if (DebugUiStyle::beginProperties("##farSettings"))
    {
        DebugUiStyle::property("enabled");
        changed |= ImGui::Checkbox("##far enabled", &settings.enabled);
        DebugUiStyle::property("full distance D0");
        float d0 = float(settings.fullDistance);
        // AlwaysClamp: a value typed with Ctrl+Click stays in range (CodeRabbit #97: a typed level ratio of 1 reached
        // setSettings, which exits on it)
        const ImGuiSliderFlags clamp = ImGuiSliderFlags_AlwaysClamp;
        if (ImGui::DragFloat("##far d0", &d0, 10, 0, 100000, d0 == 0 ? "the template's fullRadius" : "%.0f m", clamp))
        {
            settings.fullDistance = std::max(0.0f, d0);
            changed               = true;
        }
        DebugUiStyle::property("level ratio");
        float ratio = float(settings.levelRatio);
        if (ImGui::SliderFloat("##far ratio", &ratio, 1.05f, 2.0f, "%.2f", clamp))
        {
            settings.levelRatio = ratio;
            changed             = true;
        }
        if (ImGui::IsItemHovered())
            ImGui::SetTooltip("An instance of importance level L is drawn up to D0 * ratio^L (smaller: thinner)");
        DebugUiStyle::property("view distance");
        float viewDistance = float(settings.viewDistance);
        if (ImGui::DragFloat("##far view", &viewDistance, 100, 100, 100000, "%.0f m", clamp))
        {
            settings.viewDistance = std::max(100.0f, viewDistance);
            changed               = true;
        }
        DebugUiStyle::property("min pixels");
        changed |= ImGui::SliderFloat("##far px", &settings.render.minPixels, 0, 8, "%.2f px", clamp);
        DebugUiStyle::property("size compensation");
        changed |= ImGui::SliderFloat("##far comp", &settings.render.compensationStrength, 0, 3, "%.2f", clamp);
        DebugUiStyle::property("node bounds");
        ImGui::Checkbox("##far bounds", &farNodeBounds);
        if (ImGui::IsItemHovered()) ImGui::SetTooltip("Draws the installed far nodes' squares, coloured by level");
        DebugUiStyle::endProperties();
    }
    // Applied between steps: only the fields this frame's UI changed, onto the settings current then (CodeRabbit #97:
    // the whole snapshot reverted a change an MCP call made in the poll before the queue ran)
    if (changed)
        queueBetweenSteps(
            [this, before, settings]()
            {
                FarContentSettings now = gameWorld->farContent().settings();
                if (settings.enabled != before.enabled) now.enabled = settings.enabled;
                if (settings.fullDistance != before.fullDistance) now.fullDistance = settings.fullDistance;
                if (settings.levelRatio != before.levelRatio) now.levelRatio = settings.levelRatio;
                if (settings.viewDistance != before.viewDistance) now.viewDistance = settings.viewDistance;
                if (settings.render.minPixels != before.render.minPixels)
                    now.render.minPixels = settings.render.minPixels;
                if (settings.render.compensationStrength != before.render.compensationStrength)
                    now.render.compensationStrength = settings.render.compensationStrength;
                gameWorld->setFarContentSettings(now);
            });
    // S27c: the impostors (the scene's atlas and bakes, the sink's file reads) and the debug tint per frame
    if (renderScene && sink && DebugUiStyle::beginProperties("##impostors"))
    {
        const Vulkan::ImpostorStatistics& is = renderScene->impostorStatistics();
        const ImpostorLoadStats& ls          = sink->impostorLoads();
        DebugUiStyle::property("impostors");
        ImGui::Text("%u of %u meshes ready, %u pending (%u reading)", is.ready, is.meshes, is.pending, is.deferred);
        DebugUiStyle::property("atlas layers");
        ImGui::Text("%u of %u", is.layers, is.layerCapacity);
        DebugUiStyle::property("files");
        ImGui::Text("%llu loaded, %llu missing, %llu stale, %llu invalid", (unsigned long long)ls.loaded,
                    (unsigned long long)ls.missing, (unsigned long long)ls.stale, (unsigned long long)ls.invalid);
        DebugUiStyle::property("run-time bakes");
        ImGui::Text("%llu (%llu failed)", (unsigned long long)is.bakes, (unsigned long long)is.failedBakes);
        if (is.bakes > 0 && ImGui::IsItemHovered()) ImGui::SetTooltip("run --bake-impostors to write the files");
        DebugUiStyle::property("drawn impostors");
        ImGui::Text("%u", renderScene->statistics().instancesPerLod[Vulkan::kImpostorLod]);
        DebugUiStyle::property("frame tint");
        bool tint = renderScene->impostorDebug();
        if (ImGui::Checkbox("##impostor tint", &tint)) renderScene->setImpostorDebug(tint);
        if (ImGui::IsItemHovered()) ImGui::SetTooltip("Tints each impostor pixel by its frame of the largest weight");
        DebugUiStyle::endProperties();
    }
}

void EngineApp::drawFarNodeBounds()
{
    if (!renderScene || !gameWorld) return;
    const World& w = *gameWorld;
    // One colour per level (sRGB display colours)
    static const vec3 colors[] = {vec3(1, 1, 1),       vec3(1, 0.3f, 0.3f),   vec3(1, 0.7f, 0.2f), vec3(1, 1, 0.2f),
                                  vec3(0.3f, 1, 0.3f), vec3(0.2f, 1, 1),      vec3(0.3f, 0.5f, 1), vec3(0.7f, 0.3f, 1),
                                  vec3(1, 0.3f, 1),    vec3(0.6f, 0.6f, 0.6f)};
    for (const RegionId& n : w.farContent().installedNodes())
    {
        if (n.space != view.space) continue;
        const double size = std::ldexp(chunkSize, n.level);
        const double x0 = n.x * size, z0 = n.z * size;
        // Slightly inside the square (neighbours' outlines stay apart), on the terrain at the corners plus 2 m
        const double inset          = std::min(4.0, size * 0.02);
        const std::array<Vec3, 4> c = {Vec3(x0 + inset, 0, z0 + inset), Vec3(x0 + size - inset, 0, z0 + inset),
                                       Vec3(x0 + size - inset, 0, z0 + size - inset),
                                       Vec3(x0 + inset, 0, z0 + size - inset)};
        std::array<Vec3, 4> p;
        for (int i = 0; i < 4; ++i)
            p[size_t(i)] = Vec3(c[size_t(i)].x(), w.terrainHeight(n.space, c[size_t(i)].x(), c[size_t(i)].z()) + 2,
                                c[size_t(i)].z());
        const vec3 color = colors[std::min<int>(n.level, 9)];
        for (int i = 0; i < 4; ++i) renderScene->debugLines().addLine(p[size_t(i)], p[size_t(i + 1) % 4], color);
    }
}

void EngineApp::engineTab()
{
    World& w = *gameWorld;
    if (ui->section("engine/Simulation", "Simulation"))
    {
        // Pause, step and time scale change the world: queued, applied between steps (after the next poll)
        if (ImGui::SmallButton(w.isPaused() ? "resume" : "pause")) togglePause();
        if (ImGui::IsItemHovered()) ImGui::SetTooltip("Pause key");
        ImGui::SameLine();
        if (ImGui::SmallButton("step 1"))
            queueBetweenSteps([this]() { worldApi->call("step", json11::Json::object{{"n", 1}}); });
        ImGui::SameLine();
        if (ImGui::SmallButton("step 10"))
            queueBetweenSteps([this]() { worldApi->call("step", json11::Json::object{{"n", 10}}); });
        if (DebugUiStyle::beginProperties("##simulation"))
        {
            DebugUiStyle::property(coop() ? "world (client)" : "world");
            ImGui::Text("%s", w.isPaused() ? "paused" : "running");
            DebugUiStyle::property("step");
            ImGui::Text("%llu  (%.0f steps/s)", (unsigned long long)w.stepIndex(), 1.0 / w.dt());
            DebugUiStyle::property("time scale");
            float scale = float(w.timeScale());
            if (ImGui::SliderFloat("##time scale", &scale, 0.1f, 4.0f, "%.2f", ImGuiSliderFlags_Logarithmic))
                queueBetweenSteps([this, scale]()
                                  { worldApi->call("time_scale", json11::Json::object{{"scale", double(scale)}}); });
            DebugUiStyle::property("dropped steps");
            ImGui::Text("%llu", (unsigned long long)w.droppedSteps());
            DebugUiStyle::property("entities");
            ImGui::Text("%u", w.registry().aliveCount());
            DebugUiStyle::endProperties();
        }
    }
    // S26c: the world threads and the levels of every phase's schedule (read-only): a level of two or more declared
    // systems runs concurrently with more than 1 thread; an exclusive system is a level of its own
    if (ui->section("engine/Systems", "Systems", false))
    {
        const bool concurrent = w.parallelSchedule() && w.workerThreads() > 1;
        ImGui::Text("world threads %d, %s", w.workerThreads(),
                    concurrent ? "parallel schedule" : (w.parallelSchedule() ? "serial (1 thread)" : "serial order"));
        if (ImGui::BeginTable("##schedule", 2, ImGuiTableFlags_RowBg | ImGuiTableFlags_SizingStretchProp))
        {
            ImGui::TableSetupColumn("phase", ImGuiTableColumnFlags_WidthStretch, 1.0f);
            ImGui::TableSetupColumn("levels", ImGuiTableColumnFlags_WidthStretch, 4.0f);
            DebugUiStyle::headerRow({"phase", "levels ([declared, concurrent] or exclusive)"});
            for (int p = kFirstPhase; p <= kLastPhase; ++p)
            {
                const PhaseSchedule& schedule = w.schedule(Phase(p));
                if (schedule.levels.empty()) continue;
                const auto& list = w.systemList().systems(Phase(p));
                std::string text;
                for (const ScheduleLevel& level : schedule.levels)
                {
                    if (!text.empty()) text += "  ";
                    if (!level.exclusive) text += "[";
                    for (size_t k = 0; k < level.systems.size(); ++k)
                        text += (k ? ", " : "") + list[level.systems[k]].name;
                    if (!level.exclusive) text += "]";
                }
                ImGui::TableNextRow();
                ImGui::TableNextColumn();
                ImGui::TextDisabled("%s", phaseName(Phase(p)));
                ImGui::TableNextColumn();
                ImGui::TextWrapped("%s", text.c_str());
            }
            ImGui::EndTable();
        }
    }
    if (renderScene && ui->section("engine/Rendering", "Rendering"))
    {
        if (DebugUiStyle::beginProperties("##rendering"))
        {
            // The tone map and exposure of the frame (R-MECH-1; applied from the next frame)
            DebugUiStyle::property("tone map");
            int toneMap                = int(renderScene->parameters().toneMap);
            const char* toneMapNames[] = {"clay (identity)", "ACES"};
            if (ImGui::Combo("##tone map", &toneMap, toneMapNames, 2))
                renderScene->setToneMap(Vulkan::ToneMap(toneMap));
            // The exposure multiplier acts only on the ACES tone map (the range of --exposure); a multiplier on top of
            // the EV100 exposure of the Lighting tab (S36, UI rating round 1 of F5, finding 5: two "exposure" values on
            // two tabs)
            DebugUiStyle::property("exposure multiplier");
            float exposure = renderScene->parameters().exposure;
            ImGui::BeginDisabled(renderScene->parameters().toneMap == Vulkan::ToneMap::Identity);
            if (ImGui::SliderFloat("##exposure", &exposure, 1.0f / 1024, 1024, "%.3f", ImGuiSliderFlags_Logarithmic))
                renderScene->setExposure(exposure);
            ImGui::EndDisabled();
            if (ImGui::IsItemHovered(ImGuiHoveredFlags_AllowWhenDisabled))
                ImGui::SetTooltip("A multiplier on the EV100 exposure of F5 Lighting > Exposure (ACES only)");
            DebugUiStyle::endProperties();
        }
        // What cannot be changed at runtime, in one line
        ImGui::TextDisabled("vsync %s, %dx MSAA, %d x %d", renderScene->vsync() ? "on" : "off",
                            renderScene->parameters().msaaSamples, int(renderScene->size()(0)),
                            int(renderScene->size()(1)));
    }
    // The terrain (S20): streaming per level, requests, uploads, memory, the stream time of complete points
    if (ui->section("engine/Terrain", "Terrain", false))
    {
        const TerrainSystem& terrain  = w.terrain();
        const TerrainSystem::Stats& t = terrain.stats();
        double gpuMb = 0, cpuMb = double(t.cpuBytes) / (1 << 20);
        if (renderScene)
        {
            gpuMb = double(renderScene->terrainAtlasStats().memory.gpuBytes()) / (1 << 20);
            cpuMb += double(renderScene->terrainAtlasStats().memory.cpuBytes()) / (1 << 20);
        }
        if (DebugUiStyle::beginProperties("##terrain"))
        {
            DebugUiStyle::property("requests / uploads");
            ImGui::Text("%d pending, %d tiles sent last frame", t.pending, t.uploadsLastUpdate);
            DebugUiStyle::property("upload bytes pending");
            ImGui::Text("%.0f", double(terrain.terrainUploadsPending()));
            DebugUiStyle::property("memory");
            ImGui::Text("CPU %.1f MB, GPU %.1f MB", cpuMb, gpuMb);
            DebugUiStyle::property("stream time");
            ImGui::Text("%.2f ms (last completeView %.2f ms)", streamMs, t.lastCompleteMs);
            DebugUiStyle::property("readiness at 256 m");
            ImGui::Text("%.3f", terrain.readiness(view.space, view.position, 256));
            // S21: the camera's space and a running load
            DebugUiStyle::property("camera space");
            ImGui::Text("%d '%s'", int(view.space),
                        view.space < w.spaceCount() ? w.spaceTemplate(view.space).name.c_str() : "?");
            DebugUiStyle::property("loading");
            if (loading)
                ImGui::Text("space %d, %.0f %%, %llu frames", int(loading->space), loading->progress * 100,
                            (unsigned long long)loading->frames);
            else
                ImGui::Text("no");
            DebugUiStyle::property("grass masks");
            ImGui::Text("%d desired, %d sent", t.masksDesired, t.masksSent);
            if (renderScene)
            {
                DebugUiStyle::property("patches ignored");
                ImGui::Text("%llu", (unsigned long long)renderScene->terrainAtlasStats().patchesIgnored);
            }
            DebugUiStyle::endProperties();
        }
        if (ImGui::BeginTable("##terrainLevels", 6, ImGuiTableFlags_SizingFixedFit | ImGuiTableFlags_RowBg))
        {
            for (const char* h : {"level", "desired", "truncated", "resident", "sent", "nodes"})
                ImGui::TableSetupColumn(h);
            ImGui::TableHeadersRow();
            const Vulkan::TerrainPass::Stats* pass = renderScene ? &renderScene->terrainPassStats() : nullptr;
            for (int k = 0; k < 8; ++k)
            {
                const auto& l   = t.levels[size_t(k)];
                const int nodes = pass ? pass->nodesPerLevel[size_t(k)] : 0;
                if (l.desired + l.resident + l.sent + nodes == 0) continue;
                ImGui::TableNextRow();
                for (int v : {k, l.desired, l.truncated, l.resident, l.sent, nodes})
                {
                    ImGui::TableNextColumn();
                    ImGui::Text("%d", v);
                }
            }
            ImGui::EndTable();
        }
    }
    // S24: the resident chunk set of this world (its streaming centres), stalls, islands, Simulated
    if (ui->section("engine/Streaming", "Streaming", false)) streamingSection();
    // S27a: the far nodes of the view
    if (ui->section("engine/Far", "Far content", false)) farContentSection();
    // S25: the save directory in one line (commit, in flight, last error)
    {
        const World& sw = startWorld();
        if (sw.hasSaveDirectory())
        {
            const SaveStatus st = sw.saveStatus();
            ImGui::Text("save: commit %llu, in flight %llu%s%s", (unsigned long long)st.committed,
                        (unsigned long long)st.inFlight, st.lastError.empty() ? "" : ", error: ", st.lastError.c_str());
        }
        else
            ImGui::TextDisabled("save: no save directory (--save <dir>)");
    }
    // S28a: the physics in one line (bodies, S29a characters, Jolt systems, colliders, contacts, the last physics step)
    {
        const PhysicsStats& ps = gameWorld->physics().stats();
        // Two lines, so the panel's default width shows every count (CodeRabbit)
        ImGui::Text(
            "physics: %u bodies (%u active, %u frozen, %u held), %u characters (%llu holds), %u proxies, %llu "
            "pushes",
            ps.bodies, ps.active, ps.frozen, ps.held, ps.characters, (unsigned long long)ps.characterHolds, ps.proxies,
            (unsigned long long)(ps.pushesSent + ps.pushesApplied));
        ImGui::Text("  %u spaces, %u terrain colliders, %u cells, %llu contacts, %.2f ms", ps.spaces,
                    ps.terrainColliders, ps.cells, (unsigned long long)ps.contacts, ps.stepMs);
        if (ps.overflows > 0)
        {
            ImGui::SameLine();
            ImGui::TextColored(ImVec4(1, 0.4f, 0.3f, 1), "%llu overflows", (unsigned long long)ps.overflows);
        }
    }
    if (ui->section("engine/Camera", "Camera and input", false))
    {
        // S19d: the camera tools. The command is a plain set_camera console line (notes, chat, the console); paste
        // and the inputs run set_camera through callLocal (logged, takes the hold like an agent's call)
        auto setCamera = [this](const json11::Json& args)
        {
            cameraToolError.clear();
            server->callLocal("set_camera", args,
                              [this](McpServer::ToolResult r)
                              {
                                  if (r.isError && !r.content.empty())
                                      cameraToolError = r.content[0]["text"].string_value();
                              });
        };
        if (ImGui::SmallButton("copy camera")) ImGui::SetClipboardText(cameraCommand(view).c_str());
        ui->markItem("engine/copy camera");
        if (ImGui::IsItemHovered())
            ImGui::SetTooltip(
                "Copies the view as a set_camera console line:\n%s\nRun it in the console, or paste it here, to "
                "restore the view.\nset_camera has no roll: a rolled view (a chase camera) restores the position and "
                "the forward direction only; at pitch +-90 the yaw is arbitrary",
                cameraCommand(view).c_str());
        ImGui::SameLine();
        if (ImGui::SmallButton("copy JSON##camera")) ImGui::SetClipboardText(cameraArguments(view).dump().c_str());
        if (ImGui::IsItemHovered()) ImGui::SetTooltip("Copies the set_camera arguments as JSON");
        ImGui::SameLine();
        if (ImGui::SmallButton("paste camera"))
        {
            json11::Json args;
            const char* clip = ImGui::GetClipboardText();
            if (parseCameraCommand(clip ? clip : "", args, cameraToolError)) setCamera(args);
        }
        ui->markItem("engine/paste camera");
        if (ImGui::IsItemHovered())
            ImGui::SetTooltip("Runs the set_camera line (or JSON) on the clipboard; takes the camera hold");
        if (cameraHeld)
        {
            ImGui::SameLine();
            if (ImGui::SmallButton("release")) setCamera(json11::Json::object{{"release", true}});
            if (ImGui::IsItemHovered())
                ImGui::SetTooltip("Gives the camera back to the game (set_camera release=true)");
        }
        if (!cameraToolError.empty()) coloredText(DebugUiStyle::kError, cameraToolError.c_str());
        if (DebugUiStyle::beginProperties("##camera"))
        {
            double yaw = 0, pitch = 0;
            yawPitchFromDirection(view.rotation * Vec3(0, 0, -1), yaw, pitch);
            // The inputs: a committed value runs set_camera; the buffer is kept while a widget is active
            DebugUiStyle::property("position");
            ImGui::SetNextItemWidth(-1);
            if (!cameraPositionActive)
                for (int i = 0; i < 3; ++i) cameraPositionBuffer[size_t(i)] = view.position(i);
            ImGui::InputScalarN("##camera position", ImGuiDataType_Double, cameraPositionBuffer.data(), 3, nullptr,
                                nullptr, "%.3f");
            cameraPositionActive = ImGui::IsItemActive();
            if (ImGui::IsItemDeactivatedAfterEdit())
                setCamera(json11::Json::object{
                    {"position",
                     json11::Json::array{cameraPositionBuffer[0], cameraPositionBuffer[1], cameraPositionBuffer[2]}}});
            DebugUiStyle::property("yaw / pitch (deg)");
            ImGui::SetNextItemWidth(-1);
            if (!cameraAnglesActive) cameraAnglesBuffer = {yaw, pitch};
            ImGui::InputScalarN("##camera angles", ImGuiDataType_Double, cameraAnglesBuffer.data(), 2, nullptr, nullptr,
                                "%.2f");
            cameraAnglesActive = ImGui::IsItemActive();
            if (ImGui::IsItemDeactivatedAfterEdit())
                setCamera(json11::Json::object{{"yaw_deg", cameraAnglesBuffer[0]},
                                               {"pitch_deg", std::clamp(cameraAnglesBuffer[1], -90.0, 90.0)}});
            DebugUiStyle::property("field of view");
            ImGui::Text("%.1f deg", view.fovy * 180 / 3.14159265358979323846);
            if (ImGui::IsItemHovered()) ImGui::SetTooltip("A game setting (read-only)");
            DebugUiStyle::property("held by a tool");
            ImGui::Text("%s", cameraHeld ? "yes (set_camera release=true)" : "no");
            DebugUiStyle::property("local player");
            if (localPlayerEntity.valid())
                ImGui::Text("entity %u", localPlayerEntity.index);
            else
                ImGui::Text("none (free camera)");
            DebugUiStyle::property("move");
            const Vec2 m = inputMap.move();
            ImGui::Text("%.2f  %.2f", m.x(), m.y());
            DebugUiStyle::property("held buttons");
            ImGui::Text("0x%x", inputMap.heldBits());
            DebugUiStyle::endProperties();
        }
    }
}

// ---- S19d: profile freeze ------------------------------------------------------------------------------------------

void EngineApp::freezeProfile(bool spike)
{
    // The newest live numbers, then the copy (the FrameStatistics deques once per freeze)
    snapshot.reset();
    refreshShownStatistics();
    ProfileSnapshot s;
    s.stats           = frameStats;
    s.shown           = shownStatistics;
    s.verdict         = shownVerdict;
    s.gpu             = gpuRows();
    const ApiResult r = worldApi->call("get_profile", json11::Json::object{});
    s.profile         = r.ok ? r.value : json11::Json(r.error);
    s.spike           = spike && freezeDetector.spike().has_value();
    snapshot          = std::move(s);
    if (snapshot->spike)
    {
        // One app line per freeze on a spike: the interval and the top-level scopes
        const ProfileFreeze::Spike& sp = *freezeDetector.spike();
        std::string scopes;
        for (const auto& sc : sp.report["frame"]["scopes"].array_items())
        {
            const std::string& path = sc["scope"].string_value();
            if (path.rfind("frame/", 0) != 0 || path.find('/', 6) != std::string::npos) continue;
            char text[96];
            std::snprintf(text, sizeof(text), "%s%s %.2f ms", scopes.empty() ? "" : ", ", path.c_str() + 6,
                          sc["avg"].number_value());
            scopes += text;
        }
        SAIGA_LOG("app", "profile frozen on a spike: frame interval %.2f ms (threshold %.2f ms; %s)", sp.intervalMs,
                  sp.thresholdMs, scopes.empty() ? "no frame scopes" : scopes.c_str());
    }
}

void EngineApp::unfreezeProfile()
{
    snapshot.reset();
    freezeDetector.arm(false);
    shownStatistics.valid = false;
}

json11::Json EngineApp::profileFreezeJson() const
{
    const ProfileFreeze::Settings& st = freezeDetector.settings;
    json11::Json::object o{
        {"frozen", profileFrozen()},
        {"reason", profileFrozen() ? json11::Json(snapshot->spike ? "spike" : "manual") : json11::Json()},
        {"armed", freezeDetector.armed()},
        {"waiting", freezeDetector.waiting()},
        {"settings", json11::Json::object{{"spike_ms", st.spikeMs},
                                          {"spike_factor", st.spikeFactor},
                                          {"after_seconds", st.afterSeconds},
                                          {"min_frames", st.minFrames},
                                          {"include_tool_frames", st.includeToolFrames}}},
        {"threshold_ms", freezeDetector.threshold()}};
    if (const auto& sp = freezeDetector.spike())
    {
        json11::Json::object spike = sp->report.object_items();
        spike["interval_ms"]       = sp->intervalMs;
        spike["work_ms"]           = sp->workMs;
        spike["threshold_ms"]      = sp->thresholdMs;
        spike["time"]              = sp->time;
        spike["steps_ran"]         = sp->context.steps;
        o["spike"]                 = spike;
    }
    return o;
}

void EngineApp::freezeControls()
{
    // freeze / live, freeze on spike, the threshold (in the toolbar line of window, reset and copy JSON)
    auto sameLineIfFits = [](float w)
    {
        if (ImGui::GetContentRegionAvail().x > w + ImGui::GetStyle().ItemSpacing.x) ImGui::SameLine();
    };
    const float em = ImGui::GetFontSize();
    sameLineIfFits(4 * em);
    if (profileFrozen())
    {
        ImGui::PushStyleColor(ImGuiCol_Button, IM_COL32(150, 60, 50, 255));
        if (ImGui::SmallButton("live")) unfreezeProfile();
        ImGui::PopStyleColor();
        if (ImGui::IsItemHovered()) ImGui::SetTooltip("Back to the live numbers (also the bar's FROZEN)");
    }
    else
    {
        if (ImGui::SmallButton("freeze")) freezeProfile(false);
        if (ImGui::IsItemHovered())
            ImGui::SetTooltip(
                "Stops the numbers and the graph on this moment (the profiles keep recording;\n"
                "get_profile and measure_performance stay live)");
    }
    ui->markItem("performance/freeze");
    sameLineIfFits(14 * em);
    bool armed = freezeDetector.armed();
    if (ImGui::Checkbox("freeze on spike", &armed))
    {
        if (armed && profileFrozen()) unfreezeProfile();
        freezeDetector.arm(armed);
    }
    ui->markItem("performance/freeze on spike");
    if (ImGui::IsItemHovered())
        ImGui::SetTooltip(
            "Freezes once after a long frame (%.1f s later, with its GPU times) and shows the frame's report.\n"
            "A frame whose MCP poll ran a tool longer than the threshold is no spike (freeze_profile "
            "include_tool_frames).%s",
            freezeDetector.settings.afterSeconds, freezeDetector.waiting() ? "\nSpike recorded: freezing soon" : "");
    ImGui::SameLine();
    ImGui::SetNextItemWidth(6 * em);
    double ms = freezeDetector.settings.spikeMs;
    char autoFormat[48];
    std::snprintf(autoFormat, sizeof(autoFormat), "auto %.0f ms", freezeDetector.threshold());
    if (ImGui::DragScalar("##spike ms", ImGuiDataType_Double, &ms, 0.1f, nullptr, nullptr,
                          ms > 0 ? "%.1f ms" : (freezeDetector.threshold() > 0 ? autoFormat : "auto")))
        freezeDetector.settings.spikeMs = std::clamp(ms, 0.0, 10000.0);
    if (ImGui::IsItemHovered())
        ImGui::SetTooltip(
            "The spike threshold: 0 = automatic, max(%.1f x the median, the median + 2 ms) of the last 3 s",
            freezeDetector.settings.spikeFactor);
}

void EngineApp::perfSpike()
{
    const ProfileFreeze::Spike& sp = *freezeDetector.spike();
    const json11::Json& r          = sp.report;
    if (DebugUiStyle::beginProperties("##spike"))
    {
        DebugUiStyle::property("frame interval");
        coloredText(kWarnColor, (msText(sp.intervalMs) + " ms").c_str());
        ImGui::SameLine();
        ImGui::TextDisabled("(threshold %s ms)", msText(sp.thresholdMs).c_str());
        DebugUiStyle::property("CPU work / wait");
        ImGui::Text("%s ms / %s ms", msText(sp.workMs).c_str(),
                    msText(std::max(sp.intervalMs - sp.workMs, 0.0)).c_str());
        DebugUiStyle::property("steps");
        ImGui::Text("%d", sp.context.steps);
        if (sp.partial || r["partial"].bool_value())
        {
            DebugUiStyle::property("report");
            coloredText(kWarnColor, "partial (a profile reset, or samples already gone)");
        }
        DebugUiStyle::endProperties();
    }
    if (freezeDetector.waiting()) ImGui::TextDisabled("spike recorded: freezing soon");
    // The frame scopes of its loop
    auto scopeTable = [&](const char* id, const json11::Json& report, bool perStep)
    {
        if (!ImGui::BeginTable(id, perStep ? 3 : 2, ImGuiTableFlags_RowBg | ImGuiTableFlags_SizingStretchProp)) return;
        ImGui::TableSetupColumn("scope", ImGuiTableColumnFlags_WidthStretch, 2.4f);
        ImGui::TableSetupColumn("ms", ImGuiTableColumnFlags_WidthStretch, 1.0f);
        if (perStep) ImGui::TableSetupColumn("max", ImGuiTableColumnFlags_WidthStretch, 1.0f);
        if (perStep)
            DebugUiStyle::headerRow({"scope", "avg ms / step", "max ms"});
        else
            DebugUiStyle::headerRow({"scope", "ms"});
        for (const auto& sc : report["scopes"].array_items())
        {
            const double avg = sc["avg"].number_value();
            if (avg < 0.005 && perStep) continue;
            ImGui::TableNextRow();
            ImGui::TableNextColumn();
            ImGui::TextUnformatted(sc["scope"].string_value().c_str());
            cellRight(msText(avg).c_str());
            if (perStep) cellRight(msText(sc["max"].number_value()).c_str());
        }
        ImGui::EndTable();
    };
    if (ui->subSection("performance/Spike: frame scopes", "Frame scopes", true))
    {
        if (r["frame"].is_null())
            ImGui::TextDisabled("not kept");
        else
            scopeTable("##spike frame", r["frame"], false);
    }
    if (ui->subSection("performance/Spike: steps", "Steps", false))
    {
        if (r["steps"].is_null())
            ImGui::TextDisabled("%s", sp.context.steps > 0 ? "not kept" : "the frame ran no step");
        else
            scopeTable("##spike steps", r["steps"], true);
    }
    if (ui->subSection("performance/Spike: gpu", "GPU sections", false))
    {
        if (r["gpu"].is_null())
            ImGui::TextDisabled("%s", sp.context.renderFrame == 0 ? "not rendered" : "not arrived");
        else
            for (const auto& g : r["gpu"].array_items())
                ImGui::Text("%s  %s ms", g["section"].string_value().c_str(), msText(g["ms"].number_value()).c_str());
    }
    if (ui->subSection("performance/Spike: mcp", "MCP calls", false))
    {
        if (r["mcp"].array_items().empty()) ImGui::TextDisabled("none in its poll");
        for (const auto& c : r["mcp"].array_items())
            ImGui::Text("%s%s  %s", c["local"].bool_value() ? "(console) " : "", c["tool"].string_value().c_str(),
                        c["answered"].bool_value() ? (msText(c["ms"].number_value()) + " ms").c_str() : "running");
    }
    if (ui->subSection("performance/Spike: log", "Log lines", false))
    {
        if (r["log"].array_items().empty()) ImGui::TextDisabled("none");
        for (const auto& l : r["log"].array_items())
            ImGui::TextWrapped("[%s] %s", l["category"].string_value().c_str(), l["message"].string_value().c_str());
        if (r["log_more"].int_value() > 0) ImGui::TextDisabled("%d more", r["log_more"].int_value());
    }
    ui->endSubSection();
}

// ---- S19d: the inspector's highlight
// ---------------------------------------------------------------------------------

void EngineApp::drawSelectionHighlight()
{
    if (!renderScene || !inspectorPtr || !inspectorPtr->highlight || !ui->enabled() ||
        !ui->isSelected(DebugTab::Entities))
        return;
    const Entity e = inspectorPtr->selected();
    World& w       = *gameWorld;
    if (!e.valid() || !w.alive(e)) return;
    // The interpolated render pose when the entity renders, else its Transform
    WorldPose pose;
    if (!w.extract().interpolatedPose(e, w.alpha(), pose))
    {
        const Transform& t = w.read<Transform>(e);
        pose.space         = t.space();
        pose.position      = t.position();
        pose.rotation      = t.rotation();
    }
    if (pose.space != view.space) return;
    const double size    = std::max(0.02 * (pose.position - view.position).norm(), 0.05);
    const vec3 colors[3] = {vec3(1, 0.25f, 0.25f), vec3(0.3f, 1, 0.3f), vec3(0.3f, 0.5f, 1)};
    for (int i = 0; i < 3; ++i)
    {
        Vec3 axis = Vec3::Zero();
        axis(i)   = 1;
        axis      = pose.rotation * axis;
        renderScene->debugLines().addLine(pose.position - axis * size, pose.position + axis * size, colors[i]);
    }
}

void EngineApp::setupDebugUi()
{
    // The call log of every MCP tool call (agents and the console) into the engine log, category "mcp"
    callLog = std::make_unique<McpCallLog>();
    server->setCallObserver([this](const McpServer::CallRecord& r) { callLog->record(r); });
    server->addPollListener(
        [this]()
        {
            callLog->tick();
            return true;
        });
    // Every run starts from the defaults (no state file: S36, the user's choice)
    ui = std::make_unique<DebugUi>(server.get());
    ui->setEnabled(appSetup.debugUi);
    if (appOptions.showStatistics) ui->select(DebugTab::Performance);
    if (appOptions.debugTab >= 1) ui->select(appOptions.debugTab - 1);
    ui->setTabContent(DebugTab::Performance, [this]() { performanceTab(); });
    ui->setTabContent(DebugTab::Engine, [this]() { engineTab(); });
    lightingTab = std::make_unique<LightingTab>(*this);
    ui->setTabContent(DebugTab::Lighting, [this]() { lightingTab->draw(); });
    // S19d: the Entities tab (the inspector on the tools' WorldApi; edits between steps, "look at" as a console call)
    inspectorPtr = std::make_unique<EntityInspector>(
        *worldApi, [this](std::function<void()> fn) { queueBetweenSteps(std::move(fn)); });
    inspectorPtr->setDebugUi(ui.get());
    // A game that drives the camera itself (it resets it on the release edge) overwrites an unheld jump in its next
    // beforeRender: there the jump takes the hold (the Engine tab's release gives it back)
    inspectorPtr->jumpHolds = bool(appSetup.onCameraReleased);
    inspectorPtr->setToolCaller([this](const std::string& tool, const json11::Json& args)
                                { server->callLocal(tool, args, [](McpServer::ToolResult) {}); });
    ui->setTabContent(DebugTab::Entities, [this]() { inspectorPtr->draw(view); });
    ui->setTabDefaultWidth(DebugTab::Entities, kEntitiesPanelEm);
    // S19d: the console's value completion by (tool, argument): world names from the registries and API reads
    ui->console().setValueCompleter(
        [this](const std::string& tool, const std::string& argument, const json11::Json& given)
        {
            std::vector<std::string> out;
            auto names = [&](const json11::Json& list, const char* key = "name")
            {
                for (const auto& x : list.array_items()) out.push_back(x[key].string_value());
            };
            const bool wantsComponent = argument == "component" || argument == "components" ||
                                        (argument == "include" && tool == "list_entities");
            if (wantsComponent || argument == "class" || argument == "event" ||
                (argument == "type" && tool == "get_data") || (argument == "name" && tool == "get_data"))
            {
                const ApiResult d = worldApi->call("describe_world", json11::Json::object{});
                if (!d.ok) return out;
                if (wantsComponent) names(d.value["components"]);
                if (argument == "class") names(d.value["classes"]);
                if (argument == "event") names(d.value["events"]);
                if (argument == "type") names(d.value["data_types"]);
                if (argument == "name")
                    for (const auto& t : d.value["data_types"].array_items())
                        if (given["type"].is_null() || t["name"] == given["type"])
                            for (const auto& e : t["entries"].array_items()) out.push_back(e.string_value());
            }
            else if (argument == "entity")
            {
                if (inspectorPtr->selected().valid())
                    out.push_back(std::to_string(inspectorPtr->selected().index) + ":" +
                                  std::to_string(inspectorPtr->selected().generation));
            }
            else if (argument == "player")
            {
                const ApiResult r =
                    worldApi->call("list_entities",
                                   json11::Json::object{{"components", json11::Json::array{"Player"}}, {"limit", 100}});
                if (r.ok)
                    for (const auto& e : r.value["entities"].array_items())
                        out.push_back(std::to_string(int64_t(e["entity"]["index"].number_value())) + ":" +
                                      std::to_string(int64_t(e["entity"]["generation"].number_value())));
            }
            else if (argument == "name" && tool == "run_scenario")
            {
                ScenarioList list;
                if (appSetup.scenarios) appSetup.scenarios(list);
                for (const ScenarioList::Entry* e : list.match("")) out.push_back(e->name);
            }
            else if (argument == "name" && tool.find("snapshot") != std::string::npos)
            {
                const ApiResult r = worldApi->call("list_snapshots", json11::Json::object{});
                if (r.ok) names(r.value["snapshots"]);
            }
            return out;
        });
    ui->setSummary([this](float width) { barSummary(width); });
    ui->setPauseKey([this]() { togglePause(); });
}

}  // namespace Engine
}  // namespace Saiga
