/**
 * Copyright (c) 2021 Darius Rückert
 * Licensed under the MIT License.
 * See LICENSE file for more information.
 */

#pragma once

#include "saiga/core/util/json11.hpp"
#include "saiga/engine/app/EngineApp.h"

#include "games/common/GameEngine.h"

#include <chrono>
#include <map>
#include <set>
#include <string>
#include <vector>

namespace Saiga
{
namespace Game
{
/**
 * The crossing benchmark of the flight demo (game_flight --benchmark crossing; docs/engine_design.md §17.7, S27e, H19
 * of docs/stages/S27_far_content.plan.md): a benchmark Player entity (no input, no plane) moves each step from
 * (1024, 16384) to (31744, 16384) at 200 m/s (warmupFrames at the start, then measuredFrames = 9216 frames of one
 * 60 Hz step each: 153.6 s), 300 m above max(ground, sea) (the maximum over +-150 m along the path: no jitter over
 * ridges); the view camera on it looks along +x, 10 degrees down. Streaming and far content run as in the game (no
 * per-frame completeView: the first frame is the only complete point). The far disk cache is the game's choice
 * (main.cpp: a fresh temporary directory, the cold run, or --far-cache <dir>; farCacheState names it).
 *
 * The result (benchmark_crossing.json in the working directory): the common keys (gpu, build, headless, width, height,
 * frames) and the frame interval (cpu_ms: mean, median, p95, p99, max), p99, max_ms, frames_over_33ms, the CPU work
 * (cpu_work_ms), the GPU frame and RenderScene's sections (gpu_frame_ms), streaming_stalls (steps with the player on a
 * chunk that is not ready, over the whole run) with the streaming block, and far: {cache, nodes_per_level,
 * resident_instances, drawn_impostors, far_instances, band_ms, node_builds, cache_hits, cache_misses, max_pending,
 * installs, resident_bytes}. The frame times are reported, not gated (tech demo): ok() fails only on streaming stalls,
 * an unfinished run or a result that could not be written.
 */
class FlightCrossing
{
   public:
    static constexpr const char* kName  = "crossing";
    static constexpr int warmupFrames   = 60;
    static constexpr int measuredFrames = 9216;
    static constexpr double kStartX = 1024, kEndX = 31744, kPathZ = 16384;
    static constexpr double kSpeed = 200, kAltitude = 300, kPitchDeg = 10;
    static constexpr double kGroundReach = 150;

    // farCacheState: "cold" (a fresh or empty directory) or "warm"
    FlightCrossing(std::string farCacheState, std::string farCacheDirectory);

    // In engineMain's start hook: one step per frame (setFixedFrameTime), the path's heights, the benchmark player
    void start(Engine::EngineApp& app);
    // Every rendered frame after the game's beforeRender: the player's and the camera's position, the samples; after
    // the last measured frame (and its GPU samples) the result is written and the app quits (exit code 0 or 1)
    void beforeRender(Engine::EngineApp& app);

    bool done() const { return finished; }
    bool ok() const { return passed; }

   private:
    std::string cacheState, cacheDirectory;
    Entity player;
    // The camera height per path frame (index 0: the start, i: measured frame i)
    std::vector<double> heights;
    std::chrono::steady_clock::time_point last;
    bool hasLast = false, finished = false, passed = false;
    uint64_t lastFrame = 0;
    // The measured frames' samples
    std::vector<double> intervalMs, workMs, impostors, farDrawn;
    uint64_t stallsAtStart = 0;
    bool stallsTaken       = false;
    int width = 0, height = 0;
    bool sizeChanged = false;
    // The GPU samples (they arrive a few frames later): the measured frames still missing, the values by section
    std::set<uint64_t> gpuPending;
    std::map<std::string, std::vector<double>> gpuMs;
    int gpuFramesWaited = 0;
    double startSeconds = 0;

    Vec3 pathPosition(int pathFrame) const;
    void collectGpu(Engine::EngineApp& app, uint64_t newestFrame);
    void finish(Engine::EngineApp& app);
};

}  // namespace Game
}  // namespace Saiga
