/**
 * Copyright (c) 2021 Darius Rückert
 * Licensed under the MIT License.
 * See LICENSE file for more information.
 */

// The crossing benchmark of the flight demo (S27e): a flight across the 32 km world at 200 m/s with streaming and far
// content as in the game.

#include "games/flight/FlightCrossing.h"

#include "saiga/core/util/env.h"
#include "saiga/engine/components/Player.h"
#include "saiga/engine/components/Transform.h"
#include "saiga/engine/content/FarCache.h"
#include "saiga/engine/content/FarContentSystem.h"
#include "saiga/engine/streaming/ChunkResidency.h"
#include "saiga/saiga_buildconfig.h"
#include "saiga/vulkan/scene/RenderScene.h"
#include "saiga/vulkan/world/WorldBenchmark.h"

#include "games/flight/FlightWorld.h"
#include "games/flight/content/OverworldGenerator.h"

#include <algorithm>
#include <cmath>
#include <iostream>

namespace Saiga
{
namespace Game
{
using namespace Engine;

namespace
{
json11::Json statJson(const std::vector<double>& values)
{
    const Vulkan::WorldBenchmark::Stat s = Vulkan::WorldBenchmark::summarize(values);
    return json11::Json::object{{"mean", s.mean}, {"median", s.median}, {"p95", s.p95}, {"p99", s.p99}, {"max", s.max}};
}
}  // namespace

FlightCrossing::FlightCrossing(std::string farCacheState, std::string farCacheDirectory)
    : cacheState(std::move(farCacheState)), cacheDirectory(std::move(farCacheDirectory))
{
}

Vec3 FlightCrossing::pathPosition(int pathFrame) const
{
    const int i    = std::clamp(pathFrame, 0, measuredFrames);
    const double x = kStartX + (kEndX - kStartX) * double(i) / double(measuredFrames);
    return Vec3(x, heights[size_t(i)], kPathZ);
}

void FlightCrossing::start(EngineApp& app)
{
    World& w = app.startWorld();
    // One 60 Hz step per frame: the path moves 200 / 60 m per frame and per step
    app.setFixedFrameTime(w.dt());
    app.setCompleteViewEachFrame(false);
    // The camera height per path frame: 300 m above the highest ground (terrain or sea) within +-150 m along the path
    // (sampled every 10 m)
    const double sea  = double(kFlightSeaLevel) * kHeightUnit;
    const double step = (kEndX - kStartX) / double(measuredFrames);
    std::vector<double> samples;
    const double x0 = kStartX - kGroundReach, x1 = kEndX + kGroundReach;
    for (double x = x0; x <= x1 + 1e-6; x += 10) samples.push_back(std::max(w.terrainHeight(0, x, kPathZ), sea));
    heights.resize(size_t(measuredFrames) + 1);
    for (int i = 0; i <= measuredFrames; ++i)
    {
        const double x = kStartX + step * double(i);
        const auto lo  = size_t(std::max(0.0, std::floor((x - kGroundReach - x0) / 10)));
        const auto hi  = std::min(samples.size() - 1, size_t(std::ceil((x + kGroundReach - x0) / 10)));
        double g       = sea;
        for (size_t k = lo; k <= hi; ++k) g = std::max(g, samples[k]);
        heights[size_t(i)] = g + kAltitude;
    }
    // The benchmark player: a streaming centre without input or a plane
    player = w.create();
    Player p;
    p.moveSpeed = kSpeed;
    w.add<Player>(player, p);
    w.get<Transform>(player).teleport(pathPosition(0), Quat::Identity());
    // Its chunks are resident before the first step (a stall there would be the start's, not the crossing's)
    if (!w.completeResidency()) std::cout << "Benchmark crossing: the start's residency did not complete" << std::endl;
    startSeconds = std::chrono::duration<double>(std::chrono::steady_clock::now().time_since_epoch()).count();
    std::remove((std::string("benchmark_") + kName + ".json").c_str());
    std::cout << "Benchmark crossing: " << measuredFrames << " frames from x " << kStartX << " to " << kEndX << " at z "
              << kPathZ << ", far cache " << cacheState
              << (cacheDirectory.empty() ? std::string() : " (" + cacheDirectory + ")") << std::endl;
}

void FlightCrossing::collectGpu(EngineApp& app, uint64_t newestFrame)
{
    std::vector<std::pair<std::string, double>> sample;
    for (auto it = gpuPending.begin(); it != gpuPending.end();)
    {
        // The app's log keeps the last 600 frames
        if (*it + 500 < newestFrame)
        {
            it = gpuPending.erase(it);
            continue;
        }
        if (!app.gpuFrameSample(*it, sample))
        {
            ++it;
            continue;
        }
        for (const auto& v : sample)
        {
            const std::string& n = v.first;
            if (n == "gpu")
                gpuMs["gpu"].push_back(v.second);
            else if (n.rfind("gpu/", 0) == 0 && n.find('/', 4) == std::string::npos)
                gpuMs[n.substr(4)].push_back(v.second);
        }
        it = gpuPending.erase(it);
    }
}

void FlightCrossing::beforeRender(EngineApp& app)
{
    if (finished) return;
    Vulkan::RenderScene& scene = *app.scene();
    World& w                   = app.world();
    const uint64_t frame       = scene.frames() + 1;
    const int pathFrame        = int(std::max<int64_t>(int64_t(frame) - warmupFrames, 0));
    const auto now             = std::chrono::steady_clock::now();
    const bool newFrame        = !hasLast || frame != lastFrame;

    // The previous frame's interval and work (a frame that was not submitted is attempted again with its number)
    if (newFrame && hasLast)
    {
        const uint64_t prev = frame - 1;
        if (prev > uint64_t(warmupFrames) && prev <= uint64_t(warmupFrames + measuredFrames))
        {
            intervalMs.push_back(std::chrono::duration<double, std::milli>(now - last).count());
            workMs.push_back(scene.lastRecordingMs());
            // The newest statistics (a frame behind): the drawn impostors and far-managed instances
            const Vulkan::RenderStatistics& st = scene.statistics();
            impostors.push_back(double(st.instancesPerLod[Vulkan::kImpostorLod]));
            farDrawn.push_back(double(st.farInstances));
            gpuPending.insert(prev);
            const ivec2 size = scene.size();
            if (width != 0 && (size(0) != width || size(1) != height)) sizeChanged = true;
            width  = size(0);
            height = size(1);
        }
    }
    if (newFrame)
    {
        last      = now;
        lastFrame = frame;
        hasLast   = true;
    }
    if (!stallsTaken && frame > uint64_t(warmupFrames))
    {
        stallsAtStart = w.residency().stats().streamingStalls;
        stallsTaken   = true;
    }
    collectGpu(app, frame);

    // The player and the camera of this frame
    const Vec3 p = pathPosition(pathFrame);
    if (w.alive(player)) w.get<Transform>(player).setPosition(p);
    const double pitch = kPitchDeg * kPi / 180;
    app.setViewCamera(0, p, cameraLookRotation(Vec3(std::cos(pitch), -std::sin(pitch), 0)), radians(60.0));

    if (frame > uint64_t(warmupFrames + measuredFrames))
    {
        gpuFramesWaited++;
        if (gpuPending.empty() || gpuFramesWaited > 16) finish(app);
    }
}

void FlightCrossing::finish(EngineApp& app)
{
    finished                   = true;
    Vulkan::RenderScene& scene = *app.scene();
    World& w                   = app.world();
    json11::Json::object r;
    r["gpu"]           = std::string(scene.base().physicalDevice.getProperties().deviceName.data());
    r["build"]         = Vulkan::WorldBenchmark::buildInfo();
    r["headless"]      = app.setup().headless;
    r["width"]         = width;
    r["height"]        = height;
    r["frames"]        = int(intervalMs.size());
    r["warmup_frames"] = warmupFrames;
    r["seconds"] =
        std::chrono::duration<double>(std::chrono::steady_clock::now().time_since_epoch()).count() - startSeconds;
    const Vulkan::WorldBenchmark::Stat interval = Vulkan::WorldBenchmark::summarize(intervalMs);
    r["cpu_ms"]                                 = statJson(intervalMs);
    r["p99"]                                    = interval.p99;
    r["max_ms"]                                 = interval.max;
    int over                                    = 0;
    for (double ms : intervalMs) over += ms > 33.0 ? 1 : 0;
    r["frames_over_33ms"] = over;
    r["cpu_work_ms"]      = statJson(workMs);
    json11::Json::object gpu;
    for (const auto& [section, values] : gpuMs) gpu[section] = statJson(values);
    r["gpu_frame_ms"] = gpu.empty() ? json11::Json() : json11::Json(gpu);

    // Streaming: the stalls of the run (steps with the player on a chunk that is not ready), the residency
    const StreamingStats& ss = w.residency().stats();
    const uint64_t stalls    = ss.streamingStalls;
    r["streaming_stalls"]    = double(stalls);
    r["streaming"]           = json11::Json::object{{"stalls_measured", double(stalls - stallsAtStart)},
                                                    {"requested", double(ss.requested)},
                                                    {"applied", double(ss.applied)},
                                                    {"unloaded", double(ss.unloaded)},
                                                    {"resident_chunks", ss.residentChunks},
                                                    {"resident_mb", double(ss.residentBytes) / (1 << 20)}};

    // Far content
    const FarContentSystem::Stats fs = w.farContent().stats();
    json11::Json::array levels;
    for (uint32_t n : fs.nodesPerLevel) levels.push_back(int(n));
    json11::Json::object far{{"cache", cacheState},
                             {"nodes_per_level", levels},
                             {"resident_instances", double(fs.residentInstances)},
                             {"drawn_impostors", statJson(impostors)},
                             {"far_instances", statJson(farDrawn)},
                             {"band_ms", fs.buildMs},
                             {"node_builds", double(fs.builds)},
                             {"memory_hits", double(fs.memoryHits)},
                             {"disk_hits", double(fs.diskHits)},
                             {"max_pending", fs.maxPending},
                             {"installs", double(fs.installs)},
                             {"swaps", double(fs.swaps)},
                             {"cap_limited", double(fs.capLimited)},
                             {"resident_bytes", double(fs.residentInstances * sizeof(Vulkan::StaticInstance))}};
    if (const FarCache* c = w.farContent().diskCache(); c && c->enabled())
    {
        const FarCache::Stats cs = c->stats();
        far["cache_hits"]        = double(cs.hits);
        far["cache_misses"]      = double(cs.misses);
        far["cache_writes"]      = double(cs.writes);
        far["cache_mb_read"]     = double(cs.bytesRead) / (1 << 20);
        far["cache_mb_written"]  = double(cs.bytesWritten) / (1 << 20);
    }
    r["far"]                             = far;
    const Vulkan::ImpostorStatistics& is = scene.impostorStatistics();
    r["impostors"] =
        json11::Json::object{{"meshes", int(is.meshes)}, {"ready", int(is.ready)}, {"bakes", int(is.bakes)}};

    const bool complete    = intervalMs.size() == size_t(measuredFrames);
    const std::string file = std::string("benchmark_") + kName + ".json";
    const bool written     = Vulkan::WorldBenchmark::writeResult(file, json11::Json(r));
    std::cout << "Benchmark crossing (" << r["gpu"].string_value() << ", " << width << " x " << height
              << (app.setup().headless ? ", headless" : "") << ", far cache " << cacheState << "):\n"
              << "  frame interval ms: median " << interval.median << ", p99 " << interval.p99 << ", max "
              << interval.max << ", frames over 33 ms " << over << " of " << intervalMs.size() << "\n";
    if (!gpu.empty())
        std::cout << "  gpu frame ms: median " << gpu["gpu"]["median"].number_value() << ", p99 "
                  << gpu["gpu"]["p99"].number_value() << "\n";
    std::cout << "  streaming stalls " << stalls << "; far: resident instances " << fs.residentInstances << ", builds "
              << fs.builds << ", band " << fs.buildMs << " ms, max pending " << fs.maxPending
              << ", drawn impostors median " << far["drawn_impostors"]["median"].number_value() << "\n";
    if (!complete) std::cout << "Benchmark error: not every measured frame was sampled" << std::endl;
    if (sizeChanged) std::cout << "Benchmark error: the rendered size changed during the run" << std::endl;
    // The measured frames' stalls (S27 review: the gate counted the warm-up's too)
    const uint64_t measuredStalls = stalls - stallsAtStart;
    if (measuredStalls > 0)
        std::cout << "Benchmark error: " << measuredStalls << " streaming stalls in the measured frames" << std::endl;
    std::cout << (written ? "Benchmark result: " + file : "Benchmark error: could not write " + file) << std::endl;
    passed = written && complete && !sizeChanged && measuredStalls == 0;
    app.quit(passed ? 0 : 1);
}

}  // namespace Game
}  // namespace Saiga
