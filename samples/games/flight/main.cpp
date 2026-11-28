/**
 * Copyright (c) 2021 Darius Rückert
 * Licensed under the MIT License.
 * See LICENSE file for more information.
 */

/**
 * Flight simulator tech demo (samples/games/flight, docs/engine_design.md §18.4) on the engine app: fly a small
 * airplane over a 32 km generated overworld (S23c: the integer OverworldGenerator with forests, rocks, grass and ruin
 * sites). --demo: the autopilot flies a circuit past the fixed ruin. --scenarios: the game's scenarios.
 * --coop [delay]: co-op over loopback in one process (S16b): the client's plane next to the host's autopilot (with
 * --demo the client's plane is flown by the autopilot on the client too).
 * S27e: forests, rocks and ruins to the horizon (far content with impostors). --impostors octahedral|billboard|off (the
 * comparison: the trees as octahedral impostors (default) or billboards, or no impostors: the meshes' last LOD to the
 * view distance). --far-cache <dir>: the far disk cache (default: <user cache>/saiga/flight/far; --scenarios and
 * screenshot runs keep it in memory, --benchmark uses a fresh temporary directory: the cold run).
 * --benchmark crossing (also --headless): the flight across the 32 km world at 200 m/s (FlightCrossing), writes
 * benchmark_crossing.json; exit code 1 on streaming stalls or an unfinished run (the frame times are reported).
 *
 * Controls (data/flight/input.json): W/S pitch, A/D roll, Q/E yaw, shift/ctrl throttle, R respawn, G GUI, ESC quit.
 */

#include "saiga/engine/app/EngineMain.h"
#include "saiga/engine/components/Player.h"
#include "saiga/engine/components/PlayerInput.h"
#include "saiga/engine/lighting/EnvironmentWrites.h"

#include "games/common/Environment.h"
#include "games/flight/FlightCrossing.h"
#include "games/flight/FlightRender.h"

#include <chrono>
#include <filesystem>
#include <iostream>
#include <memory>
#include <string>
#include <vector>

using namespace Saiga;
using namespace Saiga::Engine;
using namespace Saiga::Game;

int main(int argc, char** argv)
{
    // S27e: the game's valued options (taken out before the engine's command line)
    FlightImpostors impostors = FlightImpostors::Octahedral;
    std::string farCache;
    std::vector<char*> args;
    auto flagError = [](const std::string& message)
    {
        std::cerr
            << message
            << "\nUsage: flight [--demo] [--impostors octahedral|billboard|off] [--far-cache <dir>] [the engine's "
               "options]"
            << std::endl;
        return 1;
    };
    for (int i = 0; i < argc; ++i)
    {
        const std::string a = argv[i];
        if (a == "--impostors" || a == "--far-cache")
        {
            if (i + 1 >= argc || std::string(argv[i + 1]).rfind("--", 0) == 0)
                return flagError(a + ": expected a value");
            const std::string v = argv[++i];
            if (a == "--impostors" && !parseFlightImpostors(v, impostors))
                return flagError("--impostors: octahedral, billboard or off (got \"" + v + "\")");
            if (a == "--far-cache") farCache = v;
            continue;
        }
        args.push_back(argv[i]);
    }

    auto context = FlightContext::create(1, impostors);
    FlightRender renderer(context);
    std::unique_ptr<FlightCrossing> crossing;

    EngineAppSetup setup;
    setup.name               = "flight";
    setup.render.msaaSamples = 4;
    // The data directory: data/flight (engineMain, --data)
    setup.world = flightWorldSetup(context, "");
    // S36: the time of day and the weather (data/flight/environment.json), ACES
    enableEnvironment(setup, "flight");
    setup.scenarios       = flightScenarios;
    setup.networkVariants = true;
    // S27e: the crossing benchmark, also headless (an agent's run)
    setup.benchmarks         = {FlightCrossing::kName};
    setup.headlessBenchmarks = true;
    // S27e: the far disk cache (H9): --far-cache, else a fresh temporary directory for a benchmark (the cold run),
    // memory only for the scenarios and screenshot runs, else the user cache directory
    bool runsScenarios = false, screenshot = false;
    std::string benchmark;
    setup.checkOptions = [&](AppOptions& options, std::string& error)
    {
        runsScenarios = options.runScenarios;
        screenshot    = !options.screenshot.empty();
        benchmark     = options.benchmark;
        return clampCoopDemoDelay(options, error);
    };
    std::string temporaryCache, chosenCache, cacheState = "cold";
    setup.onDataDirectory = [&](EngineAppSetup& s)
    {
        std::string dir = farCache;
        if (dir.empty() && !benchmark.empty())
        {
            const auto stamp = std::chrono::steady_clock::now().time_since_epoch().count();
            temporaryCache =
                (std::filesystem::temp_directory_path() / ("saiga_flight_far_" + std::to_string(stamp))).string();
            dir = temporaryCache;
        }
        else if (dir.empty() && !runsScenarios && !screenshot)
            dir = flightDefaultFarCache();
        std::error_code ec;
        // A warm cache: a given directory with content
        if (!farCache.empty() && std::filesystem::is_directory(farCache, ec) &&
            !std::filesystem::is_empty(farCache, ec))
            cacheState = "warm";
        s.world.farCache.directory = dir;
        chosenCache                = dir;
    };
    // --coop: the joined peer's plane (R-MECH-1); a leaving peer's driver goes, its plane stays empty
    setup.onPeerJoined = [](EngineApp& app, World& host, uint8_t peer)
    { flightPeerJoined(host, peer, app.options().has("--demo")); };
    setup.onPeerLeft = [](EngineApp&, World& host, uint8_t peer) { removeDriver(host, peer); };
    // The sticks follow the keys (released: centered); the throttle is a lever (its keys move it); the local player is
    // the driver
    bool wasActive   = false;
    setup.applyInput = [&wasActive](const InputMap& in, World& w, Entity player)
    {
        const bool active = !in.neutral();
        // The autopilot on a co-op client pauses while the player flies
        if (player.valid() && w.has<DemoPilot>(player)) w.get<DemoPilot>(player).suspended = active;
        if (!player.valid() || !w.has<AircraftControls>(player) || (!active && !wasActive)) return;
        wasActive           = active;
        AircraftControls& c = w.get<AircraftControls>(player);
        c.pitch             = in.axis("pitch");
        c.roll              = in.axis("roll");
        c.yaw               = in.axis("yaw");
        c.throttleChange    = in.axis("throttle");
    };
    setup.renderHooks.init         = [&](EngineApp& app) { renderer.init(app); };
    setup.renderHooks.shutdown     = [&](EngineApp&) { renderer.shutdown(); };
    setup.renderHooks.beforeRender = [&](EngineApp& app, double alpha)
    {
        renderer.beforeRender(alpha);
        // The benchmark's camera replaces the chase camera
        if (crossing) crossing->beforeRender(app);
    };
    setup.renderHooks.gui  = [&]() { renderer.gui(); };
    setup.onCameraReleased = [&](EngineApp&) { renderer.cameraReleased(); };

    const int code = engineMain(int(args.size()), args.data(), setup, {"--demo"},
                                [&](EngineApp& app, const AppOptions& options)
                                {
                                    World& w = app.world();
                                    // Regression (CodeRabbit, S13b): a save taken with the stick held restored the
                                    // stick values, and neutral input never cleared them (the gate writes only active
                                    // input and its release). The local player's sticks are device input: a load
                                    // centers them (the throttle lever is state and stays); the next active input or an
                                    // agent writes them again.
                                    w.addLoadListener(
                                        [&app, &wasActive](const LoadInfo&)
                                        {
                                            wasActive      = false;
                                            World& world   = app.world();
                                            const Entity p = app.localPlayer();
                                            if (!p.valid() || !world.alive(p) || !world.has<AircraftControls>(p))
                                                return;
                                            AircraftControls& c = world.get<AircraftControls>(p);
                                            c.pitch = c.roll = c.yaw = c.throttleChange = 0;
                                        });
                                    // The start state on the host (the hidden host world with --coop; the client's
                                    // plane comes from the join policy)
                                    World& start = app.startWorld();
                                    // S27e: the crossing benchmark: its player instead of a plane, the time frozen at
                                    // noon
                                    if (options.benchmark == FlightCrossing::kName)
                                    {
                                        crossing = std::make_unique<FlightCrossing>(cacheState, chosenCache);
                                        WorldTimeChange noon;
                                        noon.hours = 12.0;
                                        noon.rate  = 0.0;
                                        std::string error;
                                        if (!setWorldTime(start, noon, error))
                                            std::cout << "crossing: the time was not set: " << error << std::endl;
                                        crossing->start(app);
                                        return;
                                    }
                                    if (options.has("--demo") || options.coop)
                                        start.spawn<Autopilot>(Vec3::Zero());
                                    else
                                        app.setLocalPlayer(spawnDriven<Aircraft>(start, 0, 0).driver);
                                    // S36: the demo's day passes in 10 minutes from 6:00 (sunrise, noon, sunset, the
                                    // night with the moon; --time-of-day / --day-length override it after this)
                                    if (options.has("--demo"))
                                    {
                                        WorldTimeChange day;
                                        day.hours = 6.0;
                                        day.rate  = 86400.0 / 600.0;
                                        std::string error;
                                        if (!setWorldTime(start, day, error))
                                            std::cout << "--demo: the day was not set: " << error << std::endl;
                                    }
                                    // Fly a while before the first frame, so the demo starts in a turn (and a
                                    // screenshot shows it)
                                    if (options.has("--demo")) app.stepAll(60 * 12);
                                });
    // The benchmark's temporary far cache is removed after the run
    if (!temporaryCache.empty())
    {
        std::error_code ec;
        std::filesystem::remove_all(temporaryCache, ec);
    }
    if (code == 0 && !benchmark.empty() && (!crossing || !crossing->done()))
    {
        std::cout << "Benchmark error: did not finish" << std::endl;
        return 1;
    }
    return code;
}
