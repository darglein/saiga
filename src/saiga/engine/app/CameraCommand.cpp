/**
 * Copyright (c) 2021 Darius Rückert
 * Licensed under the MIT License.
 * See LICENSE file for more information.
 */

#include "saiga/engine/app/CameraCommand.h"

#include "saiga/engine/app/DebugConsole.h"
#include "saiga/engine/app/EngineApp.h"

#include <algorithm>
#include <cctype>
#include <cmath>
#include <cstdio>
#include <iomanip>
#include <locale>
#include <sstream>
#include <string>

namespace Saiga
{
namespace Engine
{
namespace
{
constexpr double kPi = 3.14159265358979323846;

// Rounded to the command's resolution; -0 printed as 0
double rounded(double x, double scale)
{
    const double r = std::round(x * scale) / scale;
    return r == 0 ? 0.0 : r;
}
// A fixed-point number with a decimal point in every locale (printf follows LC_NUMERIC: "1,235" under de_DE would
// break the pasted JSON array)
std::string fixed(double v, int digits)
{
    std::ostringstream s;
    s.imbue(std::locale::classic());
    s << std::fixed << std::setprecision(digits) << v;
    return s.str();
}
}  // namespace

Vec3 directionFromYawPitch(double yawDeg, double pitchDeg)
{
    const double y = yawDeg * kPi / 180.0, p = pitchDeg * kPi / 180.0;
    return Vec3(std::sin(y) * std::cos(p), std::sin(p), -std::cos(y) * std::cos(p));
}

void yawPitchFromDirection(const Vec3& d, double& yawDeg, double& pitchDeg)
{
    yawDeg   = std::atan2(d(0), -d(2)) * 180.0 / kPi;
    pitchDeg = std::asin(std::min(std::max(d(1), -1.0), 1.0)) * 180.0 / kPi;
}

json11::Json cameraArguments(const ViewCamera& camera)
{
    double yaw, pitch;
    yawPitchFromDirection(camera.rotation * Vec3(0, 0, -1), yaw, pitch);
    const Vec3& p = camera.position;
    return json11::Json::object{
        {"space", int(camera.space)},
        {"position", json11::Json::array{rounded(p(0), 1000), rounded(p(1), 1000), rounded(p(2), 1000)}},
        {"yaw_deg", rounded(yaw, 100)},
        {"pitch_deg", rounded(pitch, 100)}};
}

std::string cameraCommand(const ViewCamera& camera)
{
    double yaw, pitch;
    yawPitchFromDirection(camera.rotation * Vec3(0, 0, -1), yaw, pitch);
    const Vec3& p = camera.position;
    return "set_camera space=" + std::to_string(int(camera.space)) + " position=[" + fixed(rounded(p(0), 1000), 3) +
           "," + fixed(rounded(p(1), 1000), 3) + "," + fixed(rounded(p(2), 1000), 3) +
           "] yaw_deg=" + fixed(rounded(yaw, 100), 2) + " pitch_deg=" + fixed(rounded(pitch, 100), 2);
}

bool parseCameraCommand(const std::string& text, json11::Json& arguments, std::string& error)
{
    size_t a = 0, b = text.size();
    while (a < b && std::isspace((unsigned char)text[a])) a++;
    while (b > a && std::isspace((unsigned char)text[b - 1])) b--;
    const std::string s = text.substr(a, b - a);
    if (s.empty())
    {
        error = "nothing to paste (copy a camera first)";
        return false;
    }
    if (s[0] == '{')
    {
        std::string err;
        json11::Json j = json11::Json::parse(s, err);
        if (!err.empty() || !j.is_object())
        {
            error = "not a set_camera line or a JSON object of its arguments";
            return false;
        }
        arguments = j;
    }
    else
    {
        DebugConsole::Command c;
        if (!DebugConsole::parse(s, c, error)) return false;
        if (c.builtin || c.name != "set_camera")
        {
            error = "not a set_camera line (\"" + c.name + "\")";
            return false;
        }
        arguments = c.arguments;
    }
    for (const auto& kv : arguments.object_items())
    {
        static const char* const known[] = {"space", "position", "look_at", "yaw_deg", "pitch_deg", "release"};
        if (std::find_if(std::begin(known), std::end(known), [&](const char* k) { return kv.first == k; }) ==
            std::end(known))
        {
            error = "set_camera has no argument \"" + kv.first + "\"";
            return false;
        }
    }
    if (arguments.object_items().empty())
    {
        error = "set_camera without arguments";
        return false;
    }
    return true;
}

}  // namespace Engine
}  // namespace Saiga
