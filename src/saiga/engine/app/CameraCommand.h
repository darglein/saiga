/**
 * Copyright (c) 2021 Darius Rückert
 * Licensed under the MIT License.
 * See LICENSE file for more information.
 */

#pragma once

#include "saiga/core/math/math.h"
#include "saiga/core/util/json11.hpp"
#include "saiga/export.h"

#include <string>

namespace Saiga
{
namespace Engine
{
struct ViewCamera;

// The camera tools of the debug UI (docs/engine_design.md §17.1; S19d): the view camera as a set_camera console line,
// and the arguments of a pasted line. The yaw / pitch convention of set_camera and move_camera.

// yaw: 0 looks along -z, 90 along +x; pitch: positive looks up (degrees)
SAIGA_ENGINE_API Vec3 directionFromYawPitch(double yawDeg, double pitchDeg);
SAIGA_ENGINE_API void yawPitchFromDirection(const Vec3& direction, double& yawDeg, double& pitchDeg);

// set_camera space=0 position=[x,y,z] yaw_deg=a pitch_deg=b   (position in mm, angles in 0.01 deg)
// set_camera has no roll argument: a rolled view (flight's chase camera) restores position and forward direction only,
// and at pitch +-90 the yaw is arbitrary
SAIGA_ENGINE_API std::string cameraCommand(const ViewCamera& camera);
// The same as the set_camera arguments (copy JSON)
SAIGA_ENGINE_API json11::Json cameraArguments(const ViewCamera& camera);
// The set_camera arguments of a pasted text: a set_camera console line or a JSON object of its arguments; false and an
// error for any other tool or invalid input (the values themselves are checked by set_camera)
SAIGA_ENGINE_API bool parseCameraCommand(const std::string& text, json11::Json& arguments, std::string& error);

}  // namespace Engine
}  // namespace Saiga
