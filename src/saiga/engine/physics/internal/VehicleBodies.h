/**
 * Copyright (c) 2021 Darius Rückert
 * Licensed under the MIT License.
 * See LICENSE file for more information.
 */

// The Jolt side of a WheeledVehicle (S28b P19): the VehicleConstraint on the entity's body and its collision tester.
// Physics sources only (S28 P4).

#pragma once

#include "saiga/core/math/ChunkId.h"
#include "saiga/engine/physics/internal/JoltIncludes.h"

#include <string>

namespace Saiga
{
namespace Engine
{
struct WheeledVehicle;

namespace PhysicsDetail
{
struct VehicleEntry
{
    SpaceId space = 0;
    JPH::Ref<JPH::VehicleConstraint> constraint;
    JPH::Ref<JPH::VehicleCollisionTester> tester;
    // The constraint is a step listener of its space's system (not while the body is frozen, held or not dynamic)
    bool listening = false;
};

// The settings of a WheeledVehicle are usable (false: error names the problem)
bool validVehicle(const WheeledVehicle& v, std::string& error);
// The automatic gearbox's shift points (Jolt's 4000 / 2000 rpm, or 75 % / 35 % of a range they do not fit); false if
// the float values break Jolt's rules
bool shiftPoints(const WheeledVehicle& v, float& up, float& down);

}  // namespace PhysicsDetail
}  // namespace Engine
}  // namespace Saiga
