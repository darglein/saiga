/**
 * Copyright (c) 2021 Darius Rückert
 * Licensed under the MIT License.
 * See LICENSE file for more information.
 */

#pragma once

#include "games/common/GameMath.h"

#include <string>

namespace Saiga
{
namespace Game
{
// What the hero wants this step (the demo runner's and characterControllerSystem's input)
struct CharacterInput
{
    // Desired horizontal direction (world xz, length <= 1)
    Vec3 move = Vec3(0, 0, 0);
    bool walk = false;
    // Jump key held (variable jump height) and pressed this step
    bool jumpHeld = false, jumpPressed = false;
};

// The data file data/platformer/character_parameters.json (reload_data tunes it live). S29a: the hero is Jolt's
// CharacterVirtual (CharacterBody): radius and height size its capsule (applied at the next restart), stepHeight is
// its CharacterBody::stepHeight (written by the owner), gravity its gravityFactor; the jump policy (coyote time, the
// buffer, the variable height) and the accelerations stay the game's
struct CharacterParameters
{
    static constexpr const char* name = "CharacterParameters";
    static constexpr uint32_t version = 2;

    // The capsule: radius and total height (its bottom at the feet)
    double radius = 0.35, height = 1.8;
    double gravity = 25, jumpSpeed = 9;
    double runSpeed = 6.5, walkSpeed = 2.5;
    double groundAcceleration = 45, airAcceleration = 14;
    // Jumping shortly after leaving a ledge (coyote time) and shortly before landing (buffer)
    double coyoteTime = 0.1, jumpBuffer = 0.12;
    // Turning towards the movement direction (1/s)
    double turnRate = 12;
    // S29a: the highest step the hero walks up (m)
    double stepHeight = 0.3;

    template <class V>
    void visit(V& v)
    {
        v("radius", radius);
        v("height", height);
        v("gravity", gravity);
        v("jumpSpeed", jumpSpeed);
        v("runSpeed", runSpeed);
        v("walkSpeed", walkSpeed);
        v("groundAcceleration", groundAcceleration);
        v("airAcceleration", airAcceleration);
        v("coyoteTime", coyoteTime);
        v("jumpBuffer", jumpBuffer);
        v("turnRate", turnRate);
        v("stepHeight", stepHeight);
    }
    // Checked when the data file is read (load and reload_data): a capsule needs height > 2 radius
    bool validate(std::string& error) const
    {
        if (!(radius >= 0.01 && height > 2 * radius && gravity >= 0 && jumpSpeed >= 0 && runSpeed >= 0 &&
              walkSpeed >= 0 && groundAcceleration >= 0 && airAcceleration >= 0 && coyoteTime >= 0 && jumpBuffer >= 0 &&
              turnRate >= 0 && stepHeight >= 0 && stepHeight < height))
        {
            error =
                "radius >= 0.01, height > 2 radius, 0 <= stepHeight < height, and the speeds, accelerations, times and "
                "rates >= 0";
            return false;
        }
        return true;
    }
};

// The state the animation reads (the renderer's motion cache of a hero: CharacterMotion and CharacterBody)
struct CharacterState
{
    // Feet position
    Vec3 position = Vec3(0, 0, 0);
    Vec3 velocity = Vec3(0, 0, 0);
    // Facing (see yawRotation)
    double yaw     = 0;
    bool grounded  = false;
    double airTime = 0;
    // Set in the step that landed: the vertical speed at impact (m/s, positive)
    double landingSpeed = 0;
    bool jumped         = false;
};

}  // namespace Game
}  // namespace Saiga
