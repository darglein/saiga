/**
 * Copyright (c) 2021 Darius Rückert
 * Licensed under the MIT License.
 * See LICENSE file for more information.
 */

// The engine's typed network messages (docs/engine_design.md §13.4; S16). Spawn, ComponentChange, Snapshot and
// OwnerState are raw messages serialized once with the network visitors (Replication.cpp); registerEngineMessages
// (MessageList.h) registers all of them.

#pragma once

#include "saiga/core/math/ChunkId.h"
#include "saiga/core/math/Quaternion.h"
#include "saiga/core/math/Types.h"
#include "saiga/engine/components/LocalTransform.h"
#include "saiga/engine/net/NetIds.h"
#include "saiga/engine/net/Transport.h"

#include <cstdint>

namespace Saiga
{
namespace Engine
{
// Host -> clients: the entity (and its subtree) is destroyed; the client calls onReplicatedDestroy
struct DestroyMessage
{
    static constexpr MessageId id     = MessageId(EngineMessage::Destroy);
    static constexpr const char* name = "Destroy";
    static constexpr uint32_t version = 1;
    static constexpr Channel channel  = Channel::State;
    NetId netId                       = 0;
    template <class V>
    void visit(V& v)
    {
        v("netId", netId);
    }
};

// Host -> clients (S25, §13.4): the entity was unloaded on the host (its chunk is beyond the kept distance of every
// centre): the client removes it with its subtree without onReplicatedDestroy and frees the NetId mapping (a reload is
// a new spawn with new NetIds). One per entity, as Destroy; never for a bound NetId (state entities)
struct DespawnMessage
{
    static constexpr MessageId id     = MessageId(EngineMessage::Despawn);
    static constexpr const char* name = "Despawn";
    static constexpr uint32_t version = 1;
    static constexpr Channel channel  = Channel::State;
    NetId netId                       = 0;
    template <class V>
    void visit(V& v)
    {
        v("netId", netId);
    }
};

// Host -> clients: a reparenting (parent 0: the entity became a root) with the new LocalTransform
struct HierarchyMessage
{
    static constexpr MessageId id     = MessageId(EngineMessage::Hierarchy);
    static constexpr const char* name = "Hierarchy";
    static constexpr uint32_t version = 1;
    static constexpr Channel channel  = Channel::State;
    NetId netId                       = 0;
    NetId parent                      = 0;
    LocalTransform local;
    template <class V>
    void visit(V& v)
    {
        v("netId", netId);
        v("parent", parent);
        v("local", local);
    }
};

// Host -> owner: an effect on an owned root, applied in phase 1 (kind 0: teleport to the pose in the space; version 2,
// S21: the space); counter: the root's new command counter, which the owner stamps its owner states with. Version 3
// (S29b, C15): kind 1, an impulse on a character (World::ownerImpulse; the pose fields are unused and the counter is
// not taken: an impulse is no teleport)
struct OwnerCommandMessage
{
    static constexpr MessageId id      = MessageId(EngineMessage::OwnerCommand);
    static constexpr const char* name  = "OwnerCommand";
    static constexpr uint32_t version  = 3;
    static constexpr uint8_t kTeleport = 0;
    static constexpr uint8_t kImpulse  = 1;
    NetId netId                        = 0;
    uint8_t kind                       = kTeleport;
    Vec3 position                      = Vec3::Zero();
    Quat rotation                      = Quat::Identity();
    uint8_t counter                    = 0;
    SpaceId space                      = 0;
    Vec3 impulse                       = Vec3::Zero();
    template <class V>
    void visit(V& v)
    {
        v("netId", netId);
        v("kind", kind);
        v("position", position);
        v("rotation", rotation);
        v("counter", counter);
        v("space", space);
        v("impulse", impulse);
    }
};

// Owner -> host (S29b, §11 "Pushing", C14): the owner's character touched a host-owned body (its proxy) in the client's
// step: the contact point in the body's frame (relative to its Transform), the contact normal (unit, towards the
// character) and the character's velocity before its update. The host validates it and finishes Jolt's push impulse
// against the present body with its mass (PhysicsWorld::queuePush); at most one per character and body per client step
struct PushImpulseMessage
{
    static constexpr MessageId id     = MessageId(EngineMessage::PushImpulse);
    static constexpr const char* name = "PushImpulse";
    static constexpr uint32_t version = 1;
    static constexpr Channel channel  = Channel::State;
    NetId character                   = 0;
    NetId body                        = 0;
    Vec3 localPoint                   = Vec3::Zero();
    Vec3 normal                       = Vec3::Zero();
    Vec3 characterVelocity            = Vec3::Zero();
    template <class V>
    void visit(V& v)
    {
        v("character", character);
        v("body", body);
        v("localPoint", localPoint);
        v("normal", normal);
        v("characterVelocity", characterVelocity);
    }
};

// Owner -> host: a one-shot action of an owned player (§9.3), queued on the host with (sender, sequence)
struct PlayerActionMessage
{
    static constexpr MessageId id     = MessageId(EngineMessage::PlayerAction);
    static constexpr const char* name = "PlayerAction";
    static constexpr uint32_t version = 1;
    NetId player                      = 0;
    uint32_t action                   = 0;
    Vec3 aim                          = Vec3::Zero();
    template <class V>
    void visit(V& v)
    {
        v("player", player);
        v("action", action);
        v("aim", aim);
    }
};

// Client -> host: the client's step; echoed by Pong with the host step (the round trip in local steps)
struct PingMessage
{
    static constexpr MessageId id     = MessageId(EngineMessage::Ping);
    static constexpr const char* name = "Ping";
    static constexpr uint32_t version = 1;
    uint64_t clientStep               = 0;
    template <class V>
    void visit(V& v)
    {
        v("clientStep", clientStep);
    }
};

struct PongMessage
{
    static constexpr MessageId id     = MessageId(EngineMessage::Pong);
    static constexpr const char* name = "Pong";
    static constexpr uint32_t version = 1;
    uint64_t clientStep               = 0;
    uint64_t hostStep                 = 0;
    template <class V>
    void visit(V& v)
    {
        v("clientStep", clientStep);
        v("hostStep", hostStep);
    }
};

}  // namespace Engine
}  // namespace Saiga
