/**
 * Copyright (c) 2021 Darius Rückert
 * Licensed under the MIT License.
 * See LICENSE file for more information.
 */

// ContentMeshes (docs/engine_design.md §10.1, §12.1; S23b, moved out of ContentRenderSystem in S27a): the mesh of a
// generator slot's mesh name for the content render sets and the far nodes, with the unknown-mesh logging (once per
// generator, slot and name, for both systems: the World's ContentRenderSystem owns the one instance).

#pragma once

#include "saiga/engine/sync/RenderSink.h"
#include "saiga/export.h"

#include <cstdint>
#include <set>
#include <string>
#include <tuple>

namespace Saiga
{
namespace Engine
{
class World;

class SAIGA_ENGINE_API ContentMeshes
{
   public:
    explicit ContentMeshes(const World& world) : w(world) {}
    // The registered mesh of the name (0: an empty name, or not registered: logged once, counted)
    MeshId meshOf(const std::string& generator, uint32_t slot, const std::string& mesh);
    uint64_t unknownMeshes() const { return unknown; }

   private:
    const World& w;
    std::set<std::tuple<std::string, uint32_t, std::string>> logged;
    uint64_t unknown = 0;
};

}  // namespace Engine
}  // namespace Saiga
