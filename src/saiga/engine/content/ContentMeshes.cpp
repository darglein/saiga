/**
 * Copyright (c) 2021 Darius Rückert
 * Licensed under the MIT License.
 * See LICENSE file for more information.
 */

#include "saiga/engine/content/ContentMeshes.h"

#include "saiga/engine/core/Log.h"
#include "saiga/engine/world/World.h"

namespace Saiga
{
namespace Engine
{
MeshId ContentMeshes::meshOf(const std::string& generator, uint32_t slot, const std::string& mesh)
{
    const MeshId id = mesh.empty() ? MeshId(0) : w.findMesh(mesh);
    if (id == 0 && logged.insert({generator, slot, mesh}).second)
    {
        unknown++;
        SAIGA_LOG("content", "generator '%s' slot %u: the mesh \"%s\" is not registered (its instances are not drawn)",
                  generator.c_str(), slot, mesh.c_str());
    }
    return id;
}

}  // namespace Engine
}  // namespace Saiga
