/**
 * Copyright (c) 2021 Darius Rückert
 * Licensed under the MIT License.
 * See LICENSE file for more information.
 */

#pragma once

#include "saiga/vulkan/scene/RenderSceneTypes.h"

#include <array>
#include <cstdint>
#include <string>
#include <vector>

namespace Saiga
{
namespace Vulkan
{
// The impostor of a mesh (S27c, docs/engine_design.md §10.4, §14; docs/stages/S27_far_content.plan.md "Impostor capture
// and shading"): the frame layout of its atlas layer, the CPU references of shader/vulkan/scene/impostor_common.glsl
// (keep both in sync), the decoded .impostor file and its codec.

// The version of the baker (part of every source hash: a change of the capture or the encoding re-bakes every file)
// 2: one-sided classes captured with back-face culling (CodeRabbit, S27c round 1)
constexpr uint32_t kImpostorBakerVersion = 2;

// The frames of a layer: octahedral grid x grid frames at tile (i, j) of a grid x grid tiling; billboard: grid views
// and the top view (last) at tile (k mod G, k / G) of a G x G tiling, G = ceil(sqrt(views + top)). frameSize texels per
// frame side, layerSize per layer side
struct SAIGA_VULKAN_API ImpostorLayout
{
    ImpostorKind kind         = ImpostorKind::None;
    bool hemisphere           = true;
    bool topView              = true;
    int grid                  = 8;
    float captureElevationDeg = 0;
    int frameSize             = 64;
    int layerSize             = 512;

    // Tiles per side of the layer
    int tilesPerSide() const;
    int frameCount() const;
    // Frame k's tile (column, row)
    ivec2 tile(int frame) const;
    // The direction of frame k (mesh space, unit, from the sphere centre towards the capture camera)
    vec3 direction(int frame) const;
    bool operator==(const ImpostorLayout& o) const
    {
        return kind == o.kind && hemisphere == o.hemisphere && topView == o.topView && grid == o.grid &&
               captureElevationDeg == o.captureElevationDeg && frameSize == o.frameSize && layerSize == o.layerSize;
    }
};

// The layout of a mesh's options in a layer of layerSize texels (frameSize 0: the default of ImpostorOptions); false
// and an error if the options are invalid (grid 2..16 octahedral, 1..32 billboard views; the frames do not fit)
SAIGA_VULKAN_API bool impostorLayout(const ImpostorOptions& options, int layerSize, ImpostorLayout& out,
                                     std::string& error);

// The basis of a frame: X = normalize(cross(ref, d)), Y = cross(d, X) with ref = +y (|d.y| < 0.999) or -z
SAIGA_VULKAN_API void impostorFrameBasis(const vec3& d, vec3& x, vec3& y);
// The octahedral maps (g in [-1, 1]^2): hemisphere p = d / |d|_1, g = (p.x + p.z, p.z - p.x); the full sphere: the
// standard map with +y up (g = p.xz, folded for y < 0)
SAIGA_VULKAN_API vec2 impostorOctEncode(const vec3& d, bool hemisphere);
SAIGA_VULKAN_API vec3 impostorOctDecode(const vec2& g, bool hemisphere);

// The three frames of a view direction v (mesh space, from the sphere centre towards the viewer) and their weights
// (sum 1): octahedral the triangle of the grid cell around encode(v) (the hemisphere clamps v.y >= 0); billboard the
// two azimuth neighbours and the top view with smoothstep(45, 80 degrees, elevation)
struct ImpostorFrameWeights
{
    std::array<int, 3> frame    = {0, 0, 0};
    std::array<float, 3> weight = {1, 0, 0};
};
SAIGA_VULKAN_API ImpostorFrameWeights impostorFrameWeights(const ImpostorLayout& layout, const vec3& v);

// The decoded .impostor file (docs/stages/S27_far_content.plan.md "Data formats"): the layout, the capture sphere (mesh
// space) and the three images of the layer at mip 0, layerSize^2 texels each, row 0 at v = 0: albedo + coverage (RGBA8,
// sRGB RGB and linear coverage), object-space normal + depth (RGBA8: n * 0.5 + 0.5, dot(p - c, d) / R * 0.5 + 0.5),
// roughness + metalness (RG8)
struct ImpostorAtlasData
{
    uint64_t sourceHash = 0;
    ImpostorLayout layout;
    vec3 sphereCenter = vec3(0, 0, 0);
    float radius      = 0;
    std::vector<uint8_t> albedo, normalDepth, material;
};

// The encoding (magic "SGIM", format 1, the header, three zstd frames, the FNV-1a 64 trailer)
SAIGA_VULKAN_API void encodeImpostorFile(const ImpostorAtlasData& data, std::vector<uint8_t>& out);
// False and an error for a wrong magic, format, checksum, header or image size
SAIGA_VULKAN_API bool decodeImpostorFile(const uint8_t* data, size_t size, ImpostorAtlasData& out, std::string& error);
// <name with every '/' replaced by '_'>.<kind>.impostor (e.g. flight/spruce -> flight_spruce.octahedral.impostor)
SAIGA_VULKAN_API std::string impostorFileName(const std::string& meshName, ImpostorKind kind);

// The inputs of an impostor's source hash (H14): the generating inputs, never float geometry (a procedural builder's
// floats may differ per compiler or libm and would make committed files stale)
struct ImpostorSourceInputs
{
    std::string meshName;
    uint32_t assetVersion = 0;
    ImpostorLayout layout;
    MaterialData material;
    // The palette when the material reads it
    std::vector<PaletteEntry> palette;
    // The PrototypeFoliage class: the foliage texture's seed, the alpha cutoff and the leaves' and the bark's albedo
    bool foliage         = false;
    uint32_t foliageSeed = 0;
    float alphaCutoff    = 0;
    vec3 leaves = vec3(0, 0, 0), bark = vec3(0, 0, 0);
};
// FNV-1a 64 seeded "saiga.impostor.source.v1" over the baker version and the inputs
SAIGA_VULKAN_API uint64_t impostorSourceHash(const ImpostorSourceInputs& in);

// The mip chain of a layer (level 0 the data's images): 2 x 2 box filters weighted by the coverage (colour in linear
// space, normals renormalized), per frame tile the coverage scaled so that the fraction of texels at or above the alpha
// test (0.5) stays the level-0 fraction (coverage-preserving alpha); levels until a frame is one texel or `levels`
struct ImpostorMip
{
    int size = 0;
    std::vector<uint8_t> albedo, normalDepth, material;
};
SAIGA_VULKAN_API std::vector<ImpostorMip> impostorMipChain(const ImpostorAtlasData& data, int levels);

// Fills the texels without coverage of every frame tile with the colour, normal, depth and material of their covered
// neighbours (iterated rings; the rest with the tile's mean), so filtering at the silhouette does not darken it
SAIGA_VULKAN_API void dilateImpostor(ImpostorAtlasData& data);

}  // namespace Vulkan
}  // namespace Saiga
