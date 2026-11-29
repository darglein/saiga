/**
 * Copyright (c) 2021 Darius Rückert
 * Licensed under the MIT License.
 * See LICENSE file for more information.
 */

#include "saiga/vulkan/scene/ImpostorFile.h"

#include "saiga/core/util/assert.h"

#include <algorithm>
#include <cmath>
#include <cstring>
#include <zstd.h>

namespace Saiga
{
namespace Vulkan
{
namespace
{
constexpr uint32_t kMagic  = 0x4D494753u;  // "SGIM"
constexpr uint32_t kFormat = 1;
constexpr float kPiF       = 3.14159265358979323846f;

uint64_t fnv(const void* data, size_t size, uint64_t h = 14695981039346656037ULL)
{
    const auto* p = static_cast<const uint8_t*>(data);
    for (size_t i = 0; i < size; ++i)
    {
        h ^= p[i];
        h *= 1099511628211ULL;
    }
    return h;
}

struct Writer
{
    std::vector<uint8_t>& out;
    template <typename T>
    void put(T v)
    {
        uint8_t b[sizeof(T)];
        std::memcpy(b, &v, sizeof(T));
        out.insert(out.end(), b, b + sizeof(T));
    }
};
struct Reader
{
    const uint8_t* p;
    size_t size, pos = 0;
    template <typename T>
    bool get(T& v)
    {
        if (pos + sizeof(T) > size) return false;
        std::memcpy(&v, p + pos, sizeof(T));
        pos += sizeof(T);
        return true;
    }
};

bool powerOfTwo(int v)
{
    return v > 0 && (v & (v - 1)) == 0;
}
int floorPowerOfTwo(int v)
{
    int p = 1;
    while (p * 2 <= v) p *= 2;
    return p;
}

float srgbToLinear(float c)
{
    return c <= 0.04045f ? c / 12.92f : std::pow((c + 0.055f) / 1.055f, 2.4f);
}
float linearToSrgb(float c)
{
    return c <= 0.0031308f ? c * 12.92f : 1.055f * std::pow(c, 1.0f / 2.4f) - 0.055f;
}
uint8_t unorm8(float v)
{
    return uint8_t(std::clamp(int(std::lround(v * 255.0f)), 0, 255));
}
float smoothstepF(float e0, float e1, float x)
{
    const float t = std::clamp((x - e0) / (e1 - e0), 0.0f, 1.0f);
    return t * t * (3 - 2 * t);
}

// The hasher of the source inputs (values by their bytes; strings with their length)
struct SourceHasher
{
    uint64_t h;
    template <typename T>
    void add(const T& v)
    {
        h = fnv(&v, sizeof(T), h);
    }
    void add(const std::string& s)
    {
        add(uint32_t(s.size()));
        h = fnv(s.data(), s.size(), h);
    }
};
}  // namespace

int ImpostorLayout::tilesPerSide() const
{
    if (kind == ImpostorKind::Octahedral) return grid;
    if (kind == ImpostorKind::Billboard) return int(std::ceil(std::sqrt(double(grid + (topView ? 1 : 0))) - 1e-9));
    return 0;
}

int ImpostorLayout::frameCount() const
{
    if (kind == ImpostorKind::Octahedral) return grid * grid;
    if (kind == ImpostorKind::Billboard) return grid + (topView ? 1 : 0);
    return 0;
}

ivec2 ImpostorLayout::tile(int frame) const
{
    const int g = tilesPerSide();
    return g > 0 ? ivec2(frame % g, frame / g) : ivec2(0, 0);
}

vec3 ImpostorLayout::direction(int frame) const
{
    if (kind == ImpostorKind::Octahedral)
    {
        const int i = frame % grid, j = frame / grid;
        const vec2 g(float(i) / float(grid - 1) * 2 - 1, float(j) / float(grid - 1) * 2 - 1);
        return impostorOctDecode(g, hemisphere);
    }
    if (frame >= grid) return vec3(0, 1, 0);
    const float a = 2 * kPiF * float(frame) / float(grid);
    const float e = captureElevationDeg * kPiF / 180;
    return vec3(std::cos(e) * std::cos(a), std::sin(e), std::cos(e) * std::sin(a));
}

bool impostorLayout(const ImpostorOptions& o, int layerSize, ImpostorLayout& out, std::string& error)
{
    out                     = ImpostorLayout();
    out.kind                = o.kind;
    out.hemisphere          = o.hemisphere;
    out.topView             = o.topView;
    out.grid                = o.grid;
    out.captureElevationDeg = o.captureElevationDeg;
    out.layerSize           = layerSize;
    if (o.kind == ImpostorKind::None)
    {
        error = "no impostor";
        return false;
    }
    if (o.kind == ImpostorKind::Octahedral && (o.grid < 2 || o.grid > 16))
    {
        error = "an octahedral impostor's grid is 2..16";
        return false;
    }
    if (o.kind == ImpostorKind::Billboard && (o.grid < 1 || o.grid > 32))
    {
        error = "a billboard impostor has 1..32 views";
        return false;
    }
    if (!(std::abs(o.captureElevationDeg) < 89))
    {
        error = "the capture elevation is in (-89, 89) degrees";
        return false;
    }
    if (!powerOfTwo(layerSize) || layerSize < 64 || layerSize > 4096)
    {
        error = "the impostor layer size is a power of two 64..4096";
        return false;
    }
    const int tiles = out.tilesPerSide();
    out.frameSize   = o.frameSize > 0 ? o.frameSize : floorPowerOfTwo(layerSize / tiles);
    // A power of two (CodeRabbit: a frame of 5 texels made the mips average texels of two frames) compared before any
    // product (no overflow)
    if (out.frameSize < 4 || !powerOfTwo(out.frameSize) || out.frameSize > layerSize / tiles)
    {
        error = "the frames (" + std::to_string(tiles) + " x " + std::to_string(out.frameSize) +
                " texels per side) do not fit the layer of " + std::to_string(layerSize) + " texels";
        return false;
    }
    return true;
}

void impostorFrameBasis(const vec3& d, vec3& x, vec3& y)
{
    const vec3 ref = std::abs(d(1)) < 0.999f ? vec3(0, 1, 0) : vec3(0, 0, -1);
    x              = ref.cross(d).normalized();
    y              = d.cross(x);
}

vec2 impostorOctEncode(const vec3& d, bool hemisphere)
{
    const float l1 = std::abs(d(0)) + std::abs(d(1)) + std::abs(d(2));
    vec3 p         = l1 > 0 ? vec3(d / l1) : vec3(0, 1, 0);
    if (hemisphere) return vec2(p(0) + p(2), p(2) - p(0));
    if (p(1) < 0)
    {
        const float x = (1 - std::abs(p(2))) * (p(0) >= 0 ? 1.0f : -1.0f);
        const float z = (1 - std::abs(p(0))) * (p(2) >= 0 ? 1.0f : -1.0f);
        return vec2(x, z);
    }
    return vec2(p(0), p(2));
}

vec3 impostorOctDecode(const vec2& g, bool hemisphere)
{
    if (hemisphere)
    {
        const float x = (g(0) - g(1)) * 0.5f, z = (g(0) + g(1)) * 0.5f;
        return vec3(x, 1 - std::abs(x) - std::abs(z), z).normalized();
    }
    vec3 n(g(0), 1 - std::abs(g(0)) - std::abs(g(1)), g(1));
    if (n(1) < 0)
    {
        const float x = (1 - std::abs(n(2))) * (n(0) >= 0 ? 1.0f : -1.0f);
        const float z = (1 - std::abs(n(0))) * (n(2) >= 0 ? 1.0f : -1.0f);
        n(0)          = x;
        n(2)          = z;
    }
    return n.normalized();
}

ImpostorFrameWeights impostorFrameWeights(const ImpostorLayout& l, const vec3& vIn)
{
    ImpostorFrameWeights r;
    vec3 v = vIn;
    if (l.kind == ImpostorKind::Octahedral)
    {
        if (l.hemisphere) v(1) = std::max(v(1), 0.0f);
        v              = v.norm() > 1e-12f ? vec3(v.normalized()) : vec3(0, 1, 0);
        const int n    = l.grid;
        const vec2 g   = (impostorOctEncode(v, l.hemisphere) * 0.5f + vec2(0.5f, 0.5f)) * float(n - 1);
        const int cx   = std::clamp(int(std::floor(g(0))), 0, n - 2);
        const int cy   = std::clamp(int(std::floor(g(1))), 0, n - 2);
        const float fx = std::clamp(g(0) - float(cx), 0.0f, 1.0f);
        const float fy = std::clamp(g(1) - float(cy), 0.0f, 1.0f);
        auto index     = [n](int i, int j) { return j * n + i; };
        if (fx + fy < 1)
        {
            r.frame  = {index(cx, cy), index(cx + 1, cy), index(cx, cy + 1)};
            r.weight = {1 - fx - fy, fx, fy};
        }
        else
        {
            r.frame  = {index(cx + 1, cy + 1), index(cx + 1, cy), index(cx, cy + 1)};
            r.weight = {fx + fy - 1, 1 - fy, 1 - fx};
        }
        return r;
    }
    if (l.kind == ImpostorKind::Billboard)
    {
        const int k = l.grid;
        float az    = std::atan2(v(2), v(0));
        if (az < 0) az += 2 * kPiF;
        const float s   = az / (2 * kPiF / float(k));
        const int k0    = int(std::floor(s)) % k;
        const float w   = s - std::floor(s);
        const int k1    = (k0 + 1) % k;
        const float len = v.norm();
        const float el  = len > 0 ? std::asin(std::clamp(v(1) / len, -1.0f, 1.0f)) : 0;
        const float wt  = l.topView ? smoothstepF(45 * kPiF / 180, 80 * kPiF / 180, el) : 0;
        r.frame         = {k0, k1, l.topView ? k : k0};
        r.weight        = {(1 - wt) * (1 - w), (1 - wt) * w, wt};
    }
    return r;
}

void encodeImpostorFile(const ImpostorAtlasData& d, std::vector<uint8_t>& out)
{
    out.clear();
    Writer w{out};
    w.put(kMagic);
    w.put(kFormat);
    w.put(d.sourceHash);
    w.put(uint8_t(d.layout.kind));
    w.put(uint8_t(d.layout.hemisphere ? 1 : 0));
    w.put(uint8_t(d.layout.topView ? 1 : 0));
    w.put(uint8_t(0));
    w.put(uint16_t(d.layout.grid));
    w.put(uint16_t(d.layout.frameSize));
    w.put(uint16_t(d.layout.layerSize));
    w.put(uint16_t(0));
    for (int i = 0; i < 3; ++i) w.put(d.sphereCenter(i));
    w.put(d.radius);
    w.put(d.layout.captureElevationDeg);
    for (const std::vector<uint8_t>* img : {&d.albedo, &d.normalDepth, &d.material})
    {
        std::vector<uint8_t> frame(ZSTD_compressBound(img->size()));
        const size_t n = ZSTD_compress(frame.data(), frame.size(), img->data(), img->size(), 9);
        SAIGA_ASSERT(!ZSTD_isError(n), "encodeImpostorFile: zstd compression failed");
        w.put(uint32_t(img->size()));
        w.put(uint32_t(n));
        out.insert(out.end(), frame.begin(), frame.begin() + std::ptrdiff_t(n));
    }
    w.put(fnv(out.data(), out.size()));
}

bool decodeImpostorFile(const uint8_t* data, size_t size, ImpostorAtlasData& out, std::string& error)
{
    out = ImpostorAtlasData();
    if (size < 8 + 48)
    {
        error = "too short for an impostor file";
        return false;
    }
    uint64_t stored = 0;
    std::memcpy(&stored, data + size - 8, 8);
    if (fnv(data, size - 8) != stored)
    {
        error = "the checksum does not match";
        return false;
    }
    Reader r{data, size - 8};
    uint32_t magic = 0, format = 0;
    uint8_t kind = 0, hemi = 0, top = 0, res8 = 0;
    uint16_t grid = 0, frameSize = 0, layerSize = 0, res16 = 0;
    bool ok = r.get(magic) && r.get(format);
    if (!ok || magic != kMagic)
    {
        error = "not an impostor file (magic)";
        return false;
    }
    if (format != kFormat)
    {
        error = "unknown impostor file format " + std::to_string(format);
        return false;
    }
    ok = r.get(out.sourceHash) && r.get(kind) && r.get(hemi) && r.get(top) && r.get(res8) && r.get(grid) &&
         r.get(frameSize) && r.get(layerSize) && r.get(res16);
    for (int i = 0; i < 3 && ok; ++i) ok = r.get(out.sphereCenter(i));
    ok = ok && r.get(out.radius) && r.get(out.layout.captureElevationDeg);
    if (!ok || (kind != 1 && kind != 2) || hemi > 1 || top > 1)
    {
        error = "an invalid impostor header";
        return false;
    }
    out.layout.kind       = ImpostorKind(kind);
    out.layout.hemisphere = hemi != 0;
    out.layout.topView    = top != 0;
    out.layout.grid       = grid;
    out.layout.frameSize  = frameSize;
    out.layout.layerSize  = layerSize;
    // The grid bounded before frameCount() / tilesPerSide() (CodeRabbit: a grid of 65535 overflowed grid * grid)
    if (grid < 1 || grid > 32 || !powerOfTwo(layerSize) || layerSize < 64 || layerSize > 4096 || frameSize < 4 ||
        out.layout.frameCount() <= 0 || frameSize > layerSize / out.layout.tilesPerSide() || !(out.radius > 0) ||
        !std::isfinite(out.radius))
    {
        error = "an invalid impostor layout";
        return false;
    }
    {
        // The header must be a layout impostorLayout gives (S27 review: an octahedral grid of 1 passed and made the
        // frame lookup's clamp undefined)
        ImpostorOptions o;
        o.kind                = out.layout.kind;
        o.hemisphere          = out.layout.hemisphere;
        o.topView             = out.layout.topView;
        o.grid                = out.layout.grid;
        o.captureElevationDeg = out.layout.captureElevationDeg;
        o.frameSize           = out.layout.frameSize;
        ImpostorLayout check;
        std::string why;
        if (!impostorLayout(o, layerSize, check, why) || !(check == out.layout) || !out.sphereCenter.allFinite())
        {
            error = "an invalid impostor layout" + (why.empty() ? std::string() : ": " + why);
            return false;
        }
    }
    const size_t texels             = size_t(layerSize) * size_t(layerSize);
    const size_t sizes[3]           = {texels * 4, texels * 4, texels * 2};
    std::vector<uint8_t>* images[3] = {&out.albedo, &out.normalDepth, &out.material};
    for (int k = 0; k < 3; ++k)
    {
        uint32_t raw = 0, packed = 0;
        if (!r.get(raw) || !r.get(packed) || raw != sizes[k] || r.pos + packed > r.size)
        {
            error = "an invalid impostor image";
            return false;
        }
        images[k]->resize(raw);
        const size_t n = ZSTD_decompress(images[k]->data(), raw, data + r.pos, packed);
        if (ZSTD_isError(n) || n != raw)
        {
            error = "an impostor image does not decompress";
            return false;
        }
        r.pos += packed;
    }
    if (r.pos != r.size)
    {
        error = "bytes left over in the impostor file";
        return false;
    }
    return true;
}

std::string impostorFileName(const std::string& meshName, ImpostorKind kind)
{
    // Injective: a prefix-free code ('/' -> "_", '_' -> "-_", '-' -> "--", every other character itself). S27 review:
    // "a/b" and "a_b" shared a file; CodeRabbit: doubling '_' still mapped "a/_b" and "a_/b" to one file
    std::string n;
    for (char c : meshName)
    {
        if (c == '/')
            n += '_';
        else if (c == '_')
            n += "-_";
        else if (c == '-')
            n += "--";
        else
            n += c;
    }
    return n + "." + impostorKindName(kind) + ".impostor";
}

uint64_t impostorSourceHash(const ImpostorSourceInputs& in)
{
    const char* seed = "saiga.impostor.source.v1";
    SourceHasher h{fnv(seed, std::strlen(seed))};
    h.add(kImpostorBakerVersion);
    h.add(in.meshName);
    h.add(in.assetVersion);
    h.add(uint8_t(in.layout.kind));
    h.add(uint8_t(in.layout.hemisphere));
    h.add(uint8_t(in.layout.topView));
    h.add(int32_t(in.layout.grid));
    h.add(in.layout.captureElevationDeg);
    h.add(int32_t(in.layout.frameSize));
    h.add(int32_t(in.layout.layerSize));
    const MaterialData& m = in.material;
    h.add(uint8_t(m.model));
    h.add(uint8_t(m.usePalette));
    for (int i = 0; i < 4; ++i) h.add(m.baseColor(i));
    h.add(m.roughness);
    h.add(m.metalness);
    h.add(uint8_t(m.alphaMask));
    h.add(uint8_t(m.twoSided));
    h.add(m.pipelineClass);
    h.add(uint32_t(in.palette.size()));
    for (const PaletteEntry& p : in.palette)
    {
        for (int i = 0; i < 4; ++i) h.add(p.color(i));
        h.add(p.roughness);
        h.add(p.metalness);
    }
    h.add(uint8_t(in.foliage));
    if (in.foliage)
    {
        h.add(in.foliageSeed);
        h.add(in.alphaCutoff);
        for (int i = 0; i < 3; ++i) h.add(in.leaves(i));
        for (int i = 0; i < 3; ++i) h.add(in.bark(i));
    }
    return h.h;
}

std::vector<ImpostorMip> impostorMipChain(const ImpostorAtlasData& d, int levels)
{
    const ImpostorLayout& l = d.layout;
    std::vector<ImpostorMip> chain;
    ImpostorMip base;
    base.size        = l.layerSize;
    base.albedo      = d.albedo;
    base.normalDepth = d.normalDepth;
    base.material    = d.material;
    chain.push_back(std::move(base));
    const int tiles = l.tilesPerSide();
    // The level-0 coverage per tile: the fraction of texels at or above the alpha test
    std::vector<float> target(size_t(tiles * tiles), 0);
    {
        const int n = l.layerSize, ts = l.frameSize;
        for (int ty = 0; ty < tiles; ++ty)
            for (int tx = 0; tx < tiles; ++tx)
            {
                int covered = 0;
                for (int y = ty * ts; y < (ty + 1) * ts; ++y)
                    for (int x = tx * ts; x < (tx + 1) * ts; ++x) covered += d.albedo[size_t(y * n + x) * 4 + 3] >= 128;
                target[size_t(ty * tiles + tx)] = float(covered) / float(ts * ts);
            }
    }
    for (int level = 1; level < levels; ++level)
    {
        const ImpostorMip& p = chain.back();
        const int n          = p.size / 2;
        const int ts         = l.frameSize >> level;
        if (n < 1 || ts < 1) break;
        ImpostorMip m;
        m.size = n;
        m.albedo.assign(size_t(n * n) * 4, 0);
        m.normalDepth.assign(size_t(n * n) * 4, 0);
        m.material.assign(size_t(n * n) * 2, 0);
        std::vector<float> alpha(size_t(n * n), 0);
        for (int y = 0; y < n; ++y)
            for (int x = 0; x < n; ++x)
            {
                float a = 0, wsum = 0;
                vec3 c(0, 0, 0), nrm(0, 0, 0);
                float depth = 0, rough = 0, metal = 0;
                vec3 cu(0, 0, 0), nu(0, 0, 0);
                float du = 0, ru = 0, mu = 0;
                for (int k = 0; k < 4; ++k)
                {
                    const size_t s = size_t((2 * y + (k >> 1)) * p.size + 2 * x + (k & 1));
                    const float sa = p.albedo[s * 4 + 3] / 255.0f;
                    vec3 col, nn;
                    for (int i = 0; i < 3; ++i)
                    {
                        col(i) = srgbToLinear(p.albedo[s * 4 + size_t(i)] / 255.0f);
                        nn(i)  = p.normalDepth[s * 4 + size_t(i)] / 255.0f * 2 - 1;
                    }
                    const float dd = p.normalDepth[s * 4 + 3] / 255.0f;
                    const float rr = p.material[s * 2] / 255.0f, mm = p.material[s * 2 + 1] / 255.0f;
                    a += sa;
                    wsum += sa;
                    c += col * sa;
                    nrm += nn * sa;
                    depth += dd * sa;
                    rough += rr * sa;
                    metal += mm * sa;
                    cu += col;
                    nu += nn;
                    du += dd;
                    ru += rr;
                    mu += mm;
                }
                // Without coverage the plain mean (the dilated values)
                if (wsum <= 0)
                {
                    wsum  = 4;
                    c     = cu;
                    nrm   = nu;
                    depth = du;
                    rough = ru;
                    metal = mu;
                }
                const size_t t = size_t(y * n + x);
                alpha[t]       = a / 4;
                c /= wsum;
                nrm = nrm.norm() > 1e-6f ? vec3(nrm.normalized()) : vec3(0, 0, 1);
                for (int i = 0; i < 3; ++i)
                {
                    m.albedo[t * 4 + size_t(i)]      = unorm8(linearToSrgb(c(i)));
                    m.normalDepth[t * 4 + size_t(i)] = unorm8(nrm(i) * 0.5f + 0.5f);
                }
                m.normalDepth[t * 4 + 3] = unorm8(depth / wsum);
                m.material[t * 2]        = unorm8(rough / wsum);
                m.material[t * 2 + 1]    = unorm8(metal / wsum);
            }
        // Coverage preservation per tile: the scale of the alpha whose test fraction matches level 0's
        for (int ty = 0; ty < tiles; ++ty)
            for (int tx = 0; tx < tiles; ++tx)
            {
                const float want = target[size_t(ty * tiles + tx)];
                auto fraction    = [&](float scale)
                {
                    int covered = 0;
                    for (int y = ty * ts; y < (ty + 1) * ts; ++y)
                        for (int x = tx * ts; x < (tx + 1) * ts; ++x)
                            covered += std::min(alpha[size_t(y * n + x)] * scale, 1.0f) >= 0.5f;
                    return float(covered) / float(ts * ts);
                };
                float lo = 0, hi = 4, scale = 1;
                if (want > 0)
                {
                    for (int it = 0; it < 14; ++it)
                    {
                        scale = 0.5f * (lo + hi);
                        if (fraction(scale) < want)
                            lo = scale;
                        else
                            hi = scale;
                    }
                    scale = hi;
                }
                for (int y = ty * ts; y < (ty + 1) * ts; ++y)
                    for (int x = tx * ts; x < (tx + 1) * ts; ++x)
                        alpha[size_t(y * n + x)] = std::min(alpha[size_t(y * n + x)] * scale, 1.0f);
            }
        for (size_t t = 0; t < alpha.size(); ++t) m.albedo[t * 4 + 3] = unorm8(alpha[t]);
        chain.push_back(std::move(m));
    }
    return chain;
}

void dilateImpostor(ImpostorAtlasData& d)
{
    const ImpostorLayout& l = d.layout;
    const int n = l.layerSize, ts = l.frameSize, tiles = l.tilesPerSide();
    std::vector<uint8_t> filled(size_t(n * n), 0);
    for (size_t t = 0; t < filled.size(); ++t) filled[t] = d.albedo[t * 4 + 3] > 0 ? 1 : 0;
    // The channels of a texel: albedo RGB, normal + depth, material
    auto copyAverage = [&](int x, int y, const std::vector<int>& from)
    {
        const size_t t = size_t(y * n + x);
        int sums[9]    = {0, 0, 0, 0, 0, 0, 0, 0, 0};
        for (int s : from)
        {
            for (int i = 0; i < 3; ++i) sums[i] += d.albedo[size_t(s) * 4 + size_t(i)];
            for (int i = 0; i < 4; ++i) sums[3 + i] += d.normalDepth[size_t(s) * 4 + size_t(i)];
            for (int i = 0; i < 2; ++i) sums[7 + i] += d.material[size_t(s) * 2 + size_t(i)];
        }
        const int c = int(from.size());
        for (int i = 0; i < 3; ++i) d.albedo[t * 4 + size_t(i)] = uint8_t((sums[i] + c / 2) / c);
        for (int i = 0; i < 4; ++i) d.normalDepth[t * 4 + size_t(i)] = uint8_t((sums[3 + i] + c / 2) / c);
        for (int i = 0; i < 2; ++i) d.material[t * 2 + size_t(i)] = uint8_t((sums[7 + i] + c / 2) / c);
    };
    for (int ty = 0; ty < tiles; ++ty)
        for (int tx = 0; tx < tiles; ++tx)
        {
            const int x0 = tx * ts, y0 = ty * ts;
            std::vector<int> covered;
            for (int y = y0; y < y0 + ts; ++y)
                for (int x = x0; x < x0 + ts; ++x)
                    if (filled[size_t(y * n + x)]) covered.push_back(y * n + x);
            if (covered.empty()) continue;
            // Rings: the empty texels next to filled ones take their mean, until the tile is filled or the rings
            // reached 8 texels; the rest the tile's covered mean
            for (int ring = 0; ring < 8; ++ring)
            {
                std::vector<std::pair<int, std::vector<int>>> next;
                for (int y = y0; y < y0 + ts; ++y)
                    for (int x = x0; x < x0 + ts; ++x)
                    {
                        if (filled[size_t(y * n + x)]) continue;
                        std::vector<int> from;
                        for (int dy = -1; dy <= 1; ++dy)
                            for (int dx = -1; dx <= 1; ++dx)
                            {
                                const int nx = x + dx, ny = y + dy;
                                if ((dx || dy) && nx >= x0 && nx < x0 + ts && ny >= y0 && ny < y0 + ts &&
                                    filled[size_t(ny * n + nx)])
                                    from.push_back(ny * n + nx);
                            }
                        if (!from.empty()) next.emplace_back(y * n + x, std::move(from));
                    }
                if (next.empty()) break;
                for (auto& [t, from] : next) copyAverage(t % n, t / n, from);
                for (auto& e : next) filled[size_t(e.first)] = 1;
            }
            // The covered mean, once per tile
            int first = -1;
            for (int y = y0; y < y0 + ts && first < 0; ++y)
                for (int x = x0; x < x0 + ts; ++x)
                    if (!filled[size_t(y * n + x)])
                    {
                        copyAverage(x, y, covered);
                        first = y * n + x;
                        break;
                    }
            if (first < 0) continue;
            for (int y = y0; y < y0 + ts; ++y)
                for (int x = x0; x < x0 + ts; ++x)
                {
                    const size_t t = size_t(y * n + x);
                    if (filled[t] || int(t) == first) continue;
                    std::memcpy(&d.albedo[t * 4], &d.albedo[size_t(first) * 4], 3);
                    std::memcpy(&d.normalDepth[t * 4], &d.normalDepth[size_t(first) * 4], 4);
                    std::memcpy(&d.material[t * 2], &d.material[size_t(first) * 2], 2);
                }
        }
}

}  // namespace Vulkan
}  // namespace Saiga
