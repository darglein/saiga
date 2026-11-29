/**
 * Copyright (c) 2021 Darius Rückert
 * Licensed under the MIT License.
 * See LICENSE file for more information.
 */

#include "saiga/vulkan/scene/CascadedShadows.h"

#include <algorithm>
#include <cmath>

namespace Saiga
{
namespace Vulkan
{
using Stage  = vk::PipelineStageFlagBits2;
using Access = vk::AccessFlagBits2;

namespace
{
constexpr double kPi = 3.14159265358979323846;

// The fields whose change refits every cascade
bool sameFit(const LightingParameters& a, const LightingParameters& b)
{
    return a.cascadeCount == b.cascadeCount && a.cascadeResolution == b.cascadeResolution &&
           a.shadowDistance == b.shadowDistance && a.splitLambda == b.splitLambda &&
           a.cascadeInterval == b.cascadeInterval && a.cascadeBlend == b.cascadeBlend;
}
}  // namespace

std::vector<double> CascadedShadows::cascadeSplits(double nearPlane, double farPlane, int count, double lambda)
{
    count     = std::max(count, 1);
    nearPlane = std::max(nearPlane, 1e-3);
    farPlane  = std::max(farPlane, nearPlane * 1.001);
    std::vector<double> s(size_t(count) + 1);
    for (int i = 0; i <= count; ++i)
    {
        const double t   = double(i) / double(count);
        const double lg  = nearPlane * std::pow(farPlane / nearPlane, t);
        const double lin = nearPlane + (farPlane - nearPlane) * t;
        s[size_t(i)]     = lambda * lg + (1 - lambda) * lin;
    }
    s.front() = nearPlane;
    s.back()  = farPlane;
    return s;
}

void CascadedShadows::lightBasis(const Vec3& towardsLight, Vec3& x, Vec3& y, Vec3& z)
{
    z          = towardsLight.normalized();
    Vec3 north = Vec3(0, 0, -1);
    if (std::abs(north.dot(z)) > 0.999) north = Vec3(1, 0, 0);
    x = north.cross(z).normalized();
    y = z.cross(x);
}

int CascadedShadows::clampedResolution(const LightingParameters& p)
{
    return std::clamp(p.cascadeResolution, 256, 4096);
}

double CascadedShadows::edgeMarginTexels(const LightingParameters& p)
{
    const double offset = std::isfinite(p.normalOffsetTexels) ? std::max(double(p.normalOffsetTexels), 0.0) : 0.0;
    return kPcfMarginTexels + offset;
}

double CascadedShadows::blendBand(const LightingParameters& p, int resolution)
{
    const double texels = 2 * (edgeMarginTexels(p) + kMinBlendTexels) / double(std::max(resolution, 1));
    return std::max(std::clamp(double(p.cascadeBlend), 0.0, 0.5), texels);
}

int CascadedShadows::selectShadowLight(int previous, double sunGround, double moonGround)
{
    const bool sun = sunGround > 0, moon = moonGround > 0;
    if (!sun && !moon) return 0;
    if (!moon) return 1;
    if (!sun) return 2;
    if (previous == 1) return moonGround > 2 * sunGround ? 2 : 1;
    if (previous == 2) return sunGround > 2 * moonGround ? 1 : 2;
    return sunGround >= moonGround ? 1 : 2;
}

double CascadedShadows::groundIlluminance(double topIlluminance, double elevationRad)
{
    if (!(elevationRad > 0) || !(topIlluminance > 0)) return 0;
    const double deg     = elevationRad * 180.0 / kPi;
    const double airMass = 1.0 / (std::sin(elevationRad) + 0.50572 * std::pow(deg + 6.07995, -1.6364));
    // About 0.21 optical depth (visible band) for the clear default atmosphere, times the cosine on the ground
    return topIlluminance * std::sin(elevationRad) * std::exp(-0.21 * airMass);
}

void CascadedShadows::sliceSphere(double n, double f, double k, double& centreDistance, double& radius)
{
    // The corners at n and f with lateral radii n k and f k: (z - n)^2 + (n k)^2 = (f - z)^2 + (f k)^2
    double z = 0.5 * (n + f) * (1 + k * k);
    if (z > f) z = f;
    centreDistance = z;
    radius         = std::sqrt((f - z) * (f - z) + f * f * k * k);
}

void CascadedShadows::invalidate()
{
    for (Cascade& c : state) c = Cascade();
    activeCount = 0;
    anyFit      = false;
}

double CascadedShadows::instanceCap(const LightingParameters& p, double elevationRad)
{
    const double minEl = std::max(elevationRad, double(std::clamp(p.minShadowElevationDeg, 0.5f, 90.0f)) * kPi / 180.0);
    return double(p.maxCasterHeight) / std::sin(minEl);
}

namespace
{
// S27f: the camera frustum's projection to light xy (basis x, y): the cone from the camera spanned by the projected
// corner rays, the half angles widened by widen (radians). False: no cone (the projected rays span 180 degrees or more,
// or a ray lies along the light). normals: the two edges' inward normals in light xy
bool frustumCone(const CascadeInput& in, const Vec3& x, const Vec3& y, double widen, std::array<Vec2, 2>& normals,
                 double& tanX, double& tanY)
{
    const double halfY = std::atan(std::tan(in.fovy * 0.5)), halfX = std::atan(std::tan(in.fovy * 0.5) * in.aspect);
    // A widened half angle beyond 80 degrees: no cone (a clamped one would be narrower than the frustum)
    if (halfX + widen > 1.4 || halfY + widen > 1.4) return false;
    tanY = std::tan(halfY + widen);
    tanX = std::tan(halfX + widen);
    std::array<double, 4> angles;
    int n = 0;
    for (int sx : {-1, 1})
        for (int sy : {-1, 1})
        {
            const Vec3 d = in.cameraRotation * Vec3(sx * tanX, sy * tanY, -1.0);
            const Vec2 u(x.dot(d), y.dot(d));
            if (u.norm() < 1e-6 * d.norm()) return false;
            angles[size_t(n++)] = std::atan2(u(1), u(0));
        }
    std::sort(angles.begin(), angles.end());
    // The largest circular gap between consecutive angles: the cone is its complement
    int gapEnd = 0;
    double gap = angles[0] + 2 * kPi - angles[3];
    for (int i = 1; i < 4; ++i)
        if (angles[size_t(i)] - angles[size_t(i) - 1] > gap)
        {
            gap    = angles[size_t(i)] - angles[size_t(i) - 1];
            gapEnd = i;
        }
    if (gap <= kPi + 1e-6) return false;
    const double start = angles[size_t(gapEnd)], end = angles[size_t((gapEnd + 3) % 4)];
    // Inside: counter-clockwise of the start edge, clockwise of the end edge
    normals[0] = Vec2(-std::sin(start), std::cos(start));
    normals[1] = Vec2(std::sin(end), -std::cos(end));
    return true;
}
}  // namespace

void CascadedShadows::fitCascade(int c, const CascadeInput& in, const LightingParameters& p, const Vec3& x,
                                 const Vec3& y, const Vec3& z, const std::vector<double>& splits, double k,
                                 const Vec3& forward)
{
    Cascade& s         = state[size_t(c)];
    const int interval = c == 0 || p.forceFullUpdates ? 1 : std::max(p.cascadeInterval[size_t(c)], 1);
    const int res      = clampedResolution(p);
    const double blend = blendBand(p, res);
    const double n = splits[size_t(c)], f = splits[size_t(c) + 1];
    Vec3 centre;
    double r;
    if (interval == 1)
    {
        double zc;
        sliceSphere(n, f, k, zc, r);
        centre   = in.camera + forward * zc;
        s.margin = 0;
    }
    else
    {
        // Around the camera: the slice's far corners plus the move until the next update; quantized up (a stable
        // texel size)
        centre              = in.camera;
        const double corner = f * std::sqrt(1 + k * k);
        r                   = corner + double(interval) * std::max(in.maxSpeed, 50.0) * std::max(in.dt, 0.0);
        const double q      = std::max(f / 16.0, 1.0);
        r                   = std::ceil(r / q) * q;
        s.margin            = r - corner;
    }
    s.fitCamera        = in.camera;
    const double h     = r / (1 - blend);
    const double texel = 2 * h / double(res);
    s.valid            = true;
    s.updated          = true;
    s.lastUpdate       = in.frame;
    s.interval         = interval;
    s.axisX            = x;
    s.axisY            = y;
    s.axisZ            = z;
    s.cx               = std::round(x.dot(centre) / texel) * texel;
    s.cy               = std::round(y.dot(centre) / texel) * texel;
    s.halfExtent       = h;
    s.splitNear        = n;
    s.splitFar         = f;
    s.texelSize        = texel;
    s.resolution       = res;
    s.centre           = centre;
    s.dedup            = false;
    s.fitRotation      = in.cameraRotation;
    s.cone = frustumCone(in, x, y, interval == 1 ? 0.0 : kConeRotationMargin, s.coneNormals, s.fitTanX, s.fitTanY);
}

namespace
{
// The rectangle [cx +- half] x [cy +- half] x [z0, z1] in the light basis (x, y, z) lies inside cascade prev's caster
// volume (its rectangle shrunk to prevHalf, its depth range up to casterTop), also when prev's basis is another (the
// light moved): a point's coordinate in prev's basis differs from the one in the box's by at most |axis difference| *
// its distance from the box's centre
bool insideVolume(const CascadedShadows::Cascade& prev, double prevHalf, const Vec3& x, const Vec3& y, const Vec3& z,
                  double cx, double cy, double half, double z0, double z1)
{
    constexpr double eps = 1e-6;
    const double hz      = 0.5 * (z1 - z0);
    const Vec3 o         = x * cx + y * cy + z * (z0 + hz);
    const double rho     = std::sqrt(2 * half * half + hz * hz);
    const double dx = (prev.axisX - x).norm() * rho, dy = (prev.axisY - y).norm() * rho,
                 dz = (prev.axisZ - z).norm() * rho;
    const double oz = prev.axisZ.dot(o);
    return std::abs(prev.axisX.dot(o) - prev.cx) + half + dx <= prevHalf + eps &&
           std::abs(prev.axisY.dot(o) - prev.cy) + half + dy <= prevHalf + eps && oz - hz - dz >= prev.zFar - eps &&
           oz + hz + dz <= prev.casterTop + eps;
}
}  // namespace

void CascadedShadows::setDedup(int c, const LightingParameters& p)
{
    Cascade& s = state[size_t(c)];
    s.dedup    = false;
    if (c == 0) return;
    const Cascade& prev = state[size_t(c) - 1];
    if (!prev.valid) return;
    const double band  = blendBand(p, prev.resolution) * prev.halfExtent;
    const double guard = s.interval > 1 ? kDedupGuard * prev.halfExtent : 0.0;
    // prev's shrunk rectangle in this cascade's basis, less the rotation's slack when the bases differ, times this
    // cascade's caster depth range (shrunk by the guard)
    const Vec3 o    = prev.axisX * prev.cx + prev.axisY * prev.cy + prev.axisZ * (0.5 * (prev.zNear + prev.zFar));
    double half     = prev.halfExtent - band - guard;
    const double z0 = s.zFar + guard, z1 = s.casterTop - guard;
    if (z1 <= z0) return;
    const double hz     = 0.5 * (z1 - z0);
    const double rho    = std::sqrt(2 * half * half + hz * hz);
    const double rotate = std::max((prev.axisX - s.axisX).norm(), (prev.axisY - s.axisY).norm()) * rho;
    half -= rotate;
    if (half <= 0) return;
    const double cx = s.axisX.dot(o), cy = s.axisY.dot(o);
    if (!insideVolume(prev, prev.halfExtent - band, s.axisX, s.axisY, s.axisZ, cx, cy, half, z0, z1)) return;
    s.dedup     = true;
    s.dedupCx   = cx;
    s.dedupCy   = cy;
    s.dedupHalf = half;
    s.dedupZ0   = z0;
    s.dedupZ1   = z1;
}

bool CascadedShadows::dedupHolds(int c, const LightingParameters& p) const
{
    const Cascade& s = state[size_t(c)];
    if (!s.dedup) return true;
    const Cascade& prev = state[size_t(c) - 1];
    if (!prev.valid) return false;
    const double band = blendBand(p, prev.resolution) * prev.halfExtent;
    return insideVolume(prev, prev.halfExtent - band, s.axisX, s.axisY, s.axisZ, s.dedupCx, s.dedupCy, s.dedupHalf,
                        s.dedupZ0, s.dedupZ1);
}

void CascadedShadows::fit(const CascadeInput& in, const LightingParameters& p, bool frozen)
{
    const int count = std::clamp(p.cascadeCount, 1, kMaxCascades);
    for (Cascade& c : state) c.updated = false;
    frozenFit        = frozen;
    CascadeInput use = in;
    if (frozen && anyFit)
    {
        // Frozen: the world data and the camera stay; every valid cascade is rendered (the casters may move). After a
        // change of the parameters or the images (every cascade invalid) they are refitted once for the frozen camera
        // and light (S36a2 review, finding 11: no cascade was rendered until unfrozen)
        bool anyValid = false;
        for (int c = 0; c < activeCount; ++c) anyValid = anyValid || state[size_t(c)].valid;
        if (anyValid && sameFit(p, fittedFor))
        {
            for (int c = 0; c < activeCount; ++c) state[size_t(c)].updated = state[size_t(c)].valid;
            return;
        }
        use              = lastInput;
        use.frame        = in.frame;
        use.towardsLight = fitLight;
    }
    // A changed projection (near plane, field of view, aspect) moves every cascade's slice: all are refitted (the
    // staggered ones would keep the old slices until due; CodeRabbit #85)
    const bool projectionChanged = anyFit && (use.nearPlane != lastInput.nearPlane || use.fovy != lastInput.fovy ||
                                              use.aspect != lastInput.aspect);
    const bool refitAll          = !anyFit || !sameFit(p, fittedFor) || projectionChanged;
    if (refitAll)
        for (Cascade& c : state) c.valid = false;
    activeCount = count;
    fittedFor   = p;
    // The light in steps of shadowLightStepDeg (golden mode: exact; a first fit or a refit of all: the light itself)
    if (!anyFit || refitAll || p.forceFullUpdates ||
        std::acos(std::clamp(fitLight.dot(use.towardsLight.normalized()), -1.0, 1.0)) * 180 / kPi >
            double(p.shadowLightStepDeg))
        fitLight = use.towardsLight.normalized();
    use.towardsLight = fitLight;
    anyFit           = true;
    lastInput        = use;
    for (int c = count; c < kMaxCascades; ++c) state[size_t(c)] = Cascade();
    fitDue(use, p);
}

void CascadedShadows::fitDue(const CascadeInput& in, const LightingParameters& p)
{
    const int count = activeCount;
    Vec3 x, y, z;
    lightBasis(in.towardsLight, x, y, z);
    const std::vector<double> splits = cascadeSplits(in.nearPlane, p.shadowDistance, count, p.splitLambda);
    const double tanY                = std::tan(in.fovy * 0.5);
    const double tanX                = tanY * in.aspect;
    const double k                   = std::sqrt(tanX * tanX + tanY * tanY);
    const Vec3 forward               = in.cameraRotation * Vec3(0, 0, -1);
    const int res                    = clampedResolution(p);
    const double elevation           = std::asin(std::clamp(z(1), -1.0, 1.0));
    const double cap                 = instanceCap(p, elevation);

    // The due cascades
    for (int c = 0; c < count; ++c)
    {
        const Cascade& s = state[size_t(c)];
        // Golden mode (forceFullUpdates): every cascade every frame, fitted to its slice (deterministic)
        const int interval = c == 0 || p.forceFullUpdates ? 1 : std::max(p.cascadeInterval[size_t(c)], 1);
        bool due           = !s.valid || interval == 1 || in.frame < s.lastUpdate ||
                   in.frame - s.lastUpdate >= uint64_t(interval) || s.resolution != res ||
                   (in.camera - s.fitCamera).norm() > s.margin;
        // S27f: a staggered cascade's receiver footprint holds while the frustum stays inside the fit's widened one
        if (!due && s.cone)
        {
            const Mat3 toFit = s.fitRotation.transpose() * in.cameraRotation;
            for (int sx : {-1, 1})
                for (int sy : {-1, 1})
                {
                    const Vec3 d = toFit * Vec3(sx * tanX, sy * tanY, -1.0);
                    if (!(d(2) < 0) || std::abs(d(0)) > -d(2) * s.fitTanX || std::abs(d(1)) > -d(2) * s.fitTanY)
                        due = true;
                }
        }
        if (due) fitCascade(c, in, p, x, y, z, splits, k, forward);
    }
    // The shared depth range of every valid cascade's sphere (rendered or not: the range depends on the layout, not on
    // the due cascades), the rendered cascades' de-duplication; a cascade not rendered this frame whose stored
    // de-duplication is no longer covered by c - 1's current volume is rendered too (then the range is recomputed:
    // at most count rounds)
    for (int round = 0; round <= count; ++round)
    {
        double zNear = -1e300, zFar = 1e300;
        for (int c = 0; c < count; ++c)
        {
            const Cascade& s = state[size_t(c)];
            if (!s.valid) continue;
            const double lz = z.dot(s.centre);
            zNear           = std::max(zNear, lz + s.halfExtent);
            zFar            = std::min(zFar, lz - s.halfExtent);
        }
        for (int c = 0; c < count; ++c)
        {
            Cascade& s = state[size_t(c)];
            if (!s.updated) continue;
            s.zNear     = zNear;
            s.zFar      = zFar;
            s.casterTop = zNear + cap;
        }
        for (int c = 0; c < count; ++c)
            if (state[size_t(c)].updated) setDedup(c, p);
        bool refit = false;
        for (int c = 1; c < count; ++c)
        {
            if (state[size_t(c)].updated || !state[size_t(c)].valid || dedupHolds(c, p)) continue;
            fitCascade(c, in, p, x, y, z, splits, k, forward);
            refit = true;
        }
        if (!refit) break;
    }
}

mat4 CascadedShadows::matrix(int c, const Vec3& camera) const
{
    const Cascade& s = state[size_t(c)];
    mat4 m           = mat4::Zero();
    if (!s.valid) return mat4::Identity();
    const double h = s.halfExtent, range = std::max(s.zNear - s.zFar, 1e-3);
    // NDC x = (x.(p + camera) - cx) / h, y negated (Vulkan's y down, as the camera's projection: the winding stays),
    // depth (zNear - z.(p + camera)) / range; the translations in double
    const double tx = (s.axisX.dot(camera) - s.cx) / h;
    const double ty = -(s.axisY.dot(camera) - s.cy) / h;
    const double tz = (s.zNear - s.axisZ.dot(camera)) / range;
    for (int j = 0; j < 3; ++j)
    {
        m(0, j) = float(s.axisX(j) / h);
        m(1, j) = float(-s.axisY(j) / h);
        m(2, j) = float(-s.axisZ(j) / range);
    }
    m(0, 3) = float(tx);
    m(1, 3) = float(ty);
    m(2, 3) = float(tz);
    m(3, 3) = 1;
    return m;
}

ShadowView CascadedShadows::view(int c, const Vec3& camera, const LightingParameters& p, double elevationRad) const
{
    const Cascade& s = state[size_t(c)];
    ShadowView v;
    v.axisX         = s.axisX;
    v.axisY         = s.axisY;
    v.axisZ         = s.axisZ;
    const Vec2 rel  = Vec2(s.cx - s.axisX.dot(camera), s.cy - s.axisY.dot(camera));
    v.rectMin       = rel - Vec2(s.halfExtent, s.halfExtent);
    v.rectMax       = rel + Vec2(s.halfExtent, s.halfExtent);
    const double cz = s.axisZ.dot(camera);
    v.zMin          = s.zFar - cz;
    v.zMax          = s.zNear - cz;
    v.instanceCap   = instanceCap(p, elevationRad);
    v.terrainCap    = double(p.cascadeCasterDistance) / std::max(std::cos(std::max(elevationRad, 0.0)), 0.25);
    // De-duplication: the stored volume (CascadedShadows::fit)
    if (s.dedup)
    {
        const Vec2 pr = Vec2(s.dedupCx - s.axisX.dot(camera), s.dedupCy - s.axisY.dot(camera));
        v.dedup       = true;
        v.dedupMin    = pr - Vec2(s.dedupHalf, s.dedupHalf);
        v.dedupMax    = pr + Vec2(s.dedupHalf, s.dedupHalf);
        v.dedupZMin   = s.dedupZ0 - s.axisZ.dot(camera);
        v.dedupZMax   = s.dedupZ1 - s.axisZ.dot(camera);
        // The terrain: also inside the previous cascade's terrain volume (its near end plus the terrain cap; the bases
        // are equal or the rotation's slack is in the rectangle)
        const Cascade& prev = state[size_t(c) - 1];
        v.dedupZMaxTerrain  = std::min(v.dedupZMax, prev.zNear - prev.axisZ.dot(camera) + v.terrainCap);
    }
    v.smallRadius = double(p.smallCasterTexels) * s.texelSize;
    // S27f: the receiver footprint (camera-relative planes through the fit camera): grown by the camera's allowed move
    // until the next update (margin), the receivers' PCF footprint and normal offset (texels) and 2 m for the grass's
    // per-vertex shadows (a blade's vertices may lie just outside the frustum). Off while frozen (the camera leaves the
    // frozen fit); golden mode fits every cascade in every frame (no rotation margin)
    if (s.cone && !frozenFit && receiverFootprint)
    {
        const Vec3 apex     = s.fitCamera - camera;
        const double margin = s.margin + s.texelSize * (double(p.normalOffsetTexels) + 3.0) + 2.0;
        v.coneCount         = 2;
        for (int i = 0; i < 2; ++i)
        {
            const Vec3 n            = s.axisX * s.coneNormals[size_t(i)](0) + s.axisY * s.coneNormals[size_t(i)](1);
            v.conePlanes[size_t(i)] = Vec4(n(0), n(1), n(2), -n.dot(apex) + margin);
        }
    }
    v.lodBias  = c >= 2 ? std::max(p.shadowLodBias, 0) : 0;
    v.viewProj = matrix(c, camera);
    return v;
}

void CascadedShadows::init(VulkanBase& b)
{
    destroy();
    base = &b;
}

void CascadedShadows::releaseImages()
{
    if (!base) return;
    auto device = base->device;
    for (vk::ImageView& v : layerViews)
    {
        auto view = v;
        if (view) base->deferDelete([device, view]() { device.destroyImageView(view); });
        v = nullptr;
    }
    // Texture::destroy releases the image after the frames in flight
    if (depthArray) depthArray->destroy();
    depthArray.reset();
    imageResolution = imageLayers = 0;
}

void CascadedShadows::destroy()
{
    releaseImages();
    base = nullptr;
}

void CascadedShadows::ensureImages(int count, int resolution)
{
    if (depthArray && imageLayers == count && imageResolution == resolution) return;
    releaseImages();
    depthArray = std::make_unique<Texture2DArray>();
    depthArray->create(*base, uint32_t(resolution), uint32_t(resolution), uint32_t(count), vk::Format::eD32Sfloat,
                       vk::ImageUsageFlagBits::eDepthStencilAttachment | vk::ImageUsageFlagBits::eSampled);
    imageResolution = resolution;
    imageLayers     = count;
    for (int c = 0; c < count; ++c)
    {
        vk::ImageViewCreateInfo info({}, depthArray->image(), vk::ImageViewType::e2D, vk::Format::eD32Sfloat, {},
                                     vk::ImageSubresourceRange(vk::ImageAspectFlagBits::eDepth, 0, 1, uint32_t(c), 1));
        layerViews[size_t(c)] = base->device.createImageView(info);
    }
    // Every layer lit (1) and readable
    auto& q               = base->mainQueue;
    vk::CommandBuffer cmd = q.commandPool.createAndBeginOneTimeBuffer();
    const vk::ImageSubresourceRange range(vk::ImageAspectFlagBits::eDepth, 0, 1, 0, uint32_t(count));
    vk::ImageMemoryBarrier2 toDst(Stage::eNone, Access::eNone, Stage::eClear, Access::eTransferWrite,
                                  vk::ImageLayout::eUndefined, vk::ImageLayout::eTransferDstOptimal,
                                  VK_QUEUE_FAMILY_IGNORED, VK_QUEUE_FAMILY_IGNORED, depthArray->image(), range);
    cmd.pipelineBarrier2(vk::DependencyInfo({}, nullptr, nullptr, toDst));
    cmd.clearDepthStencilImage(depthArray->image(), vk::ImageLayout::eTransferDstOptimal,
                               vk::ClearDepthStencilValue(1.0f, 0), range);
    vk::ImageMemoryBarrier2 toRead(Stage::eClear, Access::eTransferWrite, Stage::eAllCommands,
                                   Access::eShaderSampledRead, vk::ImageLayout::eTransferDstOptimal,
                                   vk::ImageLayout::eShaderReadOnlyOptimal, VK_QUEUE_FAMILY_IGNORED,
                                   VK_QUEUE_FAMILY_IGNORED, depthArray->image(), range);
    cmd.pipelineBarrier2(vk::DependencyInfo({}, nullptr, nullptr, toRead));
    cmd.end();
    q.submitAndWait(cmd);
    q.commandPool.freeCommandBuffer(cmd);
    depthArray->setImageLayout(vk::ImageLayout::eShaderReadOnlyOptimal);
    // The cascades refit (their images are new)
    for (Cascade& c : state) c.valid = false;
}

uint64_t CascadedShadows::memoryBytes() const
{
    return uint64_t(imageResolution) * uint64_t(imageResolution) * uint64_t(imageLayers) * 4;
}

}  // namespace Vulkan
}  // namespace Saiga
