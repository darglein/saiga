/**
 * Copyright (c) 2021 Darius Rückert
 * Licensed under the MIT License.
 * See LICENSE file for more information.
 */

// TextureUploadQueue: texture uploads that the next frame records, without waiting for the GPU.

#include "saiga/vulkan/renderModules/TextureDisplay.h"
#include "saiga/vulkan/texture/Sampler.h"
#include "saiga/vulkan/texture/Texture.h"
#include "saiga/vulkan/texture/TextureUploadQueue.h"

#include <utility>
#include <vector>

#include "vulkan_test_context.h"

using namespace Saiga;

namespace
{
class VulkanTextureUploadQueue : public VulkanTest
{
   protected:
    void TearDown() override
    {
        app.onRender = nullptr;
        VulkanTest::TearDown();
    }

    static Vulkan::TextureUploadQueue& queue() { return base().uploads(); }

    // A w x h R8 texture with the value v everywhere
    static Vulkan::Texture2D Solid(int w, int h, uint8_t v, bool mipmaps = false)
    {
        std::vector<uint8_t> data(w * h, v);
        Vulkan::Texture2D texture;
        texture.fromData(base(), w, h, vk::Format::eR8Unorm, data.data(), vk::ImageUsageFlagBits::eSampled, mipmaps);
        return texture;
    }
};
}  // namespace

TEST_F(VulkanTextureUploadQueue, TheNextFrameRecordsIt)
{
    auto texture = Solid(4, 3, 10);
    std::vector<uint8_t> data(12);
    for (size_t i = 0; i < data.size(); ++i) data[i] = uint8_t(100 + i);
    texture.queueUpload(data.data());
    // The data was copied: the caller's memory may go.
    data.assign(12, 0);
    EXPECT_EQ(queue().pending(), 1u);

    RenderFrame();
    EXPECT_EQ(queue().pending(), 0u);
    std::vector<uint8_t> expected(12);
    for (size_t i = 0; i < expected.size(); ++i) expected[i] = uint8_t(100 + i);
    EXPECT_EQ(texture.download(), expected);
}

TEST_F(VulkanTextureUploadQueue, TheFrameDrawsTheNewTexels)
{
    const uint8_t old_value = 30, new_value = 200;
    auto texture = Solid(1, 1, old_value);

    Vulkan::SamplerParameters params;
    params.setFilter(vk::Filter::eNearest);
    Vulkan::Sampler nearest;
    nearest.create(base(), params);
    Vulkan::TextureDisplay display;
    display.init(base(), renderer->renderingFormats());
    auto set = display.createDescriptorSet();
    set.assign("colorTexture", &texture, nearest);
    app.onRender = [&](vk::CommandBuffer cmd)
    {
        if (display.bind(cmd)) display.renderTexture(cmd, set, vec2(0, 0), vec2(width, height));
    };

    EXPECT_EQ(RenderFrame()(height / 2, width / 2), ucvec4(old_value, 0, 0, 255));
    // Queued while the GUI of the next frame is built, before its commands
    texture.queueUpload(&new_value);
    EXPECT_EQ(RenderFrame()(height / 2, width / 2), ucvec4(new_value, 0, 0, 255));
}

TEST_F(VulkanTextureUploadQueue, RegionsKeepTheirOrderAndRegenerateTheMipmaps)
{
    auto texture = Solid(4, 4, 0, true);
    ASSERT_EQ(texture.mipLevels, 3u);

    // The right half, then a column of it again: the later upload wins where they overlap.
    std::vector<uint8_t> half(2 * 4, 100), column(4, 200);
    texture.queueUploadRegion(ivec2(2, 0), ivec2(2, 4), half.data());
    texture.queueUploadRegion(ivec2(3, 0), ivec2(1, 4), column.data());
    EXPECT_EQ(queue().pending(), 2u);
    RenderFrame();

    std::vector<uint8_t> expected;
    for (int y = 0; y < 4; ++y) expected.insert(expected.end(), {0, 0, 100, 200});
    EXPECT_EQ(texture.download(), expected);
    // Level 1 is 2x2: the left texel averages zeros, the right one 100 and 200.
    auto level1 = texture.download(1);
    ASSERT_EQ(level1.size(), 4u);
    EXPECT_EQ(level1[0], 0);
    EXPECT_NEAR(level1[1], 150, 1);
}

TEST_F(VulkanTextureUploadQueue, AWholeUploadReplacesTheEarlierOnes)
{
    auto texture = Solid(2, 2, 0);
    const std::vector<uint8_t> one(1, 50), whole = {1, 2, 3, 4}, last = {5, 6, 7, 8};
    texture.queueUploadRegion(ivec2(1, 1), ivec2(1, 1), one.data());
    texture.queueUpload(whole.data());
    texture.queueUpload(last.data());
    EXPECT_EQ(queue().pending(), 1u);
    RenderFrame();
    EXPECT_EQ(texture.download(), last);
}

TEST_F(VulkanTextureUploadQueue, ADestroyedTextureDropsItsUploads)
{
    auto kept = Solid(1, 1, 0);
    {
        auto destroyed      = Solid(1, 1, 0);
        const uint8_t value = 9;
        destroyed.queueUpload(&value);
        kept.queueUpload(&value);
        EXPECT_EQ(queue().pending(), 2u);
    }
    EXPECT_EQ(queue().pending(), 1u);
    RenderFrame();
    EXPECT_EQ(kept.download(), std::vector<uint8_t>{9});
}

TEST_F(VulkanTextureUploadQueue, AMovedTextureKeepsItsUploads)
{
    auto texture        = Solid(1, 1, 0);
    const uint8_t value = 77;
    texture.queueUpload(&value);

    Vulkan::Texture2D moved(std::move(texture));
    Vulkan::Texture2D assigned;
    assigned = std::move(moved);
    RenderFrame();
    EXPECT_EQ(queue().pending(), 0u);
    EXPECT_EQ(assigned.download(), std::vector<uint8_t>{77});
}

TEST_F(VulkanTextureUploadQueue, VolumeRegion)
{
    const int w = 4, h = 3, d = 2;
    std::vector<uint8_t> data(w * h * d, 0);
    Vulkan::Texture3D texture;
    texture.fromData(base(), w, h, d, vk::Format::eR8Unorm, data.data());

    std::vector<uint8_t> box(2 * 2 * 2, 255);
    texture.queueUploadRegion(ivec3(1, 1, 0), ivec3(2, 2, 2), box.data());
    RenderFrame();
    for (int z = 0; z < d; ++z)
        for (int y = 1; y < 3; ++y)
            for (int x = 1; x < 3; ++x) data[(z * h + y) * w + x] = 255;
    EXPECT_EQ(texture.download(), data);
}

// Levels such as the minimum and maximum of the level above, which a regeneration would average: uploads into levels
// other than 0 keep the texels as uploaded, also with an upload into level 0 in the same frame. A later frame with
// uploads into level 0 only regenerates them.
TEST_F(VulkanTextureUploadQueue, UploadsIntoMipLevelsKeepTheirTexels)
{
    std::vector<uint8_t> zeros(4 * 4 * 4, 0);
    Vulkan::Texture3D texture;
    texture.create(base(), 4, 4, 4, vk::Format::eR8Unorm, vk::ImageUsageFlagBits::eSampled, 3);
    texture.queueUpload(zeros.data());
    const std::vector<uint8_t> level1 = {1, 2, 3, 4, 5, 6, 7, 8};
    texture.queueUpload(level1.data(), 1);
    const uint8_t level2 = 99;
    texture.queueUploadRegion(ivec3(0, 0, 0), ivec3(1, 1, 1), &level2, 2);
    EXPECT_EQ(queue().pending(), 3u);
    RenderFrame();
    EXPECT_EQ(texture.download(0), zeros);
    EXPECT_EQ(texture.download(1), level1);
    EXPECT_EQ(texture.download(2), std::vector<uint8_t>{99});

    // A region of level 1 alone replaces only its texels.
    const uint8_t corner = 50;
    texture.queueUploadRegion(ivec3(1, 1, 1), ivec3(1, 1, 1), &corner, 1);
    RenderFrame();
    std::vector<uint8_t> expected = level1;
    expected[7]                   = corner;
    EXPECT_EQ(texture.download(1), expected);
    EXPECT_EQ(texture.download(2), std::vector<uint8_t>{99});

    // Level 0 alone: the levels are generated from it again.
    std::vector<uint8_t> full(4 * 4 * 4, 200);
    texture.queueUpload(full.data());
    RenderFrame();
    EXPECT_EQ(texture.download(1), std::vector<uint8_t>(8, 200));
    EXPECT_EQ(texture.download(2), std::vector<uint8_t>{200});
}

// A whole level replaces the earlier uploads into that level only.
TEST_F(VulkanTextureUploadQueue, AWholeLevelReplacesOnlyItsOwnUploads)
{
    auto texture = Solid(4, 4, 0, true);
    std::vector<uint8_t> level0(16, 7), level1(4, 8), last(4, 9);
    texture.queueUpload(level0.data());
    texture.queueUpload(level1.data(), 1);
    texture.queueUpload(last.data(), 1);
    EXPECT_EQ(queue().pending(), 2u);
    RenderFrame();
    EXPECT_EQ(texture.download(0), level0);
    EXPECT_EQ(texture.download(1), last);
}

TEST_F(VulkanTextureUploadQueue, DownloadAndBlockingUploadsFlushTheQueue)
{
    auto texture        = Solid(1, 1, 0);
    const uint8_t first = 11, second = 22, third = 33;

    // A download reads what was queued, without a frame.
    texture.queueUpload(&first);
    EXPECT_EQ(texture.download(), std::vector<uint8_t>{first});
    EXPECT_EQ(queue().pending(), 0u);

    // A blocking upload after a queued one wins: the queued one doesn't overwrite it in the next frame.
    texture.queueUpload(&second);
    texture.upload(&third);
    RenderFrame();
    EXPECT_EQ(texture.download(), std::vector<uint8_t>{third});
}
