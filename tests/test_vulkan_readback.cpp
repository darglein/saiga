/**
 * Copyright (c) 2021 Darius Rückert
 * Licensed under the MIT License.
 * See LICENSE file for more information.
 */

// ReadbackQueue: reads of textures and buffers whose callbacks run once their frame has completed, without a stall.

#include "saiga/vulkan/buffer/ReadbackQueue.h"
#include "saiga/vulkan/buffer/UniformBuffer.h"
#include "saiga/vulkan/texture/Texture.h"

#include <cstring>
#include <functional>
#include <stdexcept>
#include <vector>

#include "vulkan_test_context.h"

using namespace Saiga;

namespace
{
class VulkanReadback : public VulkanDeviceTest
{
   protected:
    // A 7x5 RGBA8 texture whose texel (x, y) is (x, y, x + y, 255)
    static std::unique_ptr<Vulkan::Texture2D> MakeTexture()
    {
        std::vector<ucvec4> texels;
        for (int y = 0; y < 5; ++y)
            for (int x = 0; x < 7; ++x) texels.push_back(ucvec4(x, y, x + y, 255));
        auto texture = std::make_unique<Vulkan::Texture2D>();
        texture->fromData(base(), 7, 5, vk::Format::eR8G8B8A8Unorm, texels.data(),
                          vk::ImageUsageFlagBits::eSampled | vk::ImageUsageFlagBits::eTransferSrc);
        return texture;
    }
};
}  // namespace

TEST_F(VulkanReadback, TextureRegionAfterItsFrame)
{
    auto texture                 = MakeTexture();
    auto& queue                  = base().readbacks();
    const vk::ImageLayout layout = texture->memoryLocation->data.layout;

    std::vector<ucvec4> region;
    Submit(
        [&](vk::CommandBuffer cmd)
        {
            queue.readTexture(
                cmd, *texture,
                [&](const void* data, size_t size)
                {
                    region.resize(size / sizeof(ucvec4));
                    std::memcpy(region.data(), data, size);
                },
                ivec2(2, 1), ivec2(3, 2));
        });
    // The copy has run, but its frame has not ended: nothing is called yet.
    EXPECT_EQ(queue.pending(), 1u);
    EXPECT_EQ(queue.poll(), 0u);
    EXPECT_TRUE(region.empty());

    // The frame ends; its completion calls the callback (finish_frame polls, or a later poll).
    base().endFrame();
    base().waitFrameValue(base().currentFrameSignalValue() - 1);
    queue.poll();
    EXPECT_EQ(queue.pending(), 0u);
    ASSERT_EQ(region.size(), 6u);
    for (int y = 0; y < 2; ++y)
        for (int x = 0; x < 3; ++x) EXPECT_EQ(region[y * 3 + x], ucvec4(x + 2, y + 1, x + y + 3, 255)) << x << "," << y;
    // Back in its layout
    EXPECT_EQ(texture->memoryLocation->data.layout, layout);
}

TEST_F(VulkanReadback, WholeTextureAndBufferInRequestOrder)
{
    auto texture = MakeTexture();
    Vulkan::UniformBuffer buffer;
    const std::vector<float> values = {1.f, 2.f, 3.f, 4.f};
    buffer.init(base(), values.data(), values.size() * sizeof(float));

    auto& queue = base().readbacks();
    std::vector<int> order;
    std::vector<ucvec4> whole;
    std::vector<float> read;
    Submit(
        [&](vk::CommandBuffer cmd)
        {
            queue.readTexture(cmd, *texture,
                              [&](const void* data, size_t size)
                              {
                                  order.push_back(0);
                                  whole.resize(size / sizeof(ucvec4));
                                  std::memcpy(whole.data(), data, size);
                              });
            queue.readBuffer(cmd, buffer.createInfo().buffer, sizeof(float), 2 * sizeof(float),
                             [&](const void* data, size_t size)
                             {
                                 order.push_back(1);
                                 read.resize(size / sizeof(float));
                                 std::memcpy(read.data(), data, size);
                             });
        });
    // endFrame polls already if the GPU is done; flush calls whatever is left.
    base().endFrame();
    queue.flush();
    EXPECT_EQ(queue.pending(), 0u);
    EXPECT_EQ(order, (std::vector<int>{0, 1}));
    ASSERT_EQ(whole.size(), 35u);
    EXPECT_EQ(whole[6 + 4 * 7], ucvec4(6, 4, 10, 255));
    EXPECT_EQ(read, (std::vector<float>{2.f, 3.f}));
}

TEST_F(VulkanReadback, ReadsOfLaterFramesWait)
{
    auto texture = MakeTexture();
    auto& queue  = base().readbacks();
    int calls    = 0;
    auto record  = [&]()
    {
        Submit([&](vk::CommandBuffer cmd) { queue.readTexture(cmd, *texture, [&](const void*, size_t) { calls++; }); });
    };

    record();
    base().endFrame();
    // A read of the next frame, whose frame has not ended
    record();
    base().waitFrameValue(base().currentFrameSignalValue() - 1);
    queue.poll();
    EXPECT_EQ(calls, 1);
    EXPECT_EQ(queue.pending(), 1u);

    base().endFrame();
    queue.flush();
    EXPECT_EQ(calls, 2);
    EXPECT_EQ(queue.pending(), 0u);
}

// A callback that requests a read and completes it (on a device without a renderer): the reads complete in request
// order. A callback that throws leaves the reads after it queued.
TEST_F(VulkanReadback, NestedCompletionKeepsTheOrderAndAThrowLosesNothingElse)
{
    auto texture = MakeTexture();
    auto& queue  = base().readbacks();
    std::vector<char> order;
    auto read = [&](vk::CommandBuffer cmd, char name, std::function<void()> then = {})
    {
        queue.readTexture(cmd, *texture,
                          [&order, name, then](const void*, size_t)
                          {
                              order.push_back(name);
                              if (then) then();
                          });
    };
    Submit(
        [&](vk::CommandBuffer cmd)
        {
            read(cmd, 'A',
                 [&]()
                 {
                     Submit([&](vk::CommandBuffer cmd2) { read(cmd2, 'C'); });
                     base().endFrame();
                     queue.flush();
                 });
            read(cmd, 'B');
        });
    base().endFrame();
    queue.flush();
    EXPECT_EQ(order, (std::vector<char>{'A', 'B', 'C'}));

    order.clear();
    Submit(
        [&](vk::CommandBuffer cmd)
        {
            read(cmd, 'D', []() { throw std::runtime_error("callback"); });
            read(cmd, 'E');
        });
    // endFrame polls after the frame (D may throw there already), then flush calls what is left.
    try
    {
        base().endFrame();
        queue.flush();
    }
    catch (const std::runtime_error&)
    {
    }
    EXPECT_EQ(order.front(), 'D');
    queue.flush();
    EXPECT_EQ(order, (std::vector<char>{'D', 'E'}));
    EXPECT_EQ(queue.pending(), 0u);
}
