/**
 * Copyright (c) 2021 Darius Rückert
 * Licensed under the MIT License.
 * See LICENSE file for more information.
 */

#include "saiga/core/image/templatedImage.h"
#include "saiga/vulkan/VulkanDevice.h"
#include "saiga/vulkan/buffer/Buffer.h"
#include "saiga/vulkan/texture/Texture.h"

#include "gtest/gtest.h"

#include <cstring>
#include <numeric>

using namespace Saiga;

// A device without a window or renderer (createHeadlessVulkanDevice). Each test creates its own (the reuse of the
// test executables makes that cheap).
class VulkanHeadlessDevice : public ::testing::Test
{
   protected:
    void SetUp() override
    {
        if (!Vulkan::Instance::suitableDeviceAvailable()) GTEST_SKIP() << "No Vulkan 1.3 device available";
    }
};

TEST_F(VulkanHeadlessDevice, UploadAndDownload)
{
    Vulkan::VulkanParameters parameters;
    parameters.enableValidationLayer = true;
    auto device                      = Vulkan::createHeadlessVulkanDevice(parameters);
    ASSERT_TRUE(device);
    auto& base = device->base;
    EXPECT_TRUE(base.device);
    EXPECT_EQ(device->surface, VK_NULL_HANDLE);

    std::vector<int> data(1000);
    std::iota(data.begin(), data.end(), 1);
    Vulkan::Buffer buffer;
    buffer.createBuffer(base, data.size() * sizeof(int), vk::BufferUsageFlagBits::eStorageBuffer,
                        vk::MemoryPropertyFlagBits::eHostVisible | vk::MemoryPropertyFlagBits::eHostCoherent);
    buffer.upload(data.data(), data.size() * sizeof(int));
    std::vector<int> result(data.size(), 0);
    buffer.download(result.data(), result.size() * sizeof(int));
    EXPECT_EQ(result, data);

    // Through the main queue: the upload and download of a texture record and submit commands
    TemplatedImage<ucvec4> image(5, 7);
    for (int y = 0; y < image.h; ++y)
        for (int x = 0; x < image.w; ++x) image(y, x) = ucvec4(x * 30, y * 40, x + y, 255);
    Vulkan::Texture2D texture;
    texture.fromImage(base, image, vk::ImageUsageFlagBits::eSampled, false);
    auto texels = texture.download();
    ASSERT_EQ(texels.size(), size_t(image.w * image.h * 4));
    for (int y = 0; y < image.h; ++y)
        EXPECT_EQ(std::memcmp(texels.data() + size_t(y) * image.w * 4, image.rowPtr(y), image.w * 4), 0);

    // Destroyed before the device: freed with the frame (the validation layer reports leaked objects)
    texture.destroy();
    buffer.destroy();
    base.endFrame();
}

TEST_F(VulkanHeadlessDevice, EndFrameRunsTheDeferredDeletions)
{
    auto device = Vulkan::createHeadlessVulkanDevice();
    auto& base  = device->base;

    const uint32_t frame = base.current_frame;
    bool deleted         = false;
    base.deferDelete([&] { deleted = true; });

    // Nothing ends the frame without a renderer: the deletion waits.
    base.processDeferredDeletes();
    EXPECT_FALSE(deleted);

    base.endFrame();
    EXPECT_EQ(base.current_frame, frame + 1);
    base.waitFrameValue(frame + 1);
    EXPECT_GE(base.completedFrameValue(), frame + 1);
    base.processDeferredDeletes();
    EXPECT_TRUE(deleted);

    // A deletion that was never followed by endFrame runs when the device is destroyed.
    bool atDestruction = false;
    base.deferDelete([&] { atDestruction = true; });
    device.reset();
    EXPECT_TRUE(atDestruction);
}

TEST_F(VulkanHeadlessDevice, IsReused)
{
    if (!Vulkan::headlessDeviceReuse()) GTEST_SKIP() << "The device reuse is off";
    VkDevice first;
    {
        auto device = Vulkan::createHeadlessVulkanDevice();
        first       = device->base.device;
    }
    auto device = Vulkan::createHeadlessVulkanDevice();
    EXPECT_EQ(VkDevice(device->base.device), first);
    EXPECT_EQ(device->base.current_frame, 0u);
}
