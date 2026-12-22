/**
 * Copyright (c) 2021 Darius Rückert
 * Licensed under the MIT License.
 * See LICENSE file for more information.
 */

#include "saiga/vulkan/VulkanDevice.h"
#include "saiga/vulkan/pipeline/ComputePipeline.h"

#include "gtest/gtest.h"

#include <cstring>
#include <filesystem>
#include <fstream>
#include <random>

using namespace Saiga;

namespace
{
const char* computeShader = R"(
#version 450
layout(local_size_x = 1) in;
layout(binding = 0) buffer Numbers { uint numbers[]; };
void main() { numbers[0] = 1; }
)";

std::vector<uint8_t> readFile(const std::filesystem::path& file)
{
    std::ifstream stream(file, std::ios::binary);
    return {std::istreambuf_iterator<char>(stream), std::istreambuf_iterator<char>()};
}

std::vector<std::filesystem::path> filesIn(const std::filesystem::path& directory)
{
    std::vector<std::filesystem::path> files;
    std::error_code ec;
    for (const auto& entry : std::filesystem::directory_iterator(directory, ec)) files.push_back(entry.path());
    return files;
}
}  // namespace

// VulkanParameters::pipelineCacheDirectory. Devices with a cache folder are not reused (setHeadlessDeviceReuse) and
// don't share the cache of the process, so each test starts with only what the folder holds.
class VulkanPipelineCacheDirectory : public ::testing::Test
{
   protected:
    void SetUp() override
    {
        if (!Vulkan::Instance::suitableDeviceAvailable()) GTEST_SKIP() << "No Vulkan 1.3 device available";
        directory = std::filesystem::temp_directory_path() /
                    ("saiga_test_pipeline_cache_" + std::to_string(std::random_device{}())) / "cache";
        parameters.pipelineCacheDirectory = directory;
    }

    void TearDown() override
    {
        std::error_code ec;
        if (!directory.empty()) std::filesystem::remove_all(directory.parent_path(), ec);
    }

    // Creates a device with the cache folder and a compute pipeline on it. Returns the cache data the device started
    // with.
    std::vector<uint8_t> createPipelineOnDevice()
    {
        auto device      = Vulkan::createHeadlessVulkanDevice(parameters);
        auto& base       = device->base;
        properties       = base.physicalDevice.getProperties();
        auto initialData = base.device.getPipelineCacheData(base.pipelineCache);
        initialSize      = base.pipelineCacheInitialSize;

        Vulkan::ComputePipeline pipeline;
        pipeline.init(base);
        const bool loaded =
            pipeline.shaderPipeline.loadGLSLStrings(base.device, {{vk::ShaderStageFlagBits::eCompute, computeShader}});
        EXPECT_TRUE(loaded);
        if (loaded) pipeline.create();
        pipeline.destroy();
        return initialData;
    }

    // The folder holds one file, with the cache header of the device.
    std::filesystem::path expectCacheOfDevice()
    {
        const auto files = filesIn(directory);
        EXPECT_EQ(files.size(), 1u);
        if (files.empty()) return {};
        const auto data = readFile(files[0]);
        VkPipelineCacheHeaderVersionOne header;
        EXPECT_GE(data.size(), sizeof(header));
        if (data.size() < sizeof(header)) return files[0];
        std::memcpy(&header, data.data(), sizeof(header));
        EXPECT_EQ(header.headerVersion, VK_PIPELINE_CACHE_HEADER_VERSION_ONE);
        EXPECT_EQ(header.vendorID, properties.vendorID);
        EXPECT_EQ(header.deviceID, properties.deviceID);
        EXPECT_EQ(std::memcmp(header.pipelineCacheUUID, properties.pipelineCacheUUID.data(), VK_UUID_SIZE), 0);
        return files[0];
    }

    // What loadPipelineCacheFile gives a device on the same GPU (as createLogicalDevice does) for the file
    static std::vector<uint8_t> loadedForDevice(const std::filesystem::path& file)
    {
        auto device = Vulkan::createHeadlessVulkanDevice();
        return Vulkan::loadPipelineCacheFile(file, device->base.physicalDevice);
    }

    std::filesystem::path directory;
    Vulkan::VulkanParameters parameters;
    vk::PhysicalDeviceProperties properties;
    // VulkanBase::pipelineCacheInitialSize of the last device
    size_t initialSize = 0;
};

TEST_F(VulkanPipelineCacheDirectory, IsWrittenWhenTheDeviceIsDestroyed)
{
    createPipelineOnDevice();
    expectCacheOfDevice();
}

TEST_F(VulkanPipelineCacheDirectory, SeedsTheNextDevice)
{
    createPipelineOnDevice();
    const auto written = readFile(expectCacheOfDevice());
    // The file is given to the driver as written, also if the driver writes only the header.
    EXPECT_EQ(loadedForDevice(expectCacheOfDevice()), written);
    // The next device is created with it, and the driver keeps what it loaded.
    EXPECT_GE(createPipelineOnDevice().size(), written.size());
    EXPECT_EQ(initialSize, written.size());
}

TEST_F(VulkanPipelineCacheDirectory, IgnoresTheDataOfAnotherDevice)
{
    // Learn the file name, then replace the file by the header of another device and data no driver can read.
    createPipelineOnDevice();
    const auto file = expectCacheOfDevice();
    const auto own  = readFile(file);

    const VkPipelineCacheHeaderVersionOne header = {
        sizeof(VkPipelineCacheHeaderVersionOne), VK_PIPELINE_CACHE_HEADER_VERSION_ONE, properties.vendorID + 1, 0, {}};
    std::vector<uint8_t> foreign(own.size() + 4096, 0xab);
    std::memcpy(foreign.data(), &header, sizeof(header));
    std::ofstream(file, std::ios::binary)
        .write(reinterpret_cast<const char*>(foreign.data()), std::streamsize(foreign.size()));

    // Rejected before it reaches the driver, then replaced by the cache of the device
    EXPECT_TRUE(loadedForDevice(file).empty());
    EXPECT_LT(createPipelineOnDevice().size(), foreign.size());
    EXPECT_EQ(initialSize, 0u);
    expectCacheOfDevice();
}
