/**
 * Copyright (c) 2021 Darius Rückert
 * Licensed under the MIT License.
 * See LICENSE file for more information.
 */


#pragma once

#include "saiga/vulkan/svulkan.h"

#include <filesystem>

namespace Saiga
{
namespace Vulkan
{
struct SAIGA_VULKAN_API VulkanParameters
{
    vk::PhysicalDeviceFeatures physicalDeviceFeatures;
    std::vector<const char*> deviceExtensions;
    bool enableValidationLayer = true;
    bool enableImgui           = true;
    bool expand_memory_stats   = false;
    // Incremental defragmentation of the dynamic allocations after every frame (see Memory::VulkanMemory).
    bool enableDefragmentation = false;
    bool vsync                 = true;
    /**
     * How long the renderer waits for a swap chain image (ms). A compositor can hold on to the images of a window it
     * doesn't show (e.g. behind a locked screen): the renderer then skips the frame and the main loop goes on, instead
     * of waiting until the window is shown again. 0: wait as long as it takes.
     */
    uint32_t acquireTimeoutMs = 100;
    // Index of the physical device to use (vkEnumeratePhysicalDevices order). -1: pick the best suitable device.
    int preferredDevice        = -1;
    uint32_t maxDescriptorSets = 4096 * 4;
    // The color format of the offscreen images of a headless renderer (HeadlessWindow): eR8G8B8A8Unorm or
    // eR8G8B8A8Srgb (the hardware encodes the written linear values)
    vk::Format offscreenFormat = vk::Format::eR8G8B8A8Unorm;
    // for {uniformBuffer,texture}
    std::array<uint32_t, 4> descriptorCounts = {4096, 4096, 4096, 4096};
    /**
     * The pipeline cache of the device is loaded from a file in this folder and written back to it when the device is
     * destroyed, so that the next run of the application doesn't compile its pipelines again. Each GPU has its own
     * file; the data of another driver version is ignored. Empty: the cache is kept only for the devices created later
     * in the same process.
     */
    std::filesystem::path pipelineCacheDirectory;



    /**
     *  Reads all paramters from the given config file.
     *  Creates the file with the default values if it doesn't exist.
     */
    void fromConfigFile(const std::string& file);
};


}  // namespace Vulkan
}  // namespace Saiga
