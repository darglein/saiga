/*
 * Vulkan device class
 *
 * Encapsulates a physical Vulkan device and it's logical representation
 *
 * Copyright (C) 2016-2017 by Sascha Willems - www.saschawillems.de
 *
 * This code is licensed under the MIT license (MIT) (http://opensource.org/licenses/MIT)
 */

#pragma once

#include "saiga/core/util/easylogging++.h"
#include "saiga/vulkan/CommandPool.h"
#include "saiga/vulkan/DescriptorPool.h"
#include "saiga/vulkan/Parameters.h"
#include "saiga/vulkan/Queue.h"
#include "saiga/vulkan/memory/VulkanMemory.h"
#include "saiga/vulkan/svulkan.h"

#include "VulkanBuffer.hpp"
#include "VulkanTools.h"

#include <algorithm>
#include <assert.h>
#include <atomic>
#include <deque>
#include <exception>
#include <functional>
#include <map>
#include <mutex>
#include <string>

namespace Saiga
{
namespace Vulkan
{
class Instance;
class DefaultDescriptors;
class FrameUniformAllocator;
class ReadbackQueue;
class TextureUploadQueue;

struct SAIGA_VULKAN_API VulkanBase
{
   private:
    // TODO: Rename to backing fields for dedicated queues
    std::unique_ptr<Queue> dedicated_compute_queue;
    std::unique_ptr<Queue> dedicated_transfer_queue;
    Instance* instance = nullptr;
    // The queues of createLogicalDevice (family, index), for createDeviceObjects
    std::pair<uint32_t, uint32_t> mainQueueInfo, computeQueueInfo, transferQueueInfo;

    // The objects on the device (frame timeline, queues, descriptor pool) from m_parameters
    void createDeviceObjects();

    // Deferred deletions, see deferDelete().
    std::mutex deletionMutex;
    std::deque<std::pair<uint64_t, std::function<void()>>> deletionQueue;

    // The pipeline pool of reusePipelines: (pipeline, the layout it was created with) by key
    std::mutex sharedObjectsMutex;
    std::unique_ptr<DefaultDescriptors> defaultDescriptorObjects;
    std::unique_ptr<FrameUniformAllocator> frameUniformAllocator;
    std::unique_ptr<ReadbackQueue> readbackQueue;
    std::unique_ptr<TextureUploadQueue> textureUploadQueue;

    std::mutex pipelinePoolMutex;
    std::multimap<std::string, std::pair<vk::Pipeline, vk::PipelineLayout>> pipelinePool;
    uint64_t pipelinePoolHits = 0, pipelinePoolMisses = 0;
    void destroyPooledPipelines();

   public:
    /**
     * The number of the frame that is currently recorded. Incremented by finish_frame() after the frame was submitted.
     * Frame f signals frameTimeline with the value f + 1 when all its commands on the main queue have completed.
     */
    std::atomic_uint32_t current_frame = 0;
    uint32_t numSwapchainFrames        = 0;
    VulkanParameters m_parameters;

    // Timeline semaphore of the main queue, see current_frame.
    vk::Semaphore frameTimeline;

    // The value frameTimeline is signaled with when the current frame is complete.
    uint64_t currentFrameSignalValue() const { return uint64_t(current_frame) + 1; }

    // The value frameTimeline has reached: all frames f with f + 1 <= value are complete.
    uint64_t completedFrameValue() const;

    // Blocks until frameTimeline reaches the value.
    void waitFrameValue(uint64_t value);

    /**
     * Executes the function (e.g. destroying a Vulkan object) once the GPU has finished all frames that were submitted
     * so far, including the frame that is currently recorded. Use this for objects that may still be referenced by
     * command buffers in flight.
     */
    void deferDelete(std::function<void()> f);

    // Runs the deferred deletions whose frames are complete. Called every frame by finish_frame().
    void processDeferredDeletes();

    // Waits for the device and runs all deferred deletions.
    void flushDeferredDeletes();

    /**
     * Pipeline reuse (on for the reused headless devices of setHeadlessDeviceReuse, i.e. the tests): a destroyed
     * PipelineBase returns its pipeline and the layout it was created with (its own copy, identically defined) to a
     * pool on the device, keyed by the content of its create info (the shaders by their SPIR-V); a new pipeline with
     * the same key takes it instead of compiling (lavapipe: ~2 ms per pipeline, ~50 ms per RenderScene). The pool
     * keeps them until the device is destroyed (they outlive destroyDeviceObjects).
     */
    bool reusePipelines = false;
    bool takePooledPipeline(const std::string& key, vk::Pipeline& pipeline, vk::PipelineLayout& layout);
    void returnPooledPipeline(const std::string& key, vk::Pipeline pipeline, vk::PipelineLayout layout);
    size_t pooledPipelines();
    // Cumulative over the device's life: takes that found a pipeline (hits) and that did not (misses)
    struct PipelineReuseStats
    {
        uint64_t hits = 0, misses = 0;
    };
    PipelineReuseStats pipelineReuseStats();
    ~VulkanBase();

    vk::PhysicalDevice physicalDevice;
    vk::Device device;
    vk::PhysicalDeviceFeatures enabledFeatures = {};

    /**
     * VK_KHR_push_descriptor (core in Vulkan 1.4), enabled when the device has it: pipelines can push the descriptors
     * of a set (PipelineBase::setPushDescriptorSet). cmdPushDescriptorSet is its command (nullptr without it).
     */
    bool pushDescriptors                               = false;
    PFN_vkCmdPushDescriptorSetKHR cmdPushDescriptorSet = nullptr;
    // VK_EXT_memory_budget is supported (a query of the physical device, not enabled on the device): see deviceMemory()
    bool memoryBudget = false;

    // The descriptors written to the bindings a descriptor set doesn't assign (see DefaultDescriptors), created on
    // first use.
    DefaultDescriptors& defaultDescriptors();
    // Host visible memory for the uniforms of the frame being recorded (see FrameUniformAllocator), created on first
    // use.
    FrameUniformAllocator& frameUniforms();
    // Reads of GPU data without a stall (ReadbackQueue); finish_frame calls their completed callbacks.
    ReadbackQueue& readbacks();
    // Texture uploads without a stall (TextureUploadQueue), created on first use.
    TextureUploadQueue& uploads();
    // Records the queued uploads of uploads() (if it was created), outside of rendering. The renderers call it at the
    // start of each frame's command buffer (VulkanRenderer::beginCommands).
    void recordUploads(vk::CommandBuffer cmd);
    // The API version the device is used with (SAIGA_VULKAN_API_VERSION = 1.3)
    uint32_t apiVersion = 0;

    struct DeviceMemoryInfo
    {
        // The size of the device local heaps
        uint64_t total = 0;
        // With VK_EXT_memory_budget (budgetKnown): what this process can still allocate in them before the driver
        // moves memory out, each heap's budget for this process minus what it uses. Without it the total.
        uint64_t available = 0;
        bool budgetKnown   = false;
    };
    /**
     * The device local memory (the heaps with eDeviceLocal), e.g. to check whether data fits before uploading it.
     * The budget is queried on each call. On integrated GPUs the device local heap is part of system memory.
     */
    DeviceMemoryInfo deviceMemory() const;

    Saiga::Vulkan::Memory::VulkanMemory memory;

    std::vector<vk::QueueFamilyProperties> queueFamilyProperties;

    vk::PipelineCache pipelineCache;
    // The bytes of cache data the pipeline cache was created with (from the cache file or the cache of the process)
    size_t pipelineCacheInitialSize = 0;

    /**
     * The main queue must be able to do Graphics and Compute (and Transfer).
     */
    Queue mainQueue;

    /**
     * This queue is a dedicated transfer queue. If the GPU does not provide enough queues this will point to the same
     * queue as mainQueue. Depending on the GPU the queue may have other capabilities. If the GPU provides dedicated
     * transfer queues (without graphics and compute capabilities) one of them will be used.
     */
    Queue* transferQueue = nullptr;

    inline bool has_dedicated_transfer() { return dedicated_transfer_queue != nullptr; }

    /**
     * A dedicated compute queue. If the GPU does not provide enough queues this will point to the same
     * queue as mainQueue. Depending on the GPU the queue may have other capabilities.
     * If the GPU provides dedicated Compute queues (without graphics capabilities) one of them will be used.
     */
    Queue* computeQueue = nullptr;
    inline bool has_dedicated_compute() { return dedicated_compute_queue != nullptr; }


    // A large descriptor pool which should be used by the application
    // The size is controlled by the vulkan parameters
    DescriptorPool descriptorPool;

    VulkanBase();
    operator vk::Device() { return device; }


    void setPhysicalDevice(Instance& instance, vk::PhysicalDevice physicalDevice);

    // The instance of the physical device (set by setPhysicalDevice()).
    vk::Instance getInstance() const;

    /**
     * Default destructor
     *
     * @note Frees the logical device
     */
    void destroy();

    /**
     * Create the logical device based on the assigned physical device, also gets default queue family indices
     *
     * Enables the Vulkan 1.3 features saiga uses (dynamic rendering, synchronization2, timeline semaphores) and the
     * requested core features that are available.
     *
     * @param surface If set, the swapchain extension is enabled and the main queue family must support presenting to
     *                this surface. Pass nullptr for headless rendering.
     */
    void createLogicalDevice(VulkanParameters& parameters, vk::SurfaceKHR surface);

    /**
     * For the reuse of a device (see setHeadlessDeviceReuse in VulkanDevice.h): destroyDeviceObjects() waits for the
     * device, runs the deferred deletions and destroys everything created on it except the device itself and the
     * pipeline cache (the memory allocator, the queues with their command pools, the descriptor pool, the frame
     * timeline); recreateDeviceObjects() creates them again for the parameters (which must request the same device:
     * features and extensions), as createLogicalDevice does, and resets current_frame. initMemory follows.
     */
    void destroyDeviceObjects();
    void recreateDeviceObjects(const VulkanParameters& parameters);

    void renderGUI();

    bool findQueueFamily(vk::QueueFlags flags, uint32_t& family, uint32_t offset = 0);

    bool findDedicatedQueueFamily(vk::QueueFlags flags, uint32_t& family);

    void initMemory(uint32_t swapchain_frames)
    {
        numSwapchainFrames = swapchain_frames;
        memory.init(this, swapchain_frames, m_parameters);
    }

    /**
     * Ends the current frame without a renderer (createHeadlessVulkanDevice): submits a signal of frameTimeline with
     * currentFrameSignalValue() to the main queue, after everything submitted to it so far, and calls finish_frame().
     * The deferred deletions of the frame run once that signal is reached (on a later endFrame() or
     * processDeferredDeletes()). A renderer ends its frames itself: don't call this while one uses the device.
     */
    void endFrame();

    // Called after the current frame was submitted (with frameTimeline = currentFrameSignalValue()). The incremental
    // defragmentation (memory.update()) submits its copies after the frame.
    inline void finish_frame()
    {
        current_frame++;
        processDeferredDeletes();
        memory.update();
        // Last: a callback may throw
        pollReadbacks();
    }
    // The callbacks of the completed reads of readbacks() (if it was created)
    void pollReadbacks();
};

/**
 * The pipeline cache file of the physical device in the folder (VulkanParameters::pipelineCacheDirectory). One file per
 * GPU, so that a device on another GPU doesn't replace the cache; a new driver replaces the file.
 */
SAIGA_VULKAN_API std::filesystem::path pipelineCacheFile(const std::filesystem::path& directory,
                                                         vk::PhysicalDevice physicalDevice);

/**
 * The data of a pipeline cache file, or nothing if its header is not that of the physical device or it is larger than
 * 64 MiB. The driver has to check the header too, but not every driver copes with the data of another device.
 */
SAIGA_VULKAN_API std::vector<uint8_t> loadPipelineCacheFile(const std::filesystem::path& file,
                                                            vk::PhysicalDevice physicalDevice);

}  // namespace Vulkan
}  // namespace Saiga
