/**
 * Copyright (c) 2021 Darius Rückert
 * Licensed under the MIT License.
 * See LICENSE file for more information.
 */

#include "Base.h"

#include "saiga/core/util/file.h"
#include "saiga/core/util/string_to_path.h"
#include "saiga/core/util/table.h"
#include "saiga/core/util/tostring.h"
#include "saiga/vulkan/Instance.h"
#include "saiga/vulkan/Shader/GLSL.h"
#include "saiga/vulkan/buffer/FrameUniformAllocator.h"
#include "saiga/vulkan/buffer/ReadbackQueue.h"
#include "saiga/vulkan/pipeline/DefaultDescriptors.h"
#include "saiga/vulkan/texture/TextureUploadQueue.h"

#include "Debug.h"

#include <array>
#include <cstring>
#include <fstream>
#include <limits>
#include <map>
#include <mutex>

namespace Saiga
{
namespace Vulkan
{
// The pipeline cache data of the devices without a VulkanParameters::pipelineCacheDirectory destroyed in this process,
// per physical device (vendor, device id and the driver's pipelineCacheUUID): a device created later on the same
// physical device starts with the pipelines of the previous ones (e.g. the tests, which create a device and the same
// pipelines per test). The driver checks the data's header again and ignores data it cannot use.
namespace
{
struct PipelineCacheStore
{
    std::mutex mutex;
    std::map<std::string, std::vector<uint8_t>> data;
};
PipelineCacheStore& pipelineCacheStore()
{
    static PipelineCacheStore store;
    return store;
}
std::string pipelineCacheKey(vk::PhysicalDevice physicalDevice)
{
    auto p = physicalDevice.getProperties();
    std::string key(reinterpret_cast<const char*>(p.pipelineCacheUUID.data()), VK_UUID_SIZE);
    key += std::to_string(p.vendorID) + ":" + std::to_string(p.deviceID) + ":" + std::to_string(p.driverVersion);
    return key;
}

// One file per GPU, so that a device on another GPU doesn't replace the cache. A new driver replaces the file.
std::filesystem::path pipelineCacheFile(const std::filesystem::path& directory, vk::PhysicalDevice physicalDevice)
{
    const auto properties = physicalDevice.getProperties();
    return directory / ("pipeline_cache_" + std::to_string(properties.vendorID) + "_" +
                        std::to_string(properties.deviceID) + ".bin");
}

// A cache file only grows: the entries of pipelines the application no longer creates stay in it. A larger file is
// not loaded, so the next write starts it again with the pipelines of one run.
constexpr std::streamoff maxPipelineCacheFileSize = 64 << 20;

// The data of the file, if its header is that of the physical device. The driver has to check the header too, but not
// every driver copes with the data of another device.
std::vector<uint8_t> loadPipelineCacheFile(const std::filesystem::path& file, vk::PhysicalDevice physicalDevice)
{
    std::ifstream stream(file, std::ios::binary | std::ios::ate);
    if (!stream) return {};
    const std::streamoff size = stream.tellg();
    if (size < std::streamoff(sizeof(VkPipelineCacheHeaderVersionOne)) || size > maxPipelineCacheFileSize) return {};
    std::vector<uint8_t> data(static_cast<size_t>(size));
    stream.seekg(0);
    if (!stream.read(reinterpret_cast<char*>(data.data()), size)) return {};

    // The header is stored least significant byte first, as the supported hosts store integers.
    VkPipelineCacheHeaderVersionOne header;
    std::memcpy(&header, data.data(), sizeof(header));
    const auto properties = physicalDevice.getProperties();
    const bool fits = header.headerSize == sizeof(header) &&
                      header.headerVersion == VK_PIPELINE_CACHE_HEADER_VERSION_ONE &&
                      header.vendorID == properties.vendorID && header.deviceID == properties.deviceID &&
                      std::memcmp(header.pipelineCacheUUID, properties.pipelineCacheUUID.data(), VK_UUID_SIZE) == 0;
    if (!fits) return {};
    return data;
}
}  // namespace

VulkanBase::VulkanBase()
{
    Vulkan::GLSLANG::init();
}

VulkanBase::~VulkanBase()
{
    destroy();
    Vulkan::GLSLANG::quit();
}

void VulkanBase::setPhysicalDevice(Instance& instance, vk::PhysicalDevice physicalDevice)
{
    SAIGA_ASSERT(physicalDevice);
    this->instance       = &instance;
    this->physicalDevice = physicalDevice;
    apiVersion           = instance.getApiVersion();
    SAIGA_ASSERT(physicalDevice.getProperties().apiVersion >= SAIGA_VULKAN_API_VERSION);

    // Queue family properties, used for setting up requested queues upon device creation
    queueFamilyProperties = physicalDevice.getQueueFamilyProperties();

    memoryBudget = false;
    for (const auto& extension : physicalDevice.enumerateDeviceExtensionProperties())
        if (std::strcmp(extension.extensionName, VK_EXT_MEMORY_BUDGET_EXTENSION_NAME) == 0) memoryBudget = true;
}

VulkanBase::DeviceMemoryInfo VulkanBase::deviceMemory() const
{
    SAIGA_ASSERT(physicalDevice);
    vk::PhysicalDeviceMemoryProperties2 properties;
    vk::PhysicalDeviceMemoryBudgetPropertiesEXT budget;
    if (memoryBudget) properties.pNext = &budget;
    physicalDevice.getMemoryProperties2(&properties);

    DeviceMemoryInfo info;
    info.budgetKnown                                 = memoryBudget;
    const vk::PhysicalDeviceMemoryProperties& memory = properties.memoryProperties;
    for (uint32_t heap = 0; heap < memory.memoryHeapCount; ++heap)
    {
        if (!(memory.memoryHeaps[heap].flags & vk::MemoryHeapFlagBits::eDeviceLocal)) continue;
        info.total += memory.memoryHeaps[heap].size;
        if (memoryBudget)
        {
            const uint64_t heap_budget = budget.heapBudget[heap];
            const uint64_t heap_usage  = budget.heapUsage[heap];
            info.available += heap_budget > heap_usage ? heap_budget - heap_usage : 0;
        }
    }
    if (!memoryBudget) info.available = info.total;
    return info;
}

vk::Instance VulkanBase::getInstance() const
{
    SAIGA_ASSERT(instance);
    return *instance;
}

void VulkanBase::destroy()
{
    if (!device) return;

    VLOG(3) << "Destroying VulkanBase with device: " << device;

    destroyDeviceObjects();
    destroyPooledPipelines();

    if (pipelineCache)
    {
        auto data             = device.getPipelineCacheData(pipelineCache);
        const auto& directory = m_parameters.pipelineCacheDirectory;
        if (!directory.empty())
        {
            const auto file = pipelineCacheFile(directory, physicalDevice);
            std::error_code ec;
            std::filesystem::create_directories(directory, ec);
            if (!File::saveFileBinaryAtomic(file, data.data(), data.size()))
                LOG(WARNING) << "Could not write the pipeline cache " << path_to_string(file);
        }
        else
        {
            auto& store = pipelineCacheStore();
            std::lock_guard<std::mutex> lock(store.mutex);
            store.data[pipelineCacheKey(physicalDevice)] = std::move(data);
        }
    }
    vkDestroyPipelineCache(device, pipelineCache, nullptr);
    pipelineCache = nullptr;

    device.destroy();
    device = nullptr;

    VLOG(3) << "Vulkan device destroyed.";
}

bool VulkanBase::takePooledPipeline(const std::string& key, vk::Pipeline& pipeline, vk::PipelineLayout& layout)
{
    std::lock_guard<std::mutex> lock(pipelinePoolMutex);
    auto it = pipelinePool.find(key);
    if (it == pipelinePool.end())
    {
        pipelinePoolMisses++;
        return false;
    }
    pipelinePoolHits++;
    pipeline = it->second.first;
    layout   = it->second.second;
    pipelinePool.erase(it);
    return true;
}

void VulkanBase::returnPooledPipeline(const std::string& key, vk::Pipeline pipeline, vk::PipelineLayout layout)
{
    std::lock_guard<std::mutex> lock(pipelinePoolMutex);
    pipelinePool.emplace(key, std::make_pair(pipeline, layout));
}

size_t VulkanBase::pooledPipelines()
{
    std::lock_guard<std::mutex> lock(pipelinePoolMutex);
    return pipelinePool.size();
}

VulkanBase::PipelineReuseStats VulkanBase::pipelineReuseStats()
{
    std::lock_guard<std::mutex> lock(pipelinePoolMutex);
    PipelineReuseStats s;
    s.hits   = pipelinePoolHits;
    s.misses = pipelinePoolMisses;
    return s;
}

void VulkanBase::destroyPooledPipelines()
{
    std::lock_guard<std::mutex> lock(pipelinePoolMutex);
    for (auto& [key, entry] : pipelinePool)
    {
        device.destroyPipeline(entry.first);
        device.destroyPipelineLayout(entry.second);
    }
    pipelinePool.clear();
}

DefaultDescriptors& VulkanBase::defaultDescriptors()
{
    std::scoped_lock lock(sharedObjectsMutex);
    if (!defaultDescriptorObjects) defaultDescriptorObjects = std::make_unique<DefaultDescriptors>(*this);
    return *defaultDescriptorObjects;
}

ReadbackQueue& VulkanBase::readbacks()
{
    std::scoped_lock lock(sharedObjectsMutex);
    if (!readbackQueue) readbackQueue = std::make_unique<ReadbackQueue>(*this);
    return *readbackQueue;
}

TextureUploadQueue& VulkanBase::uploads()
{
    std::scoped_lock lock(sharedObjectsMutex);
    if (!textureUploadQueue) textureUploadQueue = std::make_unique<TextureUploadQueue>(*this);
    return *textureUploadQueue;
}

void VulkanBase::recordUploads(vk::CommandBuffer cmd)
{
    TextureUploadQueue* queue = nullptr;
    {
        std::scoped_lock lock(sharedObjectsMutex);
        queue = textureUploadQueue.get();
    }
    if (queue) queue->record(cmd);
}

void VulkanBase::pollReadbacks()
{
    ReadbackQueue* queue = nullptr;
    {
        std::scoped_lock lock(sharedObjectsMutex);
        queue = readbackQueue.get();
    }
    if (queue) queue->poll();
}

FrameUniformAllocator& VulkanBase::frameUniforms()
{
    std::scoped_lock lock(sharedObjectsMutex);
    if (!frameUniformAllocator)
    {
        frameUniformAllocator = std::make_unique<FrameUniformAllocator>();
        frameUniformAllocator->init(*this);
    }
    return *frameUniformAllocator;
}

void VulkanBase::destroyDeviceObjects()
{
    if (!device) return;
    {
        // Their textures and buffers are deleted with the deferred deletions, before the memory.
        std::scoped_lock lock(sharedObjectsMutex);
        defaultDescriptorObjects.reset();
        frameUniformAllocator.reset();
        readbackQueue.reset();
        textureUploadQueue.reset();
    }
    flushDeferredDeletes();

    // Before the queues: a defragmentation pass frees its command buffer of the main queue.
    memory.destroy();

    if (dedicated_compute_queue)
    {
        dedicated_compute_queue->destroy();
        dedicated_compute_queue.reset();
    }
    if (dedicated_transfer_queue)
    {
        dedicated_transfer_queue->destroy();
        dedicated_transfer_queue.reset();
    }
    mainQueue.destroy();

    descriptorPool.destroy();

    computeQueue  = nullptr;
    transferQueue = nullptr;

    device.destroy(frameTimeline);
    frameTimeline = nullptr;
}

void VulkanBase::recreateDeviceObjects(const VulkanParameters& parameters)
{
    SAIGA_ASSERT(device && !frameTimeline, "recreateDeviceObjects needs a device without its objects");
    m_parameters = parameters;
    createDeviceObjects();
}

uint64_t VulkanBase::completedFrameValue() const
{
    return device.getSemaphoreCounterValue(frameTimeline);
}

void VulkanBase::waitFrameValue(uint64_t value)
{
    if (value == 0) return;
    vk::SemaphoreWaitInfo info;
    info.semaphoreCount = 1;
    info.pSemaphores    = &frameTimeline;
    info.pValues        = &value;
    auto result         = device.waitSemaphores(info, std::numeric_limits<uint64_t>::max());
    SAIGA_ASSERT(result == vk::Result::eSuccess);
}

void VulkanBase::endFrame()
{
    // A signal operation waits for all commands submitted to the queue before it
    vk::SemaphoreSubmitInfo signal(frameTimeline, currentFrameSignalValue(), vk::PipelineStageFlagBits2::eAllCommands);
    vk::SubmitInfo2 submitInfo;
    submitInfo.signalSemaphoreInfoCount = 1;
    submitInfo.pSignalSemaphoreInfos    = &signal;
    mainQueue.submit2(submitInfo);
    finish_frame();
}

void VulkanBase::deferDelete(std::function<void()> f)
{
    std::scoped_lock lock(deletionMutex);
    deletionQueue.emplace_back(currentFrameSignalValue(), std::move(f));
}

void VulkanBase::processDeferredDeletes()
{
    if (!device) return;
    auto completed = completedFrameValue();

    // Run outside of the lock, the functions may defer further deletions.
    std::vector<std::function<void()>> ready;
    {
        std::scoped_lock lock(deletionMutex);
        while (!deletionQueue.empty() && deletionQueue.front().first <= completed)
        {
            ready.push_back(std::move(deletionQueue.front().second));
            deletionQueue.pop_front();
        }
    }
    for (auto& f : ready) f();
}

void VulkanBase::flushDeferredDeletes()
{
    if (!device) return;
    device.waitIdle();
    while (true)
    {
        std::deque<std::pair<uint64_t, std::function<void()>>> all;
        {
            std::scoped_lock lock(deletionMutex);
            all.swap(deletionQueue);
        }
        if (all.empty()) break;
        for (auto& f : all) f.second();
    }
}

void VulkanBase::createLogicalDevice(VulkanParameters& parameters, vk::SurfaceKHR surface)
{
    m_parameters = parameters;
    std::vector<uint32_t> queueCounts(queueFamilyProperties.size(), 0);

    // The main queue does graphics, compute, transfer and presents.
    uint32_t main_idx = 0;
    bool found_main   = false;
    for (uint32_t i = 0; i < queueFamilyProperties.size(); ++i)
    {
        auto required = vk::QueueFlagBits::eCompute | vk::QueueFlagBits::eGraphics;
        if ((queueFamilyProperties[i].queueFlags & required) == required &&
            (!surface || physicalDevice.getSurfaceSupportKHR(i, surface)))
        {
            main_idx   = i;
            found_main = true;
            break;
        }
    }
    SAIGA_ASSERT(found_main, "A main queue with compute, graphics (and present) capabilities is required");

    uint32_t transfer_idx = main_idx, compute_idx = main_idx;
    int offset = 0;
    if (!findDedicatedQueueFamily(vk::QueueFlagBits::eCompute, compute_idx))
    {
        findQueueFamily(vk::QueueFlagBits::eCompute, compute_idx, ++offset);
    }

    if (!findDedicatedQueueFamily(vk::QueueFlagBits::eTransfer, transfer_idx))
    {
        findQueueFamily(vk::QueueFlagBits::eTransfer, transfer_idx, ++offset);
    }

    std::pair<uint32_t, uint32_t>& main_queue_info = mainQueueInfo;
    std::pair<uint32_t, uint32_t>& transfer_info   = transferQueueInfo;
    std::pair<uint32_t, uint32_t>& compute_info    = computeQueueInfo;

    main_queue_info = std::make_pair(main_idx, queueCounts[main_idx] % queueFamilyProperties[main_idx].queueCount);
    queueCounts[main_idx]++;
    compute_info =
        std::make_pair(compute_idx, queueCounts[compute_idx] % queueFamilyProperties[compute_idx].queueCount);
    queueCounts[compute_idx]++;
    transfer_info =
        std::make_pair(transfer_idx, queueCounts[transfer_idx] % queueFamilyProperties[transfer_idx].queueCount);
    queueCounts[transfer_idx]++;

    if (main_queue_info == compute_info)
    {
        VLOG(1) << "Main queue and compute queue are the same";
    }

    if (main_queue_info == transfer_info)
    {
        VLOG(1) << "Main queue and transfer queue are the same";
    }

    for (uint32_t i = 0; i < queueCounts.size(); ++i)
    {
        queueCounts[i] = std::min(queueCounts[i], queueFamilyProperties[i].queueCount);
    }

    auto maxCount = std::max_element(queueCounts.begin(), queueCounts.end());
    std::vector<float> prios(*maxCount, 1.0f);

    std::vector<vk::DeviceQueueCreateInfo> queueCreateInfos{};
    for (uint32_t i = 0; i < queueCounts.size(); ++i)
    {
        auto queueCount = queueCounts[i];
        if (queueCount > 0)
        {
            queueCreateInfos.emplace_back(vk::DeviceQueueCreateFlags(), i, queueCount, prios.data());
        }
    }

    std::vector<const char*> deviceExtensions(parameters.deviceExtensions);
    if (surface)
    {
        deviceExtensions.push_back(VK_KHR_SWAPCHAIN_EXTENSION_NAME);
    }
    pushDescriptors = false;
    for (const auto& extension : physicalDevice.enumerateDeviceExtensionProperties())
        if (std::strcmp(extension.extensionName, VK_KHR_PUSH_DESCRIPTOR_EXTENSION_NAME) == 0) pushDescriptors = true;
    if (pushDescriptors && std::none_of(deviceExtensions.begin(), deviceExtensions.end(), [](const char* e)
                                        { return std::strcmp(e, VK_KHR_PUSH_DESCRIPTOR_EXTENSION_NAME) == 0; }))
        deviceExtensions.push_back(VK_KHR_PUSH_DESCRIPTOR_EXTENSION_NAME);

    // Core features: enable the requested ones that are available.
    auto featuresToEnable  = parameters.physicalDeviceFeatures;
    auto availableFeatures = physicalDevice.getFeatures();
    auto disableIfMissing  = [&](vk::Bool32& requested, vk::Bool32 available, const char* name)
    {
        if (requested && !available)
        {
            requested = VK_FALSE;
            LOG(WARNING) << "Vulkan feature " << name << " requested but not available on this device";
        }
    };
    disableIfMissing(featuresToEnable.wideLines, availableFeatures.wideLines, "wideLines");
    disableIfMissing(featuresToEnable.fillModeNonSolid, availableFeatures.fillModeNonSolid, "fillModeNonSolid");
    disableIfMissing(featuresToEnable.largePoints, availableFeatures.largePoints, "largePoints");
    disableIfMissing(featuresToEnable.samplerAnisotropy, availableFeatures.samplerAnisotropy, "samplerAnisotropy");
    disableIfMissing(featuresToEnable.multiDrawIndirect, availableFeatures.multiDrawIndirect, "multiDrawIndirect");
    disableIfMissing(featuresToEnable.drawIndirectFirstInstance, availableFeatures.drawIndirectFirstInstance,
                     "drawIndirectFirstInstance");
    disableIfMissing(featuresToEnable.fragmentStoresAndAtomics, availableFeatures.fragmentStoresAndAtomics,
                     "fragmentStoresAndAtomics");
    disableIfMissing(featuresToEnable.shaderStorageImageExtendedFormats,
                     availableFeatures.shaderStorageImageExtendedFormats, "shaderStorageImageExtendedFormats");

    // Vulkan 1.2/1.3 features saiga requires (checked in Instance::pickPhysicalDevice).
    vk::StructureChain<vk::PhysicalDeviceFeatures2, vk::PhysicalDeviceVulkan12Features,
                       vk::PhysicalDeviceVulkan13Features>
        features;
    features.get<vk::PhysicalDeviceFeatures2>().features                 = featuresToEnable;
    features.get<vk::PhysicalDeviceVulkan12Features>().timelineSemaphore = VK_TRUE;
    features.get<vk::PhysicalDeviceVulkan13Features>().dynamicRendering  = VK_TRUE;
    features.get<vk::PhysicalDeviceVulkan13Features>().synchronization2  = VK_TRUE;
    // SPIR-V 1.6 (GLSL.cpp) compiles discard to OpDemoteToHelperInvocation
    features.get<vk::PhysicalDeviceVulkan13Features>().shaderDemoteToHelperInvocation = VK_TRUE;
    // SPIR-V 1.6 compiles local_size_x_id (specialized workgroup sizes) to LocalSizeId, which needs maintenance4
    features.get<vk::PhysicalDeviceVulkan13Features>().maintenance4 = VK_TRUE;

    vk::DeviceCreateInfo deviceCreateInfo    = {};
    deviceCreateInfo.pNext                   = &features.get<vk::PhysicalDeviceFeatures2>();
    deviceCreateInfo.queueCreateInfoCount    = static_cast<uint32_t>(queueCreateInfos.size());
    deviceCreateInfo.pQueueCreateInfos       = queueCreateInfos.data();
    deviceCreateInfo.pEnabledFeatures        = nullptr;  // in VkPhysicalDeviceFeatures2
    deviceCreateInfo.enabledExtensionCount   = (uint32_t)deviceExtensions.size();
    deviceCreateInfo.ppEnabledExtensionNames = deviceExtensions.data();

    device               = physicalDevice.createDevice(deviceCreateInfo);
    enabledFeatures      = featuresToEnable;
    cmdPushDescriptorSet = pushDescriptors ? reinterpret_cast<PFN_vkCmdPushDescriptorSetKHR>(vkGetDeviceProcAddr(
                                                 static_cast<VkDevice>(device), "vkCmdPushDescriptorSetKHR"))
                                           : nullptr;
    pushDescriptors      = cmdPushDescriptorSet != nullptr;

    vk::PipelineCacheCreateInfo pipelineCacheCreateInfo = {};
    std::vector<uint8_t> initialCacheData;
    if (!parameters.pipelineCacheDirectory.empty())
    {
        initialCacheData =
            loadPipelineCacheFile(pipelineCacheFile(parameters.pipelineCacheDirectory, physicalDevice), physicalDevice);
    }
    else
    {
        auto& store = pipelineCacheStore();
        std::lock_guard<std::mutex> lock(store.mutex);
        auto it = store.data.find(pipelineCacheKey(physicalDevice));
        if (it != store.data.end()) initialCacheData = it->second;
    }
    pipelineCacheCreateInfo.initialDataSize = initialCacheData.size();
    pipelineCacheCreateInfo.pInitialData    = initialCacheData.empty() ? nullptr : initialCacheData.data();
    pipelineCache                           = device.createPipelineCache(pipelineCacheCreateInfo);
    SAIGA_ASSERT(pipelineCache);

    createDeviceObjects();
}

void VulkanBase::createDeviceObjects()
{
    const VulkanParameters& parameters                   = m_parameters;
    const std::pair<uint32_t, uint32_t>& main_queue_info = mainQueueInfo;
    const std::pair<uint32_t, uint32_t>& compute_info    = computeQueueInfo;
    const std::pair<uint32_t, uint32_t>& transfer_info   = transferQueueInfo;
    {
        vk::SemaphoreTypeCreateInfo timelineInfo(vk::SemaphoreType::eTimeline, 0);
        vk::SemaphoreCreateInfo semaphoreInfo;
        semaphoreInfo.pNext = &timelineInfo;
        frameTimeline       = device.createSemaphore(semaphoreInfo);
    }

    mainQueue.create(device, main_queue_info.first, main_queue_info.second,
                     vk::CommandPoolCreateFlagBits::eTransient | vk::CommandPoolCreateFlagBits::eResetCommandBuffer);

    if (main_queue_info != compute_info)
    {
        dedicated_compute_queue = std::make_unique<Saiga::Vulkan::Queue>();
        dedicated_compute_queue->create(device, compute_info.first, compute_info.second);
        computeQueue = dedicated_compute_queue.get();
    }
    else
    {
        computeQueue = &mainQueue;
    }

    if (main_queue_info != transfer_info)
    {
        dedicated_transfer_queue = std::make_unique<Saiga::Vulkan::Queue>();
        dedicated_transfer_queue->create(device, transfer_info.first, transfer_info.second);
        transferQueue = dedicated_transfer_queue.get();
    }
    else
    {
        transferQueue = &mainQueue;
    }

    descriptorPool.create(
        device, parameters.maxDescriptorSets,
        {
            vk::DescriptorPoolSize{vk::DescriptorType::eUniformBuffer, parameters.descriptorCounts[0]},
            vk::DescriptorPoolSize{vk::DescriptorType::eCombinedImageSampler, parameters.descriptorCounts[1]},
            vk::DescriptorPoolSize{vk::DescriptorType::eStorageBuffer, parameters.descriptorCounts[2]},
            vk::DescriptorPoolSize{vk::DescriptorType::eStorageImage, parameters.descriptorCounts[3]},
            vk::DescriptorPoolSize{vk::DescriptorType::eSampledImage, parameters.descriptorCounts[3]},
        });

    current_frame = 0;
}

bool VulkanBase::findQueueFamily(vk::QueueFlags flags, uint32_t& family, uint32_t offset)
{
    for (uint32_t i = 0; i < queueFamilyProperties.size(); ++i)
    {
        auto offset_index = (i + offset) % queueFamilyProperties.size();
        auto& prop        = queueFamilyProperties[offset_index];

        if ((prop.queueFlags & flags) == flags)
        {
            family = offset_index;
            return true;
        }
    }

    return false;
}

bool VulkanBase::findDedicatedQueueFamily(vk::QueueFlags flags, uint32_t& family)
{
    for (uint32_t i = 0; i < queueFamilyProperties.size(); ++i)
    {
        auto& prop = queueFamilyProperties[i];

        if (prop.queueFlags == flags)
        {
            family = i;
            return true;
        }
    }

    return false;
}

}  // namespace Vulkan
}  // namespace Saiga
