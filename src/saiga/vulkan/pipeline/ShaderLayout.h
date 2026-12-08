/**
 * Copyright (c) 2021 Darius Rückert
 * Licensed under the MIT License.
 * See LICENSE file for more information.
 */

#pragma once

#include "saiga/core/rendering/ShaderReflection.h"
#include "saiga/vulkan/svulkan.h"

#include "DescriptorSetLayout.h"

#include <string>
#include <vector>

// The Vulkan objects of a shader's reflection (saiga/core/rendering/ShaderReflection.h): the descriptor set layouts
// and push constant ranges a pipeline needs for its shaders, and the checks of layouts written by hand.
namespace Saiga::Vulkan
{
SAIGA_VULKAN_API vk::ShaderStageFlags toVulkanStages(GLSLStageFlags stages);
SAIGA_VULKAN_API vk::DescriptorType toVulkanDescriptorType(ShaderResourceKind kind);

// The bindings of a set as the shaders declare them, keyed by their binding number.
SAIGA_VULKAN_API DescriptorSetLayout::BindingMapType descriptorBindings(const ShaderReflection& reflection,
                                                                        uint32_t set);

// One range from the first to the last byte of the push constant block, for all stages that declare it (none without
// push constants).
SAIGA_VULKAN_API std::vector<vk::PushConstantRange> shaderPushConstantRanges(const ShaderReflection& reflection);

/**
 * Checks a layout of set `set` against the shaders: every resource of the shaders in that set must have a binding of
 * the same number and descriptor type with enough descriptors for its stages. The layout may have more bindings and
 * stages. False (and the reason in error) if not.
 */
SAIGA_VULKAN_API bool checkDescriptorSetLayout(const DescriptorSetLayout::BindingMapType& layout,
                                               const ShaderReflection& reflection, uint32_t set,
                                               std::string* error = nullptr);

// Checks that the ranges cover the push constant block of each stage that declares one.
SAIGA_VULKAN_API bool checkPushConstantRanges(const std::vector<vk::PushConstantRange>& ranges,
                                              const ShaderReflection& reflection, std::string* error = nullptr);

}  // namespace Saiga::Vulkan
