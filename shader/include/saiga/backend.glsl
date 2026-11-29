/**
 * Copyright (c) 2021 Darius Rückert
 * Licensed under the MIT License.
 * See LICENSE file for more information.
 */

// The differences between GLSL for OpenGL and for Vulkan that a shader in the single-file format, compiled for both
// (Saiga::Vulkan::GLSLANG::loadGLSLStage), can't avoid. glslang defines VULKAN when it compiles for Vulkan.
#ifndef SAIGA_BACKEND_GLSL
#define SAIGA_BACKEND_GLSL

#ifdef VULKAN
// gl_InstanceIndex starts at the first instance of the draw, gl_InstanceID at 0.
#    define VERTEX_ID gl_VertexIndex
#    define INSTANCE_ID gl_InstanceIndex
#else
#    define VERTEX_ID gl_VertexID
#    define INSTANCE_ID gl_InstanceID
#endif

// The block of the values that change with each draw: push constants in Vulkan, a uniform block with the binding in
// OpenGL. Both are laid out as std140, so one C++ struct fits both:
//   DRAW_BLOCK(1) Draw { mat4 model; vec4 color; } draw;
#ifdef VULKAN
#    define DRAW_BLOCK(index) layout(push_constant, std140) uniform
#else
#    define DRAW_BLOCK(index) layout(std140, binding = index) uniform
#endif

#endif
