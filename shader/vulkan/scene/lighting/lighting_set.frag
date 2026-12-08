#version 450
/**
 * Copyright (c) 2021 Darius Rückert
 * Licensed under the MIT License.
 * See LICENSE file for more information.
 */
#extension GL_GOOGLE_include_directive : require

// Only declares set 1 of the scene draws, for SceneLightingSet::layout() (a fragment shader: lighting.glsl uses
// fragment-only functions).

#include "lighting.glsl"

void main() {}
