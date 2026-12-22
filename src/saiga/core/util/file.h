/**
 * Copyright (c) 2021 Darius Rückert
 * Licensed under the MIT License.
 * See LICENSE file for more information.
 */

#pragma once

#include "saiga/config.h"

#include <filesystem>
#include <string>
#include <vector>

namespace Saiga
{
namespace File
{
SAIGA_CORE_API std::vector<char> loadFileBinary(const std::filesystem::path& file);

SAIGA_CORE_API std::string loadFileString(const std::filesystem::path& file);

// returns an array of lines
SAIGA_CORE_API std::vector<std::string> loadFileStringArray(const std::filesystem::path& file);

SAIGA_CORE_API void removeWindowsLineEnding(std::string& line);
SAIGA_CORE_API void removeWindowsLineEnding(std::vector<std::string>& file);


SAIGA_CORE_API void saveFileBinary(const std::filesystem::path& file, const void* data, size_t size);

/**
 * Writes the file through a temporary file (in a folder next to it that only this call uses), which replaces it only
 * once it is written completely: neither a crash nor another process writing the same file leaves half a file. Returns
 * false if it could not be written; the previous file stays then.
 */
SAIGA_CORE_API bool saveFileBinaryAtomic(const std::filesystem::path& file, const void* data, size_t size);
}  // namespace File
}  // namespace Saiga
