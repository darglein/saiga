/**
 * Copyright (c) 2021 Darius Rückert
 * Licensed under the MIT License.
 * See LICENSE file for more information.
 */

#include "saiga/core/image/managedImage.h"

#include "saiga/core/util/BinaryFile.h"
#include "saiga/core/util/assert.h"
#include "saiga/core/util/file.h"
#include "saiga/core/util/zlib.h"

// for the load and save function
#include "saiga/core/image/freeimage.h"
#include "saiga/core/image/libavif_wrapper.h"
#include "saiga/core/image/libtiff_wrapper.h"
#include "saiga/core/image/png_wrapper.h"
#include "saiga/core/image/templatedImage.h"
#include "saiga/core/image/tinytiff_wrapper.h"
#include "saiga/core/math/imath.h"
#include "saiga/core/util/color.h"
#include "saiga/core/util/fileChecker.h"
#include "saiga/core/util/string_to_path.h"
#include "saiga/core/util/tostring.h"

#include "internal/noGraphicsAPI.h"
#include "internal/stb_image_read_wrapper.h"
#include "internal/stb_image_write_wrapper.h"

#include <algorithm>
#include <fstream>
#include <limits>
namespace Saiga
{
Image::Image(int h, int w, ImageType type)
    : ImageBase(h, w, iAlignUp(elementSize(type) * w, DEFAULT_ALIGNMENT)), type(type)
{
    create();
}

Image::Image(ImageDimensions dimensions, ImageType type) : Image(dimensions.h, dimensions.w, type) {}


void Image::create()
{
    SAIGA_ASSERT(width > 0 && height > 0 && type != TYPE_UNKNOWN);

    if (pitchBytes == 0)
    {
        pitchBytes = iAlignUp(elementSize(type) * width, DEFAULT_ALIGNMENT);
    }

    vdata.resize(size());

    SAIGA_ASSERT(valid());
}

void Image::create(ImageDimensions dimensions)
{
    create(dimensions.h, dimensions.w);
}

void Image::create(int h, int w)
{
    pitchBytes = 0;
    height     = h;
    width      = w;
    create();
}

void Image::create(int h, int w, ImageType t)
{
    create(h, w, 0, t);
}

void Image::create(int h, int w, int p, ImageType t)
{
    pitchBytes = p;
    height     = h;
    width      = w;
    type       = t;
    create();
}

void Image::clear()
{
    (*this) = Image();
}

void Image::free()
{
    pitchBytes = 0;
    vdata.clear();
    vdata.shrink_to_fit();
}

void Image::makeZero()
{
    std::fill(vdata.begin(), vdata.end(), 0);
}

bool Image::valid() const
{
    return width > 0 && height > 0 && pitchBytes > 0 && type != TYPE_UNKNOWN && size() == vdata.size();
}



bool Image::load(const std::filesystem::path& _path)
{
    clear();

    auto path = SearchPathes::image(_path);

    if (path.empty())
    {
        //        std::cout << "could not find " << _path << std::endl;
        return false;
    }

    bool erg         = false;
    std::string type = path.extension().string();
    std::transform(type.begin(), type.end(), type.begin(), [](char c) { return std::tolower(c); });


    if (type == ".saigai")
    {
        // saiga raw image format
        return loadRaw(path);
    }

    // use libpng for png images
    if (type == ".png")
    {
#ifdef SAIGA_USE_PNG
        ImageIOLibPNG io;
        auto result = io.LoadFromFile(path);
        if (result.has_value())
        {
            *this = result.value();
            return true;
        }
        else
        {
            return false;
        }

#else
        std::cerr << "Warning: Using .png without libpng. This might be slow." << std::endl;
#endif
    }

    if (type == ".tif" || type == ".tiff")
    {
#ifdef SAIGA_USE_LIBTIFF
        return loadImageLibTiff(path, *this);
#endif
#ifdef SAIGA_USE_TINYTIFF
        return loadImageTinyTiff(path, *this);
#endif
    }

    if (type == ".avif")
    {
#ifdef SAIGA_USE_LIBAVIF
        return loadImageLibAVIF(path, *this);
#endif
    }


    // use libfreeimage if available
#ifdef SAIGA_USE_FREEIMAGE
    {
        ImageIOLibFreeimage io;
        auto result = io.LoadFromFile(path);
        if (result.has_value())
        {
            *this = result.value();
            return true;
        }
        else
        {
            return false;
        }
    }
#endif

    // as a last resort use stb_image.h from the internals directory
    erg = loadImageSTB(path, *this);
    return erg;
}

bool Image::loadFromMemory(ArrayView<const char> data, const std::string& hint)
{
    bool erg = false;

    // The hint is either a file name or only the ending, e.g. the format hint of an embedded texture ("png").
    std::string type = fileEnding(hint);
    if (type.empty()) type = hint;
    std::transform(type.begin(), type.end(), type.begin(), [](char c) { return std::tolower(c); });

    if (type == "png")
    {
#ifdef SAIGA_USE_PNG
        ImageIOLibPNG io;
        auto result = io.LoadFromMemory(data.data(), data.size());
        if (result.has_value())
        {
            *this = result.value();
            return true;
        }
        else
        {
            return false;
        }
#endif
    }

    if (type == "tif" || type == "tiff")
    {
#ifdef SAIGA_USE_LIBTIFF
        // A file without a usable resolution must not keep the previous image's.
        clear();
        return loadImageFromMemoryLibTiff(data.data(), data.size(), *this);
#endif
    }

    if (type == "avif")
    {
#ifdef SAIGA_USE_LIBAVIF
        return loadImageFromMemoryLibAVIF(data.data(), data.size(), *this);
#endif
    }

    // stb_image detects the format from the data (for example jpg, bmp or png without libpng)
    {
        std::vector<uint8_t> bytes(data.begin(), data.end());
        erg = decompressImageSTB(*this, bytes);
        if (erg) return true;
    }

#ifdef SAIGA_USE_FREEIMAGE
    SAIGA_EXIT_ERROR("not implemented");
    // erg = FIP::loadFromMemory(data, *this);
    // return erg;
#endif


    return erg;
}

std::vector<unsigned char> Image::saveToMemory(std::string file_extension) const
{
    std::vector<unsigned char> result;

    if (file_extension == "png")
    {
#ifdef SAIGA_USE_PNG
        ImageIOLibPNG io;
        return io.Save2Memory(*this);
        SAIGA_EXIT_ERROR("png not implemneted");
#endif
    }

    if (file_extension == "tif" || file_extension == "tiff")
    {
#ifdef SAIGA_USE_LIBTIFF
        return saveImageLibTiff2Memory(*this);
#endif
    }

    if (file_extension == "jpg")
    {
        return compressImageSTB(*this, file_extension);
    }

    return result;
}

bool Image::save(const std::filesystem::path& path) const
{
    SAIGA_ASSERT(valid());

    // The extension is case insensitive, like in load()
    std::string output_type = path.extension().string();
    std::transform(output_type.begin(), output_type.end(), output_type.begin(), [](char c) { return std::tolower(c); });

    if (output_type == ".saigai")
    {
        // saiga raw image format
        return saveRaw(path);
    }

    if (output_type == ".jpg" && channels(this->type) != 3)
    {
        std::cerr << "jpg is only supported with 3 channels" << std::endl;
        return false;
    }

    if (output_type == ".png")
    {
#ifdef SAIGA_USE_PNG
        // return LibPNG::save(path, *this, false);

        ImageIOLibPNG io;
        return io.Save2File(path, *this);

#else
        std::cerr << "Warning: Using .png without libpng. This might be slow." << std::endl;
#endif
    }

    if (output_type == ".tif" || output_type == ".tiff")
    {
#ifdef SAIGA_USE_LIBTIFF
        return saveImageLibTiff(path, *this);
#endif
    }

    if (output_type == ".avif")
    {
#ifdef SAIGA_USE_LIBAVIF
        return saveImageLibAVIF(path, *this);
#endif
    }

#ifdef SAIGA_USE_FREEIMAGE
    {
        ImageIOLibFreeimage io;
        // Formats unknown to FreeImage fall through to stb.
        if (io.Save2File(path_to_string(path), *this)) return true;
    }
    // return FIP::save(path, *this);
#endif

    // as a last resort use stb_image.h from the internals directory
    return saveImageSTB(path, *this);
}

constexpr int saiga_image_magic_number            = 8574385;
constexpr int saiga_compressed_image_magic_number = 198760233;
constexpr size_t saiga_image_header_size          = 4 * sizeof(int);



bool Image::loadRaw(const std::filesystem::path& path)
{
    clear();



    // The file is untrusted: validate the header before using it.
    auto data = File::loadFileBinary(path);
    if (data.size() < saiga_image_header_size)
    {
        std::cerr << "Invalid saiga image " << path << std::endl;
        return false;
    }
    BinaryInputVector stream(data.data(), data.size());

    int magic, w, h, t;
    stream >> magic >> w >> h >> t;

    bool compress = false;
    if (magic == saiga_image_magic_number)
    {
        compress = false;
    }
    else if (magic == saiga_compressed_image_magic_number)
    {
        compress = true;
    }
    else
    {
        std::cerr << "Invalid magic number in " << path << std::endl;
        return false;
    }

    if (w <= 0 || h <= 0 || t < 0 || t >= int(TYPE_UNKNOWN) ||
        size_t(w) * elementSize(ImageType(t)) > size_t(std::numeric_limits<int>::max()))
    {
        std::cerr << "Invalid image size or type in " << path << std::endl;
        return false;
    }

    size_t line_size = size_t(w) * elementSize(ImageType(t));
    size_t data_size = line_size * h;

    const unsigned char* pixels = (const unsigned char*)data.data() + saiga_image_header_size;
    size_t pixels_size          = data.size() - saiga_image_header_size;

#ifdef SAIGA_USE_ZLIB
    std::vector<unsigned char> uncompressed;
#endif
    if (compress)
    {
#ifdef SAIGA_USE_ZLIB
        auto result = Saiga::uncompress(pixels, pixels_size, data_size);
        if (!result.has_value() || result->size() != data_size)
        {
            std::cerr << "Invalid compressed data in " << path << std::endl;
            return false;
        }
        uncompressed = std::move(result.value());
        pixels       = uncompressed.data();
        pixels_size  = uncompressed.size();
#else
        std::cerr << "Loading compressed saiga images requires zlib" << std::endl;
        return false;
#endif
    }

    if (pixels_size < data_size)
    {
        std::cerr << "Truncated saiga image " << path << std::endl;
        return false;
    }

    width      = w;
    height     = h;
    type       = ImageType(t);
    pitchBytes = 0;
    create();
    for (int i = 0; i < height; ++i)
    {
        memcpy(rowPtr(i), pixels + i * line_size, line_size);
    }

    return true;
}

bool Image::saveRaw(const std::filesystem::path& path, bool do_compress) const
{
    BinaryOutputVector stream;

#ifndef SAIGA_USE_ZLIB
    // Without zlib the pixels are stored uncompressed, so the header must not claim otherwise.
    do_compress = false;
#endif
    int magic = do_compress ? saiga_compressed_image_magic_number : saiga_image_magic_number;
    stream << magic << width << height << type;
    SAIGA_ASSERT(stream.data.size() == saiga_image_header_size);

    int es = elementSize(type);
    for (int i = 0; i < height; ++i)
    {
        // store it compact
        stream.write((char*)rowPtr(i), width * es);
    }

    std::ofstream is(path, std::ios::binary | std::ios::out);
#ifdef SAIGA_USE_ZLIB
    if (do_compress)
    {
        auto compressed_data =
            Saiga::compress(stream.data.data() + saiga_image_header_size, stream.data.size() - saiga_image_header_size);

        is.write(stream.data.data(), saiga_image_header_size);
        is.write((const char*)compressed_data.data(), compressed_data.size());
    }
    else
#endif
    {
        is.write(stream.data.data(), stream.data.size());
    }
    is.close();
    // Report a file that could not be opened or written.
    return bool(is);
}

bool Image::saveConvert(const std::filesystem::path& path, float minValue, float maxValue)
{
    if (type == ImageType::F1)
    {
        Saiga::TemplatedImage<ucvec4> i(h, w);
        Saiga::ImageTransformation::depthToRGBA(getImageView<float>(), i.getImageView(), minValue, maxValue);
        return i.save(path);
    }

    return false;
}

std::vector<uint8_t> Image::compress()
{
    return compressImageSTB(*this, "png");
}

void Image::decompress(std::vector<uint8_t> data)
{
    decompressImageSTB(*this, data);
}

std::ostream& operator<<(std::ostream& os, const Image& f)
{
    os << "Image " << f.width << "x" << f.height << " "
       << " pitch " << f.pitchBytes << " "
       << " channels/elementType " << channels(f.type) << "/" << (int)elementType(f.type)
       << " BPP: " << bitsPerPixel(f.type);
    return os;
}
vec4 Image::texture(vec2 uv)
{
    switch (type)
    {
        case ImageType::UC3:
            return make_vec4(getImageView<ucvec3>().interUVGL(uv(0), uv(1)).cast<float>() * (1.f / 255.f), 1);
            break;
        case ImageType::UC4:
            return getImageView<ucvec4>().interUVGL(uv(0), uv(1)).cast<float>() * (1.f / 255.f);
            break;
        default:
            SAIGA_EXIT_ERROR("texture not implemented for this image type");
    }
    return Saiga::vec4(0, 0, 0, 0);
}

}  // namespace Saiga
