/**
 * Copyright (c) 2021 Darius Rückert
 * Licensed under the MIT License.
 * See LICENSE file for more information.
 */

#include "saiga/vulkan/renderModules/TextureDisplay.h"
#include "saiga/vulkan/texture/Sampler.h"
#include "saiga/vulkan/texture/Texture.h"

#include <cstring>
#include <vector>

#include "vulkan_test_context.h"

using namespace Saiga;

class VulkanTexture : public VulkanTest
{
   protected:
    static TemplatedImage<ucvec4> Pattern(int w, int h)
    {
        TemplatedImage<ucvec4> img(h, w);
        for (int y = 0; y < h; ++y)
            for (int x = 0; x < w; ++x) img(y, x) = ucvec4(x * 7, y * 13, x + y, 255 - x);
        return img;
    }

    // Reads back one mip level of one layer of an RGBA8 texture.
    static TemplatedImage<ucvec4> Download(Vulkan::Texture& texture, uint32_t mipLevel = 0, uint32_t layer = 0)
    {
        auto data = texture.download(mipLevel, layer);
        TemplatedImage<ucvec4> img(texture.mipHeight(mipLevel), texture.mipWidth(mipLevel));
        EXPECT_EQ(data.size(), size_t(img.w) * img.h * 4);
        if (data.size() == size_t(img.w) * img.h * 4) std::memcpy(img.data(), data.data(), data.size());
        return img;
    }

    static TemplatedImage<ucvec4> Solid(int w, int h, ucvec4 color)
    {
        TemplatedImage<ucvec4> img(h, w);
        img.getImageView().set(color);
        return img;
    }

    static void ExpectEqual(const TemplatedImage<ucvec4>& a, const TemplatedImage<ucvec4>& b)
    {
        ASSERT_EQ(a.w, b.w);
        ASSERT_EQ(a.h, b.h);
        for (int y = 0; y < a.h; ++y)
            for (int x = 0; x < a.w; ++x) ASSERT_EQ(a(y, x), b(y, x)) << "at " << x << "," << y;
    }
};

TEST_F(VulkanTexture, UploadDownload)
{
    auto img = Pattern(20, 12);

    Vulkan::Texture2D texture;
    texture.fromImage(base(), img, vk::ImageUsageFlagBits::eSampled, false);
    EXPECT_EQ(texture.width, 20u);
    EXPECT_EQ(texture.height, 12u);
    EXPECT_EQ(texture.format, vk::Format::eR8G8B8A8Unorm);

    ExpectEqual(Download(texture), img);
}

TEST_F(VulkanTexture, FlipY)
{
    auto img = Pattern(8, 6);

    Vulkan::Texture2D texture;
    texture.fromImage(base(), img, vk::ImageUsageFlagBits::eSampled, true);

    auto result = Download(texture);
    for (int y = 0; y < img.h; ++y)
        for (int x = 0; x < img.w; ++x) ASSERT_EQ(result(y, x), img(img.h - 1 - y, x)) << "at " << x << "," << y;
}

// 3-channel images are expanded to 4 channels, because the 3-channel formats are almost never supported.
TEST_F(VulkanTexture, RGBIsExpandedToRGBA)
{
    TemplatedImage<ucvec3> img(5, 9);
    for (int y = 0; y < img.h; ++y)
        for (int x = 0; x < img.w; ++x) img(y, x) = ucvec3(x * 20, y * 40, 3);

    Vulkan::Texture2D texture;
    texture.fromImage(base(), img, vk::ImageUsageFlagBits::eSampled, false);
    EXPECT_EQ(texture.format, vk::Format::eR8G8B8A8Unorm);

    auto result = Download(texture);
    for (int y = 0; y < img.h; ++y)
        for (int x = 0; x < img.w; ++x)
            ASSERT_EQ(result(y, x), ucvec4(x * 20, y * 40, 3, 255)) << "at " << x << "," << y;
}

TEST_F(VulkanTexture, UploadImageReplacesContent)
{
    Vulkan::Texture2D texture;
    TemplatedImage<ucvec4> black(6, 6);
    black.getImageView().set(ucvec4(0, 0, 0, 255));
    texture.fromImage(base(), black, vk::ImageUsageFlagBits::eSampled, false);

    auto img = Pattern(6, 6);
    texture.uploadImage(img, false);
    ExpectEqual(Download(texture), img);
}

TEST_F(VulkanTexture, DownloadKeepsLayout)
{
    auto img = Pattern(4, 4);
    Vulkan::Texture2D texture;
    texture.fromImage(base(), img, vk::ImageUsageFlagBits::eSampled, false);
    ASSERT_EQ(texture.memoryLocation->data.layout, vk::ImageLayout::eShaderReadOnlyOptimal);
    ExpectEqual(Download(texture), img);
    EXPECT_EQ(texture.memoryLocation->data.layout, vk::ImageLayout::eShaderReadOnlyOptimal);
}

TEST_F(VulkanTexture, FullMipLevels)
{
    EXPECT_EQ(Vulkan::Texture::fullMipLevels(1, 1), 1u);
    EXPECT_EQ(Vulkan::Texture::fullMipLevels(8, 8), 4u);
    EXPECT_EQ(Vulkan::Texture::fullMipLevels(9, 3), 4u);
    EXPECT_EQ(Vulkan::Texture::fullMipLevels(4, 4, 32), 6u);
}

TEST_F(VulkanTexture, Mipmaps)
{
    // Left half black, right half white: the average is gray.
    TemplatedImage<ucvec4> img(8, 8);
    for (int y = 0; y < img.h; ++y)
        for (int x = 0; x < img.w; ++x) img(y, x) = x < 4 ? ucvec4(0, 0, 0, 255) : ucvec4(255, 255, 255, 255);

    Vulkan::Texture2D texture;
    texture.fromImage(base(), img, vk::ImageUsageFlagBits::eSampled, false, true);
    ASSERT_EQ(texture.mipLevels, 4u);
    // The defragmentation copies all mip levels.
    EXPECT_TRUE(texture.is_movable());

    ExpectEqual(Download(texture, 0), img);

    // 2x2: still a sharp edge
    auto level2 = Download(texture, 2);
    ASSERT_EQ(level2.w, 2);
    ASSERT_EQ(level2.h, 2);
    EXPECT_EQ(level2(0, 0), ucvec4(0, 0, 0, 255));
    EXPECT_EQ(level2(1, 1), ucvec4(255, 255, 255, 255));

    auto level3 = Download(texture, 3);
    ASSERT_EQ(level3.w, 1);
    ASSERT_EQ(level3.h, 1);
    EXPECT_NEAR(level3(0, 0)(0), 128, 2);
    EXPECT_NEAR(level3(0, 0)(1), 128, 2);
    EXPECT_EQ(level3(0, 0)(3), 255);
}

// uploadImage must regenerate the mip levels from the new content.
TEST_F(VulkanTexture, UploadRegeneratesMipmaps)
{
    Vulkan::Texture2D texture;
    texture.fromImage(base(), Solid(4, 4, ucvec4(255, 0, 0, 255)), vk::ImageUsageFlagBits::eSampled, false, true);
    ASSERT_EQ(texture.mipLevels, 3u);
    EXPECT_EQ(Download(texture, 2)(0, 0), ucvec4(255, 0, 0, 255));

    texture.uploadImage(Solid(4, 4, ucvec4(0, 0, 255, 255)), false);
    EXPECT_EQ(Download(texture, 1)(1, 1), ucvec4(0, 0, 255, 255));
    EXPECT_EQ(Download(texture, 2)(0, 0), ucvec4(0, 0, 255, 255));
}

TEST_F(VulkanTexture, Array)
{
    std::vector<TemplatedImage<ucvec4>> layers;
    layers.push_back(Pattern(6, 4));
    layers.push_back(Solid(6, 4, ucvec4(10, 20, 30, 40)));
    layers.push_back(Solid(6, 4, ucvec4(200, 100, 50, 255)));

    Vulkan::Texture2DArray texture;
    texture.fromImages(base(), {&layers[0], &layers[1], &layers[2]}, vk::ImageUsageFlagBits::eSampled, false);
    EXPECT_EQ(texture.layerCount, 3u);
    EXPECT_EQ(texture.width, 6u);
    EXPECT_EQ(texture.height, 4u);
    for (uint32_t i = 0; i < 3; ++i) ExpectEqual(Download(texture, 0, i), layers[i]);

    // Replacing one layer keeps the others.
    auto replacement = Solid(6, 4, ucvec4(1, 2, 3, 4));
    texture.uploadLayer(1, replacement, false);
    ExpectEqual(Download(texture, 0, 0), layers[0]);
    ExpectEqual(Download(texture, 0, 1), replacement);
    ExpectEqual(Download(texture, 0, 2), layers[2]);
}

TEST_F(VulkanTexture, Cube)
{
    std::vector<TemplatedImage<ucvec4>> faces;
    std::vector<const Image*> pointers;
    for (int i = 0; i < 6; ++i) faces.push_back(Solid(4, 4, ucvec4(i * 40, 255 - i * 40, i, 255)));
    for (auto& f : faces) pointers.push_back(&f);

    Vulkan::TextureCube texture;
    texture.fromImages(base(), pointers, vk::ImageUsageFlagBits::eSampled, false, true);
    EXPECT_EQ(texture.layerCount, 6u);
    EXPECT_EQ(texture.mipLevels, 3u);
    for (uint32_t i = 0; i < 6; ++i)
    {
        ExpectEqual(Download(texture, 0, i), faces[i]);
        // The mipmaps are generated per face.
        EXPECT_EQ(Download(texture, 2, i)(0, 0), faces[i](0, 0));
    }

    auto replacement = Solid(4, 4, ucvec4(9, 8, 7, 255));
    texture.uploadFace(3, replacement, false);
    ExpectEqual(Download(texture, 0, 3), replacement);
    ExpectEqual(Download(texture, 0, 2), faces[2]);
    EXPECT_EQ(Download(texture, 2, 3)(0, 0), ucvec4(9, 8, 7, 255));
}

TEST_F(VulkanTexture, Volume)
{
    const int w = 5, h = 4, d = 3;
    std::vector<uint8_t> data(w * h * d);
    for (size_t i = 0; i < data.size(); ++i) data[i] = uint8_t(i * 3);

    Vulkan::Texture3D texture;
    texture.fromData(base(), w, h, d, vk::Format::eR8Unorm, data.data());
    EXPECT_EQ(texture.depth, 3u);
    EXPECT_EQ(texture.download(), data);

    // Replace a 2x2x2 box at (1,1,1)
    std::vector<uint8_t> box(8, 255);
    texture.uploadRegion(ivec3(1, 1, 1), ivec3(2, 2, 2), box.data());

    auto expected = data;
    for (int z = 1; z < 3; ++z)
        for (int y = 1; y < 3; ++y)
            for (int x = 1; x < 3; ++x) expected[(z * h + y) * w + x] = 255;
    EXPECT_EQ(texture.download(), expected);
}

TEST_F(VulkanTexture, VolumeMipmaps)
{
    std::vector<uint8_t> data(8 * 8 * 8, 77);
    Vulkan::Texture3D texture;
    texture.fromData(base(), 8, 8, 8, vk::Format::eR8Unorm, data.data(), vk::ImageUsageFlagBits::eSampled, true);
    ASSERT_EQ(texture.mipLevels, 4u);

    auto level1 = texture.download(1);
    ASSERT_EQ(level1.size(), size_t(4 * 4 * 4));
    for (auto v : level1) ASSERT_EQ(v, 77);

    auto level3 = texture.download(3);
    ASSERT_EQ(level3.size(), 1u);
    EXPECT_EQ(level3[0], 77);
}

TEST_F(VulkanTexture, FromTightData)
{
    // Odd widths: rows of 1 and 2 byte texels that are not a multiple of 4 bytes.
    const int w = 7, h = 5;
    std::vector<uint8_t> r8(w * h);
    for (size_t i = 0; i < r8.size(); ++i) r8[i] = uint8_t(i * 5 + 1);
    Vulkan::Texture2D gray;
    gray.fromData(base(), w, h, vk::Format::eR8Unorm, r8.data());
    EXPECT_EQ(gray.width, uint32_t(w));
    EXPECT_EQ(gray.height, uint32_t(h));
    EXPECT_EQ(gray.format, vk::Format::eR8Unorm);
    // No flip: row 0 of the data is row 0 of the image.
    EXPECT_EQ(gray.download(), r8);

    std::vector<uint16_t> r16(w * h);
    for (size_t i = 0; i < r16.size(); ++i) r16[i] = uint16_t(i * 1000 + 7);
    Vulkan::Texture2D deep;
    deep.fromData(base(), w, h, vk::Format::eR16Unorm, r16.data());
    auto bytes = deep.download();
    ASSERT_EQ(bytes.size(), r16.size() * 2);
    EXPECT_EQ(std::memcmp(bytes.data(), r16.data(), bytes.size()), 0);

    auto img = Pattern(w, h);
    std::vector<ucvec4> rgba(img.data(), img.data() + w * h);
    Vulkan::Texture2D color;
    color.fromData(base(), w, h, vk::Format::eR8G8B8A8Unorm, rgba.data());
    ExpectEqual(Download(color), img);
}

TEST_F(VulkanTexture, UploadTightData)
{
    const int w = 5, h = 3;
    std::vector<uint8_t> data(w * h, 10);
    Vulkan::Texture2D texture;
    texture.fromData(base(), w, h, vk::Format::eR8Unorm, data.data());

    for (size_t i = 0; i < data.size(); ++i) data[i] = uint8_t(i);
    texture.upload(data.data());
    EXPECT_EQ(texture.download(), data);

    // Replace a 3x2 rectangle at (2,1)
    std::vector<uint8_t> rect = {200, 201, 202, 210, 211, 212};
    texture.uploadRegion(ivec2(2, 1), ivec2(3, 2), rect.data());
    auto expected = data;
    for (int y = 0; y < 2; ++y)
        for (int x = 0; x < 3; ++x) expected[(1 + y) * w + 2 + x] = rect[y * 3 + x];
    EXPECT_EQ(texture.download(), expected);
}

TEST_F(VulkanTexture, TightDataMipmaps)
{
    const int w = 8, h = 4;
    std::vector<uint8_t> data(w * h * 4, 100);
    Vulkan::Texture2D texture;
    texture.fromData(base(), w, h, vk::Format::eR8G8B8A8Unorm, data.data(), vk::ImageUsageFlagBits::eSampled, true);
    EXPECT_EQ(texture.mipLevels, 4u);
    EXPECT_EQ(Download(texture, 3), Solid(1, 1, ucvec4(100, 100, 100, 100)));

    std::fill(data.begin(), data.end(), uint8_t(40));
    texture.upload(data.data());
    EXPECT_EQ(Download(texture, 3), Solid(1, 1, ucvec4(40, 40, 40, 40)));
}

TEST_F(VulkanTexture, Swizzle)
{
    // One R8 texel over the whole frame
    const uint8_t value = 90;
    Vulkan::Texture2D texture;
    texture.fromData(base(), 1, 1, vk::Format::eR8Unorm, &value);
    EXPECT_EQ(texture.getSwizzle(), vk::ComponentMapping());

    Vulkan::SamplerParameters params;
    params.setFilter(vk::Filter::eNearest);
    Vulkan::Sampler nearest;
    nearest.create(base(), params);

    Vulkan::TextureDisplay display;
    display.init(base(), renderer->renderingFormats());
    auto set     = display.createDescriptorSet();
    auto dynamic = display.createDynamicDescriptorSet();
    set.assign("colorTexture", &texture, nearest);
    dynamic.assign("colorTexture", &texture, nearest);

    auto render = [&](Vulkan::DescriptorSet& descriptors)
    {
        app.onRender = [&](vk::CommandBuffer cmd)
        {
            if (display.bind(cmd)) display.renderTexture(cmd, descriptors, vec2(0, 0), vec2(width, height));
        };
        auto frame   = RenderFrame();
        app.onRender = nullptr;
        renderer->waitIdle();
        return frame(height / 2, width / 2);
    };

    // Identity: red only, alpha 1 for a format without alpha
    EXPECT_EQ(render(set), ucvec4(value, 0, 0, 255));
    EXPECT_EQ(render(dynamic), ucvec4(value, 0, 0, 255));

    texture.setSwizzle(
        {vk::ComponentSwizzle::eR, vk::ComponentSwizzle::eR, vk::ComponentSwizzle::eR, vk::ComponentSwizzle::eOne});
    EXPECT_EQ(texture.getSwizzle().g, vk::ComponentSwizzle::eR);
    // The dynamic set takes the new view when it is bound, the static one is written again.
    EXPECT_EQ(render(dynamic), ucvec4(value, value, value, 255));
    set.assign("colorTexture", &texture, nearest);
    EXPECT_EQ(render(set), ucvec4(value, value, value, 255));

    // The content is the same: the mapping applies to the view only.
    EXPECT_EQ(texture.download(), std::vector<uint8_t>{value});
}

TEST_F(VulkanTexture, DepthFromData)
{
    // A depth format is uploaded to the depth aspect.
    const std::vector<float> depth = {0.f, 0.25f, 0.5f, 1.f, 0.125f, 0.75f};
    Vulkan::Texture2D texture;
    texture.fromData(base(), 3, 2, vk::Format::eD32Sfloat, depth.data());
    auto bytes = texture.download();
    ASSERT_EQ(bytes.size(), depth.size() * sizeof(float));
    EXPECT_EQ(std::memcmp(bytes.data(), depth.data(), bytes.size()), 0);
}

TEST_F(VulkanTexture, SwizzleKeptByMove)
{
    // mark_dynamic moves the image into the defragmentable pool and creates the view from the stored create info.
    const uint8_t value = 7;
    Vulkan::Texture2D texture;
    texture.fromData(base(), 1, 1, vk::Format::eR8Unorm, &value);
    const vk::ComponentMapping gray(vk::ComponentSwizzle::eR, vk::ComponentSwizzle::eR, vk::ComponentSwizzle::eR,
                                    vk::ComponentSwizzle::eOne);
    texture.setSwizzle(gray);
    auto view = texture.view();
    // The same mapping again keeps the view.
    texture.setSwizzle(gray);
    EXPECT_EQ(texture.view(), view);

    if (!texture.mark_dynamic()) GTEST_SKIP() << "No defragmentable pool for this image";
    EXPECT_NE(texture.view(), view);
    EXPECT_EQ(texture.getSwizzle(), gray);
    EXPECT_EQ(texture.download(), std::vector<uint8_t>{value});
}

TEST_F(VulkanTexture, StorageOnlyUpload)
{
    // Without the sampled usage the upload leaves the image in eGeneral, not in a shader read-only layout.
    auto img = Pattern(3, 2);
    std::vector<ucvec4> rgba(img.data(), img.data() + 6);
    Vulkan::Texture2D texture;
    texture.fromData(base(), 3, 2, vk::Format::eR8G8B8A8Unorm, rgba.data(), vk::ImageUsageFlagBits::eStorage);
    EXPECT_EQ(texture.getImageLayout(), vk::ImageLayout::eGeneral);
    ExpectEqual(Download(texture), img);

    Vulkan::Texture2D sampled;
    sampled.fromData(base(), 3, 2, vk::Format::eR8G8B8A8Unorm, rgba.data());
    EXPECT_EQ(sampled.getImageLayout(), vk::ImageLayout::eShaderReadOnlyOptimal);
}
