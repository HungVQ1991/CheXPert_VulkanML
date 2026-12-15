#include "chexlocalize/rle_decoder.h"

#include <algorithm>
#include <format>
#include <limits>
#include <stdexcept>

namespace chexlocalize {

namespace
{
std::vector<uint32_t> parseAndValidateTotalPixels(
    std::string_view counts_str,
    uint64_t expected_pixels,
    const char *caller)
{
    auto cnts = Rle_Decoder::parseCounts(counts_str);
    uint64_t sum = 0;
    for (uint32_t count : cnts)
    {
        if (static_cast<uint64_t>(count) > std::numeric_limits<uint64_t>::max() - sum)
        {
            throw std::invalid_argument(std::format(
                "{}: RLE run sum overflows uint64_t", caller));
        }
        sum += count;
    }
    if (sum != expected_pixels)
    {
        throw std::invalid_argument(std::format(
            "{}: RLE pixel sum {} does not match expected image pixel count {}",
            caller, sum, expected_pixels));
    }
    return cnts;
}
}

std::vector<uint32_t> Rle_Decoder::parseCounts(std::string_view counts_str)
{
    std::vector<uint32_t> cnts;
    cnts.reserve(counts_str.size() / 2);

    size_t p = 0;
    size_t m = 0;
    size_t n = counts_str.size();

    while (p < n)
    {
        uint64_t ux = 0;
        size_t k = 0;
        bool more = true;

        while (more && p < n)
        {
            unsigned char raw_ch = static_cast<unsigned char>(counts_str[p]);
            if (raw_ch < 48u || raw_ch > 111u)
            {
                throw std::invalid_argument(std::format(
                    "Rle_Decoder::parseCounts: Invalid RLE character byte {} at offset {}",
                    static_cast<unsigned>(raw_ch), p));
            }
            if (k >= 12)
            {
                throw std::invalid_argument(
                    "Rle_Decoder::parseCounts: LEB128 run exceeds maximum 12-character encoding");
            }

            unsigned int c = static_cast<unsigned int>(raw_ch - 48u);
            ux |= static_cast<uint64_t>(c & 0x1fu) << (5u * k);
            more = (c & 0x20u) != 0;
            p++;
            k++;

            if (!more && (c & 0x10u))
            {
                ux |= (~0ULL) << (5u * k);
            }
        }

        if (more)
        {
            throw std::invalid_argument(
                "Rle_Decoder::parseCounts: Truncated LEB128 sequence at end of RLE string");
        }

        int64_t x = static_cast<int64_t>(ux);
        if (m > 2)
        {
            x += static_cast<int64_t>(cnts[m - 2]);
        }

        if (x < 0 || x > static_cast<int64_t>(std::numeric_limits<uint32_t>::max()))
        {
            throw std::invalid_argument(std::format(
                "Rle_Decoder::parseCounts: Decoded run length {} is out of uint32_t range", x));
        }

        cnts.push_back(static_cast<uint32_t>(x));
        m++;
    }

    return cnts;
}

uint64_t Rle_Decoder::computeArea(std::string_view counts_str)
{
    auto cnts = parseCounts(counts_str);
    uint64_t area = 0;
    for (size_t j = 1; j < cnts.size(); j += 2)
    {
        area += cnts[j];
    }
    return area;
}

std::vector<uint8_t> Rle_Decoder::decodeToColumnMajor(
    std::string_view counts_str,
    uint32_t height,
    uint32_t width)
{
    if (height == 0 || width == 0)
    {
        return {};
    }

    const uint64_t total_pixels_u64 = static_cast<uint64_t>(height) * width;
    if (total_pixels_u64 > std::numeric_limits<size_t>::max())
    {
        throw std::overflow_error("Rle_Decoder::decodeToColumnMajor: Image dimensions exceed size_t range");
    }
    const size_t total_pixels = static_cast<size_t>(total_pixels_u64);
    std::vector<uint8_t> mask(total_pixels, 0);
    if (counts_str.empty())
    {
        return mask;
    }

    auto cnts = parseAndValidateTotalPixels(counts_str, total_pixels_u64, "Rle_Decoder::decodeToColumnMajor");

    size_t pixel_idx = 0;
    uint8_t val = 0;
    for (uint32_t count : cnts)
    {
        if (val != 0 && count > 0)
        {
            std::fill_n(mask.data() + pixel_idx, static_cast<size_t>(count), uint8_t{1});
        }
        pixel_idx += static_cast<size_t>(count);
        val = 1 - val;
    }

    return mask;
}

std::vector<uint8_t> Rle_Decoder::decodeToRowMajor(
    std::string_view counts_str,
    uint32_t height,
    uint32_t width)
{
    if (height == 0 || width == 0)
    {
        return {};
    }

    const uint64_t total_pixels_u64 = static_cast<uint64_t>(height) * width;
    if (total_pixels_u64 > std::numeric_limits<size_t>::max())
    {
        throw std::overflow_error("Rle_Decoder::decodeToRowMajor: Image dimensions exceed size_t range");
    }
    const size_t total_pixels = static_cast<size_t>(total_pixels_u64);
    std::vector<uint8_t> row_major_mask(total_pixels, 0);
    if (counts_str.empty())
    {
        return row_major_mask;
    }

    auto cnts = parseAndValidateTotalPixels(counts_str, total_pixels_u64, "Rle_Decoder::decodeToRowMajor");

    uint64_t col_major_idx = 0;
    uint32_t c = 0;
    uint32_t r = 0;
    uint8_t val = 0;

    for (uint32_t count : cnts)
    {
        if (val == 0)
        {
            col_major_idx += count;
            c = static_cast<uint32_t>(col_major_idx / height);
            r = static_cast<uint32_t>(col_major_idx % height);
        }
        else
        {
            for (uint32_t k = 0; k < count; ++k)
            {
                row_major_mask[static_cast<size_t>(r) * width + c] = 1;
                if (++r == height)
                {
                    r = 0;
                    ++c;
                }
            }
            col_major_idx += count;
        }
        val = 1 - val;
    }

    return row_major_mask;
}

}
