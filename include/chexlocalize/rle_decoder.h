#pragma once

#include <cstdint>
#include <cstddef>
#include <string>
#include <string_view>
#include <vector>

namespace chexlocalize {

class Rle_Decoder {
public:
    [[nodiscard]] static std::vector<uint32_t> parseCounts(std::string_view counts_str);

    [[nodiscard]] static std::vector<uint8_t> decodeToRowMajor(
        std::string_view counts_str,
        uint32_t height,
        uint32_t width
    );

    [[nodiscard]] static std::vector<uint8_t> decodeToColumnMajor(
        std::string_view counts_str,
        uint32_t height,
        uint32_t width
    );

    [[nodiscard]] static uint64_t computeArea(std::string_view counts_str);
};

}
