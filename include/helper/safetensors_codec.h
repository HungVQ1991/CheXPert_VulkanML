#pragma once

#include <cstddef>
#include <cstdint>
#include <filesystem>
#include <string>
#include <unordered_map>
#include <vector>

class Tensor;

namespace safetensors_codec
{

enum class Safetensors_Dtype : uint8_t
{
    F32 = 0,
    F16,
    BF16,
    I8,
    U8,
    I16,
    I32,
    I64,
    F64,
    UNKNOWN
};

struct Safetensors_Write_Entry
{
    std::string name;
    Safetensors_Dtype dtype = Safetensors_Dtype::F32;
    std::vector<size_t> shape;
    std::vector<uint8_t> raw_bytes;
};

struct Safetensors_Read_Entry
{
    std::string name;
    Safetensors_Dtype dtype = Safetensors_Dtype::UNKNOWN;
    std::vector<size_t> shape;
    uint64_t data_begin = 0;
    uint64_t data_end = 0;
    size_t byte_size = 0;
};

struct Safetensors_Parsed_File
{
    uint64_t data_base_offset = 0;
    std::vector<std::string> ordered_names;
    std::unordered_map<std::string, Safetensors_Read_Entry> entries;
    std::unordered_map<std::string, std::string> metadata;
};

const char *dtypeToString(Safetensors_Dtype dtype) noexcept;
Safetensors_Dtype stringToDtype(const std::string &s) noexcept;
size_t dtypeByteSize(Safetensors_Dtype dtype) noexcept;

float f16ToF32(uint16_t h) noexcept;
uint16_t f32ToF16(float f) noexcept;
float bf16ToF32(uint16_t b) noexcept;
uint16_t f32ToBf16(float f) noexcept;

Safetensors_Write_Entry makeEntryFromF32(
    std::string name,
    std::vector<size_t> shape,
    const std::vector<float> &values,
    Safetensors_Dtype target_dtype = Safetensors_Dtype::F32);

Safetensors_Write_Entry makeEntryFromTensor(
    std::string name,
    const Tensor &tensor,
    Safetensors_Dtype target_dtype = Safetensors_Dtype::F32);

void writeSafetensorsFile(
    const std::filesystem::path &path,
    const std::vector<Safetensors_Write_Entry> &entries,
    const std::unordered_map<std::string, std::string> &metadata = {});

Safetensors_Parsed_File parseSafetensorsHeader(const std::filesystem::path &path);
std::vector<uint8_t> readSafetensorsRawBytes(
    const std::filesystem::path &path,
    const Safetensors_Parsed_File &parsed,
    const std::string &name);
std::vector<float> readSafetensorsAsF32(
    const std::filesystem::path &path,
    const Safetensors_Parsed_File &parsed,
    const std::string &name);

void saveStateDictSafetensors(
    const std::filesystem::path &path,
    const std::unordered_map<std::string, const Tensor *> &state_dict,
    Safetensors_Dtype target_dtype = Safetensors_Dtype::F32,
    const std::unordered_map<std::string, std::string> &metadata = {});

size_t loadStateDictSafetensors(
    const std::filesystem::path &path,
    const std::unordered_map<std::string, Tensor *> &state_dict,
    bool strict = true);

}
