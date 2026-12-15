#include "helper/safetensors_codec.h"

#include <algorithm>
#include <cstring>
#include <format>
#include <fstream>
#include <stdexcept>
#include <unordered_set>

#include "engine/execution_engine.h"
#include "helper/json.hpp"
#include "math/tensor.h"

namespace safetensors_codec
{

const char *dtypeToString(Safetensors_Dtype dtype) noexcept
{
    switch (dtype)
    {
    case Safetensors_Dtype::F32: return "F32";
    case Safetensors_Dtype::F16: return "F16";
    case Safetensors_Dtype::BF16: return "BF16";
    case Safetensors_Dtype::I8: return "I8";
    case Safetensors_Dtype::U8: return "U8";
    case Safetensors_Dtype::I16: return "I16";
    case Safetensors_Dtype::I32: return "I32";
    case Safetensors_Dtype::I64: return "I64";
    case Safetensors_Dtype::F64: return "F64";
    default: return "UNKNOWN";
    }
}

Safetensors_Dtype stringToDtype(const std::string &s) noexcept
{
    if (s == "F32") return Safetensors_Dtype::F32;
    if (s == "F16") return Safetensors_Dtype::F16;
    if (s == "BF16") return Safetensors_Dtype::BF16;
    if (s == "I8") return Safetensors_Dtype::I8;
    if (s == "U8") return Safetensors_Dtype::U8;
    if (s == "I16") return Safetensors_Dtype::I16;
    if (s == "I32") return Safetensors_Dtype::I32;
    if (s == "I64") return Safetensors_Dtype::I64;
    if (s == "F64") return Safetensors_Dtype::F64;
    return Safetensors_Dtype::UNKNOWN;
}

size_t dtypeByteSize(Safetensors_Dtype dtype) noexcept
{
    switch (dtype)
    {
    case Safetensors_Dtype::I8:
    case Safetensors_Dtype::U8:
        return 1;
    case Safetensors_Dtype::F16:
    case Safetensors_Dtype::BF16:
    case Safetensors_Dtype::I16:
        return 2;
    case Safetensors_Dtype::F32:
    case Safetensors_Dtype::I32:
        return 4;
    case Safetensors_Dtype::I64:
    case Safetensors_Dtype::F64:
        return 8;
    default:
        return 0;
    }
}

float f16ToF32(uint16_t h) noexcept
{
    const uint32_t sign = (static_cast<uint32_t>(h & 0x8000u)) << 16;
    const uint32_t exp = (h >> 10) & 0x1Fu;
    const uint32_t mant = h & 0x03FFu;
    uint32_t bits = 0;
    if (exp == 0)
    {
        if (mant == 0)
        {
            bits = sign;
        }
        else
        {
            uint32_t m = mant;
            uint32_t e = 127 - 15 + 1;
            while ((m & 0x0400u) == 0)
            {
                m <<= 1;
                --e;
            }
            m &= 0x03FFu;
            bits = sign | (e << 23) | (m << 13);
        }
    }
    else if (exp == 0x1Fu)
    {
        bits = sign | 0x7F800000u | (mant << 13);
    }
    else
    {
        bits = sign | ((exp + 127 - 15) << 23) | (mant << 13);
    }
    float out = 0.0f;
    std::memcpy(&out, &bits, sizeof(out));
    return out;
}

uint16_t f32ToF16(float f) noexcept
{
    uint32_t bits = 0;
    std::memcpy(&bits, &f, sizeof(bits));
    const uint32_t sign = (bits >> 16) & 0x8000u;
    const uint32_t abs_bits = bits & 0x7FFFFFFFu;
    if (abs_bits > 0x7F800000u)
    {
        return static_cast<uint16_t>(sign | 0x7E00u);
    }
    if (abs_bits >= 0x47800000u)
    {
        return static_cast<uint16_t>(sign | 0x7C00u);
    }
    if (abs_bits < 0x38800000u)
    {
        if (abs_bits < 0x33000000u)
        {
            return static_cast<uint16_t>(sign);
        }
        const uint32_t shift = 113u - (abs_bits >> 23);
        const uint32_t mant = (abs_bits & 0x007FFFFFu) | 0x00800000u;
        const uint32_t rounded = (mant + (1u << (shift + 12u))) >> (shift + 13u);
        return static_cast<uint16_t>(sign | rounded);
    }
    const uint32_t exp = ((abs_bits >> 23) - 112u) << 10;
    const uint32_t mant = (abs_bits & 0x007FFFFFu) + 0x00001000u;
    return static_cast<uint16_t>(sign | (exp + (mant >> 13)));
}

float bf16ToF32(uint16_t b) noexcept
{
    const uint32_t bits = static_cast<uint32_t>(b) << 16;
    float out = 0.0f;
    std::memcpy(&out, &bits, sizeof(out));
    return out;
}

uint16_t f32ToBf16(float f) noexcept
{
    uint32_t bits = 0;
    std::memcpy(&bits, &f, sizeof(bits));
    if ((bits & 0x7FFFFFFFu) > 0x7F800000u)
    {
        return static_cast<uint16_t>((bits >> 16) | 0x0040u);
    }
    const uint32_t round_bias = 0x7FFFu + ((bits >> 16) & 1u);
    return static_cast<uint16_t>((bits + round_bias) >> 16);
}

static size_t computeShapeElementCount(const std::vector<size_t> &shape) noexcept
{
    size_t n = 1;
    for (size_t d : shape)
    {
        n *= d;
    }
    return n;
}

Safetensors_Write_Entry makeEntryFromF32(
    std::string name,
    std::vector<size_t> shape,
    const std::vector<float> &values,
    Safetensors_Dtype target_dtype)
{
    const size_t expected = computeShapeElementCount(shape);
    if (values.size() != expected)
    {
        throw std::invalid_argument(std::format(
            "safetensors_codec::makeEntryFromF32: '{}' value count ({}) does not match shape elements ({})",
            name, values.size(), expected));
    }
    Safetensors_Write_Entry entry;
    entry.name = std::move(name);
    entry.dtype = target_dtype;
    entry.shape = std::move(shape);

    if (target_dtype == Safetensors_Dtype::F32)
    {
        entry.raw_bytes.resize(values.size() * sizeof(float));
        if (!values.empty())
        {
            std::memcpy(entry.raw_bytes.data(), values.data(), entry.raw_bytes.size());
        }
    }
    else if (target_dtype == Safetensors_Dtype::F16)
    {
        entry.raw_bytes.resize(values.size() * sizeof(uint16_t));
        uint16_t *dst = reinterpret_cast<uint16_t *>(entry.raw_bytes.data());
        for (size_t i = 0; i < values.size(); ++i)
        {
            dst[i] = f32ToF16(values[i]);
        }
    }
    else if (target_dtype == Safetensors_Dtype::BF16)
    {
        entry.raw_bytes.resize(values.size() * sizeof(uint16_t));
        uint16_t *dst = reinterpret_cast<uint16_t *>(entry.raw_bytes.data());
        for (size_t i = 0; i < values.size(); ++i)
        {
            dst[i] = f32ToBf16(values[i]);
        }
    }
    else
    {
        throw std::invalid_argument("safetensors_codec::makeEntryFromF32: unsupported target dtype");
    }
    return entry;
}

Safetensors_Write_Entry makeEntryFromTensor(
    std::string name,
    const Tensor &tensor,
    Safetensors_Dtype target_dtype)
{
    const auto dims = tensor.getShape().getDimensions();
    return makeEntryFromF32(std::move(name), std::vector<size_t>(dims.begin(), dims.end()), tensor.getData(), target_dtype);
}

void writeSafetensorsFile(
    const std::filesystem::path &path,
    const std::vector<Safetensors_Write_Entry> &entries,
    const std::unordered_map<std::string, std::string> &metadata)
{
    std::vector<const Safetensors_Write_Entry *> sorted;
    sorted.reserve(entries.size());
    std::unordered_set<std::string> seen_names;
    for (const auto &e : entries)
    {
        if (e.name.empty() || e.name == "__metadata__")
        {
            throw std::invalid_argument("safetensors_codec::writeSafetensorsFile: invalid tensor name");
        }
        if (!seen_names.insert(e.name).second)
        {
            throw std::invalid_argument("safetensors_codec::writeSafetensorsFile: duplicate tensor name '" + e.name + "'");
        }
        const size_t elem_bytes = dtypeByteSize(e.dtype);
        if (elem_bytes == 0)
        {
            throw std::invalid_argument("safetensors_codec::writeSafetensorsFile: unknown dtype for '" + e.name + "'");
        }
        const size_t expected_bytes = computeShapeElementCount(e.shape) * elem_bytes;
        if (e.raw_bytes.size() != expected_bytes)
        {
            throw std::invalid_argument(std::format(
                "safetensors_codec::writeSafetensorsFile: '{}' raw_bytes ({}) != expected ({})",
                e.name, e.raw_bytes.size(), expected_bytes));
        }
        sorted.push_back(&e);
    }
    std::sort(sorted.begin(), sorted.end(), [](const auto *a, const auto *b) {
        return a->name < b->name;
    });

    nlohmann::json header = nlohmann::json::object();
    if (!metadata.empty())
    {
        nlohmann::json meta_obj = nlohmann::json::object();
        for (const auto &[k, v] : metadata)
        {
            meta_obj[k] = v;
        }
        header["__metadata__"] = std::move(meta_obj);
    }

    uint64_t offset = 0;
    for (const auto *e : sorted)
    {
        const uint64_t next_offset = offset + static_cast<uint64_t>(e->raw_bytes.size());
        nlohmann::json entry_json = nlohmann::json::object();
        entry_json["dtype"] = dtypeToString(e->dtype);
        entry_json["shape"] = e->shape;
        entry_json["data_offsets"] = {offset, next_offset};
        header[e->name] = std::move(entry_json);
        offset = next_offset;
    }

    std::string header_str = header.dump();
    while ((header_str.size() % 8u) != 0u)
    {
        header_str.push_back(' ');
    }

    std::error_code ec;
    if (!path.parent_path().empty())
    {
        std::filesystem::create_directories(path.parent_path(), ec);
    }
    std::ofstream out(path, std::ios::binary | std::ios::trunc);
    if (!out.is_open())
    {
        throw std::runtime_error("safetensors_codec::writeSafetensorsFile: failed to open '" + path.string() + "'");
    }

    const uint64_t header_len = static_cast<uint64_t>(header_str.size());
    out.write(reinterpret_cast<const char *>(&header_len), sizeof(header_len));
    if (!header_str.empty())
    {
        out.write(header_str.data(), static_cast<std::streamsize>(header_str.size()));
    }
    for (const auto *e : sorted)
    {
        if (!e->raw_bytes.empty())
        {
            out.write(reinterpret_cast<const char *>(e->raw_bytes.data()), static_cast<std::streamsize>(e->raw_bytes.size()));
        }
    }
    out.flush();
    if (!out.good())
    {
        throw std::runtime_error("safetensors_codec::writeSafetensorsFile: stream error writing '" + path.string() + "'");
    }
}

Safetensors_Parsed_File parseSafetensorsHeader(const std::filesystem::path &path)
{
    std::ifstream in(path, std::ios::binary);
    if (!in.is_open())
    {
        throw std::runtime_error("Safetensors: failed to open '" + path.string() + "'");
    }
    uint64_t header_len = 0;
    if (!in.read(reinterpret_cast<char *>(&header_len), sizeof(header_len)))
    {
        throw std::runtime_error("Safetensors: failed reading header length in '" + path.string() + "'");
    }
    if (header_len == 0 || header_len > (256ULL * 1024ULL * 1024ULL))
    {
        throw std::runtime_error("Safetensors: invalid header length in '" + path.string() + "'");
    }
    std::string header_str(static_cast<size_t>(header_len), '\0');
    if (!in.read(header_str.data(), static_cast<std::streamsize>(header_len)))
    {
        throw std::runtime_error("Safetensors: truncated JSON header in '" + path.string() + "'");
    }

    Safetensors_Parsed_File parsed;
    parsed.data_base_offset = 8ULL + header_len;
    nlohmann::json header = nlohmann::json::parse(header_str);
    for (auto it = header.begin(); it != header.end(); ++it)
    {
        if (it.key() == "__metadata__")
        {
            if (it.value().is_object())
            {
                for (auto mit = it.value().begin(); mit != it.value().end(); ++mit)
                {
                    if (mit.value().is_string())
                    {
                        parsed.metadata[mit.key()] = mit.value().get<std::string>();
                    }
                }
            }
            continue;
        }
        const auto &obj = it.value();
        if (!obj.is_object() || !obj.contains("dtype") || !obj.contains("shape") || !obj.contains("data_offsets"))
        {
            continue;
        }
        Safetensors_Read_Entry e;
        e.name = it.key();
        e.dtype = stringToDtype(obj["dtype"].get<std::string>());
        for (const auto &d : obj["shape"])
        {
            e.shape.push_back(d.get<size_t>());
        }
        e.data_begin = obj["data_offsets"].at(0).get<uint64_t>();
        e.data_end = obj["data_offsets"].at(1).get<uint64_t>();
        if (e.data_end < e.data_begin)
        {
            throw std::runtime_error("Safetensors: invalid offsets for '" + it.key() + "'");
        }
        e.byte_size = static_cast<size_t>(e.data_end - e.data_begin);
        parsed.ordered_names.push_back(e.name);
        parsed.entries.insert_or_assign(e.name, std::move(e));
    }
    return parsed;
}

std::vector<uint8_t> readSafetensorsRawBytes(
    const std::filesystem::path &path,
    const Safetensors_Parsed_File &parsed,
    const std::string &name)
{
    auto it = parsed.entries.find(name);
    if (it == parsed.entries.end())
    {
        throw std::runtime_error("Safetensors: missing tensor '" + name + "'");
    }
    const auto &e = it->second;
    std::ifstream in(path, std::ios::binary);
    if (!in.is_open())
    {
        throw std::runtime_error("Safetensors: cannot reopen '" + path.string() + "'");
    }
    in.seekg(static_cast<std::streamoff>(parsed.data_base_offset + e.data_begin), std::ios::beg);
    std::vector<uint8_t> raw(e.byte_size);
    if (!raw.empty() && !in.read(reinterpret_cast<char *>(raw.data()), static_cast<std::streamsize>(raw.size())))
    {
        throw std::runtime_error("Safetensors: read error for '" + name + "'");
    }
    return raw;
}

std::vector<float> readSafetensorsAsF32(
    const std::filesystem::path &path,
    const Safetensors_Parsed_File &parsed,
    const std::string &name)
{
    auto it = parsed.entries.find(name);
    if (it == parsed.entries.end())
    {
        throw std::runtime_error("Safetensors: missing tensor '" + name + "'");
    }
    const auto &e = it->second;
    const size_t total = computeShapeElementCount(e.shape);
    const size_t elem_bytes = dtypeByteSize(e.dtype);
    if (elem_bytes == 0 || static_cast<uint64_t>(total) * elem_bytes != e.byte_size)
    {
        throw std::runtime_error("Safetensors: byte size or dtype mismatch for '" + name + "'");
    }
    const std::vector<uint8_t> raw = readSafetensorsRawBytes(path, parsed, name);
    std::vector<float> out(total, 0.0f);
    if (e.dtype == Safetensors_Dtype::F32)
    {
        if (!raw.empty())
        {
            std::memcpy(out.data(), raw.data(), total * sizeof(float));
        }
        return out;
    }
    if (e.dtype == Safetensors_Dtype::F16)
    {
        const uint16_t *src = reinterpret_cast<const uint16_t *>(raw.data());
        for (size_t i = 0; i < total; ++i)
        {
            out[i] = f16ToF32(src[i]);
        }
        return out;
    }
    if (e.dtype == Safetensors_Dtype::BF16)
    {
        const uint16_t *src = reinterpret_cast<const uint16_t *>(raw.data());
        for (size_t i = 0; i < total; ++i)
        {
            out[i] = bf16ToF32(src[i]);
        }
        return out;
    }
    throw std::runtime_error("Safetensors: unsupported float conversion dtype for '" + name + "'");
}

void saveStateDictSafetensors(
    const std::filesystem::path &path,
    const std::unordered_map<std::string, const Tensor *> &state_dict,
    Safetensors_Dtype target_dtype,
    const std::unordered_map<std::string, std::string> &metadata)
{
    bool need_gpu_idle = false;
    for (const auto &[name, t_ptr] : state_dict)
    {
        (void)name;
        if (t_ptr && !t_ptr->isEmpty() && t_ptr->getExecutionTarget() == Execution_Target::VULKAN_GPU)
        {
            need_gpu_idle = true;
            break;
        }
    }
    if (need_gpu_idle)
    {
        auto &engine = Execution_Engine::getInstance();
        if (!engine.getCurrentGraph().getNodes().empty())
        {
            engine.executeGraph();
        }
        engine.waitIdle();
    }

    std::vector<Safetensors_Write_Entry> entries;
    entries.reserve(state_dict.size());
    for (const auto &[name, t_ptr] : state_dict)
    {
        if (!t_ptr || t_ptr->isEmpty())
        {
            continue;
        }
        entries.push_back(makeEntryFromTensor(name, *t_ptr, target_dtype));
    }
    writeSafetensorsFile(path, entries, metadata);
}

size_t loadStateDictSafetensors(
    const std::filesystem::path &path,
    const std::unordered_map<std::string, Tensor *> &state_dict,
    bool strict)
{
    const Safetensors_Parsed_File parsed = parseSafetensorsHeader(path);
    size_t loaded_count = 0;
    bool touched_gpu = false;

    for (const auto &[name, t_ptr] : state_dict)
    {
        if (!t_ptr || t_ptr->isEmpty())
        {
            continue;
        }
        auto it = parsed.entries.find(name);
        if (it == parsed.entries.end())
        {
            if (strict)
            {
                throw std::runtime_error("Safetensors: missing state_dict tensor '" + name + "'");
            }
            continue;
        }
        const size_t file_elems = computeShapeElementCount(it->second.shape);
        if (file_elems != t_ptr->getTotalElements())
        {
            throw std::runtime_error(std::format(
                "Safetensors: tensor '{}' element count mismatch (file={}, target={})",
                name, file_elems, t_ptr->getTotalElements()));
        }
        t_ptr->uploadData(readSafetensorsAsF32(path, parsed, name));
        if (t_ptr->getExecutionTarget() == Execution_Target::VULKAN_GPU)
        {
            touched_gpu = true;
        }
        ++loaded_count;
    }

    if (strict)
    {
        for (const std::string &file_key : parsed.ordered_names)
        {
            auto it = state_dict.find(file_key);
            if (it == state_dict.end() || !it->second || it->second->isEmpty())
            {
                throw std::runtime_error("Safetensors: unexpected tensor '" + file_key + "' in strict mode");
            }
        }
    }

    if (touched_gpu)
    {
        Execution_Engine::getInstance().getContext().executePendingTransfers();
    }
    return loaded_count;
}

}
