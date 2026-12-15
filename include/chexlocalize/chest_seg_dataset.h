#pragma once

#include <cstdint>
#include <cstddef>
#include <string>
#include <vector>
#include <fstream>
#include <stdexcept>
#include <format>
#include <random>
#include <cmath>
#include <algorithm>
#include <limits>
#include <mutex>
#include <string_view>

#include "math/tensor.h"
#include "math/shape.h"

namespace chexlocalize {

#pragma pack(push, 1)
struct LungSegHeader {
    char magic[4];
    uint32_t total_samples;
    uint32_t image_height;
    uint32_t image_width;
    uint32_t channels;
    uint32_t record_size;
    char reserved[40];
};
#pragma pack(pop)

struct LungSegBatch {
    Tensor images;
    Tensor masks;
};

struct LungSegBatchDS {
    Tensor images;
    Tensor masks;
    Tensor masks_80;
    Tensor masks_40;
};

struct LungSegAugConfig {
    bool enable_hflip = true;
    float hflip_prob = 0.5f;

    bool enable_affine = true;
    float affine_prob = 0.6f;
    float max_rotation_deg = 10.0f;
    float max_scale_pct = 0.10f;
    float max_translate_pct = 0.05f;

    bool enable_intensity = true;
    float intensity_prob = 0.6f;
    float brightness_range = 0.15f;
    float contrast_range = 0.20f;
    float gamma_range = 0.20f;

    bool enable_lordotic = true;
    float lordotic_prob = 0.5f;
    float max_lordotic_squeeze = 0.22f;
    float max_shear_deg = 5.0f;

    bool enable_apical_occlusion = true;
    float apical_prob = 0.5f;
    float apical_max_intensity = 0.35f;

    bool enable_synthetic_wires = true;
    float wire_prob = 0.5f;
    uint32_t max_wires = 3;
};

class Chest_Seg_Dataset {
private:
    std::string binary_path;
    LungSegHeader header{};
    mutable std::ifstream file_stream;
    mutable std::mutex io_mutex;
    bool is_loaded = false;

    float norm_mean = 0.485f;
    float norm_std = 0.229f;

    void closeUnlocked() noexcept
    {
        if (file_stream.is_open())
        {
            file_stream.close();
        }
        file_stream.clear();
        is_loaded = false;
        binary_path.clear();
        header = LungSegHeader{};
    }

public:
    Chest_Seg_Dataset() = default;
    explicit Chest_Seg_Dataset(const std::string& _path, float _mean = 0.485f, float _std = 0.229f)
        : norm_mean(_mean), norm_std(_std)
    {
        if (!std::isfinite(_mean) || !std::isfinite(_std) || _std <= 0.0f)
        {
            throw std::invalid_argument("Chest_Seg_Dataset: Normalization parameters must be finite and std > 0");
        }
        open(_path);
    }

    ~Chest_Seg_Dataset()
    {
        close();
    }

    Chest_Seg_Dataset(const Chest_Seg_Dataset&) = delete;
    Chest_Seg_Dataset& operator=(const Chest_Seg_Dataset&) = delete;

    Chest_Seg_Dataset(Chest_Seg_Dataset&& other) noexcept
    {
        std::lock_guard<std::mutex> lock(other.io_mutex);
        binary_path = std::move(other.binary_path);
        header = other.header;
        file_stream = std::move(other.file_stream);
        is_loaded = other.is_loaded;
        norm_mean = other.norm_mean;
        norm_std = other.norm_std;
        other.is_loaded = false;
        other.header = LungSegHeader{};
        other.binary_path.clear();
    }

    Chest_Seg_Dataset& operator=(Chest_Seg_Dataset&& other) noexcept
    {
        if (this != &other)
        {
            std::scoped_lock lock(io_mutex, other.io_mutex);
            closeUnlocked();
            binary_path = std::move(other.binary_path);
            header = other.header;
            file_stream = std::move(other.file_stream);
            is_loaded = other.is_loaded;
            norm_mean = other.norm_mean;
            norm_std = other.norm_std;
            other.is_loaded = false;
            other.header = LungSegHeader{};
            other.binary_path.clear();
        }
        return *this;
    }

    void setNormalization(float _mean, float _std)
    {
        if (!std::isfinite(_mean) || !std::isfinite(_std) || _std <= 0.0f)
        {
            throw std::invalid_argument("Chest_Seg_Dataset::setNormalization: Parameters must be finite and std > 0");
        }
        std::lock_guard<std::mutex> lock(io_mutex);
        norm_mean = _mean;
        norm_std = _std;
    }

    void open(const std::string& _path)
    {
        std::lock_guard<std::mutex> lock(io_mutex);
        closeUnlocked();
        file_stream.open(_path, std::ios::binary);
        if (!file_stream.is_open())
        {
            throw std::runtime_error(std::format("Chest_Seg_Dataset: Cannot open file: {}", _path));
        }

        file_stream.read(reinterpret_cast<char*>(&header), sizeof(LungSegHeader));
        if (!file_stream || std::string_view(header.magic, 4) != "LUNG")
        {
            closeUnlocked();
            throw std::runtime_error(std::format("Chest_Seg_Dataset: Invalid header magic in {}", _path));
        }

        if (header.image_height == 0 || header.image_width == 0 || header.channels != 1)
        {
            uint32_t h = header.image_height;
            uint32_t w = header.image_width;
            uint32_t c = header.channels;
            closeUnlocked();
            throw std::runtime_error(std::format(
                "Chest_Seg_Dataset: Invalid dimensions in {} (H={}, W={}, C={})", _path, h, w, c));
        }

        const uint64_t orig_pixels = static_cast<uint64_t>(header.image_height) * header.image_width;
        if (orig_pixels > (std::numeric_limits<uint64_t>::max() - 8ULL) / 2ULL)
        {
            closeUnlocked();
            throw std::runtime_error(std::format("Chest_Seg_Dataset: Record size overflow in {}", _path));
        }
        const uint64_t expected_record_size = 8ULL + 2ULL * orig_pixels;
        if (static_cast<uint64_t>(header.record_size) != expected_record_size)
        {
            uint32_t rec = header.record_size;
            closeUnlocked();
            throw std::runtime_error(std::format(
                "Chest_Seg_Dataset: Record size mismatch in {} (header={}, expected={})",
                _path, rec, expected_record_size));
        }

        file_stream.seekg(0, std::ios::end);
        const std::streamoff end_pos = file_stream.tellg();
        if (end_pos < static_cast<std::streamoff>(sizeof(LungSegHeader)))
        {
            closeUnlocked();
            throw std::runtime_error(std::format("Chest_Seg_Dataset: Truncated file: {}", _path));
        }
        const uint64_t payload_bytes = static_cast<uint64_t>(end_pos) - sizeof(LungSegHeader);
        if (header.record_size > 0 && static_cast<uint64_t>(header.total_samples) > payload_bytes / header.record_size)
        {
            closeUnlocked();
            throw std::runtime_error(std::format(
                "Chest_Seg_Dataset: Truncated payload in {} (declared samples={} exceed file size)",
                _path, header.total_samples));
        }
        file_stream.clear();

        binary_path = _path;
        is_loaded = true;
    }

    void close() noexcept
    {
        std::lock_guard<std::mutex> lock(io_mutex);
        closeUnlocked();
    }

    [[nodiscard]] bool isOpen() const noexcept { return is_loaded; }
    [[nodiscard]] size_t size() const noexcept { return header.total_samples; }
    [[nodiscard]] uint32_t getHeight() const noexcept { return header.image_height; }
    [[nodiscard]] uint32_t getWidth() const noexcept { return header.image_width; }

    std::vector<uint8_t> getRawImage(size_t idx) const
    {
        std::lock_guard<std::mutex> lock(io_mutex);
        if (!is_loaded)
        {
            throw std::runtime_error("Chest_Seg_Dataset: Dataset is not open");
        }
        if (idx >= header.total_samples)
        {
            throw std::out_of_range("Chest_Seg_Dataset: Sample index out of range");
        }
        size_t pixels_per_img = static_cast<size_t>(header.image_height) * header.image_width;
        std::vector<uint8_t> raw_img(pixels_per_img);
        size_t offset = sizeof(LungSegHeader) + idx * static_cast<size_t>(header.record_size) + 8;
        file_stream.seekg(static_cast<std::streamoff>(offset), std::ios::beg);
        file_stream.read(reinterpret_cast<char*>(raw_img.data()), static_cast<std::streamsize>(pixels_per_img));
        if (!file_stream)
        {
            file_stream.clear();
            throw std::runtime_error(std::format(
                "Chest_Seg_Dataset::getRawImage: Failed reading {} bytes at sample {}", pixels_per_img, idx));
        }
        return raw_img;
    }

    LungSegBatch getBatch(
        const std::vector<size_t>& indices,
        Execution_Target target = Tensor::getDefaultExecutionTarget(),
        bool apply_augmentation = false,
        std::mt19937* rng = nullptr,
        const LungSegAugConfig& aug_cfg = LungSegAugConfig{},
        uint32_t target_height = 160,
        uint32_t target_width = 160) const
    {
        auto ds = loadBatchInternal(indices, target, apply_augmentation, rng, aug_cfg, target_height, target_width, false);
        return LungSegBatch{ std::move(ds.images), std::move(ds.masks) };
    }

    LungSegBatchDS getBatchDS(
        const std::vector<size_t>& indices,
        Execution_Target target = Tensor::getDefaultExecutionTarget(),
        bool apply_augmentation = false,
        std::mt19937* rng = nullptr,
        const LungSegAugConfig& aug_cfg = LungSegAugConfig{},
        uint32_t target_height = 160,
        uint32_t target_width = 160) const
    {
        return loadBatchInternal(indices, target, apply_augmentation, rng, aug_cfg, target_height, target_width, true);
    }

private:
    static LungSegAugConfig sanitizeAugConfig(const LungSegAugConfig& raw) noexcept
    {
        auto clean_prob = [](float v, float fallback) noexcept -> float {
            return std::isfinite(v) ? std::clamp(v, 0.0f, 1.0f) : fallback;
        };
        auto clean_range = [](float v, float max_v, float fallback) noexcept -> float {
            return std::isfinite(v) ? std::clamp(v, 0.0f, max_v) : fallback;
        };

        LungSegAugConfig cfg = raw;
        cfg.hflip_prob = clean_prob(cfg.hflip_prob, 0.5f);
        cfg.affine_prob = clean_prob(cfg.affine_prob, 0.6f);
        cfg.max_rotation_deg = clean_range(cfg.max_rotation_deg, 180.0f, 10.0f);
        cfg.max_scale_pct = clean_range(cfg.max_scale_pct, 0.95f, 0.10f);
        cfg.max_translate_pct = clean_range(cfg.max_translate_pct, 1.0f, 0.05f);

        cfg.intensity_prob = clean_prob(cfg.intensity_prob, 0.6f);
        cfg.brightness_range = clean_range(cfg.brightness_range, 1.0f, 0.15f);
        cfg.contrast_range = clean_range(cfg.contrast_range, 0.95f, 0.20f);
        cfg.gamma_range = clean_range(cfg.gamma_range, 0.95f, 0.20f);

        cfg.lordotic_prob = clean_prob(cfg.lordotic_prob, 0.5f);
        cfg.max_lordotic_squeeze = clean_range(cfg.max_lordotic_squeeze, 0.95f, 0.22f);
        cfg.max_shear_deg = clean_range(cfg.max_shear_deg, 45.0f, 5.0f);

        cfg.apical_prob = clean_prob(cfg.apical_prob, 0.5f);
        cfg.apical_max_intensity = clean_range(cfg.apical_max_intensity, 1.0f, 0.35f);

        cfg.wire_prob = clean_prob(cfg.wire_prob, 0.5f);
        return cfg;
    }

    LungSegBatchDS loadBatchInternal(
        const std::vector<size_t>& indices,
        Execution_Target target = Tensor::getDefaultExecutionTarget(),
        bool apply_augmentation = false,
        std::mt19937* rng = nullptr,
        const LungSegAugConfig& raw_aug_cfg = LungSegAugConfig{},
        uint32_t target_height = 160,
        uint32_t target_width = 160,
        bool with_deep_supervision = false) const
    {
        const LungSegAugConfig aug_cfg = sanitizeAugConfig(raw_aug_cfg);
        LungSegHeader local_header{};
        float local_mean = 0.485f;
        float local_std = 0.229f;
        {
            std::lock_guard<std::mutex> lock(io_mutex);
            if (!is_loaded)
            {
                throw std::runtime_error("Chest_Seg_Dataset: Dataset is not open");
            }
            local_header = header;
            local_mean = norm_mean;
            local_std = norm_std;
        }

        if (!std::isfinite(local_mean) || !std::isfinite(local_std) || local_std <= 0.0f)
        {
            throw std::invalid_argument("Chest_Seg_Dataset: Normalization parameters must be finite and std > 0");
        }
        if (local_header.image_height == 0 || local_header.image_width == 0)
        {
            throw std::runtime_error("Chest_Seg_Dataset: Invalid header dimensions (height or width is 0)");
        }

        if (target_height == 0 || target_width == 0)
        {
            target_height = local_header.image_height;
            target_width = local_header.image_width;
        }

        size_t b_size = indices.size();
        size_t orig_pixels = static_cast<size_t>(local_header.image_height) * local_header.image_width;
        size_t dst_pixels = static_cast<size_t>(target_height) * target_width;
        size_t payload_bytes = orig_pixels * 2;

        std::vector<float> batch_img_data(b_size * dst_pixels);
        std::vector<float> batch_mask_data(b_size * dst_pixels);

        std::vector<uint8_t> raw_buf(payload_bytes);

        std::bernoulli_distribution hflip_dist(aug_cfg.hflip_prob);
        std::bernoulli_distribution affine_dist(aug_cfg.affine_prob);
        std::bernoulli_distribution intensity_dist(aug_cfg.intensity_prob);
        std::bernoulli_distribution lordotic_dist(aug_cfg.lordotic_prob);
        std::bernoulli_distribution apical_dist(aug_cfg.apical_prob);
        std::bernoulli_distribution wire_dist(aug_cfg.wire_prob);

        std::uniform_real_distribution<float> rot_dist(-aug_cfg.max_rotation_deg, aug_cfg.max_rotation_deg);
        std::uniform_real_distribution<float> scale_dist(1.0f - aug_cfg.max_scale_pct, 1.0f + aug_cfg.max_scale_pct);
        std::uniform_real_distribution<float> trans_x_dist(-aug_cfg.max_translate_pct * local_header.image_width, aug_cfg.max_translate_pct * local_header.image_width);
        std::uniform_real_distribution<float> trans_y_dist(-aug_cfg.max_translate_pct * local_header.image_height, aug_cfg.max_translate_pct * local_header.image_height);

        std::uniform_real_distribution<float> squeeze_dist(-aug_cfg.max_lordotic_squeeze, aug_cfg.max_lordotic_squeeze);
        std::uniform_real_distribution<float> shear_dist(-aug_cfg.max_shear_deg, aug_cfg.max_shear_deg);
        const float apical_lo = std::min(0.15f, aug_cfg.apical_max_intensity);
        const float apical_hi = std::max(0.15f, aug_cfg.apical_max_intensity);
        std::uniform_real_distribution<float> apical_intensity_dist(apical_lo, apical_hi);
        std::uniform_int_distribution<uint32_t> num_wires_dist(1, std::max<uint32_t>(1, aug_cfg.max_wires));
        std::uniform_real_distribution<float> wire_alpha_dist(0.70f, 0.95f);
        std::uniform_real_distribution<float> wire_val_dist(0.85f, 1.0f);

        std::uniform_real_distribution<float> bright_dist(-aug_cfg.brightness_range, aug_cfg.brightness_range);
        std::uniform_real_distribution<float> contrast_dist(1.0f - aug_cfg.contrast_range, 1.0f + aug_cfg.contrast_range);
        std::uniform_real_distribution<float> gamma_dist(1.0f - aug_cfg.gamma_range, 1.0f + aug_cfg.gamma_range);

        const float inv_255 = 1.0f / 255.0f;
        const float inv_norm_std = 1.0f / local_std;

        const float scale_y = static_cast<float>(local_header.image_height) / static_cast<float>(target_height);
        const float scale_x = static_cast<float>(local_header.image_width) / static_cast<float>(target_width);
        const bool is_same_res = (target_height == local_header.image_height && target_width == local_header.image_width);

        for (size_t b = 0; b < b_size; ++b)
        {
            size_t idx = indices[b];
            if (idx >= local_header.total_samples)
            {
                throw std::out_of_range("Chest_Seg_Dataset: Sample index out of range");
            }

            {
                std::lock_guard<std::mutex> lock(io_mutex);
                if (!is_loaded || idx >= header.total_samples || header.record_size != local_header.record_size)
                {
                    throw std::runtime_error("Chest_Seg_Dataset: Dataset closed or modified during batch read");
                }
                size_t offset = sizeof(LungSegHeader) + idx * static_cast<size_t>(local_header.record_size) + 8;
                file_stream.seekg(static_cast<std::streamoff>(offset), std::ios::beg);
                file_stream.read(reinterpret_cast<char*>(raw_buf.data()), static_cast<std::streamsize>(payload_bytes));
                if (!file_stream)
                {
                    file_stream.clear();
                    throw std::runtime_error(std::format(
                        "Chest_Seg_Dataset: Failed reading {} payload bytes at sample {}", payload_bytes, idx));
                }
            }

            const uint8_t* raw_img = raw_buf.data();
            const uint8_t* raw_mask = raw_buf.data() + orig_pixels;

            float* dst_img_ptr = batch_img_data.data() + b * dst_pixels;
            float* dst_mask_ptr = batch_mask_data.data() + b * dst_pixels;

            bool do_aug = apply_augmentation && (rng != nullptr);
            bool do_hflip = do_aug && aug_cfg.enable_hflip && hflip_dist(*rng);
            bool do_affine = do_aug && aug_cfg.enable_affine && affine_dist(*rng);
            bool do_intensity = do_aug && aug_cfg.enable_intensity && intensity_dist(*rng);
            bool do_lordotic = do_aug && aug_cfg.enable_lordotic && lordotic_dist(*rng);
            bool do_warp = do_affine || do_lordotic;

            float b_val = 0.0f;
            float c_val = 1.0f;
            float gamma_val = 1.0f;
            if (do_intensity)
            {
                b_val = bright_dist(*rng);
                c_val = contrast_dist(*rng);
                gamma_val = gamma_dist(*rng);
            }

            if (!do_hflip && !do_warp && is_same_res)
            {
                for (size_t i = 0; i < dst_pixels; ++i)
                {
                    float p = static_cast<float>(raw_img[i]) * inv_255;
                    if (do_intensity)
                    {
                        p += b_val;
                        p = 0.5f + c_val * (p - 0.5f);
                        if (p > 0.0f)
                        {
                            p = std::pow(std::min(p, 1.0f), gamma_val);
                        }
                        p = std::clamp(p, 0.0f, 1.0f);
                    }
                    dst_img_ptr[i] = (p - local_mean) * inv_norm_std;
                    dst_mask_ptr[i] = static_cast<float>(raw_mask[i]);
                }
            }
            else if (!do_warp)
            {
                for (uint32_t r = 0; r < target_height; ++r)
                {
                    float src_y = std::clamp(
                        (static_cast<float>(r) + 0.5f) * scale_y - 0.5f,
                        0.0f,
                        static_cast<float>(local_header.image_height - 1));
                    int y0 = std::clamp(static_cast<int>(std::floor(src_y)), 0, static_cast<int>(local_header.image_height) - 1);
                    int y1 = std::clamp(y0 + 1, 0, static_cast<int>(local_header.image_height) - 1);
                    float dy = src_y - static_cast<float>(y0);

                    size_t dst_row_offset = r * target_width;

                    for (uint32_t c = 0; c < target_width; ++c)
                    {
                        float src_x = (static_cast<float>(c) + 0.5f) * scale_x - 0.5f;
                        if (do_hflip)
                        {
                            src_x = static_cast<float>(local_header.image_width - 1) - src_x;
                        }
                        src_x = std::clamp(src_x, 0.0f, static_cast<float>(local_header.image_width - 1));

                        int x0 = std::clamp(static_cast<int>(std::floor(src_x)), 0, static_cast<int>(local_header.image_width) - 1);
                        int x1 = std::clamp(x0 + 1, 0, static_cast<int>(local_header.image_width) - 1);
                        float dx = src_x - static_cast<float>(x0);

                        float p00 = static_cast<float>(raw_img[y0 * local_header.image_width + x0]);
                        float p01 = static_cast<float>(raw_img[y0 * local_header.image_width + x1]);
                        float p10 = static_cast<float>(raw_img[y1 * local_header.image_width + x0]);
                        float p11 = static_cast<float>(raw_img[y1 * local_header.image_width + x1]);

                        float val = (1.0f - dx) * (1.0f - dy) * p00 +
                                    dx * (1.0f - dy) * p01 +
                                    (1.0f - dx) * dy * p10 +
                                    dx * dy * p11;

                        float p = val * inv_255;
                        if (do_intensity)
                        {
                            p += b_val;
                            p = 0.5f + c_val * (p - 0.5f);
                            if (p > 0.0f)
                            {
                                p = std::pow(std::min(p, 1.0f), gamma_val);
                            }
                            p = std::clamp(p, 0.0f, 1.0f);
                        }

                        int x_nn = std::clamp(static_cast<int>(std::round(src_x)), 0, static_cast<int>(local_header.image_width) - 1);
                        int y_nn = std::clamp(static_cast<int>(std::round(src_y)), 0, static_cast<int>(local_header.image_height) - 1);
                        float mask_val = static_cast<float>(raw_mask[y_nn * local_header.image_width + x_nn]);

                        size_t dst_idx = dst_row_offset + c;
                        dst_img_ptr[dst_idx] = (p - local_mean) * inv_norm_std;
                        dst_mask_ptr[dst_idx] = mask_val;
                    }
                }
            }
            else
            {
                uint32_t width = local_header.image_width;
                uint32_t height = local_header.image_height;

                float rot_deg = do_affine ? rot_dist(*rng) : 0.0f;
                float scale = do_affine ? scale_dist(*rng) : 1.0f;
                float tx = do_affine ? trans_x_dist(*rng) : 0.0f;
                float ty = do_affine ? trans_y_dist(*rng) : 0.0f;

                float squeeze_k = do_lordotic ? squeeze_dist(*rng) : 0.0f;
                float shear_deg = do_lordotic ? shear_dist(*rng) : 0.0f;

                constexpr float DEG_TO_RAD = 3.14159265358979323846f / 180.0f;
                float rad = rot_deg * DEG_TO_RAD;
                float cos_a = std::cos(rad);
                float sin_a = std::sin(rad);
                float tan_shear = std::tan(shear_deg * DEG_TO_RAD);

                float inv_s = 1.0f / scale;
                float A11 = inv_s * cos_a;
                float A12 = inv_s * sin_a;
                float A21 = -inv_s * sin_a;
                float A22 = inv_s * cos_a;

                float cx = (static_cast<float>(width) - 1.0f) * 0.5f;
                float cy = (static_cast<float>(height) - 1.0f) * 0.5f;

                float tx_prime = -(A11 * tx + A12 * ty);
                float ty_prime = -(A21 * tx + A22 * ty);

                for (uint32_t r = 0; r < target_height; ++r)
                {
                    float yd = (static_cast<float>(r) + 0.5f) * scale_y - 0.5f;
                    if (do_lordotic)
                    {
                        float y_norm = static_cast<float>(r) / static_cast<float>(target_height);
                        yd += squeeze_k * static_cast<float>(height) * y_norm * (1.0f - y_norm);
                    }
                    float dy = yd - cy;

                    float xs_row = A12 * dy + cx + tx_prime - A11 * cx;
                    float ys_row = A22 * dy + cy + ty_prime - A21 * cx;

                    size_t dst_row_offset = r * target_width;

                    for (uint32_t c = 0; c < target_width; ++c)
                    {
                        float xd = (static_cast<float>(c) + 0.5f) * scale_x - 0.5f;
                        if (do_lordotic)
                        {
                            xd += tan_shear * dy;
                        }
                        float xs = xs_row + A11 * xd;
                        float ys = ys_row + A21 * xd;

                        if (do_hflip)
                        {
                            xs = static_cast<float>(width - 1) - xs;
                        }

                        float img_pixel = 0.0f;
                        float mask_pixel = 0.0f;

                        if (xs >= 0.0f && xs <= static_cast<float>(width - 1) &&
                            ys >= 0.0f && ys <= static_cast<float>(height - 1))
                        {
                            int x0 = static_cast<int>(xs);
                            int y0 = static_cast<int>(ys);
                            int x1 = std::min(x0 + 1, static_cast<int>(width - 1));
                            int y1 = std::min(y0 + 1, static_cast<int>(height - 1));

                            float ax = xs - static_cast<float>(x0);
                            float ay = ys - static_cast<float>(y0);

                            float v00 = static_cast<float>(raw_img[y0 * width + x0]);
                            float v10 = static_cast<float>(raw_img[y0 * width + x1]);
                            float v01 = static_cast<float>(raw_img[y1 * width + x0]);
                            float v11 = static_cast<float>(raw_img[y1 * width + x1]);

                            float val = (1.0f - ax) * (1.0f - ay) * v00 +
                                        ax * (1.0f - ay) * v10 +
                                        (1.0f - ax) * ay * v01 +
                                        ax * ay * v11;
                            img_pixel = val * inv_255;

                            if (do_intensity)
                            {
                                img_pixel += b_val;
                                img_pixel = 0.5f + c_val * (img_pixel - 0.5f);
                                if (img_pixel > 0.0f)
                                {
                                    img_pixel = std::pow(std::min(img_pixel, 1.0f), gamma_val);
                                }
                                img_pixel = std::clamp(img_pixel, 0.0f, 1.0f);
                            }

                            int x_nn = static_cast<int>(std::round(xs));
                            int y_nn = static_cast<int>(std::round(ys));
                            x_nn = std::clamp(x_nn, 0, static_cast<int>(width - 1));
                            y_nn = std::clamp(y_nn, 0, static_cast<int>(height - 1));
                            mask_pixel = static_cast<float>(raw_mask[y_nn * width + x_nn]);
                        }

                        size_t dst_idx = dst_row_offset + c;
                        dst_img_ptr[dst_idx] = (img_pixel - local_mean) * inv_norm_std;
                        dst_mask_ptr[dst_idx] = mask_pixel;
                    }
                }

                float warped_lung_area = 0.0f;
                for (size_t px = 0; px < dst_pixels; ++px)
                {
                    warped_lung_area += dst_mask_ptr[px];
                }
                if (warped_lung_area < 0.08f * static_cast<float>(dst_pixels))
                {
                    if (is_same_res)
                    {
                        for (size_t px = 0; px < dst_pixels; ++px)
                        {
                            float p = static_cast<float>(raw_img[px]) * inv_255;
                            if (do_intensity)
                            {
                                p += b_val;
                                p = 0.5f + c_val * (p - 0.5f);
                                if (p > 0.0f)
                                {
                                    p = std::pow(std::min(p, 1.0f), gamma_val);
                                }
                                p = std::clamp(p, 0.0f, 1.0f);
                            }
                            dst_img_ptr[px] = (p - local_mean) * inv_norm_std;
                            dst_mask_ptr[px] = static_cast<float>(raw_mask[px]);
                        }
                    }
                    else
                    {
                        for (uint32_t r = 0; r < target_height; ++r)
                        {
                            float src_y = (static_cast<float>(r) + 0.5f) * scale_y - 0.5f;
                            int y0 = std::clamp(static_cast<int>(std::floor(src_y)), 0, static_cast<int>(local_header.image_height) - 1);
                            int y1 = std::clamp(y0 + 1, 0, static_cast<int>(local_header.image_height) - 1);
                            float dy = std::clamp(src_y - static_cast<float>(y0), 0.0f, 1.0f);
                            size_t dst_row_offset = static_cast<size_t>(r) * target_width;

                            for (uint32_t c = 0; c < target_width; ++c)
                            {
                                float src_x = (static_cast<float>(c) + 0.5f) * scale_x - 0.5f;
                                int x0 = std::clamp(static_cast<int>(std::floor(src_x)), 0, static_cast<int>(local_header.image_width) - 1);
                                int x1 = std::clamp(x0 + 1, 0, static_cast<int>(local_header.image_width) - 1);
                                float dx = std::clamp(src_x - static_cast<float>(x0), 0.0f, 1.0f);

                                float p00 = static_cast<float>(raw_img[static_cast<size_t>(y0) * local_header.image_width + x0]);
                                float p01 = static_cast<float>(raw_img[static_cast<size_t>(y0) * local_header.image_width + x1]);
                                float p10 = static_cast<float>(raw_img[static_cast<size_t>(y1) * local_header.image_width + x0]);
                                float p11 = static_cast<float>(raw_img[static_cast<size_t>(y1) * local_header.image_width + x1]);

                                float val = (1.0f - dx) * (1.0f - dy) * p00 +
                                            dx * (1.0f - dy) * p01 +
                                            (1.0f - dx) * dy * p10 +
                                            dx * dy * p11;

                                float p = val * inv_255;
                                if (do_intensity)
                                {
                                    p += b_val;
                                    p = 0.5f + c_val * (p - 0.5f);
                                    if (p > 0.0f)
                                    {
                                        p = std::pow(std::min(p, 1.0f), gamma_val);
                                    }
                                    p = std::clamp(p, 0.0f, 1.0f);
                                }

                                int x_nn = std::clamp(static_cast<int>(std::round(src_x)), 0, static_cast<int>(local_header.image_width) - 1);
                                int y_nn = std::clamp(static_cast<int>(std::round(src_y)), 0, static_cast<int>(local_header.image_height) - 1);
                                float mask_val = static_cast<float>(raw_mask[static_cast<size_t>(y_nn) * local_header.image_width + x_nn]);

                                size_t dst_idx = dst_row_offset + c;
                                dst_img_ptr[dst_idx] = (p - local_mean) * inv_norm_std;
                                dst_mask_ptr[dst_idx] = mask_val;
                            }
                        }
                    }
                }
            }

            if (do_aug && aug_cfg.enable_apical_occlusion && apical_dist(*rng))
            {
                float apical_strength = apical_intensity_dist(*rng);
                uint32_t apex_h = static_cast<uint32_t>(target_height * 0.35f);
                for (uint32_t r = 0; r < apex_h; ++r)
                {
                    float t = static_cast<float>(r) / static_cast<float>(apex_h);
                    float w = std::sin(t * 3.14159265f) * apical_strength;
                    float add_val = w * inv_norm_std;
                    size_t row_off = r * target_width;
                    for (uint32_t c = 0; c < target_width; ++c)
                    {
                        dst_img_ptr[row_off + c] += add_val;
                    }
                }
            }

            if (do_aug && aug_cfg.enable_synthetic_wires && wire_dist(*rng))
            {
                uint32_t n_wires = num_wires_dist(*rng);
                std::uniform_real_distribution<float> coord_x(0.0f, static_cast<float>(target_width - 1));
                std::uniform_real_distribution<float> coord_y(0.0f, static_cast<float>(target_height - 1));

                for (uint32_t w_idx = 0; w_idx < n_wires; ++w_idx)
                {
                    float x0 = (w_idx % 2 == 0) ? 0.0f : coord_x(*rng);
                    float y0 = (w_idx % 2 == 0) ? coord_y(*rng) : 0.0f;
                    float x1 = coord_x(*rng);
                    float y1 = coord_y(*rng);
                    float x2 = (w_idx % 2 == 0) ? static_cast<float>(target_width - 1) : coord_x(*rng);
                    float y2 = (w_idx % 2 == 0) ? coord_y(*rng) : static_cast<float>(target_height - 1);

                    float alpha = wire_alpha_dist(*rng);
                    float wire_raw = wire_val_dist(*rng);
                    float wire_norm = (wire_raw - local_mean) * inv_norm_std;

                    constexpr int STEPS = 120;
                    for (int s = 0; s <= STEPS; ++s)
                    {
                        float t = static_cast<float>(s) / static_cast<float>(STEPS);
                        float one_minus_t = 1.0f - t;
                        float bx = one_minus_t * one_minus_t * x0 + 2.0f * one_minus_t * t * x1 + t * t * x2;
                        float by = one_minus_t * one_minus_t * y0 + 2.0f * one_minus_t * t * y1 + t * t * y2;

                        int ix = static_cast<int>(std::round(bx));
                        int iy = static_cast<int>(std::round(by));

                        for (int dy = -1; dy <= 1; ++dy)
                        {
                            int py = iy + dy;
                            if (py < 0 || py >= static_cast<int>(target_height)) continue;
                            for (int dx = -1; dx <= 1; ++dx)
                            {
                                int px = ix + dx;
                                if (px < 0 || px >= static_cast<int>(target_width)) continue;

                                size_t p_idx = py * target_width + px;
                                dst_img_ptr[p_idx] = (1.0f - alpha) * dst_img_ptr[p_idx] + alpha * wire_norm;
                            }
                        }
                    }
                }
            }
        }

        Tensor mask_80_t;
        Tensor mask_40_t;
        if (with_deep_supervision)
        {
            uint32_t h80 = target_height / 2;
            uint32_t w80 = target_width / 2;
            uint32_t h40 = h80 / 2;
            uint32_t w40 = w80 / 2;

            std::vector<float> batch_mask_80(b_size * h80 * w80);
            std::vector<float> batch_mask_40(b_size * h40 * w40);

            for (size_t i = 0; i < b_size; ++i)
            {
                size_t base_src = i * (target_height * target_width);
                size_t base_80 = i * (h80 * w80);
                for (uint32_t r = 0; r < h80; ++r)
                {
                    uint32_t in_r = r * 2;
                    for (uint32_t c = 0; c < w80; ++c)
                    {
                        uint32_t in_c = c * 2;
                        float m00 = batch_mask_data[base_src + in_r * target_width + in_c];
                        float m01 = batch_mask_data[base_src + in_r * target_width + in_c + 1];
                        float m10 = batch_mask_data[base_src + (in_r + 1) * target_width + in_c];
                        float m11 = batch_mask_data[base_src + (in_r + 1) * target_width + in_c + 1];
                        batch_mask_80[base_80 + r * w80 + c] = std::max({ m00, m01, m10, m11 });
                    }
                }

                size_t base_40 = i * (h40 * w40);
                for (uint32_t r = 0; r < h40; ++r)
                {
                    uint32_t in_r = r * 2;
                    for (uint32_t c = 0; c < w40; ++c)
                    {
                        uint32_t in_c = c * 2;
                        float m00 = batch_mask_80[base_80 + in_r * w80 + in_c];
                        float m01 = batch_mask_80[base_80 + in_r * w80 + in_c + 1];
                        float m10 = batch_mask_80[base_80 + (in_r + 1) * w80 + in_c];
                        float m11 = batch_mask_80[base_80 + (in_r + 1) * w80 + in_c + 1];
                        batch_mask_40[base_40 + r * w40 + c] = std::max({ m00, m01, m10, m11 });
                    }
                }
            }
            mask_80_t = Tensor(Shape{ static_cast<uint32_t>(b_size), 1, h80, w80 }, std::move(batch_mask_80), target);
            mask_40_t = Tensor(Shape{ static_cast<uint32_t>(b_size), 1, h40, w40 }, std::move(batch_mask_40), target);
        }

        LungSegBatchDS batch;
        batch.images = Tensor(Shape{ static_cast<uint32_t>(b_size), 1, target_height, target_width }, std::move(batch_img_data), target);
        batch.masks = Tensor(Shape{ static_cast<uint32_t>(b_size), 1, target_height, target_width }, std::move(batch_mask_data), target);
        batch.masks_80 = std::move(mask_80_t);
        batch.masks_40 = std::move(mask_40_t);

        return batch;
    }
};

}
