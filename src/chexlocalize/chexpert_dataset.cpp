#include "chexlocalize/chexpert_dataset.h"

#include <cstring>
#include <cmath>
#include <format>
#include <limits>
#include <string_view>
#include <random>
#include <algorithm>
#include <array>
#include <numbers>
#include <numeric>

namespace chexlocalize {

namespace {

template <typename FetchFn>
void warpBilinearInverseAffine(
    float* dst,
    uint32_t height,
    uint32_t width,
    const Sample_Augment_Transform& tf,
    bool clamp_01,
    FetchFn&& fetch_pixel)
{
    const int h = static_cast<int>(height);
    const int w = static_cast<int>(width);
    const float max_x = static_cast<float>(w - 1);
    const float max_y = static_cast<float>(h - 1);
    const float cx = 0.5f * max_x;
    const float cy = 0.5f * max_y;

    const float rad = -tf.angle_deg * (std::numbers::pi_v<float> / 180.0f);
    const float cos_a = std::cos(rad);
    const float sin_a = std::sin(rad);
    const float inv_s = 1.0f / std::max(tf.scale, 1e-4f);
    const float a_cos = inv_s * cos_a;
    const float a_sin = inv_s * sin_a;

    for (int y = 0; y < h; ++y)
    {
        const float uy = static_cast<float>(y) - cy - tf.shift_y;
        const float row_base_sx = cx - a_sin * uy;
        const float row_base_sy = cy + a_cos * uy;
        float* row_dst = dst + static_cast<size_t>(y) * width;

        for (int x = 0; x < w; ++x)
        {
            const float x_eff = tf.flip_h ? (max_x - static_cast<float>(x)) : static_cast<float>(x);
            const float ux = x_eff - cx - tf.shift_x;

            const float sx = std::clamp(row_base_sx + a_cos * ux, 0.0f, max_x);
            const float sy = std::clamp(row_base_sy + a_sin * ux, 0.0f, max_y);

            const int x0 = static_cast<int>(sx);
            const int y0 = static_cast<int>(sy);
            const int x1 = (x0 + 1 < w) ? (x0 + 1) : x0;
            const int y1 = (y0 + 1 < h) ? (y0 + 1) : y0;
            const float fx = sx - static_cast<float>(x0);
            const float fy = sy - static_cast<float>(y0);

            const float v00 = fetch_pixel(x0, y0);
            const float v10 = fetch_pixel(x1, y0);
            const float v01 = fetch_pixel(x0, y1);
            const float v11 = fetch_pixel(x1, y1);

            const float top = v00 + fx * (v10 - v00);
            const float bot = v01 + fx * (v11 - v01);
            float val = top + fy * (bot - top);
            if (clamp_01)
            {
                val = std::clamp(val, 0.0f, 1.0f);
            }
            row_dst[x] = val;
        }
    }
}

float resolveCheXpertLabelValue(float raw_val, size_t class_idx, bool extract_10_classes, Uncertainty_Policy policy) noexcept
{
    if (!std::isfinite(raw_val))
    {
        return 0.0f;
    }
    if (raw_val != -1.0f)
    {
        return raw_val;
    }

    switch (policy)
    {
    case Uncertainty_Policy::U_SOFT_MULTI_LABEL:
        if (extract_10_classes)
        {
            return (class_idx < SOFT_LABEL_Q_10.size()) ? SOFT_LABEL_Q_10[class_idx] : 0.5f;
        }
        return (class_idx < SOFT_LABEL_Q_14.size()) ? SOFT_LABEL_Q_14[class_idx] : 0.5f;
    case Uncertainty_Policy::U_STANFORD:
        return extract_10_classes
            ? ((class_idx == 4 || class_idx == 6) ? 1.0f : 0.0f)
            : ((class_idx == 5 || class_idx == 8) ? 1.0f : 0.0f);
    case Uncertainty_Policy::U_ZEROS:
        return 0.0f;
    case Uncertainty_Policy::U_ONES:
        return 1.0f;
    case Uncertainty_Policy::U_SMOOTH:
        return 0.5f;
    case Uncertainty_Policy::U_IGNORE_SELECTIVE:
        return extract_10_classes
            ? ((class_idx == 3 || class_idx == 4 || class_idx == 6 || class_idx == 8) ? 1.0f : -1.0f)
            : ((class_idx == 3 || class_idx == 5 || class_idx == 8 || class_idx == 10) ? 1.0f : -1.0f);
    default:
        return raw_val;
    }
}

void unpackSampleHeaderAndLabels(
    const uint8_t* sample_ptr,
    size_t batch_row,
    uint32_t total_num_classes,
    bool extract_10_classes,
    Uncertainty_Policy policy,
    std::vector<SampleMetadata>& metadata,
    std::vector<float>& label_data)
{
    uint32_t orig_dims[2]{};
    std::memcpy(orig_dims, sample_ptr, sizeof(orig_dims));
    metadata.push_back(SampleMetadata{orig_dims[0], orig_dims[1]});

    const uint8_t* label_bytes = sample_ptr + 8;
    if (extract_10_classes)
    {
        for (size_t c = 0; c < 10; ++c)
        {
            size_t src_class_idx = CHEXLOCALIZE_10_INDICES[c];
            float raw_val = 0.0f;
            std::memcpy(&raw_val, label_bytes + src_class_idx * sizeof(float), sizeof(float));
            label_data[batch_row * 10 + c] = resolveCheXpertLabelValue(raw_val, c, true, policy);
        }
    }
    else
    {
        for (size_t c = 0; c < total_num_classes; ++c)
        {
            float raw_val = 0.0f;
            std::memcpy(&raw_val, label_bytes + c * sizeof(float), sizeof(float));
            label_data[batch_row * total_num_classes + c] = resolveCheXpertLabelValue(raw_val, c, false, policy);
        }
    }
}

}

CheXpert_Dataset::CheXpert_Dataset(const std::string& _path, float _mean, float _std)
    : norm_mean(_mean), norm_std(_std)
{
    if (!std::isfinite(_mean) || !std::isfinite(_std) || _std <= 0.0f)
    {
        throw std::invalid_argument("CheXpert_Dataset: Normalization parameters must be finite and std > 0");
    }
    open(_path);
}

CheXpert_Dataset::~CheXpert_Dataset()
{
    close();
}

CheXpert_Dataset::CheXpert_Dataset(CheXpert_Dataset&& other) noexcept
{
    std::lock_guard<std::mutex> lock(other.io_mutex);
    binary_file_path = std::move(other.binary_file_path);
    header = other.header;
    file_stream = std::move(other.file_stream);
    is_loaded = other.is_loaded;
    norm_mean = other.norm_mean;
    norm_std = other.norm_std;

    other.is_loaded = false;
    other.binary_file_path.clear();
    std::memset(&other.header, 0, sizeof(BinaryHeader));
}

CheXpert_Dataset& CheXpert_Dataset::operator=(CheXpert_Dataset&& other) noexcept
{
    if (this != &other)
    {
        std::scoped_lock lock(io_mutex, other.io_mutex);
        closeUnlocked();
        binary_file_path = std::move(other.binary_file_path);
        header = other.header;
        file_stream = std::move(other.file_stream);
        is_loaded = other.is_loaded;
        norm_mean = other.norm_mean;
        norm_std = other.norm_std;

        other.is_loaded = false;
        other.binary_file_path.clear();
        std::memset(&other.header, 0, sizeof(BinaryHeader));
    }
    return *this;
}

void CheXpert_Dataset::open(const std::string& _path)
{
    std::lock_guard<std::mutex> lock(io_mutex);
    closeUnlocked();

    file_stream.open(_path, std::ios::binary);
    if (!file_stream.is_open())
    {
        throw std::runtime_error(std::format("CheXpert_Dataset: Failed to open file '{}'", _path));
    }

    file_stream.read(reinterpret_cast<char*>(&header), sizeof(BinaryHeader));
    if (!file_stream)
    {
        closeUnlocked();
        throw std::runtime_error(std::format("CheXpert_Dataset: Failed to read 64-byte header from '{}'", _path));
    }

    if (std::string_view(header.magic, 4) != "CHX1")
    {
        closeUnlocked();
        throw std::runtime_error(std::format("CheXpert_Dataset: Invalid magic header in '{}' (expected 'CHX1')", _path));
    }

    if (header.image_height == 0 || header.image_width == 0 || header.channels != 1 || header.num_classes == 0)
    {
        closeUnlocked();
        throw std::runtime_error(std::format(
            "CheXpert_Dataset: Invalid dimensions in '{}' (H={}, W={}, C={}, num_classes={})",
            _path, header.image_height, header.image_width, header.channels, header.num_classes));
    }

    const uint64_t label_bytes = static_cast<uint64_t>(header.num_classes) * sizeof(float);
    const uint64_t spatial_pixels = static_cast<uint64_t>(header.image_height) * header.image_width;
    if (spatial_pixels > std::numeric_limits<uint64_t>::max() / header.channels)
    {
        closeUnlocked();
        throw std::runtime_error(std::format("CheXpert_Dataset: Image byte size overflow in '{}'", _path));
    }
    const uint64_t pixel_bytes = spatial_pixels * header.channels;
    if (pixel_bytes > std::numeric_limits<uint64_t>::max() - 8ULL - label_bytes)
    {
        closeUnlocked();
        throw std::runtime_error(std::format("CheXpert_Dataset: Record size overflow in '{}'", _path));
    }
    const uint64_t expected_record_size = 8ULL + label_bytes + pixel_bytes;
    if (static_cast<uint64_t>(header.record_size) != expected_record_size)
    {
        closeUnlocked();
        throw std::runtime_error(std::format(
            "CheXpert_Dataset: Record size mismatch in '{}' (header specifies {}, expected {})",
            _path, header.record_size, expected_record_size));
    }

    file_stream.seekg(0, std::ios::end);
    const std::streamoff end_pos = file_stream.tellg();
    if (end_pos < static_cast<std::streamoff>(sizeof(BinaryHeader)))
    {
        closeUnlocked();
        throw std::runtime_error(std::format("CheXpert_Dataset: Truncated file '{}' (< header size)", _path));
    }
    const uint64_t payload_size = static_cast<uint64_t>(end_pos) - sizeof(BinaryHeader);
    if (header.record_size > 0 && static_cast<uint64_t>(header.total_samples) > payload_size / header.record_size)
    {
        closeUnlocked();
        throw std::runtime_error(std::format(
            "CheXpert_Dataset: File '{}' truncated (expected at least {} bytes for {} samples, got {})",
            _path, sizeof(BinaryHeader) + static_cast<uint64_t>(header.total_samples) * header.record_size,
            header.total_samples, static_cast<uint64_t>(end_pos)));
    }
    file_stream.clear();

    binary_file_path = _path;
    is_loaded = true;
}

void CheXpert_Dataset::closeUnlocked() noexcept
{
    if (file_stream.is_open())
    {
        file_stream.close();
    }
    file_stream.clear();
    is_loaded = false;
    binary_file_path.clear();
    std::memset(&header, 0, sizeof(BinaryHeader));
}

void CheXpert_Dataset::close() noexcept
{
    std::lock_guard<std::mutex> lock(io_mutex);
    closeUnlocked();
}

SampleMetadata CheXpert_Dataset::getOriginalResolution(size_t index) const
{
    std::lock_guard<std::mutex> lock(io_mutex);
    if (!is_loaded)
    {
        throw std::runtime_error("CheXpert_Dataset: Dataset is not opened");
    }

    if (index >= header.total_samples)
    {
        throw std::out_of_range(std::format(
            "CheXpert_Dataset: index {} is out of range (total samples: {})",
            index, header.total_samples));
    }

    size_t file_offset = sizeof(BinaryHeader) + index * static_cast<size_t>(header.record_size);
    file_stream.seekg(static_cast<std::streamoff>(file_offset), std::ios::beg);

    uint32_t dims[2] = {0, 0};
    file_stream.read(reinterpret_cast<char*>(dims), sizeof(dims));
    if (!file_stream)
    {
        file_stream.clear();
        throw std::runtime_error(std::format(
            "CheXpert_Dataset: Failed to read resolution metadata at index {}", index));
    }

    return SampleMetadata{dims[0], dims[1]};
}

std::vector<uint8_t> CheXpert_Dataset::getRawImage(size_t index) const
{
    std::lock_guard<std::mutex> lock(io_mutex);
    if (!is_loaded || index >= header.total_samples)
    {
        throw std::out_of_range("CheXpert_Dataset::getRawImage: Index out of range or dataset not open");
    }

    size_t pixel_offset = sizeof(BinaryHeader) + index * static_cast<size_t>(header.record_size)
                          + 8 + static_cast<size_t>(header.num_classes) * sizeof(float);
    file_stream.seekg(static_cast<std::streamoff>(pixel_offset), std::ios::beg);

    std::vector<uint8_t> pixels(static_cast<size_t>(header.image_height) * header.image_width);
    file_stream.read(reinterpret_cast<char*>(pixels.data()), static_cast<std::streamsize>(pixels.size()));
    if (!file_stream)
    {
        file_stream.clear();
        throw std::runtime_error(std::format(
            "CheXpert_Dataset::getRawImage: Failed to read {} pixel bytes at sample {}",
            pixels.size(), index));
    }
    return pixels;
}

void CheXpert_Dataset::setNormalization(float _mean, float _std)
{
    if (!std::isfinite(_mean) || !std::isfinite(_std) || _std <= 0.0f)
    {
        throw std::invalid_argument("CheXpert_Dataset::setNormalization: Parameters must be finite and std > 0");
    }
    std::lock_guard<std::mutex> lock(io_mutex);
    norm_mean = _mean;
    norm_std = _std;
}

CheXpert_Batch CheXpert_Dataset::getSampleWithMetadata(
    size_t index,
    Uncertainty_Policy policy,
    bool extract_10_classes,
    Execution_Target target) const
{
    return getBatchWithMetadata(index, 1, policy, extract_10_classes, target);
}

CheXpert_Batch CheXpert_Dataset::getBatchWithMetadata(
    size_t start_index,
    size_t batch_size,
    Uncertainty_Policy policy,
    bool extract_10_classes,
    Execution_Target target,
    bool shuffle_in_batch) const
{
    std::vector<uint8_t> batch_raw_bytes;
    BinaryHeader local_header{};
    float local_mean = 0.485f;
    float local_std = 0.229f;
    size_t actual_batch = 0;

    {
        std::lock_guard<std::mutex> lock(io_mutex);
        if (!is_loaded)
        {
            throw std::runtime_error("CheXpert_Dataset: Dataset is not opened");
        }

        if (extract_10_classes && header.num_classes < 14)
        {
            throw std::runtime_error(std::format(
                "CheXpert_Dataset: extract_10_classes requires at least 14 classes in dataset (got {})",
                header.num_classes));
        }

        if (start_index >= header.total_samples)
        {
            throw std::out_of_range(std::format(
                "CheXpert_Dataset: start_index {} is out of range (total samples: {})",
                start_index, header.total_samples));
        }

        actual_batch = std::min(batch_size, static_cast<size_t>(header.total_samples - start_index));
        if (actual_batch == 0)
        {
            throw std::runtime_error("CheXpert_Dataset: Requested batch size is 0");
        }

        size_t record_size = header.record_size;
        size_t file_offset = sizeof(BinaryHeader) + start_index * record_size;

        file_stream.seekg(static_cast<std::streamoff>(file_offset), std::ios::beg);

        batch_raw_bytes.resize(actual_batch * record_size);
        file_stream.read(reinterpret_cast<char*>(batch_raw_bytes.data()), static_cast<std::streamsize>(batch_raw_bytes.size()));
        if (!file_stream)
        {
            file_stream.clear();
            throw std::runtime_error(std::format(
                "CheXpert_Dataset: Failed to read {} bytes at offset {} from '{}'",
                batch_raw_bytes.size(), file_offset, binary_file_path));
        }

        local_header = header;
        local_mean = norm_mean;
        local_std = norm_std;
    }

    size_t record_size = local_header.record_size;
    size_t out_classes = extract_10_classes ? 10 : local_header.num_classes;
    size_t pixels_per_image = static_cast<size_t>(local_header.image_height) * local_header.image_width;
    size_t label_bytes_per_sample = local_header.num_classes * sizeof(float);

    std::vector<float> image_data(actual_batch * pixels_per_image);
    std::vector<float> label_data(actual_batch * out_classes);
    std::vector<SampleMetadata> metadata;
    metadata.reserve(actual_batch);

    const float inv_255 = 1.0f / 255.0f;
    const float inv_std = 1.0f / local_std;

    std::vector<size_t> sample_order(actual_batch);
    std::iota(sample_order.begin(), sample_order.end(), 0);
    if (shuffle_in_batch && actual_batch > 1)
    {
        static thread_local std::mt19937 in_batch_rng(std::random_device{}());
        std::shuffle(sample_order.begin(), sample_order.end(), in_batch_rng);
    }

    for (size_t b = 0; b < actual_batch; ++b)
    {
        size_t src_sample_idx = sample_order[b];
        const uint8_t* sample_ptr = batch_raw_bytes.data() + src_sample_idx * record_size;

        unpackSampleHeaderAndLabels(
            sample_ptr, b, local_header.num_classes, extract_10_classes, policy, metadata, label_data);

        const uint8_t* raw_pixels = sample_ptr + 8 + label_bytes_per_sample;
        float* out_pixels = image_data.data() + b * pixels_per_image;

        for (size_t p = 0; p < pixels_per_image; ++p)
        {
            out_pixels[p] = (static_cast<float>(raw_pixels[p]) * inv_255 - local_mean) * inv_std;
        }
    }

    Tensor image_tensor(
        Shape{actual_batch, 1, local_header.image_height, local_header.image_width},
        std::move(image_data),
        target);

    Tensor label_tensor(
        Shape{actual_batch, out_classes},
        std::move(label_data),
        target);

    return CheXpert_Batch{std::move(image_tensor), std::move(label_tensor), std::move(metadata)};
}

std::pair<Tensor, Tensor> CheXpert_Dataset::getSample(
    size_t index,
    Uncertainty_Policy policy,
    bool extract_10_classes,
    Execution_Target target) const
{
    auto batch = getSampleWithMetadata(index, policy, extract_10_classes, target);
    return {std::move(batch.images), std::move(batch.labels)};
}

std::pair<Tensor, Tensor> CheXpert_Dataset::getBatch(
    size_t start_index,
    size_t batch_size,
    Uncertainty_Policy policy,
    bool extract_10_classes,
    Execution_Target target,
    bool shuffle_in_batch) const
{
    auto batch = getBatchWithMetadata(start_index, batch_size, policy, extract_10_classes, target, shuffle_in_batch);
    return {std::move(batch.images), std::move(batch.labels)};
}

CheXpert_Batch CheXpert_Dataset::getBatchByIndicesWithMetadata(
    std::span<const size_t> indices,
    Uncertainty_Policy policy,
    bool extract_10_classes,
    bool augment,
    Execution_Target target,
    std::vector<Sample_Augment_Transform>* out_transforms) const
{
    BinaryHeader local_header{};
    float local_mean = 0.485f;
    float local_std = 0.229f;
    {
        std::lock_guard<std::mutex> lock(io_mutex);
        if (!is_loaded)
        {
            throw std::runtime_error("CheXpert_Dataset: Dataset file is not open");
        }
        if (extract_10_classes && header.num_classes < 14)
        {
            throw std::runtime_error(std::format(
                "CheXpert_Dataset: extract_10_classes requires at least 14 classes in dataset (got {})",
                header.num_classes));
        }
        local_header = header;
        local_mean = norm_mean;
        local_std = norm_std;
    }

    size_t actual_batch = indices.size();
    if (actual_batch == 0)
    {
        throw std::runtime_error("CheXpert_Dataset: Requested batch size is 0");
    }

    size_t record_size = local_header.record_size;
    size_t out_classes = extract_10_classes ? 10 : local_header.num_classes;
    size_t pixels_per_image = static_cast<size_t>(local_header.image_height) * local_header.image_width;
    size_t label_bytes_per_sample = local_header.num_classes * sizeof(float);

    std::vector<float> image_data(actual_batch * pixels_per_image);
    std::vector<float> label_data(actual_batch * out_classes);
    std::vector<SampleMetadata> metadata;
    metadata.reserve(actual_batch);
    if (out_transforms != nullptr)
    {
        out_transforms->clear();
        out_transforms->reserve(actual_batch);
    }

    std::vector<uint8_t> sample_raw_bytes(record_size);

    thread_local std::mt19937 aug_rng(std::random_device{}());

    for (size_t b = 0; b < actual_batch; ++b)
    {
        size_t sample_idx = indices[b];
        if (sample_idx >= local_header.total_samples)
        {
            throw std::out_of_range(std::format(
                "CheXpert_Dataset: Sample index {} out of range (max: {})",
                sample_idx, local_header.total_samples));
        }

        {
            std::lock_guard<std::mutex> lock(io_mutex);
            if (!is_loaded || sample_idx >= header.total_samples || header.record_size != record_size)
            {
                throw std::runtime_error("CheXpert_Dataset: Dataset closed or modified during batch read");
            }
            size_t file_offset = sizeof(BinaryHeader) + sample_idx * record_size;
            file_stream.seekg(static_cast<std::streamoff>(file_offset), std::ios::beg);
            file_stream.read(reinterpret_cast<char*>(sample_raw_bytes.data()), static_cast<std::streamsize>(record_size));
            if (!file_stream)
            {
                file_stream.clear();
                throw std::runtime_error(std::format(
                    "CheXpert_Dataset: Failed to read sample {} at offset {} from '{}'",
                    sample_idx, file_offset, binary_file_path));
            }
        }

        const uint8_t* sample_ptr = sample_raw_bytes.data();

        unpackSampleHeaderAndLabels(
            sample_ptr, b, local_header.num_classes, extract_10_classes, policy, metadata, label_data);

        const uint8_t* raw_pixels = sample_ptr + 8 + label_bytes_per_sample;
        float* out_pixels = image_data.data() + b * pixels_per_image;

        Sample_Augment_Transform tf{};
        if (augment)
        {
            tf = sampleAugmentTransform(aug_rng, local_header.image_height, local_header.image_width);
        }
        applyImageAugmentFromRawUint8(
            raw_pixels,
            out_pixels,
            local_header.image_height,
            local_header.image_width,
            local_mean,
            local_std,
            tf);
        if (out_transforms != nullptr)
        {
            out_transforms->push_back(tf);
        }
    }

    Tensor image_tensor(
        Shape{actual_batch, 1, local_header.image_height, local_header.image_width},
        std::move(image_data),
        target);

    Tensor label_tensor(
        Shape{actual_batch, out_classes},
        std::move(label_data),
        target);

    return CheXpert_Batch{std::move(image_tensor), std::move(label_tensor), std::move(metadata)};
}

Sample_Augment_Transform sampleAugmentTransform(
    std::mt19937& rng,
    uint32_t height,
    uint32_t width,
    const Augment_Config& cfg)
{
    Sample_Augment_Transform tf{};
    std::uniform_real_distribution<float> unit_dist(0.0f, 1.0f);

    tf.flip_h = (unit_dist(rng) < cfg.hflip_prob);

    if (unit_dist(rng) < cfg.geom_prob)
    {
        std::uniform_real_distribution<float> angle_dist(-cfg.max_rotate_deg, cfg.max_rotate_deg);
        std::uniform_real_distribution<float> scale_dist(cfg.min_scale, cfg.max_scale);
        const float max_dx = cfg.max_shift_frac * static_cast<float>(width);
        const float max_dy = cfg.max_shift_frac * static_cast<float>(height);
        std::uniform_real_distribution<float> shift_x_dist(-max_dx, max_dx);
        std::uniform_real_distribution<float> shift_y_dist(-max_dy, max_dy);

        tf.angle_deg = angle_dist(rng);
        tf.scale = scale_dist(rng);
        tf.shift_x = shift_x_dist(rng);
        tf.shift_y = shift_y_dist(rng);
    }

    if (unit_dist(rng) < cfg.photo_prob)
    {
        std::uniform_real_distribution<float> gamma_dist(cfg.min_gamma, cfg.max_gamma);
        std::uniform_real_distribution<float> contrast_dist(cfg.min_contrast, cfg.max_contrast);
        std::uniform_real_distribution<float> bright_dist(-cfg.max_brightness_shift, cfg.max_brightness_shift);

        tf.gamma = gamma_dist(rng);
        tf.contrast = contrast_dist(rng);
        tf.brightness = bright_dist(rng);
    }

    return tf;
}

void applyImageAugmentFromRawUint8(
    const uint8_t* raw_pixels,
    float* out_pixels,
    uint32_t height,
    uint32_t width,
    float norm_mean,
    float norm_std,
    const Sample_Augment_Transform& tf)
{
    if (height == 0 || width == 0)
    {
        return;
    }

    const float inv_255 = 1.0f / 255.0f;
    const float inv_std = 1.0f / norm_std;
    const bool has_gamma = (tf.gamma != 1.0f);

    std::array<float, 256> lut;
    for (int v = 0; v < 256; ++v)
    {
        float p_val = static_cast<float>(v);
        if (has_gamma)
        {
            p_val = std::pow(p_val * inv_255, tf.gamma) * 255.0f;
        }
        float p_aug = std::clamp(p_val * tf.contrast + tf.brightness, 0.0f, 255.0f);
        lut[v] = (p_aug * inv_255 - norm_mean) * inv_std;
    }

    if (tf.isSpatialIdentity())
    {
        const size_t n = static_cast<size_t>(height) * width;
        for (size_t p = 0; p < n; ++p)
        {
            out_pixels[p] = lut[raw_pixels[p]];
        }
        return;
    }

    const size_t w_sz = static_cast<size_t>(width);
    warpBilinearInverseAffine(
        out_pixels,
        height,
        width,
        tf,
        false,
        [raw_pixels, w_sz, &lut](int x, int y) noexcept -> float {
            return lut[raw_pixels[static_cast<size_t>(y) * w_sz + static_cast<size_t>(x)]];
        });
}

void applySpatialAugmentFloat(
    const float* src,
    float* dst,
    uint32_t height,
    uint32_t width,
    const Sample_Augment_Transform& tf,
    bool clamp_01)
{
    if (height == 0 || width == 0)
    {
        return;
    }

    if (tf.isSpatialIdentity())
    {
        const size_t n = static_cast<size_t>(height) * width;
        if (clamp_01)
        {
            for (size_t p = 0; p < n; ++p)
            {
                dst[p] = std::clamp(src[p], 0.0f, 1.0f);
            }
        }
        else if (dst != src)
        {
            std::memcpy(dst, src, n * sizeof(float));
        }
        return;
    }

    const size_t w_sz = static_cast<size_t>(width);
    warpBilinearInverseAffine(
        dst,
        height,
        width,
        tf,
        clamp_01,
        [src, w_sz](int x, int y) noexcept -> float {
            return src[static_cast<size_t>(y) * w_sz + static_cast<size_t>(x)];
        });
}

std::pair<Tensor, Tensor> CheXpert_Dataset::getBatchByIndices(
    std::span<const size_t> indices,
    Uncertainty_Policy policy,
    bool extract_10_classes,
    bool augment,
    Execution_Target target,
    std::vector<Sample_Augment_Transform>* out_transforms) const
{
    auto batch = getBatchByIndicesWithMetadata(indices, policy, extract_10_classes, augment, target, out_transforms);
    return {std::move(batch.images), std::move(batch.labels)};
}

}
