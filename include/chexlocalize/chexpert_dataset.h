#pragma once

#include <cstdint>
#include <cstddef>
#include <string>
#include <vector>
#include <array>
#include <fstream>
#include <mutex>
#include <random>
#include <span>
#include <stdexcept>
#include <utility>

#include "math/tensor.h"
#include "math/shape.h"

namespace chexlocalize {

enum class Uncertainty_Policy {
    U_SOFT_MULTI_LABEL,
    U_STANFORD,
    U_ZEROS,
    U_ONES,
    U_SMOOTH,
    U_IGNORE_SELECTIVE,
    RAW
};

inline constexpr std::array<float, 10> SOFT_LABEL_Q_10 = {
    0.60f,
    0.60f,
    0.50f,
    0.70f,
    0.75f,
    0.60f,
    0.75f,
    0.50f,
    0.80f,
    0.50f
};

inline constexpr std::array<float, 14> SOFT_LABEL_Q_14 = {
    0.50f,
    0.60f,
    0.60f,
    0.70f,
    0.50f,
    0.75f,
    0.60f,
    0.65f,
    0.75f,
    0.50f,
    0.80f,
    0.50f,
    0.50f,
    0.50f
};

#pragma pack(push, 1)
struct BinaryHeader {
    char magic[4];
    uint32_t total_samples;
    uint32_t image_height;
    uint32_t image_width;
    uint32_t channels;
    uint32_t num_classes;
    uint32_t record_size;
    char reserved[36];
};
#pragma pack(pop)

struct SampleMetadata {
    uint32_t orig_height = 0;
    uint32_t orig_width = 0;
};

struct CheXpert_Batch {
    Tensor images;
    Tensor labels;
    std::vector<SampleMetadata> metadata;
};

struct Augment_Config {
    float hflip_prob = 0.50f;
    float geom_prob = 0.70f;
    float max_rotate_deg = 8.0f;
    float min_scale = 0.92f;
    float max_scale = 1.08f;
    float max_shift_frac = 0.04f;
    float photo_prob = 0.85f;
    float min_gamma = 0.85f;
    float max_gamma = 1.15f;
    float min_contrast = 0.85f;
    float max_contrast = 1.15f;
    float max_brightness_shift = 15.0f;
};

struct Sample_Augment_Transform {
    bool flip_h = false;
    float angle_deg = 0.0f;
    float scale = 1.0f;
    float shift_x = 0.0f;
    float shift_y = 0.0f;
    float gamma = 1.0f;
    float contrast = 1.0f;
    float brightness = 0.0f;

    [[nodiscard]] bool isSpatialIdentity() const noexcept
    {
        return !flip_h && angle_deg == 0.0f && scale == 1.0f && shift_x == 0.0f && shift_y == 0.0f;
    }
};

Sample_Augment_Transform sampleAugmentTransform(
    std::mt19937& rng,
    uint32_t height,
    uint32_t width,
    const Augment_Config& cfg = {});

void applyImageAugmentFromRawUint8(
    const uint8_t* raw_pixels,
    float* out_pixels,
    uint32_t height,
    uint32_t width,
    float norm_mean,
    float norm_std,
    const Sample_Augment_Transform& tf);

void applySpatialAugmentFloat(
    const float* src,
    float* dst,
    uint32_t height,
    uint32_t width,
    const Sample_Augment_Transform& tf,
    bool clamp_01 = false);

inline constexpr std::array<size_t, 10> CHEXLOCALIZE_10_INDICES = {1, 2, 4, 3, 5, 6, 8, 9, 10, 13};

inline constexpr std::array<const char*, 10> CHEXLOCALIZE_10_NAMES = {
    "Enlarged Cardiomediastinum",
    "Cardiomegaly",
    "Lung Lesion",
    "Airspace Opacity",
    "Edema",
    "Consolidation",
    "Atelectasis",
    "Pneumothorax",
    "Pleural Effusion",
    "Support Devices"
};

inline constexpr std::array<const char*, 14> CHEXPERT_14_NAMES = {
    "No Finding",
    "Enlarged Cardiomediastinum",
    "Cardiomegaly",
    "Lung Opacity",
    "Lung Lesion",
    "Edema",
    "Consolidation",
    "Pneumonia",
    "Atelectasis",
    "Pneumothorax",
    "Pleural Effusion",
    "Pleural Other",
    "Fracture",
    "Support Devices"
};

class CheXpert_Dataset {
private:
    std::string binary_file_path;
    BinaryHeader header{};
    mutable std::ifstream file_stream;
    mutable std::mutex io_mutex;
    bool is_loaded = false;

    void closeUnlocked() noexcept;

    float norm_mean = 0.485f;
    float norm_std = 0.229f;

public:
    CheXpert_Dataset() = default;
    explicit CheXpert_Dataset(const std::string& _path, float _mean = 0.485f, float _std = 0.229f);
    ~CheXpert_Dataset();

    CheXpert_Dataset(const CheXpert_Dataset&) = delete;
    CheXpert_Dataset& operator=(const CheXpert_Dataset&) = delete;
    CheXpert_Dataset(CheXpert_Dataset&& other) noexcept;
    CheXpert_Dataset& operator=(CheXpert_Dataset&& other) noexcept;

    void open(const std::string& _path);
    void close() noexcept;

    [[nodiscard]] bool isOpen() const noexcept { return is_loaded; }
    [[nodiscard]] size_t size() const noexcept { return header.total_samples; }
    [[nodiscard]] uint32_t getHeight() const noexcept { return header.image_height; }
    [[nodiscard]] uint32_t getWidth() const noexcept { return header.image_width; }
    [[nodiscard]] uint32_t getChannels() const noexcept { return header.channels; }
    [[nodiscard]] uint32_t getNumClasses() const noexcept { return header.num_classes; }
    [[nodiscard]] const BinaryHeader& getHeader() const noexcept { return header; }

    void setNormalization(float _mean, float _std);

    [[nodiscard]] SampleMetadata getOriginalResolution(size_t index) const;

    [[nodiscard]] std::vector<uint8_t> getRawImage(size_t index) const;

    CheXpert_Batch getSampleWithMetadata(
        size_t index,
        Uncertainty_Policy policy = Uncertainty_Policy::U_ZEROS,
        bool extract_10_classes = true,
        Execution_Target target = Tensor::getDefaultExecutionTarget()) const;

    CheXpert_Batch getBatchWithMetadata(
        size_t start_index,
        size_t batch_size,
        Uncertainty_Policy policy = Uncertainty_Policy::U_ZEROS,
        bool extract_10_classes = true,
        Execution_Target target = Tensor::getDefaultExecutionTarget(),
        bool shuffle_in_batch = false) const;

    std::pair<Tensor, Tensor> getSample(
        size_t index,
        Uncertainty_Policy policy = Uncertainty_Policy::U_ZEROS,
        bool extract_10_classes = true,
        Execution_Target target = Tensor::getDefaultExecutionTarget()) const;

    std::pair<Tensor, Tensor> getBatch(
        size_t start_index,
        size_t batch_size,
        Uncertainty_Policy policy = Uncertainty_Policy::U_ZEROS,
        bool extract_10_classes = true,
        Execution_Target target = Tensor::getDefaultExecutionTarget(),
        bool shuffle_in_batch = false) const;

    CheXpert_Batch getBatchByIndicesWithMetadata(
        std::span<const size_t> indices,
        Uncertainty_Policy policy = Uncertainty_Policy::U_ZEROS,
        bool extract_10_classes = true,
        bool augment = false,
        Execution_Target target = Tensor::getDefaultExecutionTarget(),
        std::vector<Sample_Augment_Transform>* out_transforms = nullptr) const;

    std::pair<Tensor, Tensor> getBatchByIndices(
        std::span<const size_t> indices,
        Uncertainty_Policy policy = Uncertainty_Policy::U_ZEROS,
        bool extract_10_classes = true,
        bool augment = false,
        Execution_Target target = Tensor::getDefaultExecutionTarget(),
        std::vector<Sample_Augment_Transform>* out_transforms = nullptr) const;
};

}
