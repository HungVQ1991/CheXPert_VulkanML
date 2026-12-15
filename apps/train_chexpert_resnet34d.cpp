#include <algorithm>
#include <array>
#include <chrono>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <filesystem>
#include <format>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <limits>
#include <memory>
#include <mutex>
#include <numeric>
#include <random>
#include <span>
#include <stdexcept>
#include <string>
#include <unordered_set>
#include <utility>
#include <vector>

#include "helper/vulkan_ml.h"
#ifdef VULKAN_H_
#error "Public app must not leak Vulkan SDK headers"
#endif

#include "chexlocalize/chexpert_classifier.h"
#include "chexlocalize/chexpert_dataset.h"
#include "chexlocalize/evaluator.h"
#include "helper/json.hpp"

using namespace chexlocalize;

namespace
{

constexpr size_t kInputHeight = 320;
constexpr size_t kInputWidth = 320;
constexpr size_t kInputChannels = 2;
constexpr size_t kAsyncInputDim = kInputHeight * kInputWidth * kInputChannels;
constexpr size_t kNumClasses = 10;
constexpr size_t kMinReliableValPos = 5;

enum class Sampling_Mode
{
    BALANCED_CLASS = 0,
    EPOCH_SHUFFLE = 1
};

struct Mask_Cache_Header
{
    char magic[4] = { 'C', 'X', 'M', 'K' };
    uint32_t version = 1;
    uint32_t total_samples = 0;
    uint32_t mask_h = 80;
    uint32_t mask_w = 80;
};

#pragma pack(push, 1)
struct Index_Cache_Header
{
    char magic[4] = { 'C', 'X', 'P', '2' };
    uint32_t uncertainty_policy = 0;
    uint64_t bin_file_size = 0;
    uint64_t total_samples = 0;
    uint32_t num_classes = 10;
    uint32_t num_pos = 0;
    uint32_t num_neg = 0;
    uint32_t class_pos_counts[10] = { 0 };
};
#pragma pack(pop)

struct Dataset_Index
{
    std::vector<size_t> pos_indices;
    std::vector<size_t> neg_indices;
    std::array<std::vector<size_t>, 10> class_pos_indices;
};

struct Run_Args
{
    std::string train_bin = "data/chexpert_train_320x320.bin";
    std::string mask_cache_bin = "";
    std::string val_bin = "data/chexpert_val_internal_320x320.bin";
    std::string output_dir = "output/chexpert_resnet34d";
    std::string pretrained_safetensors = "";
    std::string resume_path = "";
    size_t epochs = 8;
    size_t freeze_epochs = 0;
    bool freeze_specified = false;
    size_t batch_size = 32;
    size_t accum_steps = 4;
    float lr = 2e-4f;
    bool lr_specified = false;
    float unfreeze_lr = 5e-5f;
    bool unfreeze_lr_specified = false;
    float weight_decay = 1e-4f;
    float csra_lambda = 0.5f;
    float max_grad_norm = 1.0f;
    float loss_scale = 1024.0f;
    float max_loss_scale = 4096.0f;
    float asl_gamma_pos = 0.0f;
    float asl_gamma_neg = 2.0f;
    float asl_clip_margin = 0.05f;
    bool asl_specified = false;
    float label_smoothing = 0.0f;
    bool train_label_hierarchy = false;
    bool self_train_uncertain = false;
    std::string pseudo_teacher_path = "";
    size_t swa_start = 0;
    std::vector<std::string> soup_checkpoints;
    std::string soup_out = "";
    std::vector<float> lr_scales;
    float ema_decay = 0.992f;
    bool enable_ema = true;
    float cutout_prob = 0.25f;
    float warmup_frac = 0.25f;
    size_t max_train_samples = 180000;
    size_t max_val_samples = 0;
    Sampling_Mode sampling_mode = Sampling_Mode::BALANCED_CLASS;
    Uncertainty_Policy uncertainty_policy = Uncertainty_Policy::U_IGNORE_SELECTIVE;
    bool enable_augment = true;
    bool enable_tta = true;
    bool eval_only = false;
    bool reset_optimizer = false;
    bool show_help = false;
    Execution_Target target = Execution_Target::VULKAN_GPU;
};

std::string resolveInputPath(const std::string &path)
{
    if (path.empty()) return "";
    std::error_code ec;
    if (std::filesystem::exists(path, ec) && !ec)
    {
        return std::filesystem::path(path).lexically_normal().generic_string();
    }
    return Resource_Path::resolveFile(path);
}

std::string resolveOutDir(const std::string &dir)
{
    if (dir.empty()) return "";
    return Resource_Path::resolveWritableDirectory(dir);
}

bool backupFileSafely(const std::string &path)
{
    std::error_code ec;
    if (path.empty() || !std::filesystem::exists(path, ec) || ec)
    {
        return false;
    }
    const std::string bak_path = path + ".bak";
    std::error_code rm_ec;
    std::filesystem::remove(bak_path, rm_ec);
    std::error_code copy_ec;
    if (!std::filesystem::copy_file(path, bak_path, std::filesystem::copy_options::overwrite_existing, copy_ec) || copy_ec)
    {
        Logger::warn(std::format("backupFileSafely: Failed copying '{}' -> '{}' ({})", path, bak_path, copy_ec.message()),
                     Log_Feature::CHECKPOINT_IO, true);
        return false;
    }
    return true;
}

template <typename SrcT>
void resampleBilinearClamped(
    const SrcT *src, uint32_t src_h, uint32_t src_w, float src_scale,
    float *dst, uint32_t dst_h, uint32_t dst_w)
{
    if (!src || !dst || src_h == 0 || src_w == 0 || dst_h == 0 || dst_w == 0) return;
    const float ratio_y = static_cast<float>(src_h) / static_cast<float>(dst_h);
    const float ratio_x = static_cast<float>(src_w) / static_cast<float>(dst_w);
    const float max_y = static_cast<float>(src_h - 1);
    const float max_x = static_cast<float>(src_w - 1);

    for (uint32_t y = 0; y < dst_h; ++y)
    {
        const float src_y = std::clamp((static_cast<float>(y) + 0.5f) * ratio_y - 0.5f, 0.0f, max_y);
        const int y0 = static_cast<int>(std::floor(src_y));
        const int y1 = std::min(y0 + 1, static_cast<int>(src_h) - 1);
        const float dy = src_y - static_cast<float>(y0);
        for (uint32_t x = 0; x < dst_w; ++x)
        {
            const float src_x = std::clamp((static_cast<float>(x) + 0.5f) * ratio_x - 0.5f, 0.0f, max_x);
            const int x0 = static_cast<int>(std::floor(src_x));
            const int x1 = std::min(x0 + 1, static_cast<int>(src_w) - 1);
            const float dx = src_x - static_cast<float>(x0);
            const float p00 = static_cast<float>(src[static_cast<size_t>(y0) * src_w + x0]) * src_scale;
            const float p01 = static_cast<float>(src[static_cast<size_t>(y0) * src_w + x1]) * src_scale;
            const float p10 = static_cast<float>(src[static_cast<size_t>(y1) * src_w + x0]) * src_scale;
            const float p11 = static_cast<float>(src[static_cast<size_t>(y1) * src_w + x1]) * src_scale;
            dst[static_cast<size_t>(y) * dst_w + x] =
                (1.0f - dx) * (1.0f - dy) * p00 + dx * (1.0f - dy) * p01 +
                (1.0f - dx) * dy * p10 + dx * dy * p11;
        }
    }
}

class Mask_Cache_Reader
{
private:
    bool is_open = false;
    uint32_t total_samples = 0;
    uint32_t mask_h = 80;
    uint32_t mask_w = 80;
    mutable std::mutex io_mutex;
    mutable std::ifstream file_stream;

public:
    bool open(const std::string &path)
    {
        std::lock_guard<std::mutex> lock(io_mutex);
        if (file_stream.is_open()) file_stream.close();
        file_stream.clear();
        is_open = false;

        std::error_code ec;
        if (path.empty() || !std::filesystem::is_regular_file(path, ec) || ec) return false;
        const uintmax_t file_bytes = std::filesystem::file_size(path, ec);
        if (ec || file_bytes < sizeof(Mask_Cache_Header)) return false;

        file_stream.open(path, std::ios::binary);
        if (!file_stream.is_open()) return false;

        Mask_Cache_Header hdr{};
        file_stream.read(reinterpret_cast<char *>(&hdr), sizeof(hdr));
        if (!file_stream.good() ||
            hdr.magic[0] != 'C' || hdr.magic[1] != 'X' || hdr.magic[2] != 'M' || hdr.magic[3] != 'K' ||
            hdr.version != 1 || hdr.mask_h == 0 || hdr.mask_w == 0)
        {
            file_stream.close();
            return false;
        }

        const uint64_t hw = static_cast<uint64_t>(hdr.mask_h) * hdr.mask_w;
        if (file_bytes < sizeof(Mask_Cache_Header) + static_cast<uint64_t>(hdr.total_samples) * hw)
        {
            file_stream.close();
            return false;
        }
        total_samples = hdr.total_samples;
        mask_h = hdr.mask_h;
        mask_w = hdr.mask_w;
        is_open = true;
        return true;
    }

    bool isLoaded() const noexcept { return is_open; }
    size_t size() const noexcept { return total_samples; }

    Tensor getBatch320(const std::vector<size_t> &indices, Execution_Target target) const
    {
        const size_t b = indices.size();
        std::vector<float> upsampled(b * kInputHeight * kInputWidth, 0.0f);

        std::lock_guard<std::mutex> lock(io_mutex);
        if (!is_open || !file_stream.is_open())
        {
            throw std::runtime_error("Mask_Cache_Reader: Cache is not open");
        }
        const uint64_t hw = static_cast<uint64_t>(mask_h) * mask_w;
        std::vector<uint8_t> raw(static_cast<size_t>(hw));
        for (size_t i = 0; i < b; ++i)
        {
            const size_t idx = indices[i];
            if (idx >= total_samples)
            {
                throw std::out_of_range("Mask_Cache_Reader::getBatch320: sample index out of range");
            }
            const uint64_t off = sizeof(Mask_Cache_Header) + static_cast<uint64_t>(idx) * hw;
            file_stream.seekg(static_cast<std::streamoff>(off), std::ios::beg);
            file_stream.read(reinterpret_cast<char *>(raw.data()), static_cast<std::streamsize>(hw));
            if (!file_stream)
            {
                throw std::runtime_error("Mask_Cache_Reader::getBatch320: failed reading mask cache");
            }
            resampleBilinearClamped(
                raw.data(), mask_h, mask_w, 1.0f / 255.0f,
                upsampled.data() + i * kInputHeight * kInputWidth, kInputHeight, kInputWidth);
        }
        return Tensor(Shape{ b, 1, kInputHeight, kInputWidth }, std::move(upsampled), target);
    }
};

std::string findMatchingMaskCachePath(const std::string &bin_path)
{
    const std::string suffix = "_320x320.bin";
    if (!bin_path.ends_with(suffix)) return "";
    std::string cand = bin_path.substr(0, bin_path.size() - suffix.size()) + "_masks_80x80.bin";
    std::error_code ec;
    if (std::filesystem::is_regular_file(cand, ec) && !ec) return cand;
    std::string resolved = resolveInputPath(cand);
    ec.clear();
    if (!resolved.empty() && std::filesystem::is_regular_file(resolved, ec) && !ec) return resolved;
    return "";
}

void packTwoChannelBatchAugmentedInto(
    const Tensor &images,
    const Tensor &masks,
    std::span<const Sample_Augment_Transform> transforms,
    std::vector<float> &out_packed,
    std::vector<float> &warped_mask_scratch)
{
    const size_t b = images.getShape()[0];
    const size_t hw = kInputHeight * kInputWidth;
    const std::vector<float> &img_data = images.getData();
    std::vector<float> mask_data;
    if (!masks.isEmpty()) mask_data = masks.getData();

    warped_mask_scratch.resize(hw);
    out_packed.resize(b * hw * 2);
    for (size_t s = 0; s < b; ++s)
    {
        const size_t src_base = s * hw;
        const size_t dst_base = s * (hw * 2);
        const float *mask_ptr = nullptr;
        if (!mask_data.empty())
        {
            if (s < transforms.size() && !transforms[s].isSpatialIdentity())
            {
                applySpatialAugmentFloat(
                    mask_data.data() + src_base, warped_mask_scratch.data(),
                    static_cast<uint32_t>(kInputHeight), static_cast<uint32_t>(kInputWidth),
                    transforms[s], true);
                mask_ptr = warped_mask_scratch.data();
            }
            else
            {
                mask_ptr = mask_data.data() + src_base;
            }
        }
        for (size_t p = 0; p < hw; ++p)
        {
            out_packed[dst_base + p * 2 + 0] = img_data[src_base + p];
            out_packed[dst_base + p * 2 + 1] = mask_ptr ? std::clamp(mask_ptr[p], 0.0f, 1.0f) : 1.0f;
        }
    }
}

void applyCutoutOnPackedBatch(
    std::vector<float> &packed,
    size_t batch_count,
    std::mt19937 &rng,
    float cutout_prob)
{
    if (cutout_prob <= 0.0f || batch_count == 0)
    {
        return;
    }
    const size_t hw = kInputHeight * kInputWidth;
    if (packed.size() < batch_count * hw * 2)
    {
        return;
    }
    std::bernoulli_distribution apply_dist(std::clamp(cutout_prob, 0.0f, 1.0f));
    std::uniform_real_distribution<float> area_dist(0.04f, 0.12f);
    std::uniform_real_distribution<float> aspect_dist(0.5f, 2.0f);
    const float hw_f = static_cast<float>(hw);

    for (size_t s = 0; s < batch_count; ++s)
    {
        if (!apply_dist(rng))
        {
            continue;
        }
        const float target_area = area_dist(rng) * hw_f;
        const float aspect = aspect_dist(rng);
        const size_t bh = std::clamp<size_t>(
            static_cast<size_t>(std::lround(std::sqrt(target_area / aspect))), 4, kInputHeight);
        const size_t bw = std::clamp<size_t>(
            static_cast<size_t>(std::lround(std::sqrt(target_area * aspect))), 4, kInputWidth);
        std::uniform_int_distribution<size_t> y_dist(0, kInputHeight - bh);
        std::uniform_int_distribution<size_t> x_dist(0, kInputWidth - bw);
        const size_t y0 = y_dist(rng);
        const size_t x0 = x_dist(rng);
        const size_t dst_base = s * (hw * 2);

        for (size_t y = y0; y < y0 + bh; ++y)
        {
            const size_t row_off = dst_base + y * kInputWidth * 2;
            for (size_t x = x0; x < x0 + bw; ++x)
            {
                packed[row_off + x * 2 + 0] = 0.0f;
            }
        }
    }
}

Tensor createTwoChannelBatch(const Tensor &images, const Tensor &masks)
{
    std::vector<float> warped_mask;
    std::vector<float> packed;
    packTwoChannelBatchAugmentedInto(images, masks, {}, packed, warped_mask);
    return Tensor(Shape{ images.getShape()[0], kInputHeight, kInputWidth, 2 }, std::move(packed), images.getExecutionTarget());
}

Tensor flipHorizontal(const Tensor &input)
{
    const Execution_Target target = input.getExecutionTarget();
    const Shape s = input.getShape();
    if (s.getRank() < 4 || s[1] != kInputHeight || s[2] != kInputWidth) return input;
    const std::vector<float> &src = input.getData();
    std::vector<float> dst(src.size());
    const size_t b = s[0], h = s[1], w = s[2], c = s[3];
    for (size_t bi = 0; bi < b; ++bi)
    {
        for (size_t y = 0; y < h; ++y)
        {
            for (size_t x = 0; x < w; ++x)
            {
                const size_t sx = w - 1 - x;
                for (size_t ch = 0; ch < c; ++ch)
                {
                    dst[((bi * h + y) * w + x) * c + ch] = src[((bi * h + y) * w + sx) * c + ch];
                }
            }
        }
    }
    return Tensor(s, std::move(dst), target);
}

Dataset_Index loadOrBuildDatasetIndex(const std::string &bin_path, const CheXpert_Dataset &dataset, Uncertainty_Policy policy)
{
    Dataset_Index index;
    const size_t total = dataset.size();
    if (total == 0) return index;

    std::error_code ec;
    const uint64_t bin_size = std::filesystem::file_size(bin_path, ec);
    const std::string cache_path = std::filesystem::path(bin_path).replace_extension(".idx").string();

    if (std::filesystem::is_regular_file(cache_path, ec))
    {
        std::ifstream in(cache_path, std::ios::binary);
        Index_Cache_Header hdr{};
        if (in.is_open() && in.read(reinterpret_cast<char *>(&hdr), sizeof(hdr)) &&
            hdr.magic[0] == 'C' && hdr.magic[1] == 'X' && hdr.magic[2] == 'P' && hdr.magic[3] == '2' &&
            hdr.uncertainty_policy == static_cast<uint32_t>(policy) &&
            (bin_size == 0 || hdr.bin_file_size == bin_size) &&
            hdr.total_samples == total && hdr.num_classes == 10)
        {
            auto readVec = [&](std::vector<size_t> &dst, uint32_t count) -> bool {
                dst.clear();
                if (count == 0) return true;
                std::vector<uint32_t> tmp(count);
                if (!in.read(reinterpret_cast<char *>(tmp.data()), static_cast<std::streamsize>(count * sizeof(uint32_t)))) return false;
                dst.assign(tmp.begin(), tmp.end());
                return true;
            };
            bool ok = readVec(index.pos_indices, hdr.num_pos) && readVec(index.neg_indices, hdr.num_neg);
            for (size_t c = 0; c < 10 && ok; ++c) ok = readVec(index.class_pos_indices[c], hdr.class_pos_counts[c]);
            if (ok)
            {
                Logger::info(std::format("  [INDEX] Loaded dataset index cache: {}", cache_path), Log_Feature::DATASET_IO, true);
                return index;
            }
            index = {};
        }
    }

    Logger::info(std::format("  [INDEX] Building class index across {} samples...", total), Log_Feature::DATASET_IO, true);
    const size_t scan_bs = 128;
    for (size_t start = 0; start < total; start += scan_bs)
    {
        const size_t count = std::min(scan_bs, total - start);
        auto [imgs, lbls] = dataset.getBatch(start, count, policy, true, Execution_Target::CPU);
        const auto &ld = lbls.getData();
        for (size_t i = 0; i < count; ++i)
        {
            bool any_pos = false;
            for (size_t c = 0; c < 10; ++c)
            {
                if (ld[i * 10 + c] >= 0.5f)
                {
                    any_pos = true;
                    index.class_pos_indices[c].push_back(start + i);
                }
            }
            if (any_pos) index.pos_indices.push_back(start + i);
            else index.neg_indices.push_back(start + i);
        }
    }
    return index;
}

class ResNet34d_Async_Pipeline final : public Async_Data_Pipeline
{
private:
    const CheXpert_Dataset &dataset;
    const Mask_Cache_Reader &mask_cache;
    const Dataset_Index &dataset_index;
    Sampling_Mode sampling_mode;
    Uncertainty_Policy uncertainty_policy;
    bool enable_augment;
    float cutout_prob = 0.25f;
    float label_smoothing = 0.0f;
    bool train_label_hierarchy = false;
    const std::vector<float> *pseudo_probs = nullptr;
    size_t max_batch_size;

    size_t total_train = 0;
    size_t num_batches = 0;
    const std::vector<size_t> *epoch_shuffle_indices = nullptr;
    std::vector<size_t> valid_elems_per_step;

    std::mt19937 rng;
    std::vector<size_t> batch_indices_scratch;
    std::vector<Sample_Augment_Transform> batch_transforms_scratch;
    std::vector<float> warped_mask_scratch;

protected:
    void prepareBatchHost(size_t batch_step, std::vector<float> &output_inputs, std::vector<float> &output_targets) override
    {
        if (batch_step >= num_batches || total_train == 0) return;
        const size_t start_idx = batch_step * max_batch_size;
        const size_t cur_batch = std::min(max_batch_size, total_train - start_idx);

        batch_indices_scratch.clear();
        batch_indices_scratch.reserve(cur_batch);

        if (sampling_mode == Sampling_Mode::BALANCED_CLASS)
        {
            std::uniform_int_distribution<size_t> global_dist(0, total_train - 1);
            std::uniform_int_distribution<size_t> pos_dist(0, dataset_index.pos_indices.empty() ? 0 : dataset_index.pos_indices.size() - 1);
            std::uniform_int_distribution<size_t> neg_dist(0, dataset_index.neg_indices.empty() ? 0 : dataset_index.neg_indices.size() - 1);
            std::uniform_int_distribution<size_t> class_choice_dist(0, 9);
            std::bernoulli_distribution rare_choice(0.5);

            const size_t num_pos = cur_batch / 2;
            const size_t num_neg = cur_batch - num_pos;
            for (size_t i = 0; i < num_pos; ++i)
            {
                if (rare_choice(rng))
                {
                    const size_t c = class_choice_dist(rng);
                    if (!dataset_index.class_pos_indices[c].empty())
                    {
                        std::uniform_int_distribution<size_t> c_dist(0, dataset_index.class_pos_indices[c].size() - 1);
                        batch_indices_scratch.push_back(dataset_index.class_pos_indices[c][c_dist(rng)]);
                        continue;
                    }
                }
                batch_indices_scratch.push_back(
                    !dataset_index.pos_indices.empty() ? dataset_index.pos_indices[pos_dist(rng)] : global_dist(rng));
            }
            for (size_t i = 0; i < num_neg; ++i)
            {
                batch_indices_scratch.push_back(
                    !dataset_index.neg_indices.empty() ? dataset_index.neg_indices[neg_dist(rng)] : global_dist(rng));
            }
            std::shuffle(batch_indices_scratch.begin(), batch_indices_scratch.end(), rng);
        }
        else
        {
            for (size_t i = 0; i < cur_batch; ++i)
            {
                const size_t idx = (epoch_shuffle_indices && start_idx + i < epoch_shuffle_indices->size())
                    ? (*epoch_shuffle_indices)[start_idx + i]
                    : (start_idx + i);
                batch_indices_scratch.push_back(idx);
            }
        }

        const Uncertainty_Policy eff_policy = (pseudo_probs != nullptr) ? Uncertainty_Policy::RAW : uncertainty_policy;
        auto [imgs_cpu, lbls_cpu] = dataset.getBatchByIndices(
            batch_indices_scratch, eff_policy, true, enable_augment, Execution_Target::CPU, &batch_transforms_scratch);
        Tensor masks_cpu = mask_cache.isLoaded()
            ? mask_cache.getBatch320(batch_indices_scratch, Execution_Target::CPU)
            : Tensor();
        packTwoChannelBatchAugmentedInto(imgs_cpu, masks_cpu, batch_transforms_scratch, output_inputs, warped_mask_scratch);
        if (enable_augment && cutout_prob > 0.0f)
        {
            applyCutoutOnPackedBatch(output_inputs, cur_batch, rng, cutout_prob);
        }
        const auto &lbl = lbls_cpu.getData();
        output_targets.assign(lbl.begin(), lbl.end());
        if (pseudo_probs != nullptr)
        {
            for (size_t s = 0; s < cur_batch; ++s)
            {
                const size_t idx = batch_indices_scratch[s];
                const size_t row_off = s * kNumClasses;
                const size_t src_off = idx * kNumClasses;
                for (size_t c = 0; c < kNumClasses; ++c)
                {
                    float y = output_targets[row_off + c];
                    if (!std::isfinite(y))
                    {
                        output_targets[row_off + c] = 0.0f;
                    }
                    else if (y == -1.0f && (src_off + c) < pseudo_probs->size())
                    {
                        output_targets[row_off + c] = std::clamp((*pseudo_probs)[src_off + c], 0.05f, 0.95f);
                    }
                }
            }
        }
        if (train_label_hierarchy)
        {
            for (size_t s = 0; s < cur_batch; ++s)
            {
                const size_t row_off = s * kNumClasses;
                const float y_cardio = output_targets[row_off + 1];
                if (std::isfinite(y_cardio) && y_cardio >= 0.5f)
                {
                    const float y_ecm = output_targets[row_off + 0];
                    const float base_ecm = (std::isfinite(y_ecm) && y_ecm >= 0.0f) ? y_ecm : 0.0f;
                    output_targets[row_off + 0] = std::max(base_ecm, y_cardio);
                }
                float max_child = -1.0f;
                for (const size_t cc : { size_t(2), size_t(4), size_t(5), size_t(6) })
                {
                    const float yc = output_targets[row_off + cc];
                    if (std::isfinite(yc) && yc >= 0.0f)
                    {
                        max_child = std::max(max_child, yc);
                    }
                }
                if (max_child >= 0.5f)
                {
                    const float y_op = output_targets[row_off + 3];
                    const float base_op = (std::isfinite(y_op) && y_op >= 0.0f) ? y_op : 0.0f;
                    output_targets[row_off + 3] = std::max(base_op, max_child);
                }
            }
        }
        if (label_smoothing > 0.0f)
        {
            for (float &y : output_targets)
            {
                if (std::isfinite(y) && y >= 0.0f)
                {
                    y = y * (1.0f - label_smoothing) + 0.5f * label_smoothing;
                }
            }
        }
        size_t valid_cnt = 0;
        for (float y : output_targets)
        {
            if (y >= 0.0f && !std::isnan(y))
            {
                ++valid_cnt;
            }
        }
        if (batch_step < valid_elems_per_step.size())
        {
            valid_elems_per_step[batch_step] = valid_cnt;
        }
    }

public:
    ResNet34d_Async_Pipeline(
        const CheXpert_Dataset &ds,
        const Mask_Cache_Reader &mc,
        const Dataset_Index &idx,
        Sampling_Mode mode,
        Uncertainty_Policy policy,
        bool augment,
        float cut_prob,
        float lbl_smooth,
        bool label_hier,
        const std::vector<float> *p_probs,
        size_t bs,
        Execution_Target target)
        : Async_Data_Pipeline(target),
          dataset(ds), mask_cache(mc), dataset_index(idx),
          sampling_mode(mode), uncertainty_policy(policy),
          enable_augment(augment), cutout_prob(cut_prob),
          label_smoothing(lbl_smooth), train_label_hierarchy(label_hier), pseudo_probs(p_probs),
          max_batch_size(bs), rng(std::random_device{}()) {}

    ~ResNet34d_Async_Pipeline() override { stop(); }

    void configureEpoch(size_t n_train, size_t n_batches, const std::vector<size_t> *shuffle_idx)
    {
        total_train = n_train;
        num_batches = n_batches;
        epoch_shuffle_indices = shuffle_idx;
        valid_elems_per_step.assign(n_batches, 0);
    }

    size_t getValidElemCount(size_t batch_step) const noexcept
    {
        return (batch_step < valid_elems_per_step.size()) ? valid_elems_per_step[batch_step] : 0;
    }

    size_t getBatchSize() const override { return max_batch_size; }
};

void syncAndCleanGpu()
{
    device::executePendingTransfers();
    device::waitIdle();
    device::collectGarbage(false);
    device::reclaimEmptyVram(true);
}

void configureAdam(
    Neural_Network &net,
    float lr,
    float min_lr,
    size_t epochs,
    float wd,
    bool recreate,
    float max_grad_norm,
    const std::vector<float> &lr_scales)
{
    auto &sched = net.setLearningRate<Cosine_Annealing>(lr, min_lr, static_cast<int>(std::max<size_t>(epochs, 1)));
    auto no_decay_vec = net.getNoDecayParameters();
    std::unordered_set<const Tensor *> no_decay_set(no_decay_vec.begin(), no_decay_vec.end());

    std::unordered_map<const Tensor *, float> scale_map;
    if (lr_scales.size() == 5 && !net.getLayers().empty())
    {
        if (auto *bb = dynamic_cast<Multi_Scale_ResNet34D_Layer *>(net.getLayers()[0].get()))
        {
            for (const auto &[p, g_id] : bb->getParameterStageGroups())
            {
                if (p && g_id < 4)
                {
                    scale_map[p] = lr_scales[g_id];
                }
            }
        }
        for (size_t li = 1; li < net.getLayers().size(); ++li)
        {
            if (!net.getLayers()[li])
            {
                continue;
            }
            for (const auto &[p, g] : net.getLayers()[li]->getParametersAndGradients())
            {
                (void)g;
                if (p)
                {
                    scale_map[p] = lr_scales[4];
                }
            }
        }
    }

    if (recreate || !net.getTrainingContext().hasOptimizer())
    {
        auto &opt = net.setOptimizer<Adam_Optimizer>(sched, 0.9f, 0.999f, 1e-8f, max_grad_norm, wd);
        opt.setNoDecayParameters(std::move(no_decay_set));
        opt.setParameterLrScales(std::move(scale_map));
        return;
    }
    if (auto *adam = dynamic_cast<Adam_Optimizer *>(&net.getTrainingContext().getOptimizer()))
    {
        adam->setLearningRate(lr);
        adam->setLearningRateScheduler(&sched);
        adam->setWeightDecay(wd);
        adam->setMaxGradient(max_grad_norm);
        adam->setNoDecayParameters(std::move(no_decay_set));
        adam->setParameterLrScales(std::move(scale_map));
    }
}

struct Swa_Accumulator
{
    std::vector<std::vector<double>> param_sums;
    std::vector<std::vector<double>> state_sums;
    size_t count = 0;

    void reset() noexcept
    {
        param_sums.clear();
        state_sums.clear();
        count = 0;
    }

    void accumulate(Neural_Network &net)
    {
        auto params = net.getParametersAndGradients();
        auto states = net.getStateTensors();
        if (count == 0)
        {
            param_sums.resize(params.size());
            for (size_t i = 0; i < params.size(); ++i)
            {
                if (params[i].first)
                {
                    param_sums[i].assign(params[i].first->getTotalElements(), 0.0);
                }
            }
            state_sums.resize(states.size());
            for (size_t i = 0; i < states.size(); ++i)
            {
                if (states[i])
                {
                    state_sums[i].assign(states[i]->getTotalElements(), 0.0);
                }
            }
        }
        if (params.size() != param_sums.size() || states.size() != state_sums.size())
        {
            throw std::runtime_error("Swa_Accumulator::accumulate: Parameter or state count mismatch");
        }
        for (size_t i = 0; i < params.size(); ++i)
        {
            if (!params[i].first)
            {
                continue;
            }
            const std::vector<float> vals = params[i].first->getData();
            if (vals.size() != param_sums[i].size())
            {
                throw std::runtime_error("Swa_Accumulator::accumulate: Parameter element count mismatch");
            }
            for (size_t j = 0; j < vals.size(); ++j)
            {
                param_sums[i][j] += static_cast<double>(vals[j]);
            }
        }
        for (size_t i = 0; i < states.size(); ++i)
        {
            if (!states[i])
            {
                continue;
            }
            const std::vector<float> vals = states[i]->getData();
            if (vals.size() != state_sums[i].size())
            {
                throw std::runtime_error("Swa_Accumulator::accumulate: State element count mismatch");
            }
            for (size_t j = 0; j < vals.size(); ++j)
            {
                state_sums[i][j] += static_cast<double>(vals[j]);
            }
        }
        ++count;
    }

    void applyTo(Neural_Network &net) const
    {
        if (count == 0)
        {
            return;
        }
        const double inv_n = 1.0 / static_cast<double>(count);
        auto params = net.getParametersAndGradients();
        auto states = net.getStateTensors();
        if (params.size() != param_sums.size() || states.size() != state_sums.size())
        {
            throw std::runtime_error("Swa_Accumulator::applyTo: Parameter or state count mismatch");
        }
        for (size_t i = 0; i < params.size(); ++i)
        {
            if (!params[i].first)
            {
                continue;
            }
            std::vector<float> avg(param_sums[i].size());
            for (size_t j = 0; j < avg.size(); ++j)
            {
                avg[j] = static_cast<float>(param_sums[i][j] * inv_n);
            }
            params[i].first->uploadData(avg);
        }
        for (size_t i = 0; i < states.size(); ++i)
        {
            if (!states[i])
            {
                continue;
            }
            std::vector<float> avg(state_sums[i].size());
            for (size_t j = 0; j < avg.size(); ++j)
            {
                avg[j] = static_cast<float>(state_sums[i][j] * inv_n);
            }
            states[i]->uploadData(avg);
        }
        net.invalidateLayerWeightCaches();
    }
};

std::vector<float> computePseudoLabels(
    Neural_Network &teacher,
    const CheXpert_Dataset &train_ds,
    const Mask_Cache_Reader &train_masks,
    size_t total_train,
    size_t batch_size)
{
    std::vector<float> probs_out(total_train * kNumClasses, 0.5f);
    if (total_train == 0)
    {
        return probs_out;
    }
    const Execution_Target target = teacher.getExecutionTarget();
    const bool prev_train = teacher.isTrainingMode();
    teacher.setTrainingMode(false);

    const size_t eval_bs = std::clamp<size_t>(batch_size, 1, 32);
    const size_t batches = (total_train + eval_bs - 1) / eval_bs;
    std::vector<float> packed;
    std::vector<float> warped_mask;

    Logger::info(std::format("  [SELF-TRAIN] Generating pseudo-labels across {} samples ({} batches)...", total_train, batches),
                 Log_Feature::DATASET_IO, true);

    for (size_t b = 0; b < batches; ++b)
    {
        const size_t start = b * eval_bs;
        const size_t cur_b = std::min(eval_bs, total_train - start);
        auto [imgs, lbls] = train_ds.getBatch(start, cur_b, Uncertainty_Policy::RAW, true, Execution_Target::CPU);
        (void)lbls;
        Tensor masks;
        if (train_masks.isLoaded() && train_masks.size() == train_ds.size())
        {
            std::vector<size_t> idxs(cur_b);
            std::iota(idxs.begin(), idxs.end(), start);
            masks = train_masks.getBatch320(idxs, Execution_Target::CPU);
        }
        packTwoChannelBatchAugmentedInto(imgs, masks, {}, packed, warped_mask);
        Tensor x(Shape{ cur_b, kInputHeight, kInputWidth, kInputChannels }, packed, target);
        Tensor probs = teacher.forward(x).sigmoid();
        device::synchronize();
        const auto &pd = probs.getData();
        const size_t copy_n = std::min(pd.size(), cur_b * kNumClasses);
        for (size_t i = 0; i < copy_n; ++i)
        {
            const float p = pd[i];
            probs_out[start * kNumClasses + i] = std::isfinite(p) ? std::clamp(p, 0.0f, 1.0f) : 0.5f;
        }
        teacher.reset();
        if ((b + 1) % 100 == 0 || b + 1 == batches)
        {
            if ((b + 1) % 500 == 0)
            {
                syncAndCleanGpu();
            }
            std::cout << std::format("  [SELF-TRAIN] [{:5d}/{:5d}] ({:5.1f}%)\r", b + 1, batches, 100.0 * (b + 1) / batches) << std::flush;
        }
    }
    std::cout << "\n";
    syncAndCleanGpu();
    teacher.setTrainingMode(prev_train);
    return probs_out;
}

struct Val_Result
{
    float mean_loss = 0.0f;
    float mean_accuracy = 0.0f;
    float macro_auc = 0.0f;
    float reliable_macro_auc = 0.0f;
    size_t reliable_count = 0;
    std::array<float, 10> aucs{};
    std::array<size_t, 10> pos_counts{};
    std::array<float, 10> best_thresholds{};
};

Val_Result evaluateModel(
    Neural_Network &net,
    const CheXpert_Dataset &val_ds,
    const Mask_Cache_Reader &val_masks,
    size_t max_samples,
    size_t batch_size,
    bool enable_tta)
{
    Val_Result out{};
    const Execution_Target target = net.getExecutionTarget();
    const bool prev_train = net.isTrainingMode();
    net.setTrainingMode(false);

    const size_t total_val = (max_samples > 0) ? std::min(max_samples, val_ds.size()) : val_ds.size();
    if (total_val == 0)
    {
        net.setTrainingMode(prev_train);
        return out;
    }

    const size_t eval_bs = std::clamp<size_t>(batch_size, 1, 16);
    const size_t batches = (total_val + eval_bs - 1) / eval_bs;
    const bool has_cost = net.getTrainingContext().hasCostFunction();

    std::array<std::vector<float>, 10> scores, labels;
    double loss_sum = 0.0;
    size_t loss_elems = 0;
    size_t correct = 0;
    size_t total_elems = 0;

    for (size_t b = 0; b < batches; ++b)
    {
        const size_t start = b * eval_bs;
        const size_t cur_b = std::min(eval_bs, total_val - start);
        auto [imgs, lbls] = val_ds.getBatch(start, cur_b, Uncertainty_Policy::U_ZEROS, true, target);
        Tensor masks;
        if (val_masks.isLoaded() && val_masks.size() == val_ds.size())
        {
            std::vector<size_t> idxs(cur_b);
            std::iota(idxs.begin(), idxs.end(), start);
            masks = val_masks.getBatch320(idxs, target);
        }
        Tensor x = createTwoChannelBatch(imgs, masks);
        Tensor logits = net.forward(x);
        Tensor probs = logits.sigmoid();
        device::synchronize();

        if (has_cost)
        {
            float bl = net.getTrainingContext().getCostFunction().computeLoss(probs, lbls);
            if (std::isfinite(bl))
            {
                loss_sum += static_cast<double>(bl) * static_cast<double>(cur_b * 10);
                loss_elems += cur_b * 10;
            }
        }

        std::vector<float> p_data = probs.getData();
        if (enable_tta)
        {
            net.reset();
            Tensor x_flip = flipHorizontal(x);
            Tensor f_probs = net.forward(x_flip).sigmoid();
            device::synchronize();
            const auto &fp = f_probs.getData();
            for (size_t i = 0; i < p_data.size() && i < fp.size(); ++i)
            {
                p_data[i] = 0.5f * (p_data[i] + fp[i]);
            }
        }

        const auto &y_data = lbls.getData();
        for (size_t i = 0; i < cur_b * 10 && i < p_data.size() && i < y_data.size(); ++i)
        {
            const size_t c = i % 10;
            const float p = std::isfinite(p_data[i]) ? std::clamp(p_data[i], 0.0f, 1.0f) : 0.0f;
            const float y = std::isfinite(y_data[i]) ? y_data[i] : 0.0f;
            scores[c].push_back(p);
            labels[c].push_back(y);
            if ((p >= 0.5f) == (y >= 0.5f)) ++correct;
            ++total_elems;
        }
        net.reset();
        if ((b + 1) % 10 == 0 || b + 1 == batches) syncAndCleanGpu();
    }

    out.mean_loss = (loss_elems > 0) ? static_cast<float>(loss_sum / loss_elems) : 0.0f;
    out.mean_accuracy = (total_elems > 0) ? (100.0f * correct / total_elems) : 0.0f;

    double sum_auc = 0.0;
    double sum_rel_auc = 0.0;
    for (size_t c = 0; c < 10; ++c)
    {
        size_t pos_n = 0;
        for (float y : labels[c])
        {
            if (y >= 0.5f) ++pos_n;
        }
        out.pos_counts[c] = pos_n;
        const float auc = static_cast<float>(Evaluator::computeAUROC(scores[c], labels[c]));
        out.aucs[c] = auc;
        sum_auc += auc;
        if (pos_n >= kMinReliableValPos)
        {
            sum_rel_auc += auc;
            ++out.reliable_count;
        }
        out.best_thresholds[c] = 0.5f;
    }
    out.macro_auc = static_cast<float>(sum_auc / 10.0);
    out.reliable_macro_auc = (out.reliable_count > 0) ? static_cast<float>(sum_rel_auc / out.reliable_count) : out.macro_auc;

    net.setTrainingMode(prev_train);
    net.reset();
    return out;
}

void configureLossScaler(Neural_Network &net, Execution_Target target, float init_scale, float max_scale)
{
    if (target != Execution_Target::VULKAN_GPU)
    {
        return;
    }
    const float safe_init = std::max(init_scale, 1.0f);
    const float safe_max = std::max(max_scale, safe_init);
    net.setLossScaler(Loss_Scaler(safe_init, 2.0f, 0.5f, 500u, true, safe_max, 1.0f));
}

std::unique_ptr<Neural_Network> buildResNet34dCsraNetwork(
    Execution_Target target,
    float lambda_csra,
    float init_loss_scale,
    float max_loss_scale,
    float asl_gamma_pos,
    float asl_gamma_neg,
    float asl_clip_margin)
{
    auto net = std::make_unique<Neural_Network>(target);
    auto backbone = std::make_unique<Multi_Scale_ResNet34D_Layer>(
        static_cast<uint32_t>(kInputHeight), static_cast<uint32_t>(kInputWidth),
        static_cast<uint32_t>(kInputChannels), target, true, true);
    const std::vector<uint32_t> scale_channels = {
        Multi_Scale_ResNet34D_Layer::STAGE2_CHANNELS,
        Multi_Scale_ResNet34D_Layer::STAGE3_CHANNELS,
        Multi_Scale_ResNet34D_Layer::STAGE4_CHANNELS
    };
    const std::vector<uint32_t> scale_heights = {
        backbone->getStage2Height(),
        backbone->getStage3Height(),
        backbone->getStage4Height()
    };
    const std::vector<uint32_t> scale_widths = {
        backbone->getStage2Width(),
        backbone->getStage3Width(),
        backbone->getStage4Width()
    };
    net->addLayer(std::move(backbone));
    net->addLayer<Csra_Head_Layer>(scale_channels, 10u, scale_heights, scale_widths, lambda_csra, 0.30f, target, Data_Type::FLOAT32);

    if (target == Execution_Target::VULKAN_GPU)
    {
        configureLossScaler(*net, target, init_loss_scale, max_loss_scale);
        net->enableMixedPrecision(true);
        net->enableStaticGraph(false);
        net->enableCooperativeMatrix(true);
    }
    net->setCostFunction<Asl_Cost>(asl_gamma_pos, asl_gamma_neg, asl_clip_margin, 1e-7f, target);
    return net;
}

void printUsage()
{
    std::cout << "=== CheXpert Pretrained ResNet-34D + Multi-Scale CSRA (VulkanML) ===\n"
              << "Usage: train_chexpert_resnet34d [options]\n"
              << "Options:\n"
              << "  --pretrained <path>       Load timm resnet34d.safetensors ImageNet weights\n"
              << "  --resume <path>           Resume from .nnck checkpoint or .bin weights\n"
              << "  --eval-only               Run validation only (requires --resume or --pretrained)\n"
              << "  --train-bin <path>        Train binary (default: data/chexpert_train_320x320.bin)\n"
              << "  --mask-cache <path>       Precomputed 80x80 train mask cache binary\n"
              << "  --val-bin <path>          Val binary (default: data/chexpert_val_internal_320x320.bin)\n"
              << "  --out-dir <dir>           Output directory (default: output/chexpert_resnet34d)\n"
              << "  --epochs <N>              Epochs to train (default: 8)\n"
              << "  --freeze-epochs <N>       Freeze backbone epochs (default: 2 with --pretrained, else 0)\n"
              << "  --batch-size <N>          Physical batch size (default: 32)\n"
              << "  --accum-steps <N>         Gradient accumulation steps (default: 4)\n"
              << "  --lr <val>                Initial learning rate (default: 2e-4)\n"
              << "  --unfreeze-lr <val>       Phase 2 unfreeze learning rate (default: 5e-5)\n"
              << "  --lr-scales <s0,s1,s2,s3,h> Discriminative LR multipliers (stem+st1,st2,st3,st4,head)\n"
              << "  --weight-decay <val>      AdamW weight decay (default: 1e-4)\n"
              << "  --loss-scale <val>        Initial FP16 dynamic loss scale, 1=off (default: 1024)\n"
              << "  --asl-gamma-pos <val>     ASL positive focusing gamma (default: 0.0)\n"
              << "  --asl-gamma-neg <val>     ASL negative focusing gamma (default: 2.0)\n"
              << "  --asl-clip-margin <val>   ASL probability shift margin (default: 0.05)\n"
              << "  --label-smoothing <val>   Symmetric binary label smoothing eps (default: 0.0)\n"
              << "  --train-label-hierarchy   Propagate positive child pathologies to parent classes\n"
              << "  --self-train-uncertain    Replace -1 uncertain labels with teacher probabilities\n"
              << "  --pseudo-teacher <path>   Optional teacher checkpoint for --self-train-uncertain\n"
              << "  --swa-start <N>           Start uniform weight averaging (SWA) at run epoch N (0=off)\n"
              << "  --soup-checkpoints <list> Comma-separated .nnck checkpoints to average offline\n"
              << "  --soup-out <path>         Output .nnck path for --soup-checkpoints\n"
              << "  --csra-lambda <val>       CSRA spatial attention lambda (default: 0.5)\n"
              << "  --uncertainty <policy>    u-selective (default) | u-soft | u-stanford | u-zeros | u-ones\n"
              << "  --ema-decay <val>         GPU Weight EMA max decay, 0=off (default: 0.992)\n"
              << "  --cutout-prob <val>       Image-channel Cutout probability, 0=off (default: 0.25)\n"
              << "  --warmup-frac <val>       Linear LR warmup fraction on unfreeze epoch (default: 0.25)\n"
              << "  --max-train <N>           Max train samples/epoch, 0=all (default: 180000)\n"
              << "  --max-val <N>             Max val samples, 0=all (default: 0)\n"
              << "  --sampling <mode>         balanced | shuffle (default: balanced)\n"
              << "  --no-augment              Disable training image-mask augmentation\n"
              << "  --no-tta                  Disable validation Horizontal-Flip TTA\n"
              << "  --reset-optimizer         Reset Adam moments and schedule when resuming\n"
              << "  --cpu                     Run on CPU instead of Vulkan GPU\n"
              << "  -h, --help                Show this help\n";
}

Run_Args parseCliArgs(int argc, char **argv)
{
    Run_Args args;
    for (int i = 1; i < argc; ++i)
    {
        const std::string arg = argv[i];
        auto needVal = [&](const char *flag) -> std::string {
            if (i + 1 >= argc) throw std::invalid_argument(std::string("Missing value for ") + flag);
            return argv[++i];
        };
        if (arg == "-h" || arg == "--help") { args.show_help = true; return args; }
        else if (arg == "--pretrained") args.pretrained_safetensors = needVal("--pretrained");
        else if (arg == "--resume") args.resume_path = needVal("--resume");
        else if (arg == "--eval-only") args.eval_only = true;
        else if (arg == "--train-bin") args.train_bin = needVal("--train-bin");
        else if (arg == "--mask-cache") args.mask_cache_bin = needVal("--mask-cache");
        else if (arg == "--val-bin") args.val_bin = needVal("--val-bin");
        else if (arg == "--out-dir") args.output_dir = needVal("--out-dir");
        else if (arg == "--epochs") args.epochs = static_cast<size_t>(std::stoull(needVal("--epochs")));
        else if (arg == "--freeze-epochs") { args.freeze_epochs = static_cast<size_t>(std::stoull(needVal("--freeze-epochs"))); args.freeze_specified = true; }
        else if (arg == "--batch-size") args.batch_size = static_cast<size_t>(std::stoull(needVal("--batch-size")));
        else if (arg == "--accum-steps") args.accum_steps = static_cast<size_t>(std::stoull(needVal("--accum-steps")));
        else if (arg == "--lr") { args.lr = std::stof(needVal("--lr")); args.lr_specified = true; }
        else if (arg == "--unfreeze-lr")
        {
            args.unfreeze_lr = std::stof(needVal("--unfreeze-lr"));
            if (!std::isfinite(args.unfreeze_lr) || args.unfreeze_lr <= 0.0f)
            {
                throw std::invalid_argument("--unfreeze-lr must be finite and > 0");
            }
            args.unfreeze_lr_specified = true;
        }
        else if (arg == "--weight-decay") args.weight_decay = std::stof(needVal("--weight-decay"));
        else if (arg == "--loss-scale")
        {
            const float val = std::stof(needVal("--loss-scale"));
            if (!std::isfinite(val) || val < 1.0f || val > 65536.0f)
            {
                throw std::invalid_argument("--loss-scale must be finite and in [1.0, 65536.0]");
            }
            args.loss_scale = val;
            args.max_loss_scale = (val <= 1.0f) ? 1.0f : std::max(val, 4096.0f);
        }
        else if (arg == "--lr-scales")
        {
            const std::string raw = needVal("--lr-scales");
            args.lr_scales.clear();
            size_t pos = 0;
            while (pos < raw.size())
            {
                const size_t comma = raw.find(',', pos);
                const std::string tok = (comma == std::string::npos) ? raw.substr(pos) : raw.substr(pos, comma - pos);
                if (!tok.empty())
                {
                    const float s = std::stof(tok);
                    if (!std::isfinite(s) || s < 0.0f)
                    {
                        throw std::invalid_argument("--lr-scales values must be finite and >= 0");
                    }
                    args.lr_scales.push_back(s);
                }
                if (comma == std::string::npos) break;
                pos = comma + 1;
            }
            if (args.lr_scales.size() != 5)
            {
                throw std::invalid_argument("--lr-scales requires exactly 5 comma-separated multipliers (s0,s1,s2,s3,head)");
            }
        }
        else if (arg == "--asl-gamma-pos")
        {
            const float val = std::stof(needVal("--asl-gamma-pos"));
            if (!std::isfinite(val) || val < 0.0f) throw std::invalid_argument("--asl-gamma-pos must be finite and >= 0");
            args.asl_gamma_pos = val;
            args.asl_specified = true;
        }
        else if (arg == "--asl-gamma-neg")
        {
            const float val = std::stof(needVal("--asl-gamma-neg"));
            if (!std::isfinite(val) || val < 0.0f) throw std::invalid_argument("--asl-gamma-neg must be finite and >= 0");
            args.asl_gamma_neg = val;
            args.asl_specified = true;
        }
        else if (arg == "--asl-clip-margin")
        {
            const float val = std::stof(needVal("--asl-clip-margin"));
            if (!std::isfinite(val) || val < 0.0f || val >= 1.0f) throw std::invalid_argument("--asl-clip-margin must be in [0, 1)");
            args.asl_clip_margin = val;
            args.asl_specified = true;
        }
        else if (arg == "--label-smoothing")
        {
            const float val = std::stof(needVal("--label-smoothing"));
            if (!std::isfinite(val) || val < 0.0f || val >= 0.5f) throw std::invalid_argument("--label-smoothing must be in [0.0, 0.5)");
            args.label_smoothing = val;
        }
        else if (arg == "--train-label-hierarchy") args.train_label_hierarchy = true;
        else if (arg == "--self-train-uncertain") args.self_train_uncertain = true;
        else if (arg == "--pseudo-teacher") args.pseudo_teacher_path = needVal("--pseudo-teacher");
        else if (arg == "--swa-start") args.swa_start = static_cast<size_t>(std::stoull(needVal("--swa-start")));
        else if (arg == "--soup-checkpoints")
        {
            const std::string raw = needVal("--soup-checkpoints");
            args.soup_checkpoints.clear();
            size_t pos = 0;
            while (pos < raw.size())
            {
                const size_t comma = raw.find(',', pos);
                const std::string tok = (comma == std::string::npos) ? raw.substr(pos) : raw.substr(pos, comma - pos);
                if (!tok.empty()) args.soup_checkpoints.push_back(tok);
                if (comma == std::string::npos) break;
                pos = comma + 1;
            }
        }
        else if (arg == "--soup-out") args.soup_out = needVal("--soup-out");
        else if (arg == "--csra-lambda") args.csra_lambda = std::stof(needVal("--csra-lambda"));
        else if (arg == "--uncertainty")
        {
            const std::string pol = needVal("--uncertainty");
            if (pol == "u-selective" || pol == "selective") args.uncertainty_policy = Uncertainty_Policy::U_IGNORE_SELECTIVE;
            else if (pol == "u-soft" || pol == "soft") args.uncertainty_policy = Uncertainty_Policy::U_SOFT_MULTI_LABEL;
            else if (pol == "u-stanford" || pol == "stanford") args.uncertainty_policy = Uncertainty_Policy::U_STANFORD;
            else if (pol == "u-zeros" || pol == "zeros") args.uncertainty_policy = Uncertainty_Policy::U_ZEROS;
            else if (pol == "u-ones" || pol == "ones") args.uncertainty_policy = Uncertainty_Policy::U_ONES;
            else throw std::invalid_argument("Unknown --uncertainty policy: " + pol);
        }
        else if (arg == "--ema-decay")
        {
            const float val = std::stof(needVal("--ema-decay"));
            if (!std::isfinite(val) || val < 0.0f || val > 1.0f)
            {
                throw std::invalid_argument("--ema-decay must be in [0.0, 1.0]");
            }
            args.enable_ema = (val > 0.0f);
            args.ema_decay = val;
        }
        else if (arg == "--cutout-prob")
        {
            const float val = std::stof(needVal("--cutout-prob"));
            if (!std::isfinite(val) || val < 0.0f || val > 1.0f)
            {
                throw std::invalid_argument("--cutout-prob must be in [0.0, 1.0]");
            }
            args.cutout_prob = val;
        }
        else if (arg == "--warmup-frac")
        {
            const float val = std::stof(needVal("--warmup-frac"));
            if (!std::isfinite(val) || val < 0.0f || val > 1.0f)
            {
                throw std::invalid_argument("--warmup-frac must be in [0.0, 1.0]");
            }
            args.warmup_frac = val;
        }
        else if (arg == "--max-train") args.max_train_samples = static_cast<size_t>(std::stoull(needVal("--max-train")));
        else if (arg == "--max-val") args.max_val_samples = static_cast<size_t>(std::stoull(needVal("--max-val")));
        else if (arg == "--sampling")
        {
            const std::string m = needVal("--sampling");
            args.sampling_mode = (m == "shuffle") ? Sampling_Mode::EPOCH_SHUFFLE : Sampling_Mode::BALANCED_CLASS;
        }
        else if (arg == "--no-augment") args.enable_augment = false;
        else if (arg == "--no-tta") args.enable_tta = false;
        else if (arg == "--reset-optimizer") args.reset_optimizer = true;
        else if (arg == "--cpu") args.target = Execution_Target::CPU;
        else throw std::invalid_argument("Unknown option: " + arg);
    }

    if (!args.pretrained_safetensors.empty() && args.resume_path.empty() && !args.freeze_specified)
    {
        args.freeze_epochs = std::min<size_t>(2, args.epochs);
    }
    return args;
}

}

int main(int argc, char **argv)
{
    try
    {
        Run_Args args = parseCliArgs(argc, argv);
        if (args.show_help)
        {
            printUsage();
            return 0;
        }

        if (argc == 1)
        {
            std::cout << "=== CheXpert Pretrained ResNet-34D + CSRA Trainer ===\n";
            std::cout << "  Pretrained SafeTensors path (empty=scratch): ";
            std::string line;
            std::getline(std::cin, line);
            if (!line.empty())
            {
                args.pretrained_safetensors = line;
                args.freeze_epochs = std::min<size_t>(2, args.epochs);
            }
            std::cout << "  Resume .nnck/.bin path (empty=none): ";
            std::getline(std::cin, line);
            if (!line.empty()) args.resume_path = line;
        }

        Logger::enableFileLogging(true);
        Logger::setOnlyActiveFeatures(Log_Feature::NONE);
        if (args.target == Execution_Target::CPU || !device::isGpuAvailable())
        {
            args.target = Execution_Target::CPU;
        }
        Tensor::setDefaultExecutionTarget(args.target);

        args.train_bin = resolveInputPath(args.train_bin);
        args.val_bin = resolveInputPath(args.val_bin);
        args.output_dir = resolveOutDir(args.output_dir);
        if (!args.pretrained_safetensors.empty()) args.pretrained_safetensors = resolveInputPath(args.pretrained_safetensors);
        if (!args.resume_path.empty()) args.resume_path = resolveInputPath(args.resume_path);
        if (!args.pseudo_teacher_path.empty()) args.pseudo_teacher_path = resolveInputPath(args.pseudo_teacher_path);

        if (!args.soup_checkpoints.empty())
        {
            if (args.soup_checkpoints.size() < 2 || args.soup_out.empty())
            {
                throw std::invalid_argument("--soup-checkpoints requires >= 2 checkpoints and --soup-out <path>");
            }
            Swa_Accumulator soup_acc;
            auto soup_net = buildResNet34dCsraNetwork(
                args.target, args.csra_lambda, args.loss_scale, args.max_loss_scale,
                args.asl_gamma_pos, args.asl_gamma_neg, args.asl_clip_margin);
            const std::string first_resolved = resolveInputPath(args.soup_checkpoints.front());
            if (!CheXpert_Classifier::loadWeights(*soup_net, first_resolved, args.target))
            {
                throw std::runtime_error(std::format("Failed loading soup checkpoint '{}'", first_resolved));
            }
            soup_acc.accumulate(*soup_net);
            for (size_t i = 1; i < args.soup_checkpoints.size(); ++i)
            {
                const std::string p = resolveInputPath(args.soup_checkpoints[i]);
                auto tmp_net = buildResNet34dCsraNetwork(
                    args.target, args.csra_lambda, args.loss_scale, args.max_loss_scale,
                    args.asl_gamma_pos, args.asl_gamma_neg, args.asl_clip_margin);
                if (!CheXpert_Classifier::loadWeights(*tmp_net, p, args.target))
                {
                    throw std::runtime_error(std::format("Failed loading soup checkpoint '{}'", p));
                }
                soup_acc.accumulate(*tmp_net);
            }
            soup_acc.applyTo(*soup_net);
            std::filesystem::path out_nnck_path(args.soup_out);
            if (out_nnck_path.has_parent_path())
            {
                std::filesystem::create_directories(out_nnck_path.parent_path());
            }
            std::filesystem::path out_bin_path = out_nnck_path;
            out_bin_path.replace_extension(".bin");
            const size_t ep = static_cast<size_t>(soup_net->getTrainingContext().getCurrentEpoch());
            CheXpert_Classifier::saveWeights(*soup_net, out_bin_path.generic_string());
            soup_net->saveTrainingCheckpoint(out_nnck_path.generic_string(), ep);
            Logger::info(std::format("[SOUP] Averaged {} checkpoints -> '{}' and '{}'",
                                     soup_acc.count, out_nnck_path.generic_string(), out_bin_path.generic_string()),
                         Log_Feature::CHECKPOINT_IO, true);
            if (!args.val_bin.empty() && std::filesystem::exists(args.val_bin))
            {
                CheXpert_Dataset val_ds;
                val_ds.open(args.val_bin);
                Mask_Cache_Reader val_mc;
                const std::string vc = findMatchingMaskCachePath(args.val_bin);
                if (!vc.empty()) val_mc.open(vc);
                auto val_res = evaluateModel(*soup_net, val_ds, val_mc, args.max_val_samples, args.batch_size, args.enable_tta);
                Logger::info(std::format("[SOUP] Val: Loss={:.4f} | Acc={:.2f}% | Macro AUC={:.4f} | Reliable AUC ({}/10)={:.4f}",
                                         val_res.mean_loss, val_res.mean_accuracy, val_res.macro_auc, val_res.reliable_count, val_res.reliable_macro_auc),
                             Log_Feature::NONE, true);
            }
            Logger::flush();
            return 0;
        }

        auto net = buildResNet34dCsraNetwork(
            args.target, args.csra_lambda, args.loss_scale, args.max_loss_scale,
            args.asl_gamma_pos, args.asl_gamma_neg, args.asl_clip_margin);
        auto *backbone = dynamic_cast<Multi_Scale_ResNet34D_Layer *>(net->getLayers()[0].get());

        if (!args.pretrained_safetensors.empty() && args.resume_path.empty())
        {
            Logger::info(std::format("[PRETRAINED] Loading timm SafeTensors into ResNet-34D: {}", args.pretrained_safetensors),
                         Log_Feature::CHECKPOINT_IO, true);
            const size_t loaded = backbone->loadTimmSafeTensors(args.pretrained_safetensors);
            Logger::info(std::format("[PRETRAINED] Loaded {} backbone tensors (RGB stem adapted to 2-ch [Image, Mask]).", loaded),
                         Log_Feature::CHECKPOINT_IO, true);
        }

        size_t start_epoch = 0;
        bool resumed_nnck = false;
        if (!args.resume_path.empty())
        {
            if (!CheXpert_Classifier::loadWeights(*net, args.resume_path, args.target))
            {
                Logger::error(std::format("Failed loading checkpoint: {}", args.resume_path), Log_Feature::CHECKPOINT_IO, true);
                return 1;
            }
            backbone = !net->getLayers().empty()
                ? dynamic_cast<Multi_Scale_ResNet34D_Layer *>(net->getLayers()[0].get())
                : nullptr;
            if (!backbone)
            {
                Logger::error(std::format("Loaded checkpoint '{}' is not a Multi_Scale_ResNet34D backbone.", args.resume_path),
                              Log_Feature::CHECKPOINT_IO, true);
                return 1;
            }
            if (args.target == Execution_Target::VULKAN_GPU)
            {
                configureLossScaler(*net, args.target, args.loss_scale, args.max_loss_scale);
                net->enableMixedPrecision(true);
                net->enableStaticGraph(false);
                net->enableCooperativeMatrix(true);
            }
            if (args.resume_path.ends_with(".nnck"))
            {
                start_epoch = static_cast<size_t>(net->getTrainingContext().getCurrentEpoch());
                resumed_nnck = net->getTrainingContext().hasOptimizer();
            }
            if (args.asl_specified)
            {
                net->setCostFunction<Asl_Cost>(args.asl_gamma_pos, args.asl_gamma_neg, args.asl_clip_margin, 1e-7f, args.target);
            }
            Logger::info(std::format("[RESUME] Loaded '{}' (epoch={}).", args.resume_path, start_epoch),
                         Log_Feature::CHECKPOINT_IO, true);
        }

        CheXpert_Dataset val_dataset;
        Mask_Cache_Reader val_mask_cache;
        const bool has_val = !args.val_bin.empty() && std::filesystem::exists(args.val_bin);
        if (has_val)
        {
            val_dataset.open(args.val_bin);
            const std::string val_cache_p = findMatchingMaskCachePath(args.val_bin);
            if (!val_cache_p.empty() && val_mask_cache.open(val_cache_p) && val_mask_cache.size() == val_dataset.size())
            {
                Logger::info(std::format("  [VAL CACHE] Loaded mask cache: {} ({} samples)", val_cache_p, val_mask_cache.size()),
                             Log_Feature::DATASET_IO, true);
            }
        }

        if (args.eval_only)
        {
            if (!has_val)
            {
                Logger::error("Validation binary not found for --eval-only.", Log_Feature::DATASET_IO, true);
                return 1;
            }
            auto res = evaluateModel(*net, val_dataset, val_mask_cache, args.max_val_samples, args.batch_size, args.enable_tta);
            Logger::info(std::format("Eval: Loss={:.4f} | Acc={:.2f}% | Macro AUC={:.4f} | Reliable AUC ({}/10)={:.4f}",
                                     res.mean_loss, res.mean_accuracy, res.macro_auc, res.reliable_count, res.reliable_macro_auc),
                         Log_Feature::NONE, true);
            for (size_t c = 0; c < 10; ++c)
            {
                Logger::info(std::format("  [{:2d}] {:<26s} AUC={:.4f} (pos={})",
                                         c + 1, CHEXLOCALIZE_10_NAMES[c], res.aucs[c], res.pos_counts[c]),
                             Log_Feature::NONE, true);
            }
            return 0;
        }

        CheXpert_Dataset train_dataset(args.train_bin);
        Mask_Cache_Reader train_mask_cache;
        if (!args.mask_cache_bin.empty())
        {
            const std::string explicit_cache = resolveInputPath(args.mask_cache_bin);
            if (explicit_cache.empty() || !train_mask_cache.open(explicit_cache) || train_mask_cache.size() != train_dataset.size())
            {
                throw std::runtime_error(std::format(
                    "Failed loading explicit --mask-cache '{}' or sample count mismatch (train={})",
                    args.mask_cache_bin, train_dataset.size()));
            }
            Logger::info(std::format("  [TRAIN CACHE] Loaded mask cache: {} ({} samples)", explicit_cache, train_mask_cache.size()),
                         Log_Feature::DATASET_IO, true);
        }
        else
        {
            std::string train_cache_p = findMatchingMaskCachePath(args.train_bin);
            if (train_cache_p.empty())
            {
                train_cache_p = resolveInputPath("data/chexpert_masks_80x80.bin");
            }
            if (!train_cache_p.empty() && train_mask_cache.open(train_cache_p) && train_mask_cache.size() == train_dataset.size())
            {
                Logger::info(std::format("  [TRAIN CACHE] Loaded mask cache: {} ({} samples)", train_cache_p, train_mask_cache.size()),
                             Log_Feature::DATASET_IO, true);
            }
            else
            {
                Logger::warn("  [TRAIN CACHE] Mask cache not found or size mismatch; falling back to constant 1.0 mask channel.",
                             Log_Feature::DATASET_IO, true);
            }
        }

        const size_t total_train = (args.max_train_samples > 0) ? std::min(args.max_train_samples, train_dataset.size()) : train_dataset.size();
        const Dataset_Index dataset_index = loadOrBuildDatasetIndex(args.train_bin, train_dataset, args.uncertainty_policy);

        std::vector<float> pseudo_probs;
        const std::vector<float> *pseudo_probs_ptr = nullptr;
        if (args.self_train_uncertain)
        {
            if (!args.pseudo_teacher_path.empty())
            {
                auto teacher = buildResNet34dCsraNetwork(
                    args.target, args.csra_lambda, args.loss_scale, args.max_loss_scale,
                    args.asl_gamma_pos, args.asl_gamma_neg, args.asl_clip_margin);
                if (!CheXpert_Classifier::loadWeights(*teacher, args.pseudo_teacher_path, args.target))
                {
                    throw std::runtime_error(std::format("Failed loading --pseudo-teacher '{}'", args.pseudo_teacher_path));
                }
                pseudo_probs = computePseudoLabels(*teacher, train_dataset, train_mask_cache, total_train, args.batch_size);
            }
            else if (!args.resume_path.empty())
            {
                pseudo_probs = computePseudoLabels(*net, train_dataset, train_mask_cache, total_train, args.batch_size);
            }
            else
            {
                throw std::invalid_argument("--self-train-uncertain requires --resume or --pseudo-teacher");
            }
            pseudo_probs_ptr = &pseudo_probs;
        }

        const size_t total_planned_epochs = start_epoch + args.epochs;
        const size_t init_sched_epochs = (args.freeze_epochs > 0 && args.freeze_epochs < args.epochs) ? args.freeze_epochs : args.epochs;
        float init_lr = args.lr;
        if (resumed_nnck && !args.lr_specified)
        {
            if (args.reset_optimizer)
            {
                init_lr = args.lr_scales.empty() ? args.unfreeze_lr : args.lr;
            }
            else
            {
                const float saved_lr = net->getTrainingContext().hasLearningRateScheduler()
                    ? net->getTrainingContext().getLearningRateScheduler().getCurrentRate()
                    : net->getTrainingContext().getOptimizer().getLearningRate();
                init_lr = (std::isfinite(saved_lr) && saved_lr > 1e-8f) ? saved_lr : args.unfreeze_lr;
            }
        }
        const float min_lr = std::min(std::max(init_lr * 0.05f, 1e-7f), init_lr * 0.5f);
        const bool recreate_opt = !resumed_nnck || args.reset_optimizer;
        configureAdam(*net, init_lr, min_lr, init_sched_epochs, args.weight_decay, recreate_opt, args.max_grad_norm, args.lr_scales);

        Logger::info(std::format("=== ResNet-34D + CSRA Training (Epochs {} -> {}, {} samples/epoch, bs={}x{}, lr={:.6f}, unfreeze_lr={:.6f}, scale={:.1f}, ASL=({:.1f},{:.1f},{:.2f}), smooth={:.2f}, hier={}, self_train={}, swa_start={}, EMA={}, Cutout={:.2f}) ===",
                                 start_epoch + 1, total_planned_epochs, total_train, args.batch_size, args.accum_steps,
                                 init_lr, args.unfreeze_lr, net->getLossScaler().getScaleFactor(),
                                 args.asl_gamma_pos, args.asl_gamma_neg, args.asl_clip_margin, args.label_smoothing,
                                 args.train_label_hierarchy ? "ON" : "OFF",
                                 args.self_train_uncertain ? "ON" : "OFF",
                                 args.swa_start,
                                 args.enable_ema ? std::format("{:.3f}", args.ema_decay) : "OFF", args.cutout_prob),
                     Log_Feature::NONE, true);

        const std::string ckpt_best = (std::filesystem::path(args.output_dir) / "chexpert_resnet34d_best.nnck").generic_string();
        const std::string bin_best = (std::filesystem::path(args.output_dir) / "chexpert_resnet34d_best.bin").generic_string();
        const std::string ckpt_latest = (std::filesystem::path(args.output_dir) / "chexpert_resnet34d_latest.nnck").generic_string();
        const std::string bin_latest = (std::filesystem::path(args.output_dir) / "chexpert_resnet34d_weights.bin").generic_string();

        float best_auc = 0.0f;
        float best_loss = std::numeric_limits<float>::max();
        if (has_val)
        {
            auto base_val = evaluateModel(*net, val_dataset, val_mask_cache, args.max_val_samples, args.batch_size, args.enable_tta);
            Logger::info(std::format("  Baseline: Loss={:.4f} | Acc={:.2f}% | Macro AUC={:.4f} | Reliable AUC ({}/10)={:.4f}",
                                     base_val.mean_loss, base_val.mean_accuracy, base_val.macro_auc, base_val.reliable_count, base_val.reliable_macro_auc),
                         Log_Feature::NONE, true);
            if (!args.resume_path.empty())
            {
                best_auc = base_val.reliable_macro_auc;
                best_loss = base_val.mean_loss;
            }
        }

        const size_t num_batches = (total_train + args.batch_size - 1) / args.batch_size;
        const size_t configured_accum = std::max<size_t>(args.accum_steps, 1);
        std::vector<Tensor> window_loss_tensors(configured_accum, Tensor(0, 0, args.target));
        std::vector<size_t> window_elems(configured_accum, 0);
        std::vector<size_t> shuffle_indices;
        if (args.sampling_mode == Sampling_Mode::EPOCH_SHUFFLE)
        {
            shuffle_indices.resize(total_train);
            std::iota(shuffle_indices.begin(), shuffle_indices.end(), 0);
        }
        std::mt19937 rng(std::random_device{}());

        Model_Ema ema(args.ema_decay);
        if (args.enable_ema && args.freeze_epochs == 0)
        {
            ema.initialize(*net);
        }

        Swa_Accumulator swa_acc;
        auto async_pipeline = std::make_unique<ResNet34d_Async_Pipeline>(
            train_dataset, train_mask_cache, dataset_index, args.sampling_mode,
            args.uncertainty_policy, args.enable_augment, args.cutout_prob,
            args.label_smoothing, args.train_label_hierarchy, pseudo_probs_ptr,
            args.batch_size, args.target);
        async_pipeline->initializeBuffers(args.batch_size, kAsyncInputDim, kNumClasses, args.target);

        for (size_t epoch = start_epoch + 1; epoch <= total_planned_epochs; ++epoch)
        {
            if (args.sampling_mode == Sampling_Mode::EPOCH_SHUFFLE)
            {
                std::shuffle(shuffle_indices.begin(), shuffle_indices.end(), rng);
            }

            const size_t step_in_run = epoch - start_epoch;
            const bool freeze_active = (args.freeze_epochs > 0) && (step_in_run <= args.freeze_epochs);
            net->setTrainingMode(true);
            if (freeze_active)
            {
                backbone->setTrainable(false);
                backbone->setTrainingMode(false);
                if (step_in_run == 1)
                {
                    Logger::info(std::format("  [PHASE 1] Backbone frozen for {} epoch(s); training CSRA head only.", args.freeze_epochs),
                                 Log_Feature::NONE, true);
                }
            }
            else if (args.freeze_epochs > 0 && step_in_run == args.freeze_epochs + 1)
            {
                backbone->setTrainable(true);
                backbone->setTrainingMode(true);
                const size_t rem = total_planned_epochs - epoch + 1;
                const float p2_lr = args.unfreeze_lr_specified ? args.unfreeze_lr : std::min(args.lr, args.unfreeze_lr);
                const float p2_min_lr = std::min(std::max(p2_lr * 0.05f, 1e-7f), p2_lr * 0.5f);
                configureAdam(*net, p2_lr, p2_min_lr, rem, args.weight_decay, true, args.max_grad_norm, args.lr_scales);
                net->invalidateStaticGraph();
                if (args.enable_ema)
                {
                    ema.reset();
                    ema.initialize(*net);
                }
                Logger::info(std::format("  [PHASE 2] Backbone unfrozen for {} epoch(s); Cosine LR {:.6f} -> {:.6f} (warmup_frac={:.2f}, EMA={}).",
                                         rem, p2_lr, p2_min_lr, args.warmup_frac, args.enable_ema ? "ON" : "OFF"),
                             Log_Feature::OPTIMIZER_STEP, true);
            }

            auto &optimizer = net->getTrainingContext().getOptimizer();
            const float cur_lr = net->getTrainingContext().getLearningRateScheduler().getCurrentRate();
            auto *asl_cost = dynamic_cast<Asl_Cost *>(&net->getTrainingContext().getCostFunction());

            const bool is_warmup_epoch = (args.warmup_frac > 0.0f) && !freeze_active &&
                ((args.freeze_epochs > 0 && step_in_run == args.freeze_epochs + 1) ||
                 (args.freeze_epochs == 0 && step_in_run == 1 &&
                  (args.reset_optimizer || (!args.pretrained_safetensors.empty() && args.resume_path.empty()))));
            const size_t total_opt_steps = (num_batches + configured_accum - 1) / configured_accum;
            const size_t warmup_opt_steps = is_warmup_epoch
                ? static_cast<size_t>(std::lround(args.warmup_frac * static_cast<float>(total_opt_steps)))
                : 0;
            size_t opt_step_idx = 0;

            double epoch_loss_sum = 0.0;
            size_t epoch_elems = 0;
            size_t skipped_overflow_steps = 0;
            double win_loss_sum = 0.0;
            size_t win_elems = 0;
            bool win_nonfinite = false;
            auto epoch_t0 = std::chrono::high_resolution_clock::now();

            async_pipeline->configureEpoch(total_train, num_batches, &shuffle_indices);
            async_pipeline->start();
            struct StopGuard { ResNet34d_Async_Pipeline *p; ~StopGuard() noexcept { if (p) p->stop(); } } stop_guard{ async_pipeline.get() };

            for (size_t b = 0; b < num_batches; ++b)
            {
                const size_t start_idx = b * args.batch_size;
                const size_t cur_batch = std::min(args.batch_size, total_train - start_idx);
                const bool is_start = (b % configured_accum == 0);
                const bool is_end = ((b + 1) % configured_accum == 0) || (b + 1 == num_batches);
                const size_t cur_win_steps = std::min(configured_accum, num_batches - (b / configured_accum) * configured_accum);

                if (is_start)
                {
                    win_loss_sum = 0.0;
                    win_elems = 0;
                    win_nonfinite = false;
                }
                net->enableGradientAccumulation(!is_start);

                Batch_Data bd = async_pipeline->nextBatch(cur_batch, kAsyncInputDim, kNumClasses);
                Tensor batch_images = bd.input_matrix->view(Shape{ cur_batch, kInputHeight, kInputWidth, kInputChannels });
                Tensor batch_labels = *bd.target_matrix;

                Tensor logits = net->forward(batch_images);
                Tensor probs = logits.sigmoid();
                Tensor grad_probs;
                const size_t slot = b % configured_accum;
                const size_t valid_cnt = async_pipeline->getValidElemCount(b);
                const size_t eff_valid = (valid_cnt > 0) ? valid_cnt : (cur_batch * kNumClasses);
                asl_cost->enqueueLossAndGradient(probs, batch_labels, grad_probs, window_loss_tensors[slot], eff_valid);
                window_elems[slot] = eff_valid;

                Tensor grad_logits = probs.sigmoidBackward(grad_probs);
                const float accum_scale = 1.0f / static_cast<float>(cur_win_steps);
                if (accum_scale != 1.0f) grad_logits.mulScalar(accum_scale, grad_logits);

                net->backward(grad_logits, true);
                if (args.target == Execution_Target::VULKAN_GPU)
                {
                    device::executeGraph(bd.sync_handle);
                }

                if (is_end)
                {
                    const bool use_loss_scaler = (args.target == Execution_Target::VULKAN_GPU) &&
                                                 net->isMixedPrecisionEnabled() &&
                                                 net->getLossScaler().isEnabled();
                    const float cur_loss_scale = use_loss_scaler ? net->getLossScaler().getScaleFactor() : 1.0f;
                    const float grad_norm = net->clipGradients(args.max_grad_norm);
                    for (size_t k = 0; k < cur_win_steps; ++k)
                    {
                        if (window_elems[k] > 0)
                        {
                            const float sl = window_loss_tensors[k].getScalar() / static_cast<float>(window_elems[k]);
                            if (std::isfinite(sl))
                            {
                                win_loss_sum += static_cast<double>(sl) * static_cast<double>(window_elems[k]);
                                win_elems += window_elems[k];
                            }
                            else win_nonfinite = true;
                        }
                    }

                    if (!std::isfinite(grad_norm) || win_nonfinite)
                    {
                        if (use_loss_scaler)
                        {
                            net->getLossScaler().step(true);
                        }
                        ++skipped_overflow_steps;
                        net->resetGradients();
                        net->reset();
                    }
                    else
                    {
                        epoch_loss_sum += win_loss_sum;
                        epoch_elems += win_elems;
                        auto *adam = dynamic_cast<Adam_Optimizer *>(&optimizer);
                        if (adam && warmup_opt_steps > 0 && opt_step_idx < warmup_opt_steps)
                        {
                            const float frac = static_cast<float>(opt_step_idx + 1) / static_cast<float>(warmup_opt_steps);
                            const float w_lr = std::max(cur_lr * (0.2f + 0.8f * frac), 1e-7f);
                            adam->detachLearningRateScheduler();
                            adam->setLearningRate(w_lr);
                        }
                        optimizer.step(net->getParametersAndGradients(), cur_loss_scale);
                        ++opt_step_idx;
                        if (adam && warmup_opt_steps > 0 && opt_step_idx == warmup_opt_steps)
                        {
                            adam->setLearningRateScheduler(&net->getTrainingContext().getLearningRateScheduler());
                            adam->setLearningRate(cur_lr);
                        }
                        net->invalidateLayerWeightCaches();
                        if (args.enable_ema && !freeze_active && ema.isInitialized())
                        {
                            ema.update(*net);
                        }
                        device::synchronize();
                        const bool step_gpu_overflow = (adam != nullptr) && adam->consumeGpuOverflowDetected();
                        if (use_loss_scaler)
                        {
                            net->getLossScaler().step(step_gpu_overflow);
                        }
                        if (step_gpu_overflow)
                        {
                            ++skipped_overflow_steps;
                        }
                        net->resetGradients();
                    }
                }
                net->reset();
                if ((b + 1) % 500 == 0) syncAndCleanGpu();
                if ((b + 1) % 5 == 0 || b + 1 == num_batches)
                {
                    const double dt = std::max(0.001, std::chrono::duration<double>(std::chrono::high_resolution_clock::now() - epoch_t0).count());
                    const float avg_loss = (epoch_elems > 0) ? static_cast<float>(epoch_loss_sum / epoch_elems) : 0.0f;
                    const double done = static_cast<double>(std::min((b + 1) * args.batch_size, total_train));
                    std::cout << std::format("  Epoch [{:2d}/{}] | Step [{:5d}/{:5d}] ({:5.1f}%) | Avg Loss: {:.4f} | {:5.1f} samples/s\r",
                                             epoch, total_planned_epochs, b + 1, num_batches, 100.0 * (b + 1) / num_batches, avg_loss, done / dt)
                              << std::flush;
                }
            }
            async_pipeline->stop();

            if (warmup_opt_steps > 0)
            {
                if (auto *adam = dynamic_cast<Adam_Optimizer *>(&optimizer))
                {
                    adam->setLearningRateScheduler(&net->getTrainingContext().getLearningRateScheduler());
                    adam->setLearningRate(cur_lr);
                }
            }

            const double ep_sec = std::chrono::duration<double>(std::chrono::high_resolution_clock::now() - epoch_t0).count();
            const float ep_loss = (epoch_elems > 0) ? static_cast<float>(epoch_loss_sum / epoch_elems) : 0.0f;
            std::cout << "\n";
            Logger::info(std::format("  --> Epoch {:2d}/{} finished in {:.2f}s | Train Loss: {:.4f} | LR: {:.6f} | Scale: {:.1f} | Skips: {}",
                                     epoch, total_planned_epochs, ep_sec, ep_loss, cur_lr, net->getLossScaler().getScaleFactor(), skipped_overflow_steps),
                         Log_Feature::NONE, true);

            net->enableGradientAccumulation(false);
            net->getTrainingContext().getLearningRateScheduler().step();

            if (has_val)
            {
                syncAndCleanGpu();
                const bool using_ema_for_val = args.enable_ema && !freeze_active && ema.isInitialized() && ema.getNumUpdates() > 0;
                Scoped_Ema_Swap ema_guard(ema, *net);
                auto val_res = evaluateModel(*net, val_dataset, val_mask_cache, args.max_val_samples, args.batch_size, args.enable_tta);
                syncAndCleanGpu();
                const std::string ema_note = using_ema_for_val
                    ? std::format(" [EMA d={:.4f} n={}]", ema.effectiveDecay(), ema.getNumUpdates())
                    : "";
                Logger::info(std::format("      Val (Epoch {:2d}): Loss={:.4f} | Acc={:.2f}% | Macro AUC={:.4f} | Reliable AUC ({}/10)={:.4f}{}",
                                         epoch, val_res.mean_loss, val_res.mean_accuracy, val_res.macro_auc, val_res.reliable_count, val_res.reliable_macro_auc, ema_note),
                             Log_Feature::NONE, true);

                if (val_res.reliable_macro_auc > best_auc ||
                    (std::abs(val_res.reliable_macro_auc - best_auc) < 1e-5f && val_res.mean_loss < best_loss))
                {
                    best_auc = val_res.reliable_macro_auc;
                    best_loss = val_res.mean_loss;
                    backupFileSafely(bin_best);
                    backupFileSafely(ckpt_best);
                    CheXpert_Classifier::saveWeights(*net, bin_best);
                    net->saveTrainingCheckpoint(ckpt_best, epoch);
                    Logger::info(std::format("      [BEST] Saved -> {}", ckpt_best), Log_Feature::CHECKPOINT_IO, true);
                }
                if (args.swa_start > 0 && step_in_run >= args.swa_start)
                {
                    swa_acc.accumulate(*net);
                    Logger::info(std::format("      [SWA] Accumulated snapshot #{} (epoch {})", swa_acc.count, epoch),
                                 Log_Feature::CHECKPOINT_IO, true);
                }
            }
            else if (args.swa_start > 0 && step_in_run >= args.swa_start)
            {
                Scoped_Ema_Swap ema_guard(ema, *net);
                swa_acc.accumulate(*net);
                Logger::info(std::format("      [SWA] Accumulated snapshot #{} (epoch {})", swa_acc.count, epoch),
                             Log_Feature::CHECKPOINT_IO, true);
            }

            backupFileSafely(bin_latest);
            backupFileSafely(ckpt_latest);
            CheXpert_Classifier::saveWeights(*net, bin_latest);
            net->saveTrainingCheckpoint(ckpt_latest, epoch);
            Logger::flush();
        }

        if (args.swa_start > 0 && swa_acc.count >= 2)
        {
            swa_acc.applyTo(*net);
            const std::string ckpt_swa = (std::filesystem::path(args.output_dir) / "chexpert_resnet34d_swa.nnck").generic_string();
            const std::string bin_swa = (std::filesystem::path(args.output_dir) / "chexpert_resnet34d_swa.bin").generic_string();
            if (has_val)
            {
                syncAndCleanGpu();
                auto swa_val = evaluateModel(*net, val_dataset, val_mask_cache, args.max_val_samples, args.batch_size, args.enable_tta);
                syncAndCleanGpu();
                Logger::info(std::format("  [SWA] Val ({} snapshots): Loss={:.4f} | Acc={:.2f}% | Macro AUC={:.4f} | Reliable AUC ({}/10)={:.4f}",
                                         swa_acc.count, swa_val.mean_loss, swa_val.mean_accuracy, swa_val.macro_auc, swa_val.reliable_count, swa_val.reliable_macro_auc),
                             Log_Feature::NONE, true);
                if (swa_val.reliable_macro_auc > best_auc ||
                    (std::abs(swa_val.reliable_macro_auc - best_auc) < 1e-5f && swa_val.mean_loss < best_loss))
                {
                    best_auc = swa_val.reliable_macro_auc;
                    best_loss = swa_val.mean_loss;
                    backupFileSafely(bin_best);
                    backupFileSafely(ckpt_best);
                    CheXpert_Classifier::saveWeights(*net, bin_best);
                    net->saveTrainingCheckpoint(ckpt_best, total_planned_epochs);
                    Logger::info(std::format("      [SWA BEST] Promoted SWA -> {}", ckpt_best), Log_Feature::CHECKPOINT_IO, true);
                }
            }
            CheXpert_Classifier::saveWeights(*net, bin_swa);
            net->saveTrainingCheckpoint(ckpt_swa, total_planned_epochs);
            Logger::info(std::format("  [SWA] Saved -> {}", ckpt_swa), Log_Feature::CHECKPOINT_IO, true);
        }

        backbone->setTrainable(true);
        Logger::info(std::format("=== Training Complete | Best Reliable AUC: {:.4f} | Output: {} ===", best_auc, args.output_dir),
                     Log_Feature::NONE, true);
        Logger::flush();
        return 0;
    }
    catch (const std::exception &e)
    {
        std::cerr << "[FATAL] " << e.what() << "\n";
        return 1;
    }
}
