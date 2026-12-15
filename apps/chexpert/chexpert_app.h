#pragma once

#include <algorithm>
#include <array>
#include <chrono>
#include <cmath>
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
#include "chexlocalize/chest_seg_dataset.h"
#include "chexlocalize/evaluator.h"
#include "chexlocalize/gradcam_engine.h"
#include "chexlocalize/quaternion_blender.h"

namespace chexpert_app
{

using namespace chexlocalize;

inline constexpr std::array<float, 10> DEFAULT_THRESHOLDS = {
    0.09f,
    0.40f,
    0.45f,
    0.57f,
    0.45f,
    0.35f,
    0.29f,
    0.25f,
    0.56f,
    0.70f};

inline std::array<float, 10> optimal_thresholds = DEFAULT_THRESHOLDS;
inline std::string current_thresholds_path = "";
inline constexpr size_t MIN_RELIABLE_VAL_POSITIVES = 5;

template <typename SrcT>
inline void resampleBilinearClamped(
    const SrcT* src,
    uint32_t src_h,
    uint32_t src_w,
    float src_scale,
    float* dst,
    uint32_t dst_h,
    uint32_t dst_w)
{
    if (!src || !dst || src_h == 0 || src_w == 0 || dst_h == 0 || dst_w == 0)
    {
        return;
    }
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
                (1.0f - dx) * (1.0f - dy) * p00 +
                dx * (1.0f - dy) * p01 +
                (1.0f - dx) * dy * p10 +
                dx * dy * p11;
        }
    }
}

#pragma pack(push, 1)
struct Mask_Cache_Header
{
    char magic[4] = { 'C', 'X', 'M', 'K' };
    uint32_t version = 1;
    uint32_t total_samples = 0;
    uint32_t mask_h = 80;
    uint32_t mask_w = 80;
};
#pragma pack(pop)

class CheXpert_Mask_Cache
{
private:
    std::string cache_path;
    bool is_open = false;
    uint32_t total_samples = 0;
    uint32_t mask_h = 80;
    uint32_t mask_w = 80;
    mutable std::mutex io_mutex;
    mutable std::ifstream file_stream;

    void closeUnlocked() noexcept
    {
        if (file_stream.is_open())
        {
            file_stream.close();
        }
        file_stream.clear();
        is_open = false;
        total_samples = 0;
        mask_h = 80;
        mask_w = 80;
        cache_path.clear();
    }

public:
    bool open(const std::string& path)
    {
        std::lock_guard<std::mutex> lock(io_mutex);
        closeUnlocked();

        std::error_code ec;
        if (path.empty() || !std::filesystem::is_regular_file(path, ec) || ec) return false;
        const uintmax_t file_bytes = std::filesystem::file_size(path, ec);
        if (ec || file_bytes < sizeof(Mask_Cache_Header)) return false;

        file_stream.open(path, std::ios::binary);
        if (!file_stream.is_open()) return false;

        Mask_Cache_Header header{};
        file_stream.read(reinterpret_cast<char*>(&header), sizeof(header));
        if (!file_stream.good() ||
            header.magic[0] != 'C' || header.magic[1] != 'X' || header.magic[2] != 'M' || header.magic[3] != 'K' ||
            header.version != 1 || header.mask_h == 0 || header.mask_w == 0)
        {
            closeUnlocked();
            return false;
        }

        const uint64_t hw = static_cast<uint64_t>(header.mask_h) * static_cast<uint64_t>(header.mask_w);
        const uint64_t required_bytes = static_cast<uint64_t>(sizeof(Mask_Cache_Header)) +
            static_cast<uint64_t>(header.total_samples) * hw;
        if (hw == 0 || file_bytes < required_bytes)
        {
            closeUnlocked();
            return false;
        }

        cache_path = path;
        total_samples = header.total_samples;
        mask_h = header.mask_h;
        mask_w = header.mask_w;
        is_open = true;
        return true;
    }

    bool isLoaded() const noexcept
    {
        std::lock_guard<std::mutex> lock(io_mutex);
        return is_open;
    }

    size_t size() const noexcept
    {
        std::lock_guard<std::mutex> lock(io_mutex);
        return total_samples;
    }

    Tensor getBatch320(const std::vector<size_t>& indices, Execution_Target target = Tensor::getDefaultExecutionTarget()) const
    {
        const size_t b = indices.size();
        std::vector<float> upsampled_320(b * 320 * 320, 0.0f);

        std::lock_guard<std::mutex> lock(io_mutex);
        if (!is_open || !file_stream.is_open())
        {
            throw std::runtime_error("CheXpert_Mask_Cache::getBatch320: Mask cache is not open");
        }

        const uint64_t hw = static_cast<uint64_t>(mask_h) * static_cast<uint64_t>(mask_w);
        std::vector<uint8_t> raw_80(static_cast<size_t>(hw));

        for (size_t i = 0; i < b; ++i)
        {
            const size_t sample_idx = indices[i];
            if (sample_idx >= total_samples)
            {
                throw std::out_of_range(std::format(
                    "CheXpert_Mask_Cache::getBatch320: sample_idx {} out of range [0, {})",
                    sample_idx, total_samples));
            }

            const uint64_t offset = static_cast<uint64_t>(sizeof(Mask_Cache_Header)) +
                static_cast<uint64_t>(sample_idx) * hw;
            file_stream.seekg(static_cast<std::streamoff>(offset), std::ios::beg);
            file_stream.read(reinterpret_cast<char*>(raw_80.data()), static_cast<std::streamsize>(hw));
            if (!file_stream)
            {
                file_stream.clear();
                throw std::runtime_error(std::format(
                    "CheXpert_Mask_Cache::getBatch320: Failed reading mask sample {}", sample_idx));
            }

            float* out_ptr = upsampled_320.data() + i * 320 * 320;
            resampleBilinearClamped(raw_80.data(), mask_h, mask_w, 1.0f / 255.0f, out_ptr, 320u, 320u);
        }
        return Tensor(Shape{ b, 1, 320, 320 }, std::move(upsampled_320), target);
    }
};

enum class Batch_Sampling_Mode
{
    BALANCED_CLASS = 0,
    DYNAMIC_RANDOM = 1,
    EPOCH_SHUFFLE = 2
};

inline std::string getSamplingModeName(Batch_Sampling_Mode mode)
{
    switch (mode)
    {
    case Batch_Sampling_Mode::BALANCED_CLASS:
        return "BALANCED_CLASS (50% pos / 50% neg per batch)";
    case Batch_Sampling_Mode::DYNAMIC_RANDOM:
        return "DYNAMIC_RANDOM (uniform random)";
    case Batch_Sampling_Mode::EPOCH_SHUFFLE:
        return "EPOCH_SHUFFLE (epoch shuffle)";
    }
    return "UNKNOWN";
}

struct Dataset_Index
{
    std::vector<size_t> pos_indices;
    std::vector<size_t> neg_indices;
    std::array<std::vector<size_t>, 10> class_pos_indices;
};

#pragma pack(push, 1)
struct Dataset_Index_Cache_Header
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

struct Train_Args
{
    std::string train_bin = "data/chexpert_train_320x320.bin";
    std::string val_bin = "data/chexpert_val_320x320.bin";
    std::string output_dir = "output/chexpert";
    std::string resume_path = "";
    std::vector<std::string> ensemble_weights;
    std::string thresholds_file = "";
    std::string save_thresholds_file = "";
    size_t epochs = 1;
    size_t batch_size = 8;
    size_t accum_steps = 4;
    Batch_Sampling_Mode sampling_mode = Batch_Sampling_Mode::BALANCED_CLASS;
    float lr = 1e-4f;
    bool lr_specified = false;
    float weight_decay = 1e-4f;
    float loss_scale = 1.0f;
    size_t max_train_samples = 0;
    size_t max_val_samples = 202;
    size_t val_interval = 1;
    Execution_Target target = Execution_Target::VULKAN_GPU;
    std::string mode = "menu";
    std::string infer_image = "";
    Uncertainty_Policy uncertainty_policy = Uncertainty_Policy::U_IGNORE_SELECTIVE;
    float asl_gamma_pos = 0.0f;
    float asl_gamma_neg = 2.0f;
    float asl_clip_margin = 0.05f;
    float lambda_gmp = 0.0f;
    bool use_csra_head = true;
    float lambda_csra = 0.5f;
    size_t freeze_backbone_epochs = 0;
    bool use_unet_masking = true;
    std::string unet_weights = "output/unet/unet_best.nnck";
    uint32_t unet_channels = 32;
    size_t unet_batch_size = 8;
    size_t unet_accum_steps = 4;
    float unet_residual_alpha = 0.20f;
    float unet_infer_threshold = 0.40f;
    size_t unet_sample_idx = 0;
    std::string unet_resume_path = "";
    std::string seg_bin = "data/chest-segment/chest_seg_320x320.bin";
    bool unet_preserve_mediastinum = false;
    float max_grad_norm = 1.0f;
    float unet_max_grad_norm = 1.0f;
    bool use_mask_channel = true;
    std::string mask_cache_bin = "";
    bool enable_tta = true;
    size_t tta_views = 2;
    std::vector<float> ensemble_ratios;
    bool calibrate_temperature = false;
    float calibration_temperature = 1.0f;
    bool calibration_temperature_specified = false;
    std::vector<float> model_temperatures;
    float hierarchy_alpha = 0.0f;
    bool hierarchy_alpha_specified = false;
    float hierarchy_opacity_alpha = 0.0f;
    bool hierarchy_opacity_alpha_specified = false;
    bool enable_augment = true;
    bool enable_ema = true;
    float ema_decay = 0.992f;
    Model_Execution_Options execution_options{};
};

struct Checkpoint_Header_Info
{
    bool is_nnck = false;
    size_t epoch = 0;
    float learning_rate = 1e-4f;
};

struct TrainingModeGuard
{
    Neural_Network& net;
    bool prev_training;
    explicit TrainingModeGuard(Neural_Network& n) : net(n), prev_training(n.isTrainingMode()) {}
    ~TrainingModeGuard() noexcept
    {
        try
        {
            net.setTrainingMode(prev_training);
            net.reset();
        }
        catch (...)
        {
        }
    }
};

struct Val_Metrics
{
    float mean_loss = 0.0f;
    float mean_accuracy = 0.0f;
    float macro_auc = 0.0f;
    std::array<float, 10> auc_scores{};
    std::array<size_t, 10> pos_counts{};
    float reliable_macro_auc = 0.0f;
    size_t reliable_class_count = 0;
};

struct Confusion_Counts
{
    size_t tp = 0;
    size_t fp = 0;
    size_t tn = 0;
    size_t fn = 0;
    float accuracy = 0.0f;
    float f1_score = 0.0f;
    float f05_score = 0.0f;
    float youden_j = 0.0f;
};

struct Threshold_Optimization_Result
{
    std::array<float, 10> optimal_thresholds{};
    std::array<float, 10> auc_scores{};
    std::array<float, 10> old_accuracies{};
    std::array<float, 10> new_accuracies{};
    std::array<float, 10> old_f1_scores{};
    std::array<float, 10> new_f1_scores{};
    std::array<float, 10> old_f05_scores{};
    std::array<float, 10> new_f05_scores{};
    float overall_old_accuracy = 0.0f;
    float overall_new_accuracy = 0.0f;
    float macro_auc = 0.0f;
    float macro_old_f1 = 0.0f;
    float macro_new_f1 = 0.0f;
    float macro_old_f05 = 0.0f;
    float macro_new_f05 = 0.0f;
    bool is_tta_enabled = false;
    std::array<size_t, 10> pos_counts{};
    std::array<bool, 10> threshold_guarded{};
    float reliable_macro_auc = 0.0f;
    size_t reliable_class_count = 0;
    float fitted_temperature = 1.0f;
    std::vector<float> fitted_model_temperatures;
    float hierarchy_alpha = 0.0f;
    float hierarchy_opacity_alpha = 0.0f;
};

struct Unet_Data_Split
{
    std::vector<size_t> val_indices;
    std::vector<size_t> pool_train_cs;
    std::vector<size_t> pool_train_qata;
    size_t total_cs = 0;
    size_t total_qata = 0;
};

struct SubdatasetDiceStats
{
    size_t count = 0;
    double sum_dice = 0.0;
    double sum_iou = 0.0;
    float min_dice = 1.0f;
    float max_dice = 0.0f;
};

struct DiagnosticTestReport
{
    std::string test_name;
    size_t total_samples = 0;
    double mean_dice = 0.0;
    double mean_iou = 0.0;
    float min_dice = 1.0f;
    float max_dice = 0.0f;
    size_t count_lt_70 = 0;
    size_t count_70_80 = 0;
    size_t count_80_90 = 0;
    size_t count_gte_90 = 0;
    SubdatasetDiceStats darwin;
    SubdatasetDiceStats shenzhen;
    SubdatasetDiceStats montgomery;
    SubdatasetDiceStats qata_cov19;
    double elapsed_sec = 0.0;
};

std::string openWindowsFileDialog(
    const std::vector<std::pair<std::wstring, std::wstring>>& filters,
    const std::string& title = "Select File",
    const std::string& default_ext = "");
void syncGpuExecution();
void syncAndCleanGpu();
void fillMediastinumAndHeart(std::vector<float>& mask_data, size_t batch_size, size_t height, size_t width, int max_gap = 150);
std::vector<float> generateBodyMask(const std::vector<float>& lung_mask_vals, size_t height, size_t width);
Tensor downsample320to160(const Tensor& in320, Execution_Target target = Tensor::getDefaultExecutionTarget());
Tensor upsample160to320(const Tensor& in160, Execution_Target target = Tensor::getDefaultExecutionTarget());
Tensor generateUnetMask(Neural_Network* unet, const Tensor& images);
Tensor createTwoChannelBatch(const Tensor& images, const Tensor& masks);
void packTwoChannelBatchAugmentedInto(
    const Tensor& images,
    const Tensor& masks,
    std::span<const Sample_Augment_Transform> transforms,
    std::vector<float>& out_packed,
    std::vector<float>& warped_mask_scratch);
Tensor createTwoChannelBatchAugmented(
    const Tensor& images,
    const Tensor& masks,
    std::span<const Sample_Augment_Transform> transforms,
    Execution_Target target);
Tensor flipHorizontal(const Tensor& input_tensor);
Tensor centerCropResizeBatch(const Tensor& input_tensor, float crop_fraction = 0.92f);
std::vector<float> forwardWithTtaLogits(Neural_Network& net, const Tensor& batch_images, size_t tta_views);
void applyLabelHierarchyProbs(std::vector<std::vector<float>>& all_probs, float ecm_alpha, float opacity_alpha);
void applyLabelHierarchyToArray(std::array<float, 10>& probs, float ecm_alpha, float opacity_alpha);
float fitScalarTemperature(const std::vector<std::vector<float>>& logits_per_class, const std::vector<std::vector<float>>& labels_per_class);
bool isTwoChannelClassifier(const Neural_Network& net);
bool ensureTwoChannelStem(Neural_Network& net);
Tensor applyUnetMask(Neural_Network* unet, const Tensor& images,
                     Tensor* out_mask = nullptr, float residual_alpha = 0.20f,
                     bool preserve_mediastinum = false,
                     Tensor* out_raw_pred = nullptr);
std::string resolveInputFilePath(const std::string& path);
std::string resolveOutputDirectoryPath(const std::string& dir);
std::string resolveWritableFilePath(const std::string& path);
void resolveTrainArgsPaths(Train_Args& args);
bool backupFileSafely(const std::string& path);
std::string findMatchingMaskCachePath(const std::string& dataset_bin_path);
bool saveThresholdsToJson(
    const std::string& path,
    const std::array<float, 10>& thresholds,
    float temperature = 1.0f,
    float hierarchy_alpha = 0.0f,
    float hierarchy_opacity_alpha = 0.0f,
    const std::vector<float>& model_temperatures = {});
bool loadThresholdsFromJson(
    const std::string& path,
    std::array<float, 10>& thresholds,
    float* out_temperature = nullptr,
    float* out_hierarchy_alpha = nullptr,
    float* out_hierarchy_opacity_alpha = nullptr,
    std::vector<float>* out_model_temperatures = nullptr);
bool tryAutoLoadThresholds(const std::string& specific_path = "");
Dataset_Index loadOrBuildDatasetIndex(
    const std::string& bin_path,
    const CheXpert_Dataset& dataset,
    Uncertainty_Policy policy = Uncertainty_Policy::U_IGNORE_SELECTIVE);

Checkpoint_Header_Info inspectCheckpointHeader(const std::string& path);
void validateTrainArgs(const Train_Args& args);
bool loadModelWeights(
    Neural_Network& net,
    const std::string& path,
    size_t total_planned_epochs = 0,
    bool allow_backbone_transfer = false,
    bool* out_transferred_backbone = nullptr);
std::string findDefaultWeights();
void configureAdamWithScheduler(
    Neural_Network& net,
    float lr,
    float min_lr,
    size_t max_epochs,
    float weight_decay,
    bool create_if_missing = false,
    float max_grad_norm = 1.0f);
Val_Metrics evaluateValidation(
    Neural_Network& net,
    const CheXpert_Dataset& val_dataset,
    size_t max_samples,
    size_t batch_size,
    Neural_Network* unet = nullptr,
    const CheXpert_Mask_Cache* mask_cache = nullptr,
    float residual_alpha = 0.20f,
    bool preserve_mediastinum = false,
    bool enable_tta = false);
Confusion_Counts computeConfusionCounts(const std::vector<float>& probs, const std::vector<float>& labels, float threshold);
Threshold_Optimization_Result optimizeThresholdsAndComputeAuc(
    Neural_Network& net,
    const CheXpert_Dataset& val_dataset,
    size_t max_samples = 0,
    size_t batch_size = 8,
    Neural_Network* unet = nullptr,
    float residual_alpha = 0.20f,
    bool preserve_mediastinum = false,
    bool use_mask_channel = false,
    bool enable_tta = false,
    float min_tau = 0.10f,
    float max_tau = 0.90f,
    const CheXpert_Mask_Cache* val_mask_cache = nullptr,
    size_t tta_views = 2,
    bool calibrate_temp = false,
    float calibration_temp = 1.0f,
    float hierarchy_alpha = 0.0f,
    float hierarchy_opacity_alpha = 0.0f);
Threshold_Optimization_Result optimizeThresholdsAndEvaluateEnsemble(
    const Train_Args& base_args,
    const std::vector<std::string>& weight_paths,
    const CheXpert_Dataset& val_dataset,
    size_t max_samples = 0,
    size_t batch_size = 8,
    Neural_Network* unet = nullptr,
    float residual_alpha = 0.20f,
    bool preserve_mediastinum = false,
    bool enable_tta = false,
    float min_tau = 0.10f,
    float max_tau = 0.90f,
    const CheXpert_Mask_Cache* val_mask_cache = nullptr);
void printThresholdOptimizationReport(const Threshold_Optimization_Result& res);
void executeGatingAblationStudy(
    Neural_Network& net,
    const CheXpert_Dataset& val_dataset,
    Neural_Network* unet,
    size_t max_samples = 0);
void saveValidationSampleVisualizations(
    Neural_Network& net,
    const CheXpert_Dataset& val_dataset,
    const std::string& out_dir,
    size_t count = 5,
    Neural_Network* unet = nullptr);
Train_Args parseCommandLine(const std::vector<std::string>& cli_args);
void printUsage();

Neural_Network buildUnetModel(uint32_t base_channels = 32, uint32_t height = 160, uint32_t width = 160);
Unet_Data_Split buildUnetTrainValSplit(size_t total_samples, size_t max_val_samples);
void executeUnetTraining(
    const std::string& dataset_path = "data/chest-segment/chest_seg_320x320.bin",
    size_t epochs = 10,
    size_t batch_size = 8,
    size_t accum_steps = 4,
    float lr = 1e-4f,
    bool lr_specified = false,
    uint32_t base_channels = 32,
    const std::string& resume_path = "",
    size_t max_train_samples = 0,
    size_t max_val_samples = 0,
    float max_grad_norm = 1.0f);
void executeUnetDiagnostic(
    const std::string& dataset_path,
    const std::string& weights_path,
    uint32_t unet_channels = 32,
    size_t max_eval_samples = 0);
void executeUnetInference(
    const std::string& input_img_path,
    const std::string& weights_path,
    const std::string& out_dir = "output/unet",
    uint32_t unet_channels = 32,
    float threshold = 0.40f,
    const std::string& seg_bin = "data/chest-segment/chest_seg_320x320.bin",
    size_t sample_idx = 0);
void executeGenerateMaskCache(
    const std::string& dataset_bin_path,
    const std::string& unet_ckpt_path,
    const std::string& output_cache_bin_path,
    uint32_t unet_channels = 32);

void executeTraining(Neural_Network& net, Train_Args args);
void executeInference(
    Neural_Network& net,
    const std::string& input_img_path,
    const std::string& weights_path,
    const std::string& out_dir,
    bool use_unet = false,
    const std::string& unet_weights = "output/unet/unet_best.nnck",
    uint32_t unet_channels = 32,
    float unet_alpha = 0.20f,
    bool enable_tta = false,
    size_t tta_views = 2,
    float calibration_temp = 1.0f,
    float hierarchy_alpha = 0.0f,
    float hierarchy_opacity_alpha = 0.0f);
void executeEnsembleInference(
    const Train_Args& base_args,
    const std::vector<std::string>& weight_paths);
void printOptimalThresholds();
bool saveOptimalThresholdsCsv(const std::string& path, const Threshold_Optimization_Result& opt_res);
std::unique_ptr<Neural_Network> buildClassifierModel(const Train_Args& args);

void runConsoleMenu(const Train_Args& base_args);

}
