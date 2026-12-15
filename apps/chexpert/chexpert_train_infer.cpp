#include "chexpert_app.h"

#include "helper/stb_image.h"

namespace chexpert_app
{

namespace
{

constexpr size_t kChexpertAsyncInputDim = 320u * 320u * 2u;
constexpr size_t kChexpertAsyncOutputDim = 10u;

class CheXpert_Async_Pipeline final : public Async_Data_Pipeline
{
private:
    const CheXpert_Dataset& dataset;
    const CheXpert_Mask_Cache& mask_cache;
    const Dataset_Index& dataset_index;
    Batch_Sampling_Mode sampling_mode;
    Uncertainty_Policy uncertainty_policy;
    bool enable_augment;
    size_t max_batch_size;

    size_t total_train = 0;
    size_t num_batches = 0;
    const std::vector<size_t>* epoch_shuffle_indices = nullptr;

    std::mt19937 rng;
    std::vector<size_t> batch_indices_scratch;
    std::vector<Sample_Augment_Transform> batch_transforms_scratch;
    std::vector<float> warped_mask_scratch;
    std::vector<size_t> batch_valid_elements;

protected:
    void prepareBatchHost(size_t batch_step, std::vector<float>& output_inputs, std::vector<float>& output_targets) override
    {
        if (batch_step >= num_batches || total_train == 0)
        {
            return;
        }

        const size_t start_idx = batch_step * max_batch_size;
        const size_t cur_batch = std::min(max_batch_size, total_train - start_idx);

        batch_indices_scratch.clear();
        batch_indices_scratch.reserve(cur_batch);

        if (sampling_mode == Batch_Sampling_Mode::BALANCED_CLASS)
        {
            std::uniform_int_distribution<size_t> global_dist(0, total_train - 1);
            std::uniform_int_distribution<size_t> pos_dist(0, dataset_index.pos_indices.empty() ? 0 : dataset_index.pos_indices.size() - 1);
            std::uniform_int_distribution<size_t> neg_dist(0, dataset_index.neg_indices.empty() ? 0 : dataset_index.neg_indices.size() - 1);
            std::uniform_int_distribution<size_t> class_choice_dist(0, 9);
            std::bernoulli_distribution rare_class_choice(0.5);

            const size_t num_pos = cur_batch / 2;
            const size_t num_neg = cur_batch - num_pos;

            for (size_t i = 0; i < num_pos; ++i)
            {
                if (rare_class_choice(rng))
                {
                    const size_t c = class_choice_dist(rng);
                    if (!dataset_index.class_pos_indices[c].empty())
                    {
                        std::uniform_int_distribution<size_t> c_dist(0, dataset_index.class_pos_indices[c].size() - 1);
                        batch_indices_scratch.push_back(dataset_index.class_pos_indices[c][c_dist(rng)]);
                        continue;
                    }
                }
                if (!dataset_index.pos_indices.empty())
                {
                    batch_indices_scratch.push_back(dataset_index.pos_indices[pos_dist(rng)]);
                }
                else
                {
                    batch_indices_scratch.push_back(global_dist(rng));
                }
            }

            for (size_t i = 0; i < num_neg; ++i)
            {
                if (!dataset_index.neg_indices.empty())
                {
                    batch_indices_scratch.push_back(dataset_index.neg_indices[neg_dist(rng)]);
                }
                else
                {
                    batch_indices_scratch.push_back(global_dist(rng));
                }
            }

            std::shuffle(batch_indices_scratch.begin(), batch_indices_scratch.end(), rng);
        }
        else if (sampling_mode == Batch_Sampling_Mode::DYNAMIC_RANDOM)
        {
            std::uniform_int_distribution<size_t> global_dist(0, total_train - 1);
            for (size_t i = 0; i < cur_batch; ++i)
            {
                batch_indices_scratch.push_back(global_dist(rng));
            }
        }
        else
        {
            for (size_t i = 0; i < cur_batch; ++i)
            {
                const size_t idx = (epoch_shuffle_indices != nullptr && start_idx + i < epoch_shuffle_indices->size())
                    ? (*epoch_shuffle_indices)[start_idx + i]
                    : (start_idx + i);
                batch_indices_scratch.push_back(idx);
            }
        }

        auto [batch_images_cpu, batch_labels_cpu] = dataset.getBatchByIndices(
            batch_indices_scratch,
            uncertainty_policy,
            true,
            enable_augment,
            Execution_Target::CPU,
            &batch_transforms_scratch);
        Tensor lung_masks_cpu = mask_cache.getBatch320(batch_indices_scratch, Execution_Target::CPU);
        packTwoChannelBatchAugmentedInto(
            batch_images_cpu, lung_masks_cpu, batch_transforms_scratch, output_inputs, warped_mask_scratch);
        const auto& lbl = batch_labels_cpu.getData();
        output_targets.assign(lbl.begin(), lbl.end());
        size_t valid_count = 0;
        for (float y : output_targets)
        {
            if (y >= 0.0f && !std::isnan(y))
            {
                ++valid_count;
            }
        }
        if (batch_step < batch_valid_elements.size())
        {
            batch_valid_elements[batch_step] = valid_count;
        }
    }

public:
    CheXpert_Async_Pipeline(
        const CheXpert_Dataset& dataset_ref,
        const CheXpert_Mask_Cache& mask_cache_ref,
        const Dataset_Index& dataset_index_ref,
        Batch_Sampling_Mode mode,
        Uncertainty_Policy policy,
        bool augment,
        size_t batch_size_val,
        Execution_Target target)
        : Async_Data_Pipeline(target),
          dataset(dataset_ref),
          mask_cache(mask_cache_ref),
          dataset_index(dataset_index_ref),
          sampling_mode(mode),
          uncertainty_policy(policy),
          enable_augment(augment),
          max_batch_size(batch_size_val),
          rng(std::random_device{}())
    {
    }

    ~CheXpert_Async_Pipeline() override
    {
        stop();
    }

    void configureEpoch(size_t epoch_total_train, size_t epoch_num_batches, const std::vector<size_t>* shuffle_indices)
    {
        total_train = epoch_total_train;
        num_batches = epoch_num_batches;
        epoch_shuffle_indices = shuffle_indices;
        batch_valid_elements.assign(epoch_num_batches, 0);
    }

    size_t getBatchValidElements(size_t batch_step) const noexcept
    {
        return (batch_step < batch_valid_elements.size()) ? batch_valid_elements[batch_step] : 0;
    }

    size_t getBatchSize() const override
    {
        return max_batch_size;
    }
};

struct Epoch_Pipeline_Stop_Guard
{
    CheXpert_Async_Pipeline* pipeline = nullptr;
    ~Epoch_Pipeline_Stop_Guard() noexcept
    {
        if (pipeline != nullptr)
        {
            pipeline->stop();
        }
    }
};

bool loadGrayscale320(
    const std::string& resolved_img,
    int& raw_w,
    int& raw_h,
    std::vector<uint8_t>& gray_320,
    std::vector<float>& norm_320)
{
    raw_w = 0;
    raw_h = 0;
    int raw_c = 0;
    uint8_t* raw_pixels = stbi_load(resolved_img.c_str(), &raw_w, &raw_h, &raw_c, 1);
    if (!raw_pixels || raw_w <= 0 || raw_h <= 0)
    {
        if (raw_pixels)
        {
            stbi_image_free(raw_pixels);
        }
        std::cerr << "[ERROR] Failed to decode image: " << resolved_img << "\n";
        return false;
    }
    std::cout << std::format("[1/4] Loaded image: {}x{} (grayscale)\n", raw_w, raw_h);

    gray_320.resize(320 * 320);
    norm_320.resize(320 * 320);
    std::vector<float> resized_f32(320 * 320, 0.0f);
    resampleBilinearClamped(
        raw_pixels,
        static_cast<uint32_t>(raw_h),
        static_cast<uint32_t>(raw_w),
        1.0f,
        resized_f32.data(),
        320u,
        320u);
    for (size_t idx = 0; idx < 320 * 320; ++idx)
    {
        uint8_t u8_val = static_cast<uint8_t>(std::clamp(resized_f32[idx], 0.0f, 255.0f));
        gray_320[idx] = u8_val;
        norm_320[idx] = (static_cast<float>(u8_val) / 255.0f - 0.485f) / 0.229f;
    }
    stbi_image_free(raw_pixels);
    return true;
}

void saveUnetCompositeDashboard(
    const Tensor& raw_unet_pred,
    const std::vector<uint8_t>& gray_320,
    const std::string& resolved_out_dir,
    const std::string& resolved_img)
{
    if (raw_unet_pred.isEmpty())
    {
        return;
    }
    if (!resolved_out_dir.empty())
    {
        std::filesystem::create_directories(resolved_out_dir);
    }
    std::string stem_name = std::filesystem::path(resolved_img).stem().string();
    std::vector<float> clean_pred_vec = raw_unet_pred.getData();

    const uint32_t composite_w = 320 * 3;
    std::vector<uint8_t> unet_composite_rgb(320 * composite_w * 3, 0);

    for (uint32_t y = 0; y < 320; ++y)
    {
        for (uint32_t x = 0; x < 320; ++x)
        {
            size_t idx = y * 320 + x;
            uint8_t gray = gray_320[idx];
            float p = std::clamp(clean_pred_vec[idx], 0.0f, 1.0f);
            uint8_t pr_u8 = static_cast<uint8_t>(p * 255.0f);

            size_t p0 = (y * composite_w + x) * 3;
            unet_composite_rgb[p0 + 0] = gray;
            unet_composite_rgb[p0 + 1] = gray;
            unet_composite_rgb[p0 + 2] = gray;

            size_t p1 = (y * composite_w + (x + 320)) * 3;
            unet_composite_rgb[p1 + 0] = 0;
            unet_composite_rgb[p1 + 1] = pr_u8;
            unet_composite_rgb[p1 + 2] = pr_u8;

            size_t p2 = (y * composite_w + (x + 640)) * 3;
            float alpha = std::clamp(p * 0.7f, 0.0f, 0.7f);
            unet_composite_rgb[p2 + 0] = static_cast<uint8_t>((1.0f - alpha) * gray);
            unet_composite_rgb[p2 + 1] = static_cast<uint8_t>((1.0f - alpha) * gray + alpha * 255.0f);
            unet_composite_rgb[p2 + 2] = static_cast<uint8_t>((1.0f - alpha) * gray + alpha * 255.0f);
        }
    }

    std::string unet_comp_jpg = std::format("{}/inference_{}_unet_composite.jpg", resolved_out_dir, stem_name);
    Quaternion_Blender::saveToJpg(unet_comp_jpg, unet_composite_rgb, 320, composite_w, 95);
    std::cout << "  Saved U-Net composite: " << unet_comp_jpg << "\n";
}

Tensor applyOneChannelMaskValues(
    const Tensor& base_input_nchw,
    const std::vector<float>& mask_vals,
    float residual_alpha)
{
    std::vector<float> img_vec = base_input_nchw.getData();
    const float mean_div_std = 0.485f / 0.229f;
    const size_t total = std::min(img_vec.size(), mask_vals.size());
    for (size_t i = 0; i < total; ++i)
    {
        const float m = std::clamp(mask_vals[i], 0.0f, 1.0f);
        const float w = residual_alpha + (1.0f - residual_alpha) * m;
        img_vec[i] = img_vec[i] * w - mean_div_std * (1.0f - w);
    }
    return Tensor(Shape{ 1, 320, 320, 1 }, std::move(img_vec), base_input_nchw.getExecutionTarget());
}

void finalizeAndSaveInferenceDashboard(
    std::vector<std::vector<float>>& heatmaps_10,
    const Tensor& lung_mask,
    bool fill_mediastinum_for_mask,
    const std::array<float, 10>& probs,
    const std::vector<uint8_t>& gray_320,
    const std::string& resolved_img,
    const std::string& resolved_out_dir,
    int raw_w,
    int raw_h,
    const std::string& model_summary_label)
{
    using namespace chexlocalize;

    if (!lung_mask.isEmpty() && heatmaps_10.size() == 10)
    {
        std::vector<float> lung_mask_vals = lung_mask.getData();
        std::vector<float> body_mask_vals = generateBodyMask(lung_mask_vals, 320, 320);
        std::vector<float> mediastinum_mask_vals = lung_mask_vals;
        if (fill_mediastinum_for_mask)
        {
            fillMediastinumAndHeart(mediastinum_mask_vals, 1, 320, 320);
        }

        for (size_t c = 0; c < 10; ++c)
        {
            const std::vector<float>& chosen_mask =
                (c == 9) ? body_mask_vals : ((c == 0 || c == 1) ? mediastinum_mask_vals : lung_mask_vals);

            float max_in_mask = 0.0f;
            for (size_t p = 0; p < 320 * 320; ++p)
            {
                heatmaps_10[c][p] *= std::clamp(chosen_mask[p], 0.0f, 1.0f);
                if (heatmaps_10[c][p] > max_in_mask)
                {
                    max_in_mask = heatmaps_10[c][p];
                }
            }
            if (max_in_mask > 1e-4f)
            {
                for (size_t p = 0; p < 320 * 320; ++p)
                {
                    heatmaps_10[c][p] /= max_in_mask;
                }
            }
        }
    }

    DashboardAnnotation annot;
    annot.sample_key = std::filesystem::path(resolved_img).stem().string();
    annot.threshold = -1.0f;
    annot.task_ious.fill(-1.0);
    annot.is_positive.fill(false);
    annot.max_activations = probs;
    annot.class_thresholds = optimal_thresholds;

    for (size_t c = 0; c < 10; ++c)
    {
        if (probs[c] >= optimal_thresholds[c])
        {
            annot.is_positive[c] = true;
        }
    }

    std::vector<std::vector<float>> display_heatmaps_10 = heatmaps_10;
    for (size_t thin_c : { size_t{7}, size_t{9} })
    {
        if (thin_c < display_heatmaps_10.size())
        {
            Quaternion_Blender::applyDisplayNoiseGatedGamma(display_heatmaps_10[thin_c], 0.12f, 0.75f);
        }
    }

    std::cout << "[4/4] Blending Grad-CAM heatmaps & rendering dashboard...\n";
    BlenderConfig blender_cfg;
    blender_cfg.active_threshold = 0.30f;
    Quaternion_Blender blender(blender_cfg);

    uint32_t dash_h = 0;
    uint32_t dash_w = 0;
    auto dashboard_rgb = blender.createAnnotatedDashboard(
        display_heatmaps_10, gray_320, 320, 320, annot, dash_h, dash_w);

    if (!resolved_out_dir.empty())
    {
        std::filesystem::create_directories(resolved_out_dir);
    }
    std::string stem_name = std::filesystem::path(resolved_img).stem().string();
    std::string out_jpg = std::format("{}/inference_{}.jpg", resolved_out_dir, stem_name);

    if (Quaternion_Blender::saveToJpg(out_jpg, dashboard_rgb, dash_h, dash_w, 92))
    {
        Logger::info(std::format("  [OK] Saved dashboard: {}", out_jpg), Log_Feature::NONE, true);
    }
    else
    {
        Logger::error(std::format("Failed writing JPEG file: {}", out_jpg), Log_Feature::NONE, true);
    }

    std::cout << "\n=== CheXpert Diagnosis Results ===\n"
        << "  Input:      " << resolved_img << " (" << raw_w << "x" << raw_h << ")\n";
    if (!model_summary_label.empty())
    {
        std::cout << "  Model:      " << model_summary_label << "\n";
    }
    std::cout << "  Thresholds: " << (current_thresholds_path.empty() ? "Default (in-memory)" : current_thresholds_path) << "\n"
        << "-----------------------------------------------------------------------\n"
        << "  " << std::left << std::setw(5) << "#"
        << std::setw(28) << "Pathology"
        << std::setw(12) << "Prob"
        << std::setw(12) << "Tau"
        << "Prediction\n"
        << "-----------------------------------------------------------------------\n";

    std::string infer_summary;
    for (size_t c = 0; c < 10; ++c)
    {
        float thresh = optimal_thresholds[c];
        bool is_pos = (probs[c] >= thresh);
        std::string status_str = is_pos ? "[+] Positive" : "[-] Negative";
        std::cout << "  " << std::left << std::setw(5) << (c + 1)
            << std::setw(28) << CHEXLOCALIZE_10_NAMES[c]
            << std::setw(12) << std::format("{:5.1f}%", probs[c] * 100.0f)
            << std::setw(12) << std::format("{:5.1f}%", thresh * 100.0f)
            << status_str << "\n";
        if (c > 0)
        {
            infer_summary += " | ";
        }
        infer_summary += std::format("{}={:.1f}%({})", CHEXLOCALIZE_10_NAMES[c], probs[c] * 100.0f, is_pos ? "+" : "-");
    }

    std::cout << "-----------------------------------------------------------------------\n"
        << "  Dashboard image: " << out_jpg << "\n\n";
    Logger::info(std::format("Diagnosis [{}]: {}", resolved_img, infer_summary), Log_Feature::NONE, false);
    Logger::flush();
}

}

void executeTraining(Neural_Network& net, Train_Args args)
{
    validateTrainArgs(args);
    args.output_dir = resolveOutputDirectoryPath(args.output_dir);
    args.train_bin = resolveInputFilePath(args.train_bin);
    args.val_bin = resolveInputFilePath(args.val_bin);
    args.unet_weights = resolveInputFilePath(args.unet_weights);
    if (!args.resume_path.empty())
    {
        args.resume_path = resolveInputFilePath(args.resume_path);
    }
    if (!args.output_dir.empty())
    {
        std::filesystem::create_directories(args.output_dir);
    }

    const std::string ckpt_prefix = args.use_csra_head ? "/chexpert_csra_" : "/chexpert_";
    std::string checkpoint_best_nnck = args.output_dir + ckpt_prefix + "best.nnck";
    std::string checkpoint_latest_nnck = args.output_dir + ckpt_prefix + "latest.nnck";
    std::string weights_best_bin = args.output_dir + ckpt_prefix + "best.bin";
    std::string weights_latest_bin = args.output_dir + (args.use_csra_head ? "/chexpert_csra_weights.bin" : "/chexpert_classifier_weights.bin");

    size_t start_epoch = 0;
    if (!args.resume_path.empty())
    {
        auto header_info = inspectCheckpointHeader(args.resume_path);
        if (header_info.is_nnck)
        {
            start_epoch = header_info.epoch;
            if (!args.lr_specified && header_info.learning_rate > 1e-6f)
            {
                args.lr = header_info.learning_rate;
            }
        }
    }
    size_t additional_epochs = args.epochs;
    size_t total_planned_epochs = start_epoch + additional_epochs;

    Logger::info("=== CheXpert Classifier Training ===", Log_Feature::NONE, true);
    Logger::info(std::format("  Train / Val:  {} | {}", args.train_bin, args.val_bin), Log_Feature::NONE, true);
    Logger::info(std::format("  Output Dir:   {}", args.output_dir), Log_Feature::NONE, true);
    Logger::info(std::format("  Resume:       {}", args.resume_path.empty() ? "(from scratch)" : args.resume_path), Log_Feature::NONE, true);
    if (start_epoch > 0)
    {
        Logger::info(std::format("  Epochs:       {} -> {} (+{})", start_epoch + 1, total_planned_epochs, additional_epochs), Log_Feature::NONE, true);
    }
    else
    {
        Logger::info(std::format("  Epochs:       {}", args.epochs), Log_Feature::NONE, true);
    }
    size_t eff_batch = args.batch_size * std::max(args.accum_steps, size_t(1));
    std::string policy_desc;
    if (args.uncertainty_policy == Uncertainty_Policy::U_IGNORE_SELECTIVE)
    {
        policy_desc = "U-Selective (U-Ones: Opacity/Edema/Atelectasis/Effusion, U-Ignore: others)";
    }
    else if (args.uncertainty_policy == Uncertainty_Policy::U_SOFT_MULTI_LABEL)
    {
        policy_desc = "U-Soft Multi-Label (q in [0.50, 0.85])";
    }
    else if (args.uncertainty_policy == Uncertainty_Policy::U_STANFORD)
    {
        policy_desc = "U-Stanford (Edema/Atelectasis=1.0, others=0.0)";
    }
    else
    {
        policy_desc = "Custom (U-Zeros/Ones/Smooth)";
    }

    Logger::info(std::format("  Batch:        {} x {} accum = {} effective", args.batch_size, args.accum_steps, eff_batch), Log_Feature::NONE, true);
    Logger::info(std::format("  Sampling:     {}", getSamplingModeName(args.sampling_mode)), Log_Feature::NONE, true);
    Logger::info(std::format("  Policy / LR:  {} | lr={}, wd={}", policy_desc, args.lr, args.weight_decay), Log_Feature::NONE, true);
    Logger::info(std::format("  Input Stem:   {}", args.use_mask_channel ? "2-Channel [Image, Mask]" : "1-Channel [Image]"), Log_Feature::NONE, true);
    Logger::info(std::format("  Head:         {}", args.use_csra_head ? std::format("Multi-Scale CSRA (80/160/320, T=1/4, lambda={:.2f})", args.lambda_csra) : "MLP (560->256->10)"), Log_Feature::NONE, true);
    if (args.freeze_backbone_epochs > 0)
    {
        Logger::info(std::format("  Freeze Stage: Backbone frozen for first {} epoch(s)", args.freeze_backbone_epochs), Log_Feature::NONE, true);
    }
    Logger::info(std::format("  Augmentation: {}", args.enable_augment ? "ON (H-Flip 50%, Rot +-8deg, Scale 0.92-1.08, Shift +-4%, Gamma/Contrast 0.85-1.15, Bright +-15)" : "OFF"), Log_Feature::NONE, true);
    Logger::info(std::format("  Weight EMA:   {}", args.enable_ema ? std::format("ON (max_decay={:.4f}, warmup+BN)", args.ema_decay) : "OFF"), Log_Feature::NONE, true);
    Logger::info(std::format("  U-Net Gating: {}", args.use_unet_masking ? std::format("ON (alpha={:.2f}, ch={}, ckpt={})", args.unet_residual_alpha, args.unet_channels, args.unet_weights) : "OFF"), Log_Feature::NONE, true);
    Logger::info(std::format("  Backend:      {}", args.target == Execution_Target::VULKAN_GPU ? "VULKAN_GPU" : "CPU"), Log_Feature::NONE, true);
    Logger::flush();

    Logger::info("[1/4] Opening CheXpert datasets...", Log_Feature::DATASET_IO, true);
    CheXpert_Dataset train_dataset;
    try
    {
        train_dataset.open(args.train_bin);
    }
    catch (const std::exception& e)
    {
        Logger::error(std::format("Cannot open train dataset: {}", e.what()), Log_Feature::DATASET_IO, true);
        Logger::flush();
        return;
    }

    std::unique_ptr<Neural_Network> unet_model;
    CheXpert_Mask_Cache mask_cache;
    if (args.use_mask_channel)
    {
        net.enableStaticGraph(false);
        std::string cache_p;
        if (!args.mask_cache_bin.empty())
        {
            cache_p = resolveInputFilePath(args.mask_cache_bin);
        }
        else
        {
            const std::string primary_cache = resolveInputFilePath("data/chexpert_masks_80x80.bin");
            cache_p = std::filesystem::exists(primary_cache)
                ? primary_cache
                : resolveInputFilePath("data/chexpert_train_masks_80x80.bin");
        }
        if (mask_cache.open(cache_p))
        {
            Logger::info(std::format("  [2-CH] Loaded mask cache: {} ({} samples)", cache_p, mask_cache.size()), Log_Feature::DATASET_IO, true);
        }
        else
        {
            Logger::warn(std::format("  [2-CH] Mask cache not found ({}); generating masks on the fly via U-Net.", cache_p), Log_Feature::DATASET_IO, true);
        }

        if (std::filesystem::exists(args.unet_weights))
        {
            unet_model = std::make_unique<Neural_Network>(buildUnetModel(args.unet_channels));
            unet_model->setTrainingMode(false);
            try
            {
                unet_model->loadTrainingCheckpoint(args.unet_weights, 1000);
                Logger::info("  [U-NET] Loaded U-Net checkpoint for validation/visualization.", Log_Feature::CHECKPOINT_IO, true);
            }
            catch (const std::exception& e)
            {
                Logger::warn(std::format("  Failed to load U-Net checkpoint: {}", e.what()), Log_Feature::CHECKPOINT_IO, true);
                unet_model.reset();
            }
        }
    }
    else if (args.use_unet_masking)
    {
        net.enableStaticGraph(false);
        Logger::info(std::format("  [U-NET] Initializing U-Net lung segmentation (base_channels={})...", args.unet_channels), Log_Feature::NONE, true);
        unet_model = std::make_unique<Neural_Network>(buildUnetModel(args.unet_channels));
        unet_model->setTrainingMode(false);
        if (std::filesystem::exists(args.unet_weights))
        {
            try
            {
                unet_model->loadTrainingCheckpoint(args.unet_weights, 1000);
                Logger::info(std::format("  [U-NET] Loaded weights from: {}", args.unet_weights), Log_Feature::CHECKPOINT_IO, true);
            }
            catch (const std::exception& e)
            {
                Logger::warn(std::format("  Failed to load U-Net checkpoint: {}", e.what()), Log_Feature::CHECKPOINT_IO, true);
                unet_model.reset();
            }
        }
        else
        {
            Logger::warn(std::format("  U-Net checkpoint not found: {}; using initialized weights.", args.unet_weights), Log_Feature::CHECKPOINT_IO, true);
        }
    }

    CheXpert_Dataset val_dataset;
    CheXpert_Mask_Cache val_mask_cache;
    bool has_val_dataset = false;
    if (std::filesystem::exists(args.val_bin))
    {
        try
        {
            val_dataset.open(args.val_bin);
            has_val_dataset = true;
            const std::string val_cache_p = findMatchingMaskCachePath(args.val_bin);
            if (!val_cache_p.empty() && val_mask_cache.open(val_cache_p))
            {
                Logger::info(std::format("  [2-CH] Loaded validation mask cache: {} ({} samples)",
                    val_cache_p, val_mask_cache.size()), Log_Feature::DATASET_IO, true);
            }
        }
        catch (const std::exception& e)
        {
            Logger::warn(std::format("Cannot open validation dataset: {}", e.what()), Log_Feature::DATASET_IO, true);
        }
    }

    size_t total_train = (args.max_train_samples > 0) ? std::min(args.max_train_samples, train_dataset.size()) : train_dataset.size();
    if (total_train == 0)
    {
        Logger::error("Empty training dataset (total_train = 0).", Log_Feature::DATASET_IO, true);
        Logger::flush();
        return;
    }
    size_t total_val = has_val_dataset ? ((args.max_val_samples > 0) ? std::min(args.max_val_samples, val_dataset.size()) : val_dataset.size()) : 0;
    Logger::info(std::format("  Train samples: {} (using {})", train_dataset.size(), total_train), Log_Feature::DATASET_IO, true);
    if (has_val_dataset)
    {
        Logger::info(std::format("  Val samples:   {} (using {})", val_dataset.size(), total_val), Log_Feature::DATASET_IO, true);
    }

    Dataset_Index dataset_index;
    if (args.sampling_mode == Batch_Sampling_Mode::BALANCED_CLASS)
    {
        dataset_index = loadOrBuildDatasetIndex(args.train_bin, train_dataset, args.uncertainty_policy);
        if (total_train < train_dataset.size())
        {
            auto out_of_subset = [total_train](size_t idx) { return idx >= total_train; };
            std::erase_if(dataset_index.pos_indices, out_of_subset);
            std::erase_if(dataset_index.neg_indices, out_of_subset);
            for (auto& class_vec : dataset_index.class_pos_indices)
            {
                std::erase_if(class_vec, out_of_subset);
            }
        }
        Logger::info(std::format("  Class index: {} positive ({:.1f}%), {} negative ({:.1f}%).",
            dataset_index.pos_indices.size(), 100.0 * dataset_index.pos_indices.size() / total_train,
            dataset_index.neg_indices.size(), 100.0 * dataset_index.neg_indices.size() / total_train), Log_Feature::DATASET_IO, true);
    }

    Logger::info("[2/4] Configuring training context...", Log_Feature::NONE, true);
    Logger::info(std::format("  Loss: Asymmetric Loss (gamma+={:.1f}, gamma-={:.1f}, margin={:.2f})",
        args.asl_gamma_pos, args.asl_gamma_neg, args.asl_clip_margin), Log_Feature::NONE, true);

    bool transferred_backbone = false;
    if (!args.resume_path.empty())
    {
        Logger::info(std::format("  Loading checkpoint: {}", args.resume_path), Log_Feature::CHECKPOINT_IO, true);
        if (!loadModelWeights(net, args.resume_path, total_planned_epochs, true, &transferred_backbone))
        {
            Logger::error(std::format("Failed to load checkpoint: {}", args.resume_path), Log_Feature::CHECKPOINT_IO, true);
            Logger::flush();
            return;
        }
        if (args.use_mask_channel)
        {
            ensureTwoChannelStem(net);
        }
        if (args.lambda_gmp > 0.0f)
        {
            if (auto* ms = dynamic_cast<Multi_Scale_ResNet18_Balanced_Layer*>(net.getLayers()[0].get()))
            {
                ms->setLambdaGmp(args.lambda_gmp);
                Logger::info(std::format("  [GMP] Enabled Stage 2/3 GMP (lambda_gmp={:.2f})", args.lambda_gmp), Log_Feature::NONE, true);
            }
        }
        net.getTrainingContext().setCostFunction(std::make_unique<Asl_Cost>(
            args.asl_gamma_pos, args.asl_gamma_neg, args.asl_clip_margin, 1e-7f, args.target));

        if (transferred_backbone)
        {
            start_epoch = 0;
            total_planned_epochs = args.epochs;
            if (!args.lr_specified && args.lr < 5e-5f)
            {
                args.lr = 2e-4f;
                Logger::info(std::format("  [TRANSFER] Adjusted initial head LR to {:.6f} for freshly initialized head.", args.lr), Log_Feature::CHECKPOINT_IO, true);
            }
            Logger::info("  [TRANSFER] Backbone weights loaded into new head; starting from epoch 1 with fresh optimizer.", Log_Feature::CHECKPOINT_IO, true);
        }
        else if (start_epoch > 0)
        {
            Logger::info(std::format("  Checkpoint loaded (resuming at epoch {}).", start_epoch + 1), Log_Feature::CHECKPOINT_IO, true);
        }
        else
        {
            Logger::info("  Checkpoint loaded.", Log_Feature::CHECKPOINT_IO, true);
        }
    }
    else
    {
        Logger::info("  Initialized weights from scratch.", Log_Feature::NONE, true);
    }

    const size_t phase1_epochs = (args.freeze_backbone_epochs > 0 && args.freeze_backbone_epochs < additional_epochs)
        ? args.freeze_backbone_epochs
        : additional_epochs;
    const size_t init_sched_epochs = (args.freeze_backbone_epochs > 0) ? phase1_epochs : additional_epochs;
    float min_lr = std::min(std::max(args.lr * 0.05f, 1e-7f), args.lr * 0.5f);
    configureAdamWithScheduler(net, args.lr, min_lr, init_sched_epochs, args.weight_decay, transferred_backbone, args.max_grad_norm);

    if (auto* adam_opt = dynamic_cast<Adam_Optimizer*>(&net.getTrainingContext().getOptimizer()))
    {
        Logger::info(std::format("[3/4] AdamW + Cosine Annealing: lr={:.6f} -> {:.6f} ({} epochs), wd={:.6f}, step={}",
            net.getLearningRate().getCurrentRate(), min_lr, init_sched_epochs,
            adam_opt->getWeightDecay(), adam_opt->getTimestep()), Log_Feature::OPTIMIZER_STEP, true);
    }
    else
    {
        Logger::info(std::format("[3/4] Optimizer initialized (lr={:.6f})", net.getTrainingContext().getOptimizer().getLearningRate()), Log_Feature::OPTIMIZER_STEP, true);
    }

    float best_macro_auc = 0.0f;
    float best_val_loss = std::numeric_limits<float>::max();
    if (has_val_dataset && total_val > 0)
    {
        Logger::info("  Running initial validation baseline...", Log_Feature::NONE, true);
        size_t val_batch_size = std::min(args.batch_size, val_mask_cache.isLoaded() ? size_t(16) : size_t(8));
        auto init_val = evaluateValidation(
            net, val_dataset, total_val, val_batch_size, unet_model.get(),
            val_mask_cache.isLoaded() ? &val_mask_cache : nullptr,
            args.unet_residual_alpha, args.unet_preserve_mediastinum, args.enable_tta);
        if (!args.resume_path.empty() && !transferred_backbone)
        {
            best_macro_auc = init_val.reliable_macro_auc;
            best_val_loss = init_val.mean_loss;
        }
        const std::string rel_note = (init_val.reliable_class_count > 0 && init_val.reliable_class_count < 10)
            ? std::format(" | Reliable AUC ({}/10, pos>={}) = {:.4f}",
                init_val.reliable_class_count, MIN_RELIABLE_VAL_POSITIVES, init_val.reliable_macro_auc)
            : "";
        Logger::info(std::format("  Baseline: Val Loss = {:.4f} | Acc = {:.2f}% | Macro AUC = {:.4f}{}",
            init_val.mean_loss, init_val.mean_accuracy, init_val.macro_auc, rel_note), Log_Feature::NONE, true);
    }

    if (start_epoch > 0)
    {
        Logger::info(std::format("[4/4] Training (Epochs {} -> {})...",
            start_epoch + 1, total_planned_epochs), Log_Feature::NONE, true);
    }
    else
    {
        Logger::info(std::format("[4/4] Training ({} epochs)...", total_planned_epochs), Log_Feature::NONE, true);
    }
    Logger::flush();
    size_t num_batches = (total_train + args.batch_size - 1) / args.batch_size;
    auto global_start_time = std::chrono::high_resolution_clock::now();

    std::vector<size_t> train_indices;
    if (args.sampling_mode == Batch_Sampling_Mode::EPOCH_SHUFFLE)
    {
        train_indices.resize(total_train);
        std::iota(train_indices.begin(), train_indices.end(), 0);
    }
    std::mt19937 train_rng(std::random_device{}());

    std::uniform_int_distribution<size_t> global_dist(0, total_train - 1);
    std::uniform_int_distribution<size_t> pos_dist(0, dataset_index.pos_indices.empty() ? 0 : dataset_index.pos_indices.size() - 1);
    std::uniform_int_distribution<size_t> neg_dist(0, dataset_index.neg_indices.empty() ? 0 : dataset_index.neg_indices.size() - 1);
    std::uniform_int_distribution<size_t> class_choice_dist(0, 9);
    std::bernoulli_distribution rare_class_choice(0.5);

    std::unique_ptr<CheXpert_Async_Pipeline> async_pipeline;
    if (isTwoChannelClassifier(net) && mask_cache.isLoaded())
    {
        async_pipeline = std::make_unique<CheXpert_Async_Pipeline>(
            train_dataset,
            mask_cache,
            dataset_index,
            args.sampling_mode,
            args.uncertainty_policy,
            args.enable_augment,
            args.batch_size,
            args.target);
        async_pipeline->initializeBuffers(args.batch_size, kChexpertAsyncInputDim, kChexpertAsyncOutputDim, args.target);
        Logger::info("  [DATA] Async_Data_Pipeline enabled (double-buffered prefetch + deferred ASL loss readback).",
            Log_Feature::DATASET_IO, true);
    }

    const size_t configured_accum_steps = std::max(args.accum_steps, size_t(1));
    std::vector<Tensor> window_loss_tensors(configured_accum_steps, Tensor(0, 0, args.target));
    std::vector<size_t> window_batch_elements(configured_accum_steps, 0);

    Model_Ema ema(args.ema_decay);
    if (args.enable_ema)
    {
        ema.initialize(net);
        Logger::info(std::format("  [EMA] Tracking {} tensors (parameters + BN stats), d_max={:.4f} with warmup.",
            ema.getTrackedTensorCount(), ema.getMaxDecay()), Log_Feature::OPTIMIZER_STEP, true);
    }

    for (size_t epoch = start_epoch + 1; epoch <= total_planned_epochs; ++epoch)
    {
        if (args.sampling_mode == Batch_Sampling_Mode::EPOCH_SHUFFLE)
        {
            std::shuffle(train_indices.begin(), train_indices.end(), train_rng);
        }

        size_t step_in_run = epoch - start_epoch;
        const bool freeze_active = (args.freeze_backbone_epochs > 0) && (step_in_run <= args.freeze_backbone_epochs);
        auto* backbone_layer = !net.getLayers().empty()
            ? dynamic_cast<Multi_Scale_ResNet18_Balanced_Layer*>(net.getLayers()[0].get())
            : nullptr;

        net.setTrainingMode(true);
        if (backbone_layer)
        {
            if (freeze_active)
            {
                backbone_layer->setTrainable(false);
                backbone_layer->setTrainingMode(false);
                if (step_in_run == 1)
                {
                    Logger::info(std::format("  [PHASE 1] Backbone frozen (weights & BN stats locked) for {} epoch(s); training head only.",
                        args.freeze_backbone_epochs), Log_Feature::NONE, true);
                }
            }
            else if (args.freeze_backbone_epochs > 0 && step_in_run == args.freeze_backbone_epochs + 1)
            {
                backbone_layer->setTrainable(true);
                backbone_layer->setTrainingMode(true);
                const size_t rem_epochs = total_planned_epochs - epoch + 1;
                const float unfreeze_lr = (args.lr <= 3e-5f) ? args.lr : std::min(args.lr * 0.25f, 3e-5f);
                const float unfreeze_min_lr = std::min(std::max(unfreeze_lr * 0.05f, 1e-7f), unfreeze_lr * 0.5f);
                configureAdamWithScheduler(net, unfreeze_lr, unfreeze_min_lr, rem_epochs, args.weight_decay, true, args.max_grad_norm);
                net.invalidateStaticGraph();
                if (args.enable_ema)
                {
                    ema.initialize(net);
                }
                Logger::info(std::format("  [PHASE 2] Unfroze backbone for {} remaining epoch(s); fresh AdamW cosine lr={:.6f} -> {:.6f}.",
                    rem_epochs, unfreeze_lr, unfreeze_min_lr), Log_Feature::OPTIMIZER_STEP, true);
            }
        }

        auto& optimizer = net.getTrainingContext().getOptimizer();
        float current_lr = net.getTrainingContext().getLearningRateScheduler().getCurrentRate();

        double epoch_loss_sum = 0.0;
        size_t epoch_elements = 0;
        double window_loss_sum = 0.0;
        size_t window_elements = 0;
        bool window_has_non_finite = false;
        float last_batch_loss = 0.0f;
        bool last_batch_loss_finite = true;
        auto epoch_start = std::chrono::high_resolution_clock::now();

        size_t accum_steps = configured_accum_steps;

        if (async_pipeline)
        {
            async_pipeline->configureEpoch(total_train, num_batches, &train_indices);
            async_pipeline->start();
        }
        {
            Epoch_Pipeline_Stop_Guard pipeline_stop_guard{ async_pipeline.get() };

            for (size_t b = 0; b < num_batches; ++b)
            {
                size_t start_idx = b * args.batch_size;
                size_t cur_batch = std::min(args.batch_size, total_train - start_idx);

                if (cur_batch != args.batch_size && net.isStaticGraphEnabled())
                {
                    net.invalidateStaticGraph();
                }

                bool is_start_of_accum = (b % accum_steps == 0);
                bool is_end_of_accum = ((b + 1) % accum_steps == 0) || (b + 1 == num_batches);
                size_t cur_window_steps = std::min(accum_steps, num_batches - (b / accum_steps) * accum_steps);

                if (is_start_of_accum)
                {
                    window_loss_sum = 0.0;
                    window_elements = 0;
                    window_has_non_finite = false;
                }
                net.enableGradientAccumulation(!is_start_of_accum);

                Tensor batch_images;
                Tensor batch_labels;
                Sync_Handle batch_sync_handle{};
                size_t batch_valid_elements = cur_batch * 10;

                if (async_pipeline)
                {
                    Batch_Data bd = async_pipeline->nextBatch(cur_batch, kChexpertAsyncInputDim, kChexpertAsyncOutputDim);
                    if (!bd.input_matrix || !bd.target_matrix)
                    {
                        throw std::runtime_error("CheXpert_Async_Pipeline returned null batch tensors");
                    }
                    batch_images = bd.input_matrix->view(Shape{ cur_batch, 320, 320, 2 });
                    batch_labels = *bd.target_matrix;
                    batch_sync_handle = bd.sync_handle;
                    batch_valid_elements = async_pipeline->getBatchValidElements(b);
                }
                else
                {
                    std::vector<size_t> batch_indices;
                    batch_indices.reserve(cur_batch);

                    if (args.sampling_mode == Batch_Sampling_Mode::BALANCED_CLASS)
                    {
                        size_t num_pos = cur_batch / 2;
                        size_t num_neg = cur_batch - num_pos;

                        for (size_t i = 0; i < num_pos; ++i)
                        {
                            if (rare_class_choice(train_rng))
                            {
                                size_t c = class_choice_dist(train_rng);
                                if (!dataset_index.class_pos_indices[c].empty())
                                {
                                    std::uniform_int_distribution<size_t> c_dist(0, dataset_index.class_pos_indices[c].size() - 1);
                                    batch_indices.push_back(dataset_index.class_pos_indices[c][c_dist(train_rng)]);
                                    continue;
                                }
                            }
                            if (!dataset_index.pos_indices.empty())
                            {
                                batch_indices.push_back(dataset_index.pos_indices[pos_dist(train_rng)]);
                            }
                            else
                            {
                                batch_indices.push_back(global_dist(train_rng));
                            }
                        }

                        for (size_t i = 0; i < num_neg; ++i)
                        {
                            if (!dataset_index.neg_indices.empty())
                            {
                                batch_indices.push_back(dataset_index.neg_indices[neg_dist(train_rng)]);
                            }
                            else
                            {
                                batch_indices.push_back(global_dist(train_rng));
                            }
                        }

                        std::shuffle(batch_indices.begin(), batch_indices.end(), train_rng);
                    }
                    else if (args.sampling_mode == Batch_Sampling_Mode::DYNAMIC_RANDOM)
                    {
                        for (size_t i = 0; i < cur_batch; ++i)
                        {
                            batch_indices.push_back(global_dist(train_rng));
                        }
                    }
                    else
                    {
                        for (size_t i = 0; i < cur_batch; ++i)
                        {
                            batch_indices.push_back(train_indices[start_idx + i]);
                        }
                    }

                    const bool need_cpu_label_count =
                        (args.uncertainty_policy == Uncertainty_Policy::U_IGNORE_SELECTIVE ||
                         args.uncertainty_policy == Uncertainty_Policy::RAW);
                    auto [imgs, lbls] = train_dataset.getBatchByIndices(
                        batch_indices, args.uncertainty_policy, true, args.enable_augment,
                        need_cpu_label_count ? Execution_Target::CPU : args.target);
                    if (need_cpu_label_count)
                    {
                        const auto& lbl_vals = lbls.getData();
                        batch_valid_elements = 0;
                        for (float y : lbl_vals)
                        {
                            if (y >= 0.0f && !std::isnan(y))
                            {
                                ++batch_valid_elements;
                            }
                        }
                        batch_images = (args.target == Execution_Target::CPU)
                            ? std::move(imgs)
                            : Tensor(imgs.getShape(), imgs.getData(), Data_Type::FLOAT32, args.target);
                        batch_labels = (args.target == Execution_Target::CPU)
                            ? std::move(lbls)
                            : Tensor(lbls.getShape(), lbl_vals, Data_Type::FLOAT32, args.target);
                    }
                    else
                    {
                        batch_images = std::move(imgs);
                        batch_labels = std::move(lbls);
                    }

                    if (isTwoChannelClassifier(net))
                    {
                        Tensor lung_masks;
                        if (unet_model)
                        {
                            lung_masks = generateUnetMask(unet_model.get(), batch_images);
                        }
                        batch_images = createTwoChannelBatch(batch_images, lung_masks);
                    }
                    else if (args.use_unet_masking && unet_model)
                    {
                        batch_images = applyUnetMask(unet_model.get(), batch_images, nullptr, args.unet_residual_alpha, args.unet_preserve_mediastinum);
                    }
                }

                Tensor logits = net.forward(batch_images);
                Tensor probs = logits.sigmoid();

                ICost_Function& cost_fn = net.getTrainingContext().getCostFunction();
                auto* asl_cost = dynamic_cast<Asl_Cost*>(&cost_fn);
                Tensor grad_probs;
                if (asl_cost != nullptr)
                {
                    const size_t accum_slot = b % accum_steps;
                    asl_cost->enqueueLossAndGradient(
                        probs, batch_labels, grad_probs, window_loss_tensors[accum_slot], batch_valid_elements);
                    window_batch_elements[accum_slot] = batch_valid_elements;
                }
                else
                {
                    float b_loss = cost_fn.computeLossAndGradient(probs, batch_labels, grad_probs);
                    const size_t batch_elements = batch_valid_elements;
                    last_batch_loss_finite = std::isfinite(b_loss);
                    last_batch_loss = last_batch_loss_finite ? b_loss : 0.0f;
                    if (last_batch_loss_finite)
                    {
                        window_loss_sum += static_cast<double>(b_loss) * static_cast<double>(batch_elements);
                        window_elements += batch_elements;
                    }
                    else
                    {
                        window_has_non_finite = true;
                    }
                }
                Tensor grad_logits = probs.sigmoidBackward(grad_probs);

                float accum_scale = args.loss_scale / static_cast<float>(cur_window_steps);
                if (accum_scale != 1.0f)
                {
                    grad_logits.mulScalar(accum_scale, grad_logits);
                }

                net.backward(grad_logits, true);
                if (args.target == Execution_Target::VULKAN_GPU)
                {
                    device::executeGraph(batch_sync_handle);
                }

                if (is_end_of_accum)
                {
                    float grad_norm = (args.max_grad_norm > 0.0f)
                        ? net.clipGradients(args.max_grad_norm * args.loss_scale)
                        : net.clipGradients(std::numeric_limits<float>::max());

                    if (asl_cost != nullptr)
                    {
                        for (size_t slot_k = 0; slot_k < cur_window_steps; ++slot_k)
                        {
                            const size_t elems = window_batch_elements[slot_k];
                            if (elems > 0)
                            {
                                const float slot_loss = window_loss_tensors[slot_k].getScalar() / static_cast<float>(elems);
                                const bool slot_finite = std::isfinite(slot_loss);
                                last_batch_loss_finite = slot_finite;
                                last_batch_loss = slot_finite ? slot_loss : 0.0f;
                                if (slot_finite)
                                {
                                    window_loss_sum += static_cast<double>(slot_loss) * static_cast<double>(elems);
                                    window_elements += elems;
                                }
                                else
                                {
                                    window_has_non_finite = true;
                                }
                            }
                        }
                    }

                    if (std::isnan(grad_norm) || std::isinf(grad_norm) || window_has_non_finite)
                    {
                        std::cout << " [OVERFLOW DETECTED: Step skipped] " << std::flush;
                        window_loss_sum = 0.0;
                        window_elements = 0;
                        window_has_non_finite = false;
                        net.resetGradients();
                        net.reset();
                    }
                    else
                    {
                        epoch_loss_sum += window_loss_sum;
                        epoch_elements += window_elements;
                        window_loss_sum = 0.0;
                        window_elements = 0;
                        optimizer.step(net.getParametersAndGradients(), args.loss_scale);
                        net.invalidateLayerWeightCaches();
                        if (args.enable_ema)
                        {
                            ema.update(net);
                        }
                        syncGpuExecution();
                        net.resetGradients();
                    }
                }

                net.reset();

                if ((b + 1) % 50 == 0)
                {
                    syncAndCleanGpu();
                }

                if ((b + 1) % 5 == 0 || b + 1 == num_batches)
                {
                    auto now = std::chrono::high_resolution_clock::now();
                    double elapsed_sec = std::chrono::duration<double>(now - epoch_start).count();
                    size_t processed_samples = start_idx + cur_batch;
                    double fps = (elapsed_sec > 0.0) ? (static_cast<double>(processed_samples) / elapsed_sec) : 0.0;
                    const size_t total_valid_elements = epoch_elements + window_elements;
                    float running_loss = (total_valid_elements > 0)
                        ? static_cast<float>((epoch_loss_sum + window_loss_sum) / static_cast<double>(total_valid_elements))
                        : 0.0f;
                    float batch_avg_loss = last_batch_loss_finite ? last_batch_loss : 0.0f;

                    std::cout << std::format("  Epoch [{:2d}/{:2d}] | Step [{:5d}/{:5d}] ({:5.1f}%) | Batch Loss: {:.4f} | Avg Loss: {:.4f} | {:5.1f} samples/s\r",
                        epoch, total_planned_epochs, b + 1, num_batches,
                        100.0 * (b + 1) / num_batches,
                        batch_avg_loss, running_loss, fps)
                        << std::flush;
                }
            }
        }

        auto epoch_end = std::chrono::high_resolution_clock::now();
        double epoch_duration = std::chrono::duration<double>(epoch_end - epoch_start).count();
        float train_epoch_loss = (epoch_elements > 0) ? static_cast<float>(epoch_loss_sum / static_cast<double>(epoch_elements)) : 0.0f;

        std::cout << "\n";
        Logger::info(std::format("  --> Epoch {:2d}/{} finished in {:.2f}s | Train Loss: {:.4f} | LR: {:.6f}",
            epoch, total_planned_epochs, epoch_duration, train_epoch_loss, current_lr), Log_Feature::NONE, true);

        net.enableGradientAccumulation(false);
        net.getTrainingContext().getLearningRateScheduler().step();

        if (has_val_dataset && (step_in_run % args.val_interval == 0 || epoch == total_planned_epochs))
        {
            syncAndCleanGpu();
            const bool using_ema_for_val = args.enable_ema && ema.isInitialized() && ema.getNumUpdates() > 0;
            Scoped_Ema_Swap ema_guard(ema, net);
            size_t val_batch_size = std::min(args.batch_size, val_mask_cache.isLoaded() ? size_t(16) : size_t(8));
            auto val_res = evaluateValidation(
                net, val_dataset, total_val, val_batch_size, unet_model.get(),
                val_mask_cache.isLoaded() ? &val_mask_cache : nullptr,
                args.unet_residual_alpha, args.unet_preserve_mediastinum, args.enable_tta);
            syncAndCleanGpu();
            const std::string rel_note = (val_res.reliable_class_count > 0 && val_res.reliable_class_count < 10)
                ? std::format(" | Reliable AUC ({}/10, pos>={}) = {:.4f}",
                    val_res.reliable_class_count, MIN_RELIABLE_VAL_POSITIVES, val_res.reliable_macro_auc)
                : "";
            const std::string ema_note = using_ema_for_val
                ? std::format(" [EMA d={:.4f} n={}]", ema.effectiveDecay(), ema.getNumUpdates())
                : "";
            Logger::info(std::format("      Val (Epoch {:2d}): Loss = {:.4f} | Acc = {:.2f}% | Macro AUC = {:.4f}{}{}",
                epoch, val_res.mean_loss, val_res.mean_accuracy, val_res.macro_auc, rel_note, ema_note), Log_Feature::NONE, true);

            std::string per_class_aucs;
            for (size_t c = 0; c < 10; ++c)
            {
                if (c > 0)
                {
                    per_class_aucs += " | ";
                }
                per_class_aucs += std::format("{}={:.4f}", CHEXLOCALIZE_10_NAMES[c], val_res.auc_scores[c]);
            }
            Logger::info(std::format("      Val Per-Class AUCs (Epoch {:2d}): {}", epoch, per_class_aucs), Log_Feature::NONE, false);

            bool is_best = false;
            if (val_res.reliable_macro_auc > best_macro_auc)
            {
                is_best = true;
                best_macro_auc = val_res.reliable_macro_auc;
                best_val_loss = val_res.mean_loss;
            }
            else if (std::abs(val_res.reliable_macro_auc - best_macro_auc) < 1e-5f && val_res.mean_loss < best_val_loss)
            {
                is_best = true;
                best_val_loss = val_res.mean_loss;
            }

            if (is_best)
            {
                backupFileSafely(weights_best_bin);
                backupFileSafely(checkpoint_best_nnck);
                bool best_saved = true;
                try
                {
                    CheXpert_Classifier::saveWeights(net, weights_best_bin);
                    net.saveTrainingCheckpoint(checkpoint_best_nnck, epoch);
                }
                catch (const std::exception& e)
                {
                    best_saved = false;
                    Logger::error(std::format("Failed to save best checkpoint ({}): {}", checkpoint_best_nnck, e.what()), Log_Feature::CHECKPOINT_IO, true);
                }
                if (best_saved)
                {
                    Logger::info(std::format("      [BEST{}] Saved checkpoint (Reliable AUC = {:.4f}, 10-cls AUC = {:.4f}, Loss = {:.4f}) -> {}",
                        using_ema_for_val ? " EMA" : "", best_macro_auc, val_res.macro_auc, best_val_loss, weights_best_bin), Log_Feature::CHECKPOINT_IO, true);
                }
            }
        }

        backupFileSafely(weights_latest_bin);
        backupFileSafely(checkpoint_latest_nnck);
        try
        {
            CheXpert_Classifier::saveWeights(net, weights_latest_bin);
            net.saveTrainingCheckpoint(checkpoint_latest_nnck, epoch);
        }
        catch (const std::exception& e)
        {
            Logger::error(std::format("Failed to save latest checkpoint ({}): {}", checkpoint_latest_nnck, e.what()), Log_Feature::CHECKPOINT_IO, true);
        }
        Logger::flush();
    }

    if (!net.getLayers().empty())
    {
        net.getLayers()[0]->setTrainable(true);
    }
    if (has_val_dataset)
    {
        Scoped_Ema_Swap viz_ema_guard(ema, net);
        Logger::info(std::format("[VIZ] Exporting sample validation Grad-CAM dashboards (.jpg) to {}/...", args.output_dir), Log_Feature::NONE, true);
        saveValidationSampleVisualizations(net, val_dataset, args.output_dir, 5, unet_model.get());
    }

    auto global_end = std::chrono::high_resolution_clock::now();
    double total_sec = std::chrono::duration<double>(global_end - global_start_time).count();

    Logger::info("=== Training Complete ===", Log_Feature::NONE, true);
    Logger::info(std::format("  Total Time:     {:.2f}s", total_sec), Log_Feature::NONE, true);
    Logger::info(std::format("  Best Macro AUC: {:.4f}", best_macro_auc), Log_Feature::NONE, true);
    Logger::info(std::format("  Best Val Loss:  {:.4f}", best_val_loss), Log_Feature::NONE, true);
    Logger::info(std::format("  Best Ckpt:      {}", checkpoint_best_nnck), Log_Feature::CHECKPOINT_IO, true);
    Logger::info(std::format("  Weights:        {}", weights_latest_bin), Log_Feature::CHECKPOINT_IO, true);
    Logger::info(std::format("  Output Dir:     {}/", args.output_dir), Log_Feature::NONE, true);
    Logger::flush();
}

void executeInference(
    Neural_Network& net,
    const std::string& input_img_path,
    const std::string& weights_path,
    const std::string& out_dir,
    bool use_unet,
    const std::string& unet_weights,
    uint32_t unet_channels,
    float unet_alpha,
    bool enable_tta,
    size_t tta_views,
    float calibration_temp,
    float hierarchy_alpha,
    float hierarchy_opacity_alpha)
{
    const std::string resolved_img = resolveInputFilePath(input_img_path);
    const std::string resolved_weights = resolveInputFilePath(weights_path);
    const std::string resolved_unet = resolveInputFilePath(unet_weights);
    const std::string resolved_out_dir = resolveOutputDirectoryPath(out_dir);

    const Execution_Target target = net.getExecutionTarget();
    if (resolved_img.empty() || !std::filesystem::exists(resolved_img))
    {
        Logger::error(std::format("Image file not found: {}", resolved_img.empty() ? input_img_path : resolved_img), Log_Feature::DATASET_IO, true);
        Logger::flush();
        return;
    }

    Logger::info("=== CheXpert Inference & Grad-CAM ===", Log_Feature::NONE, true);
    Logger::info(std::format("  Image:    {}", resolved_img), Log_Feature::NONE, true);
    Logger::info(std::format("  Weights:  {}", resolved_weights), Log_Feature::CHECKPOINT_IO, true);
    Logger::info(std::format("  Output:   {}", resolved_out_dir), Log_Feature::NONE, true);
    Logger::info(std::format("  U-Net:    {}", use_unet ? std::format("ON (ch={}, {})", unet_channels, resolved_unet) : "OFF"), Log_Feature::NONE, true);
    Logger::info(std::format("  TTA:      {}", enable_tta ? "ON" : "OFF"), Log_Feature::NONE, true);

    int raw_w = 0;
    int raw_h = 0;
    std::vector<uint8_t> gray_320;
    std::vector<float> norm_320;
    if (!loadGrayscale320(resolved_img, raw_w, raw_h, gray_320, norm_320))
    {
        return;
    }

    std::cout << "[2/4] Loading classifier weights...\n";
    net.setTrainingMode(false);

    if (!loadModelWeights(net, resolved_weights))
    {
        std::cerr << "[ERROR] Failed to load weights from: " << resolved_weights << "\n";
        return;
    }
    net.setTrainingMode(false);

    std::cout << "[3/4] Running forward pass & Grad-CAM...\n";
    Tensor input_tensor(Shape{ 1, 1, 320, 320 }, std::move(norm_320), target);

    bool is_2ch = isTwoChannelClassifier(net);
    if (is_2ch && !use_unet)
    {
        std::cout << "  [INFO] 2-channel checkpoint detected; enabling U-Net for lung mask channel.\n";
    }
    Tensor lung_mask;
    if (use_unet || is_2ch)
    {
        std::error_code unet_ec;
        if (std::filesystem::is_regular_file(resolved_unet, unet_ec))
        {
            std::cout << "  Running U-Net lung segmentation (" << resolved_unet << ")...\n";
            try
            {
                Tensor raw_unet_pred;
                {
                    Neural_Network unet = buildUnetModel(unet_channels);
                    unet.setTrainingMode(false);
                    unet.loadTrainingCheckpoint(resolved_unet, 1000);
                    unet.setTrainingMode(false);
                    if (is_2ch)
                    {
                        lung_mask = generateUnetMask(&unet, input_tensor);
                        raw_unet_pred = lung_mask;
                    }
                    else
                    {
                        input_tensor = applyUnetMask(&unet, input_tensor, &lung_mask, unet_alpha, true, &raw_unet_pred);
                    }
                }
                syncAndCleanGpu();
                saveUnetCompositeDashboard(raw_unet_pred, gray_320, resolved_out_dir, resolved_img);
            }
            catch (const std::exception& e)
            {
                std::cerr << "  [WARN] U-Net segmentation failed: " << e.what() << "\n";
                lung_mask = Tensor();
            }
        }
        else
        {
            std::cout << "  [WARN] U-Net checkpoint not found: " << resolved_unet << "\n";
        }
    }

    if (is_2ch)
    {
        if (lung_mask.isEmpty())
        {
            std::cerr << "[ERROR] 2-channel classifier requires a valid U-Net checkpoint (" << resolved_unet << ").\n";
            return;
        }
        input_tensor = createTwoChannelBatch(input_tensor, lung_mask);
    }
    else
    {
        input_tensor = input_tensor.view(Shape{ 1, 320, 320, 1 });
    }

    const size_t eff_views = enable_tta ? std::max<size_t>(tta_views, 2) : 1;
    std::vector<float> logits_data = forwardWithTtaLogits(net, input_tensor, eff_views);
    if (logits_data.size() < 10)
    {
        std::cerr << std::format(
            "[ERROR] executeInference: Classifier output has {} elements (expected >= 10).\n",
            logits_data.size());
        return;
    }

    const double inv_t = (std::isfinite(calibration_temp) && calibration_temp > 0.0f)
        ? (1.0 / static_cast<double>(calibration_temp))
        : 1.0;
    std::array<float, 10> probs{};
    for (size_t c = 0; c < 10; ++c)
    {
        const double scaled = std::clamp(static_cast<double>(logits_data[c]) * inv_t, -30.0, 30.0);
        const float p = static_cast<float>(1.0 / (1.0 + std::exp(-scaled)));
        probs[c] = std::isfinite(p) ? std::clamp(p, 0.0f, 1.0f) : 0.0f;
    }
    applyLabelHierarchyToArray(probs, hierarchy_alpha, hierarchy_opacity_alpha);

    std::vector<size_t> active_classes;
    for (size_t c = 0; c < 10; ++c)
    {
        if (probs[c] >= optimal_thresholds[c])
        {
            active_classes.push_back(c);
        }
    }

    std::vector<std::vector<float>> heatmaps_10(10, std::vector<float>(320 * 320, 0.0f));
    if (!active_classes.empty())
    {
        GradcamConfig gc_cfg;
        gc_cfg.edge_blend_factor = 0.85f;
        gc_cfg.enable_multiscale_fusion = true;
        gc_cfg.smoothgrad_samples = 4;
        gc_cfg.smoothgrad_sigma = 0.05f;
        gc_cfg.input_grad_border_margin = 10;

        Gradcam_Engine gradcam(net, gc_cfg);
        auto active_hms = gradcam.generateMultiHeatmaps(input_tensor, active_classes, 320, 320);

        for (size_t idx = 0; idx < active_classes.size(); ++idx)
        {
            if (idx < active_hms.size() && active_hms[idx].size() == 320 * 320)
            {
                heatmaps_10[active_classes[idx]] = std::move(active_hms[idx]);
            }
        }

        if (enable_tta)
        {
            Tensor flipped_input = flipHorizontal(input_tensor);
            auto flip_hms = gradcam.generateMultiHeatmaps(flipped_input, active_classes, 320, 320);
            for (size_t idx = 0; idx < active_classes.size(); ++idx)
            {
                const size_t c = active_classes[idx];
                if (idx < flip_hms.size() && heatmaps_10[c].size() == 320 * 320 && flip_hms[idx].size() == 320 * 320)
                {
                    for (size_t y = 0; y < 320; ++y)
                    {
                        for (size_t x = 0; x < 320; ++x)
                        {
                            size_t dst_idx = y * 320 + x;
                            size_t src_idx = y * 320 + (319 - x);
                            heatmaps_10[c][dst_idx] = 0.5f * (heatmaps_10[c][dst_idx] + flip_hms[idx][src_idx]);
                        }
                    }
                    Gradcam_Engine::minMaxNormalize(heatmaps_10[c]);
                }
            }
        }
    }

    net.resetGradients();
    syncAndCleanGpu();

    finalizeAndSaveInferenceDashboard(
        heatmaps_10,
        lung_mask,
        is_2ch,
        probs,
        gray_320,
        resolved_img,
        resolved_out_dir,
        raw_w,
        raw_h,
        "");
    net.reset();
}

void executeEnsembleInference(
    const Train_Args& base_args,
    const std::vector<std::string>& weight_paths)
{
    using namespace chexlocalize;

    if (weight_paths.size() < 2)
    {
        std::cerr << "[ERROR] executeEnsembleInference requires at least 2 checkpoint paths.\n";
        return;
    }

    const std::string resolved_img = resolveInputFilePath(base_args.infer_image);
    const std::string resolved_unet = resolveInputFilePath(base_args.unet_weights);
    const std::string resolved_out_dir = resolveOutputDirectoryPath(base_args.output_dir);

    if (resolved_img.empty() || !std::filesystem::exists(resolved_img))
    {
        Logger::error(std::format("Image file not found: {}", resolved_img.empty() ? base_args.infer_image : resolved_img), Log_Feature::DATASET_IO, true);
        Logger::flush();
        return;
    }

    std::vector<std::string> resolved_weights;
    resolved_weights.reserve(weight_paths.size());
    for (const auto& w : weight_paths)
    {
        resolved_weights.push_back(resolveInputFilePath(w));
    }

    Logger::info("=== CheXpert Ensemble Inference & Grad-CAM ===", Log_Feature::NONE, true);
    Logger::info(std::format("  Image:    {}", resolved_img), Log_Feature::NONE, true);
    Logger::info(std::format("  Ensemble: {} checkpoints (Logit-Averaging + HiResCAM-Averaging)", resolved_weights.size()), Log_Feature::CHECKPOINT_IO, true);
    for (size_t m = 0; m < resolved_weights.size(); ++m)
    {
        Logger::info(std::format("    [{}/{}] {}", m + 1, resolved_weights.size(), resolved_weights[m]), Log_Feature::CHECKPOINT_IO, true);
    }
    Logger::info(std::format("  Output:   {}", resolved_out_dir), Log_Feature::NONE, true);
    Logger::info(std::format("  U-Net:    {}", base_args.use_unet_masking ? std::format("ON (ch={}, {})", base_args.unet_channels, resolved_unet) : "AUTO/OFF"), Log_Feature::NONE, true);
    Logger::info(std::format("  TTA:      {}", base_args.enable_tta ? "ON" : "OFF"), Log_Feature::NONE, true);

    int raw_w = 0;
    int raw_h = 0;
    std::vector<uint8_t> gray_320;
    std::vector<float> norm_320;
    if (!loadGrayscale320(resolved_img, raw_w, raw_h, gray_320, norm_320))
    {
        return;
    }

    const Execution_Target target = base_args.target;
    Tensor base_input_nchw(Shape{ 1, 1, 320, 320 }, std::move(norm_320), target);
    Tensor lung_mask;
    std::vector<float> mediastinum_mask_vals;
    bool unet_attempted = false;
    bool any_2ch = false;

    std::array<double, 10> sum_logits{};
    std::vector<std::vector<double>> sum_heatmaps_10(10, std::vector<double>(320 * 320, 0.0));
    std::array<size_t, 10> heatmap_counts{};

    GradcamConfig gc_cfg;
    gc_cfg.edge_blend_factor = 0.85f;
    gc_cfg.enable_multiscale_fusion = true;
    gc_cfg.smoothgrad_samples = 4;
    gc_cfg.smoothgrad_sigma = 0.05f;
    gc_cfg.input_grad_border_margin = 10;

    const size_t num_models = resolved_weights.size();
    std::vector<double> model_weights(num_models, 1.0 / static_cast<double>(num_models));
    if (!base_args.ensemble_ratios.empty())
    {
        if (base_args.ensemble_ratios.size() != num_models)
        {
            std::cerr << std::format("[ERROR] --ensemble-ratios count ({}) does not match --ensemble-weights count ({}).\n",
                base_args.ensemble_ratios.size(), num_models);
            return;
        }
        double sum_w = 0.0;
        for (float r : base_args.ensemble_ratios) sum_w += static_cast<double>(r);
        if (sum_w <= 0.0)
        {
            std::cerr << "[ERROR] Sum of --ensemble-ratios must be > 0.\n";
            return;
        }
        for (size_t m = 0; m < num_models; ++m)
        {
            model_weights[m] = static_cast<double>(base_args.ensemble_ratios[m]) / sum_w;
        }
    }

    const size_t eff_views = base_args.enable_tta ? std::max<size_t>(base_args.tta_views, 2) : 1;
    std::cout << "[2/4] Loading ensemble models & [3/4] Running Logit + HiResCAM pass...\n";
    for (size_t m = 0; m < num_models; ++m)
    {
        auto net = buildClassifierModel(base_args);
        net->setTrainingMode(false);
        if (!loadModelWeights(*net, resolved_weights[m]))
        {
            std::cerr << "[ERROR] Failed to load ensemble weights from: " << resolved_weights[m] << "\n";
            return;
        }
        net->setTrainingMode(false);
        if (base_args.lambda_gmp > 0.0f)
        {
            if (auto* ms = dynamic_cast<Multi_Scale_ResNet18_Balanced_Layer*>(net->getLayers()[0].get()))
            {
                ms->setLambdaGmp(base_args.lambda_gmp);
            }
        }

        const bool is_2ch = isTwoChannelClassifier(*net);
        if (is_2ch)
        {
            any_2ch = true;
        }

        if ((base_args.use_unet_masking || is_2ch) && !unet_attempted)
        {
            unet_attempted = true;
            if (is_2ch && !base_args.use_unet_masking)
            {
                std::cout << "  [INFO] 2-channel checkpoint detected; enabling U-Net for lung mask channel.\n";
            }
            std::error_code unet_ec;
            if (std::filesystem::is_regular_file(resolved_unet, unet_ec))
            {
                std::cout << "  Running U-Net lung segmentation (" << resolved_unet << ")...\n";
                try
                {
                    {
                        Neural_Network unet = buildUnetModel(base_args.unet_channels);
                        unet.setTrainingMode(false);
                        unet.loadTrainingCheckpoint(resolved_unet, 1000);
                        unet.setTrainingMode(false);
                        lung_mask = generateUnetMask(&unet, base_input_nchw);
                    }
                    syncAndCleanGpu();
                    if (!lung_mask.isEmpty())
                    {
                        mediastinum_mask_vals = lung_mask.getData();
                        fillMediastinumAndHeart(mediastinum_mask_vals, 1, 320, 320);
                        saveUnetCompositeDashboard(lung_mask, gray_320, resolved_out_dir, resolved_img);
                    }
                }
                catch (const std::exception& e)
                {
                    std::cerr << "  [WARN] U-Net segmentation failed: " << e.what() << "\n";
                    lung_mask = Tensor();
                }
            }
            else
            {
                std::cout << "  [WARN] U-Net checkpoint not found: " << resolved_unet << "\n";
            }
        }

        Tensor model_input;
        if (is_2ch)
        {
            if (lung_mask.isEmpty())
            {
                std::cerr << "[ERROR] 2-channel classifier requires a valid U-Net checkpoint (" << resolved_unet << ").\n";
                return;
            }
            model_input = createTwoChannelBatch(base_input_nchw, lung_mask);
        }
        else if (base_args.use_unet_masking && !mediastinum_mask_vals.empty())
        {
            model_input = applyOneChannelMaskValues(base_input_nchw, mediastinum_mask_vals, base_args.unet_residual_alpha);
        }
        else
        {
            model_input = base_input_nchw.view(Shape{ 1, 320, 320, 1 });
        }

        std::cout << std::format("  >> [Ensemble {}/{}] Running forward + HiResCAM...\n", m + 1, num_models);
        std::vector<float> logits_data = forwardWithTtaLogits(*net, model_input, eff_views);
        if (logits_data.size() < 10)
        {
            std::cerr << std::format(
                "[ERROR] executeEnsembleInference: Classifier output has {} elements (expected >= 10).\n",
                logits_data.size());
            return;
        }

        const float model_temp = (m < base_args.model_temperatures.size() && base_args.model_temperatures[m] > 0.0f)
            ? base_args.model_temperatures[m]
            : 1.0f;
        const double w_over_t = model_weights[m] / static_cast<double>(model_temp);
        for (size_t c = 0; c < 10; ++c)
        {
            if (std::isfinite(logits_data[c]))
            {
                sum_logits[c] += w_over_t * static_cast<double>(logits_data[c]);
            }
        }

        std::vector<size_t> candidate_classes;
        size_t model_best_c = 0;
        float model_best_p = -1.0f;
        for (size_t c = 0; c < 10; ++c)
        {
            const float lval = std::isfinite(logits_data[c]) ? std::clamp(logits_data[c], -30.0f, 30.0f) : 0.0f;
            const float p = 1.0f / (1.0f + std::exp(-lval));
            if (p > model_best_p)
            {
                model_best_p = p;
                model_best_c = c;
            }
            if (p >= optimal_thresholds[c] - 0.12f)
            {
                candidate_classes.push_back(c);
            }
        }
        if (candidate_classes.empty())
        {
            candidate_classes.push_back(model_best_c);
        }

        Gradcam_Engine gradcam(*net, gc_cfg);
        auto candidate_hms = gradcam.generateMultiHeatmaps(model_input, candidate_classes, 320, 320);

        if (base_args.enable_tta && candidate_hms.size() == candidate_classes.size())
        {
            Tensor flipped_input = flipHorizontal(model_input);
            auto flip_hms = gradcam.generateMultiHeatmaps(flipped_input, candidate_classes, 320, 320);
            if (flip_hms.size() == candidate_classes.size())
            {
                for (size_t idx = 0; idx < candidate_classes.size(); ++idx)
                {
                    if (candidate_hms[idx].size() == 320 * 320 && flip_hms[idx].size() == 320 * 320)
                    {
                        for (size_t y = 0; y < 320; ++y)
                        {
                            for (size_t x = 0; x < 320; ++x)
                            {
                                size_t dst_idx = y * 320 + x;
                                size_t src_idx = y * 320 + (319 - x);
                                candidate_hms[idx][dst_idx] = 0.5f * (candidate_hms[idx][dst_idx] + flip_hms[idx][src_idx]);
                            }
                        }
                        Gradcam_Engine::minMaxNormalize(candidate_hms[idx]);
                    }
                }
            }
        }

        for (size_t idx = 0; idx < candidate_classes.size(); ++idx)
        {
            const size_t c = candidate_classes[idx];
            if (idx < candidate_hms.size() && candidate_hms[idx].size() == 320 * 320)
            {
                for (size_t p = 0; p < 320 * 320; ++p)
                {
                    if (std::isfinite(candidate_hms[idx][p]))
                    {
                        sum_heatmaps_10[c][p] += static_cast<double>(candidate_hms[idx][p]);
                    }
                }
                ++heatmap_counts[c];
            }
        }

        net->resetGradients();
        net->reset();
        net.reset();
        syncAndCleanGpu();
    }

    const double global_inv_t = (std::isfinite(base_args.calibration_temperature) && base_args.calibration_temperature > 0.0f)
        ? (1.0 / static_cast<double>(base_args.calibration_temperature))
        : 1.0;
    std::array<float, 10> probs{};
    std::vector<std::vector<float>> heatmaps_10(10, std::vector<float>(320 * 320, 0.0f));
    for (size_t c = 0; c < 10; ++c)
    {
        const double avg_logit = std::clamp(sum_logits[c] * global_inv_t, -30.0, 30.0);
        const float p = static_cast<float>(1.0 / (1.0 + std::exp(-avg_logit)));
        probs[c] = std::isfinite(p) ? std::clamp(p, 0.0f, 1.0f) : 0.0f;

        if (heatmap_counts[c] > 0)
        {
            const double inv_hm = 1.0 / static_cast<double>(heatmap_counts[c]);
            for (size_t q = 0; q < 320 * 320; ++q)
            {
                heatmaps_10[c][q] = static_cast<float>(sum_heatmaps_10[c][q] * inv_hm);
            }
            Gradcam_Engine::minMaxNormalize(heatmaps_10[c]);
        }
    }
    applyLabelHierarchyToArray(probs, base_args.hierarchy_alpha, base_args.hierarchy_opacity_alpha);

    Tensor mask_for_eval = lung_mask;
    if (!any_2ch && !mediastinum_mask_vals.empty())
    {
        mask_for_eval = Tensor(Shape{ 1, 1, 320, 320 }, mediastinum_mask_vals, Execution_Target::CPU);
    }

    finalizeAndSaveInferenceDashboard(
        heatmaps_10,
        mask_for_eval,
        any_2ch,
        probs,
        gray_320,
        resolved_img,
        resolved_out_dir,
        raw_w,
        raw_h,
        std::format("Logit-Averaging Ensemble ({} models)", resolved_weights.size()));
}

void printOptimalThresholds()
{
    std::string source_info = current_thresholds_path.empty()
        ? "Default (in-memory)"
        : current_thresholds_path;

    std::cout << "\n=== CheXpert Decision Thresholds (" << source_info << ") ===\n";
    for (size_t c = 0; c < 10; ++c)
    {
        std::cout << std::format("  [{:2d}] {:<26} : {:5.1f}% ({:5.3f})\n",
            c + 1, CHEXLOCALIZE_10_NAMES[c],
            optimal_thresholds[c] * 100.0f, optimal_thresholds[c]);
    }
    std::cout << "  [S] Save JSON  [L] Load JSON  [R] Reset defaults  [Enter] Back: ";

    std::string sub_choice;
    std::getline(std::cin, sub_choice);
    if (sub_choice == "S" || sub_choice == "s")
    {
        saveThresholdsToJson(current_thresholds_path.empty() ? "chexpert_thresholds.json" : current_thresholds_path, optimal_thresholds);
    }
    else if (sub_choice == "L" || sub_choice == "l")
    {
#ifdef _WIN32
        std::vector<std::pair<std::wstring, std::wstring>> filters = {
            { L"JSON Files (*.json)", L"*.json" },
            { L"All Files (*.*)", L"*.*" } };
        std::string picked = openWindowsFileDialog(filters, "Select Thresholds JSON", "json");
        if (!picked.empty())
        {
            loadThresholdsFromJson(picked, optimal_thresholds);
        }
#else
        std::cout << "Path to thresholds JSON: ";
        std::string p;
        std::getline(std::cin, p);
        if (!p.empty())
        {
            loadThresholdsFromJson(p, optimal_thresholds);
        }
#endif
    }
    else if (sub_choice == "R" || sub_choice == "r")
    {
        optimal_thresholds = DEFAULT_THRESHOLDS;
        current_thresholds_path = "";
        std::cout << "[INFO] Reset thresholds to defaults.\n";
    }
}

bool saveOptimalThresholdsCsv(const std::string& path, const Threshold_Optimization_Result& opt_res)
{
    if (path.empty())
    {
        return false;
    }
    std::error_code ec;
    const auto parent = std::filesystem::path(path).parent_path();
    if (!parent.empty())
    {
        std::filesystem::create_directories(parent, ec);
        if (ec)
        {
            return false;
        }
    }
    std::ofstream txt_out(path, std::ios::trunc);
    if (!txt_out.is_open())
    {
        return false;
    }
    txt_out << "Index,Pathology,AUC,Optimal_Threshold,Accuracy,F05_Score,F1_Score\n";
    for (size_t c = 0; c < 10; ++c)
    {
        txt_out << std::format("{},{},{:.4f},{:.2f},{:.1f}%,{:.3f},{:.3f}\n",
            c + 1, CHEXLOCALIZE_10_NAMES[c], opt_res.auc_scores[c],
            opt_res.optimal_thresholds[c], opt_res.new_accuracies[c], opt_res.new_f05_scores[c], opt_res.new_f1_scores[c]);
    }
    txt_out << std::format("-,Macro,{:.4f},-,{:.1f}%,{:.3f},{:.3f}\n",
        opt_res.macro_auc, opt_res.overall_new_accuracy, opt_res.macro_new_f05, opt_res.macro_new_f1);
    txt_out.flush();
    return txt_out.good();
}

std::unique_ptr<Neural_Network> buildClassifierModel(const Train_Args& args)
{
    const Execution_Target target = Tensor::getDefaultExecutionTarget();
    uint32_t in_channels = args.use_mask_channel ? 2 : 1;
    std::unique_ptr<Neural_Network> net;
    if (args.use_csra_head)
    {
        net = CheXpert_Classifier::buildCsraModel(target, in_channels, 320, 320, args.lambda_csra, 0.30f);
    }
    else
    {
        net = CheXpert_Classifier::buildModel(target, in_channels, 320, 320, args.lambda_gmp, 0.30f);
    }

    if (target == Execution_Target::VULKAN_GPU)
    {
        net->enableMixedPrecision(true);
        net->enableStaticGraph(!args.use_unet_masking && !args.use_mask_channel);
        net->enableCooperativeMatrix(true);
    }
    net->applyExecutionOptions(args.execution_options);

    net->setCostFunction<Asl_Cost>(
        args.asl_gamma_pos, args.asl_gamma_neg, args.asl_clip_margin, 1e-7f, target);

    float min_lr = std::min(std::max(args.lr * 0.05f, 1e-7f), args.lr * 0.5f);
    configureAdamWithScheduler(*net, args.lr, min_lr, args.epochs, args.weight_decay, true, args.max_grad_norm);

    size_t no_decay_count = net->getNoDecayParameters().size();
    if (args.use_csra_head)
    {
        std::cout << std::format("  [MODEL] ResNet-18 Multi-Scale ({}-ch) + Multi-Scale CSRA Head (80/160/320, T=1/4, lambda={:.2f}, Drop0.3->10), {} no-decay params.\n",
            in_channels, args.lambda_csra, no_decay_count);
    }
    else
    {
        std::cout << std::format("  [MODEL] ResNet-18 Multi-Scale ({}-ch) + MLP Head (560->256->10), {} no-decay params.\n",
            in_channels, no_decay_count);
    }

    return net;
}

}
