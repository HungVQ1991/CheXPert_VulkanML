#include "chexpert_app.h"

namespace chexpert_app
{

namespace
{

std::string trimLine(std::string s)
{
    while (!s.empty() && std::isspace(static_cast<unsigned char>(s.front())))
    {
        s.erase(s.begin());
    }
    while (!s.empty() && std::isspace(static_cast<unsigned char>(s.back())))
    {
        s.pop_back();
    }
    return s;
}

std::string promptString(const std::string& label, const std::string& default_val)
{
    std::cout << "  " << label;
    if (!default_val.empty())
    {
        std::cout << " [" << default_val << "]";
    }
    std::cout << ": ";
    std::string line;
    if (!std::getline(std::cin, line))
    {
        return default_val;
    }
    line = trimLine(std::move(line));
    return line.empty() ? default_val : line;
}

size_t promptSizeT(const std::string& label, size_t default_val, size_t min_val = 0)
{
    std::cout << "  " << label << " [" << default_val << "]: ";
    std::string line;
    if (!std::getline(std::cin, line))
    {
        return default_val;
    }
    line = trimLine(std::move(line));
    if (line.empty())
    {
        return default_val;
    }
    try
    {
        if (line.find('-') != std::string::npos)
        {
            throw std::invalid_argument("negative");
        }
        size_t pos = 0;
        size_t val = std::stoull(line, &pos);
        if (pos != line.size() || val < min_val)
        {
            throw std::invalid_argument("range");
        }
        return val;
    }
    catch (...)
    {
        std::cerr << "  [WARN] Invalid integer; using " << default_val << ".\n";
        return default_val;
    }
}

float promptFloat(const std::string& label, float default_val, float min_val, float max_val, bool strictly_positive = false)
{
    std::cout << std::format("  {} [{}]: ", label, default_val);
    std::string line;
    if (!std::getline(std::cin, line))
    {
        return default_val;
    }
    line = trimLine(std::move(line));
    if (line.empty())
    {
        return default_val;
    }
    try
    {
        size_t pos = 0;
        float val = std::stof(line, &pos);
        if (pos != line.size() || !std::isfinite(val) || val < min_val || val > max_val ||
            (strictly_positive && val <= 0.0f))
        {
            throw std::invalid_argument("range");
        }
        return val;
    }
    catch (...)
    {
        std::cerr << std::format("  [WARN] Invalid value; using {}.\n", default_val);
        return default_val;
    }
}

bool promptYesNo(const std::string& label, bool default_val)
{
    std::cout << "  " << label << (default_val ? " [Y/n]: " : " [y/N]: ");
    std::string line;
    if (!std::getline(std::cin, line))
    {
        return default_val;
    }
    line = trimLine(std::move(line));
    if (line.empty())
    {
        return default_val;
    }
    return line == "y" || line == "Y" || line == "yes" || line == "YES";
}

std::string findDefaultUnetCheckpoint()
{
    const std::string best = resolveInputFilePath("output/unet/unet_best.nnck");
    if (std::filesystem::exists(best))
    {
        return best;
    }
    const std::string latest = resolveInputFilePath("output/unet/unet_latest.nnck");
    if (std::filesystem::exists(latest))
    {
        return latest;
    }
    return "";
}

std::string promptFilePath(
    const std::string& label,
    const std::string& default_val,
    const std::vector<std::pair<std::wstring, std::wstring>>& filters,
    const std::string& dialog_title,
    const std::string& default_ext,
    bool allow_none)
{
    std::cout << "  " << label << " [" << (default_val.empty() ? "none" : default_val) << "]";
#ifdef _WIN32
    std::cout << " ('b'=browse";
    if (allow_none)
    {
        std::cout << ", 'none'=clear";
    }
    std::cout << ")";
#else
    if (allow_none)
    {
        std::cout << " ('none'=clear)";
    }
#endif
    std::cout << ": ";

    std::string line;
    if (!std::getline(std::cin, line))
    {
        return default_val;
    }
    line = trimLine(std::move(line));
    if (line.empty())
    {
        return default_val;
    }
    if (allow_none && (line == "none" || line == "NONE"))
    {
        return "";
    }
#ifdef _WIN32
    if (line == "b" || line == "B")
    {
        std::string picked = openWindowsFileDialog(filters, dialog_title, default_ext);
        return picked.empty() ? default_val : picked;
    }
#else
    (void)filters;
    (void)dialog_title;
    (void)default_ext;
#endif
    return line;
}

void runInteractiveTrainClassifier(const Train_Args& base_args, Execution_Target target)
{
    Train_Args args = base_args;
    args.target = target;
    args.output_dir = resolveOutputDirectoryPath(base_args.output_dir.empty() ? "output/chexpert" : base_args.output_dir);

    const std::vector<std::pair<std::wstring, std::wstring>> ckpt_filters = {
        { L"Checkpoint Files (*.nnck;*.bin)", L"*.nnck;*.bin" },
        { L"All Files (*.*)", L"*.*" } };

    std::cout << "\n=== Train CheXpert Classifier ===\n";
    args.resume_path = promptFilePath(
        "Resume checkpoint", args.resume_path, ckpt_filters, "Select Classifier Checkpoint", "nnck", true);
    if (!args.resume_path.empty())
    {
        args.resume_path = resolveInputFilePath(args.resume_path);
    }

    bool is_nnck = false;
    if (!args.resume_path.empty())
    {
        auto header_info = inspectCheckpointHeader(args.resume_path);
        if (header_info.is_nnck)
        {
            is_nnck = true;
            args.lr = header_info.learning_rate;
            std::cout << std::format("  Checkpoint .nnck: completed {} epochs, saved lr={:.6f}\n",
                header_info.epoch, header_info.learning_rate);
        }
    }

    args.use_csra_head = true;

    const bool resuming_mlp_for_csra = !args.resume_path.empty() &&
        (args.resume_path.find("csra") == std::string::npos);
    if (!args.resume_path.empty())
    {
        size_t default_freeze = (base_args.freeze_backbone_epochs > 0)
            ? base_args.freeze_backbone_epochs
            : (resuming_mlp_for_csra ? size_t(2) : size_t(0));
        args.freeze_backbone_epochs = promptSizeT("Freeze backbone epochs", default_freeze, 0);
    }

    args.epochs = promptSizeT("Epochs", std::max<size_t>(1, base_args.epochs), 1);
    args.batch_size = promptSizeT("Batch size", std::max<size_t>(1, base_args.batch_size), 1);
    args.accum_steps = promptSizeT("Accum steps", std::max<size_t>(1, base_args.accum_steps), 1);

    float default_lr = resuming_mlp_for_csra
        ? 2e-4f
        : (is_nnck ? ((args.lr < 1e-6f) ? 2e-5f : args.lr) : (args.use_csra_head ? 2e-4f : base_args.lr));
    float entered_lr = promptFloat("Learning rate", default_lr, 1e-8f, 1.0f, true);
    if (entered_lr != default_lr)
    {
        args.lr_specified = true;
    }
    args.lr = entered_lr;

    if (promptYesNo("Configure advanced options?", false))
    {
        if (args.use_csra_head)
        {
            args.lambda_csra = promptFloat("CSRA attention lambda", base_args.lambda_csra, 0.0f, 10.0f);
        }
        args.weight_decay = promptFloat("Weight decay", base_args.weight_decay, 0.0f, 1.0f);
        args.max_train_samples = promptSizeT("Max train samples (0=all)", base_args.max_train_samples, 0);

        size_t u_choice = promptSizeT("Uncertainty policy (1=U-Selective [U-Ignore/U-Ones], 2=U-Soft, 3=U-Stanford)", 1, 1);
        if (u_choice == 2)
        {
            args.uncertainty_policy = Uncertainty_Policy::U_SOFT_MULTI_LABEL;
        }
        else if (u_choice == 3)
        {
            args.uncertainty_policy = Uncertainty_Policy::U_STANFORD;
        }
        else
        {
            args.uncertainty_policy = Uncertainty_Policy::U_IGNORE_SELECTIVE;
        }

        size_t sm_choice = promptSizeT("Sampling mode (1=Balanced, 2=Random, 3=Shuffle)", 1, 1);
        if (sm_choice == 2)
        {
            args.sampling_mode = Batch_Sampling_Mode::DYNAMIC_RANDOM;
        }
        else if (sm_choice == 3)
        {
            args.sampling_mode = Batch_Sampling_Mode::EPOCH_SHUFFLE;
        }
        else
        {
            args.sampling_mode = Batch_Sampling_Mode::BALANCED_CLASS;
        }

        args.use_mask_channel = promptYesNo("Use 2-channel stem [Image, Mask]?", args.use_mask_channel);
        args.use_unet_masking = args.use_mask_channel || promptYesNo("Use U-Net gating?", args.use_unet_masking);
        args.enable_augment = promptYesNo("Enable data augmentation?", args.enable_augment);
        args.enable_tta = promptYesNo("Enable validation TTA?", args.enable_tta);
        args.enable_ema = promptYesNo("Enable GPU Weight EMA?", args.enable_ema);
        if (args.enable_ema)
        {
            args.ema_decay = promptFloat("EMA max decay", base_args.ema_decay, 0.0f, 0.9999f);
        }
    }

    if (args.use_mask_channel && args.mask_cache_bin.empty())
    {
        const std::string default_cache = resolveInputFilePath("data/chexpert_masks_80x80.bin");
        if (std::filesystem::exists(default_cache))
        {
            args.mask_cache_bin = default_cache;
        }
    }

    auto net = buildClassifierModel(args);
    executeTraining(*net, args);
    syncAndCleanGpu();
}

void runInteractiveInferClassifier(const Train_Args& base_args)
{
    const std::vector<std::pair<std::wstring, std::wstring>> img_filters = {
        { L"Image Files (*.jpg;*.jpeg;*.png;*.ppm;*.bmp)", L"*.jpg;*.jpeg;*.png;*.ppm;*.bmp" },
        { L"All Files (*.*)", L"*.*" } };
    const std::vector<std::pair<std::wstring, std::wstring>> ckpt_filters = {
        { L"Model Files (*.nnck;*.bin)", L"*.nnck;*.bin" },
        { L"All Files (*.*)", L"*.*" } };

    std::cout << "\n=== Infer Image (Classifier + Grad-CAM) ===\n";
    std::string img_path = resolveInputFilePath(promptFilePath(
        "Image path", base_args.infer_image, img_filters, "Select Chest X-ray Image", "jpg", false));
    if (img_path.empty() || !std::filesystem::exists(img_path))
    {
        std::cerr << "[ERROR] Image file not found: " << (img_path.empty() ? "(none)" : img_path) << "\n";
        return;
    }

    std::string default_weights = !base_args.resume_path.empty() ? base_args.resume_path : findDefaultWeights();
    std::string weights_path = resolveInputFilePath(promptFilePath(
        "Model weights", default_weights, ckpt_filters, "Select Classifier Weights", "nnck", false));
    if (weights_path.empty() || !std::filesystem::exists(weights_path))
    {
        std::cerr << "[ERROR] Valid checkpoint not found: " << (weights_path.empty() ? "(none)" : weights_path) << "\n";
        return;
    }

    std::vector<std::string> infer_weights{ weights_path };
    if (promptYesNo("Add more checkpoints for Logit-Averaging Ensemble?", false))
    {
        while (true)
        {
            std::string extra = promptFilePath(
                std::format("Ensemble checkpoint #{} ('none'/empty=done)", infer_weights.size() + 1),
                "", ckpt_filters, "Select Additional Classifier Checkpoint", "nnck", true);
            if (extra.empty())
            {
                break;
            }
            extra = resolveInputFilePath(extra);
            if (!std::filesystem::exists(extra))
            {
                std::cerr << "  [WARN] File not found, skipped: " << extra << "\n";
                continue;
            }
            infer_weights.push_back(std::move(extra));
        }
    }

    std::string unet_weights = resolveInputFilePath(base_args.unet_weights.empty() ? "output/unet/unet_best.nnck" : base_args.unet_weights);
    bool use_unet = std::filesystem::exists(unet_weights) ? promptYesNo("Use U-Net lung mask?", true) : false;
    if (use_unet && !std::filesystem::exists(unet_weights))
    {
        unet_weights = resolveInputFilePath(promptFilePath("U-Net weights", unet_weights, ckpt_filters, "Select U-Net Checkpoint", "nnck", false));
    }
    bool enable_tta = promptYesNo("Use horizontal-flip TTA?", base_args.enable_tta);
    std::string out_dir = resolveOutputDirectoryPath(promptString("Output dir", base_args.output_dir.empty() ? "output/chexpert" : base_args.output_dir));

    tryAutoLoadThresholds(base_args.thresholds_file);
    Train_Args infer_args = base_args;
    infer_args.infer_image = img_path;
    infer_args.output_dir = out_dir;
    infer_args.use_unet_masking = use_unet;
    infer_args.unet_weights = unet_weights;
    infer_args.enable_tta = enable_tta;
    if (infer_weights.size() >= 2)
    {
        infer_args.ensemble_weights = infer_weights;
        executeEnsembleInference(infer_args, infer_weights);
    }
    else
    {
        auto net = buildClassifierModel(infer_args);
        executeInference(*net, img_path, weights_path, out_dir, use_unet, unet_weights, base_args.unet_channels, base_args.unet_residual_alpha, enable_tta);
    }
    syncAndCleanGpu();
}

void runInteractiveOptimizeThresholds(const Train_Args& base_args)
{
    const std::vector<std::pair<std::wstring, std::wstring>> ckpt_filters = {
        { L"Model Files (*.nnck;*.bin)", L"*.nnck;*.bin" },
        { L"All Files (*.*)", L"*.*" } };
    const std::vector<std::pair<std::wstring, std::wstring>> bin_filters = {
        { L"Dataset Bin Files (*.bin)", L"*.bin" },
        { L"All Files (*.*)", L"*.*" } };

    std::cout << "\n=== Evaluate & Optimize Thresholds (AUC-ROC) ===\n";
    std::string default_weights = !base_args.resume_path.empty() ? base_args.resume_path : findDefaultWeights();
    std::string weights_path = resolveInputFilePath(promptFilePath(
        "Model weights", default_weights, ckpt_filters, "Select Classifier Weights", "nnck", false));
    if (weights_path.empty() || !std::filesystem::exists(weights_path))
    {
        std::cerr << "[ERROR] Valid checkpoint not found: " << (weights_path.empty() ? "(none)" : weights_path) << "\n";
        return;
    }

    std::vector<std::string> eval_weights{ weights_path };
    if (promptYesNo("Add more checkpoints for Logit-Averaging Ensemble?", false))
    {
        while (true)
        {
            std::string extra = promptFilePath(
                std::format("Ensemble checkpoint #{} ('none'/empty=done)", eval_weights.size() + 1),
                "", ckpt_filters, "Select Additional Classifier Checkpoint", "nnck", true);
            if (extra.empty())
            {
                break;
            }
            extra = resolveInputFilePath(extra);
            if (!std::filesystem::exists(extra))
            {
                std::cerr << "  [WARN] File not found, skipped: " << extra << "\n";
                continue;
            }
            eval_weights.push_back(std::move(extra));
        }
    }

    std::string val_bin = resolveInputFilePath(promptFilePath(
        "Validation binary", base_args.val_bin.empty() ? "data/chexpert_val_320x320.bin" : base_args.val_bin,
        bin_filters, "Select Validation Dataset", "bin", false));
    if (val_bin.empty() || !std::filesystem::exists(val_bin))
    {
        std::cerr << "[ERROR] Validation dataset not found: " << val_bin << "\n";
        return;
    }

    CheXpert_Dataset val_dataset;
    try
    {
        val_dataset.open(val_bin);
    }
    catch (const std::exception& e)
    {
        std::cerr << "[ERROR] Cannot open validation dataset: " << e.what() << "\n";
        return;
    }

    const size_t default_max_samples = (val_dataset.size() > 202) ? val_dataset.size() : base_args.max_val_samples;
    size_t max_samples = promptSizeT("Max samples (0=all)", default_max_samples, 0);

    CheXpert_Mask_Cache val_mask_cache;
    const std::string matching_cache = findMatchingMaskCachePath(val_bin);
    const bool has_matching_cache = !matching_cache.empty() && val_mask_cache.open(matching_cache) && val_mask_cache.size() == val_dataset.size();
    if (has_matching_cache)
    {
        std::cout << std::format("  [2-CH] Using validation mask cache: {} ({} samples)\n", matching_cache, val_mask_cache.size());
    }

    std::string default_unet = findDefaultUnetCheckpoint();
    std::unique_ptr<Neural_Network> unet_opt;
    if (!has_matching_cache && !default_unet.empty() && promptYesNo("Use U-Net lung mask?", false))
    {
        unet_opt = std::make_unique<Neural_Network>(buildUnetModel(base_args.unet_channels));
        unet_opt->setTrainingMode(false);
        try
        {
            unet_opt->loadTrainingCheckpoint(default_unet, 1000);
        }
        catch (const std::exception& e)
        {
            std::cerr << "  [WARN] Failed to load U-Net checkpoint (" << default_unet << "): " << e.what() << "\n";
            unet_opt.reset();
        }
    }

    Train_Args opt_args = base_args;
    opt_args.use_unet_masking = (has_matching_cache || unet_opt != nullptr);
    bool enable_tta = promptYesNo("Use horizontal-flip TTA?", base_args.enable_tta);
    const size_t eval_bs = has_matching_cache ? 16 : (unet_opt ? 2 : 8);

    Threshold_Optimization_Result opt_res{};
    if (eval_weights.size() > 1)
    {
        try
        {
            opt_res = optimizeThresholdsAndEvaluateEnsemble(
                opt_args, eval_weights, val_dataset, max_samples, eval_bs, unet_opt.get(),
                base_args.unet_residual_alpha, base_args.unet_preserve_mediastinum, enable_tta,
                0.10f, 0.90f, has_matching_cache ? &val_mask_cache : nullptr);
        }
        catch (const std::exception& e)
        {
            std::cerr << "[ERROR] Ensemble evaluation failed: " << e.what() << "\n";
            return;
        }
    }
    else
    {
        auto net = buildClassifierModel(opt_args);
        if (!loadModelWeights(*net, weights_path))
        {
            std::cerr << "[ERROR] Failed loading checkpoint: " << weights_path << "\n";
            return;
        }
        if (isTwoChannelClassifier(*net) && !has_matching_cache && !unet_opt)
        {
            std::cerr << "[ERROR] 2-channel classifier requires a valid mask cache or U-Net checkpoint.\n";
            return;
        }

        opt_res = optimizeThresholdsAndComputeAuc(
            *net, val_dataset, max_samples, eval_bs, unet_opt.get(),
            base_args.unet_residual_alpha, base_args.unet_preserve_mediastinum, false, enable_tta,
            0.10f, 0.90f, has_matching_cache ? &val_mask_cache : nullptr);
    }
    printThresholdOptimizationReport(opt_res);
    syncAndCleanGpu();

    if (promptYesNo("Apply & save tuned thresholds?", true))
    {
        optimal_thresholds = opt_res.optimal_thresholds;
        const std::string out_dir = resolveOutputDirectoryPath(base_args.output_dir.empty() ? "output/chexpert" : base_args.output_dir);
        std::filesystem::create_directories(out_dir);
        saveThresholdsToJson(out_dir + "/chexpert_thresholds.json", optimal_thresholds);
        saveThresholdsToJson("chexpert_thresholds.json", optimal_thresholds);

        const std::string csv_path = out_dir + "/chexpert_optimal_thresholds.txt";
        if (saveOptimalThresholdsCsv(csv_path, opt_res))
        {
            std::cout << "[INFO] Exported threshold table to: " << csv_path << "\n";
        }
    }
}

void runInteractiveTrainUnet(const Train_Args& base_args)
{
    const std::vector<std::pair<std::wstring, std::wstring>> bin_filters = {
        { L"Segmentation Bin Files (*.bin)", L"*.bin" },
        { L"All Files (*.*)", L"*.*" } };
    const std::vector<std::pair<std::wstring, std::wstring>> ckpt_filters = {
        { L"Checkpoint Files (*.nnck)", L"*.nnck" },
        { L"All Files (*.*)", L"*.*" } };

    std::cout << "\n=== Train Lung U-Net ===\n";
    std::string seg_bin = resolveInputFilePath(promptFilePath(
        "Segmentation binary", base_args.seg_bin.empty() ? "data/chest-segment/chest_seg_320x320.bin" : base_args.seg_bin,
        bin_filters, "Select Segmentation Dataset", "bin", false));
    if (!std::filesystem::exists(seg_bin))
    {
        std::cerr << "[ERROR] Segmentation dataset not found: " << seg_bin << "\n";
        return;
    }

    std::string default_resume = !base_args.unet_resume_path.empty() ? base_args.unet_resume_path : findDefaultUnetCheckpoint();
    std::string resume_path = resolveInputFilePath(promptFilePath(
        "Resume checkpoint", default_resume, ckpt_filters, "Select U-Net Checkpoint", "nnck", true));

    float default_lr = 1e-4f;
    if (!resume_path.empty() && std::filesystem::exists(resume_path))
    {
        auto header_info = inspectCheckpointHeader(resume_path);
        if (header_info.is_nnck && header_info.learning_rate > 0.0f)
        {
            default_lr = header_info.learning_rate;
            std::cout << std::format("  Checkpoint .nnck: epoch {}, saved lr={:.6f}\n",
                header_info.epoch, header_info.learning_rate);
        }
    }

    size_t unet_epochs = promptSizeT("Epochs", 10, 1);
    size_t unet_bs = promptSizeT("Batch size", std::max<size_t>(1, base_args.unet_batch_size), 1);
    size_t unet_accum = promptSizeT("Accum steps", std::max<size_t>(1, base_args.unet_accum_steps), 1);
    float entered_lr = promptFloat("Learning rate", default_lr, 1e-8f, 1.0f, true);
    bool lr_specified = (entered_lr != default_lr);
    uint32_t base_ch = static_cast<uint32_t>(promptSizeT("Base channels", base_args.unet_channels, 8));
    size_t max_train = promptSizeT("Max train samples (0=all)", base_args.max_train_samples, 0);
    size_t max_val = (max_train > 0) ? promptSizeT("Max val samples", std::max<size_t>(2, std::min<size_t>(200, max_train / 2)), 1) : 0;

    executeUnetTraining(seg_bin, unet_epochs, unet_bs, unet_accum, entered_lr, lr_specified, base_ch, resume_path, max_train, max_val);
    syncAndCleanGpu();
}

void runInteractiveUnetInferOrDiag(const Train_Args& base_args)
{
    const std::vector<std::pair<std::wstring, std::wstring>> ckpt_filters = {
        { L"Checkpoint Files (*.nnck)", L"*.nnck" },
        { L"All Files (*.*)", L"*.*" } };
    const std::vector<std::pair<std::wstring, std::wstring>> img_filters = {
        { L"Image Files (*.jpg;*.jpeg;*.png;*.bmp)", L"*.jpg;*.jpeg;*.png;*.bmp" },
        { L"All Files (*.*)", L"*.*" } };

    std::cout << "\n=== Lung U-Net Inference & Diagnostics ===\n"
              << "  [1] Single image or dataset sample inference\n"
              << "  [2] 3-way diagnostic ablation report\n";
    size_t mode_choice = promptSizeT("Select option", 1, 1);

    std::string default_ckpt = findDefaultUnetCheckpoint();
    std::string unet_ckpt = resolveInputFilePath(promptFilePath(
        "U-Net checkpoint", default_ckpt, ckpt_filters, "Select U-Net Checkpoint", "nnck", false));
    if (unet_ckpt.empty() || !std::filesystem::exists(unet_ckpt))
    {
        std::cerr << "[ERROR] U-Net checkpoint not found: " << (unet_ckpt.empty() ? "(none)" : unet_ckpt) << "\n";
        return;
    }

    std::string seg_bin = resolveInputFilePath(base_args.seg_bin.empty() ? "data/chest-segment/chest_seg_320x320.bin" : base_args.seg_bin);
    if (mode_choice == 2)
    {
        seg_bin = resolveInputFilePath(promptString("Segmentation binary", seg_bin));
        size_t max_eval = promptSizeT("Max eval samples (0=all)", base_args.max_val_samples, 0);
        executeUnetDiagnostic(seg_bin, unet_ckpt, base_args.unet_channels, max_eval);
        syncAndCleanGpu();
        return;
    }

    std::cout << "  [1] External image file  [2] Segmentation binary sample\n";
    size_t src_choice = promptSizeT("Input source", 1, 1);
    std::string img_path;
    size_t sample_idx = 0;

    if (src_choice == 2)
    {
        seg_bin = resolveInputFilePath(promptString("Segmentation binary", seg_bin));
        sample_idx = promptSizeT("Sample index", base_args.unet_sample_idx, 0);
    }
    else
    {
        img_path = resolveInputFilePath(promptFilePath("Image path", "", img_filters, "Select Chest X-ray Image", "jpg", false));
        if (img_path.empty() || !std::filesystem::exists(img_path))
        {
            std::cerr << "[ERROR] Image file not found: " << (img_path.empty() ? "(none)" : img_path) << "\n";
            return;
        }
    }

    float thresh = promptFloat("Mask threshold (0.0-1.0)", base_args.unet_infer_threshold, 0.0f, 1.0f);
    executeUnetInference(img_path, unet_ckpt, resolveOutputDirectoryPath("output/unet"), base_args.unet_channels, thresh, seg_bin, sample_idx);
    syncAndCleanGpu();
}

void runInteractiveGatingAblation(const Train_Args& base_args)
{
    const std::vector<std::pair<std::wstring, std::wstring>> ckpt_filters = {
        { L"Model Files (*.nnck;*.bin)", L"*.nnck;*.bin" },
        { L"All Files (*.*)", L"*.*" } };

    std::cout << "\n=== Gating Ablation Study ===\n";
    std::string val_bin = resolveInputFilePath(promptString("Validation binary", base_args.val_bin.empty() ? "data/chexpert_val_320x320.bin" : base_args.val_bin));
    CheXpert_Dataset val_dataset;
    try
    {
        val_dataset.open(val_bin);
    }
    catch (const std::exception& e)
    {
        std::cerr << "[ERROR] Cannot open validation dataset: " << e.what() << "\n";
        return;
    }

    std::string default_weights = !base_args.resume_path.empty() ? base_args.resume_path : findDefaultWeights();
    std::string weights_path = resolveInputFilePath(promptFilePath(
        "Model weights", default_weights, ckpt_filters, "Select Classifier Checkpoint", "nnck", false));
    if (weights_path.empty() || !std::filesystem::exists(weights_path))
    {
        std::cerr << "[ERROR] Checkpoint not found: " << (weights_path.empty() ? "(none)" : weights_path) << "\n";
        return;
    }

    auto net = buildClassifierModel(base_args);
    if (!loadModelWeights(*net, weights_path))
    {
        std::cerr << "[ERROR] Failed loading checkpoint: " << weights_path << "\n";
        return;
    }

    std::string unet_ckpt = resolveInputFilePath(promptString("U-Net checkpoint", findDefaultUnetCheckpoint()));
    std::unique_ptr<Neural_Network> unet_opt;
    if (!unet_ckpt.empty() && std::filesystem::exists(unet_ckpt))
    {
        unet_opt = std::make_unique<Neural_Network>(buildUnetModel(base_args.unet_channels));
        unet_opt->setTrainingMode(false);
        try
        {
            unet_opt->loadTrainingCheckpoint(unet_ckpt, 1000);
        }
        catch (const std::exception& e)
        {
            std::cerr << "  [WARN] Failed to load U-Net checkpoint: " << e.what() << "\n";
            unet_opt.reset();
        }
    }

    size_t max_samples = promptSizeT("Max samples (0=all)", 0, 0);
    executeGatingAblationStudy(*net, val_dataset, unet_opt.get(), max_samples);
    syncAndCleanGpu();
}

void runInteractiveBuildMaskCache(const Train_Args& base_args)
{
    std::cout << "\n=== Build Lung Mask Cache (80x80 uint8) ===\n";
    std::string train_bin = resolveInputFilePath(promptString("CheXpert dataset (.bin)", base_args.train_bin.empty() ? "data/chexpert_train_320x320.bin" : base_args.train_bin));
    std::string unet_ckpt = resolveInputFilePath(promptString("U-Net checkpoint (.nnck)", findDefaultUnetCheckpoint()));
    std::string out_cache = resolveWritableFilePath(promptString("Output cache (.bin)", !base_args.mask_cache_bin.empty() ? base_args.mask_cache_bin : "data/chexpert_masks_80x80.bin"));

    executeGenerateMaskCache(train_bin, unet_ckpt, out_cache, base_args.unet_channels);
    syncAndCleanGpu();
}

}

void runConsoleMenu(const Train_Args& base_args)
{
    const Execution_Target target = Tensor::getDefaultExecutionTarget();
    tryAutoLoadThresholds(base_args.thresholds_file);

    while (true)
    {
        const std::string thresh_label = current_thresholds_path.empty() ? "Default" : current_thresholds_path;
        std::cout << "\n=== CheXpert (VulkanML) ===\n"
            << "Target: " << (target == Execution_Target::VULKAN_GPU ? "GPU" : "CPU")
            << " | Thresholds: " << thresh_label << "\n"
            << "  [1] Train Classifier\n"
            << "  [2] Infer Image (Classifier + Grad-CAM)\n"
            << "  [3] Evaluate & Optimize Thresholds (AUC-ROC)\n"
            << "  [4] View / Manage Thresholds\n"
            << "  [5] Train Lung U-Net\n"
            << "  [6] Lung U-Net Inference & Diagnostics\n"
            << "  [7] Gating Ablation Study\n"
            << "  [8] Build Lung Mask Cache (80x80)\n"
            << "  [0] Exit\n"
            << "Select [0-8]: ";

        std::string choice;
        if (!std::getline(std::cin, choice))
        {
            break;
        }
        choice = trimLine(std::move(choice));

        if (choice == "0")
        {
            std::cout << "Goodbye.\n";
            break;
        }
        else if (choice == "1")
        {
            runInteractiveTrainClassifier(base_args, target);
        }
        else if (choice == "2")
        {
            runInteractiveInferClassifier(base_args);
        }
        else if (choice == "3")
        {
            runInteractiveOptimizeThresholds(base_args);
        }
        else if (choice == "4")
        {
            printOptimalThresholds();
        }
        else if (choice == "5")
        {
            runInteractiveTrainUnet(base_args);
        }
        else if (choice == "6")
        {
            runInteractiveUnetInferOrDiag(base_args);
        }
        else if (choice == "7")
        {
            runInteractiveGatingAblation(base_args);
        }
        else if (choice == "8")
        {
            runInteractiveBuildMaskCache(base_args);
        }
        else
        {
            std::cout << "[ERROR] Invalid selection.\n";
        }
    }
}

}

using namespace chexpert_app;

int main(int argc, char* argv[])
{
    try
    {
        (void)Resource_Path::ensureProjectRootWorkingDirectory();
        Logger::enableFileLogging(true);
        Logger::setOnlyActiveFeatures(Log_Feature::NONE);
        Logger::setConsoleOutput(true);

        const cli::Parsed_Cli core_cli = cli::parseAndInit(argc, argv);
        for (const std::string& warning : core_cli.warnings)
        {
            Logger::warn(std::format("[CLI WARN] {}", warning), Log_Feature::NONE, true);
        }

        Train_Args args = parseCommandLine(core_cli.remaining_args);
        resolveTrainArgsPaths(args);
        args.execution_options = core_cli.execution;

        if (args.mode == "help")
        {
            printUsage();
            return 0;
        }

        Tensor::setDefaultExecutionTarget(args.target);
        float json_temp = 1.0f;
        float json_hier_alpha = 0.0f;
        float json_hier_op_alpha = 0.0f;
        std::vector<float> json_model_temps;
        if (!args.thresholds_file.empty())
        {
            loadThresholdsFromJson(
                args.thresholds_file, optimal_thresholds,
                &json_temp, &json_hier_alpha, &json_hier_op_alpha, &json_model_temps);
        }
        else
        {
            tryAutoLoadThresholds(args.thresholds_file);
            if (args.mode == "infer" && !current_thresholds_path.empty())
            {
                loadThresholdsFromJson(
                    current_thresholds_path, optimal_thresholds,
                    &json_temp, &json_hier_alpha, &json_hier_op_alpha, &json_model_temps);
            }
        }
        if (!args.calibration_temperature_specified && !args.calibrate_temperature)
        {
            args.calibration_temperature = json_temp;
        }
        if (!args.calibrate_temperature && args.model_temperatures.empty() && !json_model_temps.empty())
        {
            args.model_temperatures = std::move(json_model_temps);
        }
        if (!args.hierarchy_alpha_specified)
        {
            args.hierarchy_alpha = json_hier_alpha;
        }
        if (!args.hierarchy_opacity_alpha_specified)
        {
            args.hierarchy_opacity_alpha = json_hier_op_alpha;
        }

        if (args.mode == "menu")
        {
            runConsoleMenu(args);
        }
        else if (args.mode == "train")
        {
            auto net = buildClassifierModel(args);      
            executeTraining(*net, args);
            syncAndCleanGpu();
        }
        else if (args.mode == "train_unet")
        {
            std::string resume_p = !args.unet_resume_path.empty() ? args.unet_resume_path : args.resume_path;
            std::string seg_p = !args.seg_bin.empty() ? args.seg_bin : resolveInputFilePath("data/chest-segment/chest_seg_320x320.bin");
            size_t unet_bs = (args.unet_batch_size > 0) ? args.unet_batch_size : args.batch_size;
            size_t unet_accum = (args.unet_accum_steps > 0) ? args.unet_accum_steps : args.accum_steps;
            executeUnetTraining(seg_p, args.epochs, unet_bs, unet_accum, args.lr, args.lr_specified, args.unet_channels, resume_p, args.max_train_samples, args.max_val_samples, args.unet_max_grad_norm);
            syncAndCleanGpu();
        }
        else if (args.mode == "infer")
        {
            if (args.ensemble_weights.size() >= 2)
            {
                executeEnsembleInference(args, args.ensemble_weights);
            }
            else
            {
                auto net = buildClassifierModel(args);
                std::string weights_path = !args.resume_path.empty()
                    ? args.resume_path
                    : (args.ensemble_weights.size() == 1 ? args.ensemble_weights.front() : findDefaultWeights());
                executeInference(
                    *net, args.infer_image, weights_path, args.output_dir,
                    args.use_unet_masking, args.unet_weights, args.unet_channels,
                    args.unet_residual_alpha, args.enable_tta,
                    args.tta_views, args.calibration_temperature,
                    args.hierarchy_alpha, args.hierarchy_opacity_alpha);
            }
            syncAndCleanGpu();
        }
        else if (args.mode == "infer_unet" || args.mode == "unet_infer")
        {
            std::string weights_path = !args.unet_weights.empty() ? args.unet_weights : resolveInputFilePath("output/unet/unet_best.nnck");
            std::string seg_p = !args.seg_bin.empty() ? args.seg_bin : resolveInputFilePath("data/chest-segment/chest_seg_320x320.bin");
            std::string default_cls_out = resolveOutputDirectoryPath("output/chexpert");
            std::string out_d = (args.output_dir.empty() || args.output_dir == default_cls_out)
                ? resolveOutputDirectoryPath("output/unet")
                : args.output_dir;
            executeUnetInference(args.infer_image, weights_path, out_d, args.unet_channels, args.unet_infer_threshold, seg_p, args.unet_sample_idx);
            syncAndCleanGpu();
        }
        else if (args.mode == "diag_unet" || args.mode == "unet_diag" || args.mode == "diagnostic_unet")
        {
            std::string weights_path = !args.unet_weights.empty() ? args.unet_weights : resolveInputFilePath("output/unet/unet_best.nnck");
            std::string seg_p = !args.seg_bin.empty() ? args.seg_bin : resolveInputFilePath("data/chest-segment/chest_seg_320x320.bin");
            executeUnetDiagnostic(seg_p, weights_path, args.unet_channels, args.max_val_samples);
            syncAndCleanGpu();
        }
        else if (args.mode == "optimize_thresholds")
        {
            std::vector<std::string> ensemble_list = args.ensemble_weights;
            if (ensemble_list.size() == 1 && args.resume_path.empty())
            {
                args.resume_path = ensemble_list.front();
                ensemble_list.clear();
            }

            CheXpert_Dataset val_dataset;
            try
            {
                val_dataset.open(args.val_bin);
            }
            catch (const std::exception& e)
            {
                std::cerr << "[ERROR] Cannot open validation dataset: " << e.what() << "\n";
                return 1;
            }
            CheXpert_Mask_Cache val_mask_cache;
            const std::string matching_cache = findMatchingMaskCachePath(args.val_bin);
            const bool has_matching_cache = !matching_cache.empty() && val_mask_cache.open(matching_cache) && val_mask_cache.size() == val_dataset.size();
            if (has_matching_cache)
            {
                std::cout << std::format("  [2-CH] Using validation mask cache: {} ({} samples)\n", matching_cache, val_mask_cache.size());
            }

            std::unique_ptr<Neural_Network> unet_opt;
            if (!has_matching_cache && args.use_unet_masking && std::filesystem::exists(args.unet_weights))
            {
                unet_opt = std::make_unique<Neural_Network>(buildUnetModel(args.unet_channels));
                unet_opt->setTrainingMode(false);
                try
                {
                    unet_opt->loadTrainingCheckpoint(args.unet_weights, 1000);
                }
                catch (const std::exception& e)
                {
                    std::cerr << "[WARN] Failed loading U-Net checkpoint (" << args.unet_weights << "): " << e.what() << "\n";
                    unet_opt.reset();
                }
            }
            else if (!has_matching_cache && args.use_unet_masking)
            {
                std::cerr << "[WARN] U-Net checkpoint not found: " << args.unet_weights << "\n";
            }

            Threshold_Optimization_Result opt_res{};
            if (ensemble_list.size() > 1)
            {
                opt_res = optimizeThresholdsAndEvaluateEnsemble(
                    args, ensemble_list, val_dataset, args.max_val_samples, args.batch_size, unet_opt.get(),
                    args.unet_residual_alpha, args.unet_preserve_mediastinum, args.enable_tta,
                    0.10f, 0.90f, has_matching_cache ? &val_mask_cache : nullptr);
            }
            else
            {
                auto net = buildClassifierModel(args);
                std::string weights_path = args.resume_path.empty() ? findDefaultWeights() : args.resume_path;
                if (!loadModelWeights(*net, weights_path))
                {
                    std::cerr << "[ERROR] Failed loading weights: " << weights_path << "\n";
                    return 1;
                }
                if (args.lambda_gmp > 0.0f)
                {
                    if (auto* ms = dynamic_cast<Multi_Scale_ResNet18_Balanced_Layer*>(net->getLayers()[0].get()))
                    {
                        ms->setLambdaGmp(args.lambda_gmp);
                        std::cout << std::format("  [GMP] Enabled Stage 2/3 GMP (lambda_gmp={:.2f})\n", args.lambda_gmp);
                    }
                }
                if (isTwoChannelClassifier(*net) && !has_matching_cache && !unet_opt)
                {
                    std::cerr << "[ERROR] 2-channel classifier requires a valid mask cache or U-Net checkpoint.\n";
                    return 1;
                }
                opt_res = optimizeThresholdsAndComputeAuc(
                    *net, val_dataset, args.max_val_samples, args.batch_size, unet_opt.get(),
                    args.unet_residual_alpha, args.unet_preserve_mediastinum, false, args.enable_tta,
                    0.10f, 0.90f, has_matching_cache ? &val_mask_cache : nullptr,
                    args.tta_views, args.calibrate_temperature, args.calibration_temperature,
                    args.hierarchy_alpha, args.hierarchy_opacity_alpha);
            }
            printThresholdOptimizationReport(opt_res);
            syncAndCleanGpu();

            std::string out_thresh_path = args.save_thresholds_file.empty()
                ? (args.thresholds_file.empty() ? resolveWritableFilePath("chexpert_thresholds.json") : args.thresholds_file)
                : args.save_thresholds_file;
            const std::string out_dir = args.output_dir.empty() ? resolveOutputDirectoryPath("output/chexpert") : args.output_dir;
            saveThresholdsToJson(
                out_thresh_path, opt_res.optimal_thresholds,
                opt_res.fitted_temperature, opt_res.hierarchy_alpha, opt_res.hierarchy_opacity_alpha,
                opt_res.fitted_model_temperatures);
            std::filesystem::create_directories(out_dir);
            saveThresholdsToJson(
                out_dir + "/chexpert_thresholds.json", opt_res.optimal_thresholds,
                opt_res.fitted_temperature, opt_res.hierarchy_alpha, opt_res.hierarchy_opacity_alpha,
                opt_res.fitted_model_temperatures);

            const std::string csv_path = out_dir + "/chexpert_optimal_thresholds.txt";
            if (saveOptimalThresholdsCsv(csv_path, opt_res))
            {
                std::cout << "[INFO] Exported optimal threshold table to: " << csv_path << "\n";
            }
            else
            {
                std::cerr << "[WARN] Failed writing threshold table to: " << csv_path << "\n";
            }
        }
        else if (args.mode == "ablation_gating" || args.mode == "ablation")
        {
            auto net = buildClassifierModel(args);
            std::string weights_path = args.resume_path.empty() ? findDefaultWeights() : args.resume_path;
            if (!loadModelWeights(*net, weights_path))
            {
                std::cerr << "[ERROR] Failed loading weights: " << weights_path << "\n";
                return 1;
            }
            if (args.lambda_gmp > 0.0f)
            {
                if (auto* ms = dynamic_cast<Multi_Scale_ResNet18_Balanced_Layer*>(net->getLayers()[0].get()))
                {
                    ms->setLambdaGmp(args.lambda_gmp);
                    std::cout << std::format("  [GMP] Enabled Stage 2/3 GMP (lambda_gmp={:.2f})\n", args.lambda_gmp);
                }
            }
            CheXpert_Dataset val_dataset;
            try
            {
                val_dataset.open(args.val_bin);
            }
            catch (const std::exception& e)
            {
                std::cerr << "[ERROR] Cannot open validation dataset: " << e.what() << "\n";
                return 1;
            }
            std::unique_ptr<Neural_Network> unet_opt;
            std::string unet_ckpt = !args.unet_weights.empty() ? args.unet_weights : resolveInputFilePath("output/unet/unet_best.nnck");
            if (std::filesystem::exists(unet_ckpt))
            {
                std::cout << ">> Loading U-Net checkpoint: " << unet_ckpt << "\n";
                unet_opt = std::make_unique<Neural_Network>(buildUnetModel(args.unet_channels));
                unet_opt->setTrainingMode(false);
                try
                {
                    unet_opt->loadTrainingCheckpoint(unet_ckpt, 1000);
                }
                catch (const std::exception& e)
                {
                    std::cerr << "[WARN] Failed loading U-Net checkpoint (" << e.what() << ")\n";
                    unet_opt.reset();
                }
            }
            else
            {
                std::cerr << "[WARN] U-Net checkpoint not found: " << unet_ckpt << "\n";
            }

            executeGatingAblationStudy(*net, val_dataset, unet_opt.get(), args.max_val_samples);
            syncAndCleanGpu();
        }
        else if (args.mode == "cache_masks")
        {
            std::string unet_ckpt = !args.unet_weights.empty() ? args.unet_weights : resolveInputFilePath("output/unet/unet_best.nnck");
            std::string out_cache = !args.mask_cache_bin.empty() ? args.mask_cache_bin : resolveWritableFilePath("data/chexpert_masks_80x80.bin");
            executeGenerateMaskCache(args.train_bin, unet_ckpt, out_cache, args.unet_channels);
            syncAndCleanGpu();
        }
        else
        {
            std::cerr << "[ERROR] Invalid --mode: '" << args.mode << "'\n";
            return 1;
        }

        Logger::flush();
        return 0;
    }
    catch (const std::exception& e)
    {
        Logger::error(std::format("[MAIN FATAL EXCEPTION] {}", e.what()), Log_Feature::NONE, true);
        Logger::flush();
        return 1;
    }
}
