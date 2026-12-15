#include "chexpert_app.h"

namespace chexpert_app
{

Checkpoint_Header_Info inspectCheckpointHeader(const std::string& path)
{
    Checkpoint_Header_Info info;
    std::error_code ec;
    if (path.empty() || !std::filesystem::is_regular_file(path, ec) || ec)
    {
        return info;
    }

    std::ifstream file_stream(path, std::ios::binary);
    if (!file_stream.is_open())
    {
        return info;
    }

    char magic[4] = { 0 };
    file_stream.read(magic, 4);
    if (!file_stream.good() || magic[0] != 'N' || magic[1] != 'N' || magic[2] != 'C' || magic[3] != 'K')
    {
        return info;
    }

    uint32_t epoch_val = 0;
    file_stream.read(reinterpret_cast<char*>(&epoch_val), sizeof(epoch_val));
    if (!file_stream.good())
    {
        return info;
    }

    Cost_Type cost_type{};
    file_stream.read(reinterpret_cast<char*>(&cost_type), sizeof(cost_type));
    if (!file_stream.good() || static_cast<uint32_t>(cost_type) >= static_cast<uint32_t>(Cost_Type::COST_TYPE_END))
    {
        return info;
    }

    switch (cost_type)
    {
    case Cost_Type::BCE:
    case Cost_Type::CCE:
    case Cost_Type::DICE:
    {
        float eps = 0.0f;
        file_stream.read(reinterpret_cast<char*>(&eps), sizeof(eps));
        break;
    }
    case Cost_Type::DICE_BCE:
    {
        float d_weight = 0.0f;
        float b_weight = 0.0f;
        float eps = 0.0f;
        file_stream.read(reinterpret_cast<char*>(&d_weight), sizeof(d_weight));
        file_stream.read(reinterpret_cast<char*>(&b_weight), sizeof(b_weight));
        file_stream.read(reinterpret_cast<char*>(&eps), sizeof(eps));
        break;
    }
    case Cost_Type::HUBER:
    {
        float delta = 0.0f;
        file_stream.read(reinterpret_cast<char*>(&delta), sizeof(delta));
        break;
    }
    case Cost_Type::FUSED_CCE:
    {
        int32_t ignore_idx = -1;
        file_stream.read(reinterpret_cast<char*>(&ignore_idx), sizeof(ignore_idx));
        break;
    }
    case Cost_Type::ASL:
    {
        float g_pos = 0.0f;
        float g_neg = 0.0f;
        float clip_m = 0.0f;
        float eps = 0.0f;
        file_stream.read(reinterpret_cast<char*>(&g_pos), sizeof(g_pos));
        file_stream.read(reinterpret_cast<char*>(&g_neg), sizeof(g_neg));
        file_stream.read(reinterpret_cast<char*>(&clip_m), sizeof(clip_m));
        file_stream.read(reinterpret_cast<char*>(&eps), sizeof(eps));
        break;
    }
    default:
        return info;
    }
    if (!file_stream.good())
    {
        return info;
    }

    Decay_Mode decay_mode{};
    file_stream.read(reinterpret_cast<char*>(&decay_mode), sizeof(decay_mode));
    if (!file_stream.good() || static_cast<uint32_t>(decay_mode) >= static_cast<uint32_t>(Decay_Mode::DECAY_MODE_END))
    {
        return info;
    }

    float lr = 0.0f;
    float min_lr = 0.0f;
    float decay_rate = 0.0f;
    float cur_lr = 0.0f;

    auto read_f32 = [&](float& out_v) {
        file_stream.read(reinterpret_cast<char*>(&out_v), sizeof(out_v));
    };

    switch (decay_mode)
    {
    case Decay_Mode::COSINE_ANNEALING:
    {
        uint32_t w0 = 0;
        file_stream.read(reinterpret_cast<char*>(&w0), sizeof(w0));
        if (w0 == 0xFFC04132u)
        {
            read_f32(lr);
        }
        else
        {
            std::memcpy(&lr, &w0, sizeof(lr));
        }
        read_f32(min_lr);
        read_f32(cur_lr);
        break;
    }
    case Decay_Mode::REDUCE_ON_PLATEAU:
    {
        uint32_t w0 = 0;
        file_stream.read(reinterpret_cast<char*>(&w0), sizeof(w0));
        if (w0 == 0xFF524F50u)
        {
            read_f32(lr);
        }
        else
        {
            std::memcpy(&lr, &w0, sizeof(lr));
        }
        read_f32(min_lr);
        read_f32(decay_rate);
        read_f32(cur_lr);
        break;
    }
    default:
        return info;
    }

    if (!file_stream.good())
    {
        return info;
    }

    info.is_nnck = true;
    info.epoch = static_cast<size_t>(epoch_val);
    if (std::isfinite(cur_lr) && cur_lr > 0.0f)
    {
        info.learning_rate = cur_lr;
    }

    return info;
}

void validateTrainArgs(const Train_Args& args)
{
    if (args.batch_size == 0)
    {
        throw std::invalid_argument("Train_Args: batch_size must be > 0");
    }
    if (args.epochs == 0)
    {
        throw std::invalid_argument("Train_Args: epochs must be > 0");
    }
    if (args.accum_steps == 0)
    {
        throw std::invalid_argument("Train_Args: accum_steps must be > 0");
    }
    if (args.val_interval == 0)
    {
        throw std::invalid_argument("Train_Args: val_interval must be > 0");
    }
    if (args.unet_channels == 0)
    {
        throw std::invalid_argument("Train_Args: unet_channels must be > 0");
    }
    if (args.unet_batch_size == 0)
    {
        throw std::invalid_argument("Train_Args: unet_batch_size must be > 0");
    }
    if (args.unet_accum_steps == 0)
    {
        throw std::invalid_argument("Train_Args: unet_accum_steps must be > 0");
    }
    if (!std::isfinite(args.lr) || args.lr <= 0.0f)
    {
        throw std::invalid_argument("Train_Args: lr must be finite and > 0");
    }
    if (!std::isfinite(args.loss_scale) || args.loss_scale <= 0.0f)
    {
        throw std::invalid_argument("Train_Args: loss_scale must be finite and > 0");
    }
    if (!std::isfinite(args.weight_decay) || args.weight_decay < 0.0f)
    {
        throw std::invalid_argument("Train_Args: weight_decay must be finite and >= 0");
    }
    if (!std::isfinite(args.max_grad_norm) || args.max_grad_norm < 0.0f ||
        !std::isfinite(args.unet_max_grad_norm) || args.unet_max_grad_norm < 0.0f)
    {
        throw std::invalid_argument("Train_Args: max_grad_norm must be finite and >= 0");
    }
    if (!std::isfinite(args.asl_gamma_pos) || args.asl_gamma_pos < 0.0f ||
        !std::isfinite(args.asl_gamma_neg) || args.asl_gamma_neg < 0.0f)
    {
        throw std::invalid_argument("Train_Args: ASL gamma values must be finite and >= 0");
    }
    if (!std::isfinite(args.asl_clip_margin) || args.asl_clip_margin < 0.0f || args.asl_clip_margin >= 1.0f)
    {
        throw std::invalid_argument("Train_Args: asl_clip_margin must be finite and in [0, 1)");
    }
    if (!std::isfinite(args.lambda_gmp) || args.lambda_gmp < 0.0f)
    {
        throw std::invalid_argument("Train_Args: lambda_gmp must be finite and >= 0");
    }
    if (!std::isfinite(args.lambda_csra) || args.lambda_csra < 0.0f)
    {
        throw std::invalid_argument("Train_Args: lambda_csra must be finite and >= 0");
    }
    if (!std::isfinite(args.unet_residual_alpha) || args.unet_residual_alpha < 0.0f || args.unet_residual_alpha > 1.0f)
    {
        throw std::invalid_argument("Train_Args: unet_residual_alpha must be finite and in [0, 1]");
    }
    if (!std::isfinite(args.unet_infer_threshold) || args.unet_infer_threshold < 0.0f || args.unet_infer_threshold > 1.0f)
    {
        throw std::invalid_argument("Train_Args: unet_infer_threshold must be finite and in [0, 1]");
    }
    if (args.tta_views != 1 && args.tta_views != 2 && args.tta_views != 4)
    {
        throw std::invalid_argument("Train_Args: tta_views must be 1, 2, or 4");
    }
    if (!std::isfinite(args.calibration_temperature) || args.calibration_temperature <= 0.0f)
    {
        throw std::invalid_argument("Train_Args: calibration_temperature must be finite and > 0");
    }
    if (!std::isfinite(args.hierarchy_alpha) || args.hierarchy_alpha < 0.0f || args.hierarchy_alpha > 1.0f ||
        !std::isfinite(args.hierarchy_opacity_alpha) || args.hierarchy_opacity_alpha < 0.0f || args.hierarchy_opacity_alpha > 1.0f)
    {
        throw std::invalid_argument("Train_Args: hierarchy alpha values must be finite and in [0, 1]");
    }
    for (float r : args.ensemble_ratios)
    {
        if (!std::isfinite(r) || r <= 0.0f)
        {
            throw std::invalid_argument("Train_Args: ensemble_ratios values must be finite and > 0");
        }
    }
}

bool loadModelWeights(
    Neural_Network& net,
    const std::string& path,
    size_t total_planned_epochs,
    bool allow_backbone_transfer,
    bool* out_transferred_backbone)
{
    if (out_transferred_backbone)
    {
        *out_transferred_backbone = false;
    }
    std::error_code ec;
    if (!std::filesystem::is_regular_file(path, ec))
    {
        return false;
    }
    std::ifstream file_stream(path, std::ios::binary);
    if (!file_stream.is_open())
    {
        return false;
    }
    char magic[4] = { 0 };
    file_stream.read(magic, 4);
    if (!file_stream)
    {
        return false;
    }
    file_stream.close();

    const Execution_Target target = net.getExecutionTarget();
    const bool prev_mp = net.isMixedPrecisionEnabled();
    const bool prev_sg = net.isStaticGraphEnabled();
    const bool prev_cm = net.isCooperativeMatrixEnabled();
    size_t target_epochs = (total_planned_epochs > 0) ? total_planned_epochs : 10000;

    Neural_Network temp_net(target);
    bool loaded = false;
    if (magic[0] == 'N' && magic[1] == 'N' && magic[2] == 'C' && magic[3] == 'K')
    {
        try
        {
            temp_net.loadTrainingCheckpoint(path, target_epochs);
            loaded = true;
        }
        catch (...)
        {
            loaded = false;
        }
    }
    if (!loaded)
    {
        try
        {
            temp_net.loadInference(path, target);
            loaded = true;
        }
        catch (...)
        {
            loaded = false;
        }
    }

    if (!loaded)
    {
        return false;
    }

    auto is_classifier_backbone = [](Layer_Type lt) noexcept {
        return lt == Layer_Type::MULTI_SCALE_RESNET_18 || lt == Layer_Type::MULTI_SCALE_RESNET_34D;
    };

    if (temp_net.getLayers().size() == net.getLayers().size())
    {
        bool all_match = true;
        for (size_t i = 0; i < net.getLayers().size(); ++i)
        {
            if (!temp_net.getLayers()[i] || !net.getLayers()[i] ||
                temp_net.getLayers()[i]->getLayerType() != net.getLayers()[i]->getLayerType())
            {
                if (!allow_backbone_transfer &&
                    !temp_net.getLayers().empty() &&
                    temp_net.getLayers()[0] &&
                    is_classifier_backbone(temp_net.getLayers()[0]->getLayerType()))
                {
                    all_match = false;
                    break;
                }
                if (!allow_backbone_transfer)
                {
                    std::cerr << std::format(
                        "[ERROR] loadModelWeights: Layer_Type mismatch at index {} while loading '{}'\n", i, path);
                    return false;
                }
                all_match = false;
                break;
            }
        }

        if (all_match)
        {
            try
            {
                if (magic[0] == 'N' && magic[1] == 'N' && magic[2] == 'C' && magic[3] == 'K')
                {
                    net.loadTrainingCheckpoint(path, target_epochs);
                }
                else
                {
                    net.loadInference(path, target);
                }
                if (target == Execution_Target::VULKAN_GPU)
                {
                    const bool is_cls_bb = !net.getLayers().empty() && net.getLayers()[0] &&
                        is_classifier_backbone(net.getLayers()[0]->getLayerType());
                    net.enableMixedPrecision(prev_mp);
                    net.enableStaticGraph(prev_sg);
                    net.enableCooperativeMatrix(prev_cm || is_cls_bb);
                }
                return true;
            }
            catch (const std::exception& e)
            {
                std::cerr << "[ERROR] loadModelWeights: Failed to load model: " << e.what() << "\n";
                return false;
            }
        }
    }

    if (!allow_backbone_transfer && !temp_net.getLayers().empty())
    {
        try
        {
            if (magic[0] == 'N' && magic[1] == 'N' && magic[2] == 'C' && magic[3] == 'K')
            {
                net.loadTrainingCheckpoint(path, target_epochs);
            }
            else
            {
                net.loadInference(path, target);
            }
            if (target == Execution_Target::VULKAN_GPU)
            {
                const bool is_cls_bb = !net.getLayers().empty() && net.getLayers()[0] &&
                    is_classifier_backbone(net.getLayers()[0]->getLayerType());
                net.enableMixedPrecision(prev_mp);
                net.enableStaticGraph(prev_sg);
                net.enableCooperativeMatrix(prev_cm || is_cls_bb);
            }
            return true;
        }
        catch (const std::exception& e)
        {
            std::cerr << "[ERROR] loadModelWeights: Failed loading architecture from checkpoint: " << e.what() << "\n";
            return false;
        }
    }

    if (allow_backbone_transfer && !temp_net.getLayers().empty() && !net.getLayers().empty() &&
        temp_net.getLayers()[0]->getLayerType() == Layer_Type::MULTI_SCALE_RESNET_18 &&
        net.getLayers()[0]->getLayerType() == Layer_Type::MULTI_SCALE_RESNET_18)
    {
        auto* temp_ms = dynamic_cast<Multi_Scale_ResNet18_Balanced_Layer*>(temp_net.getLayers()[0].get());
        auto* net_ms = dynamic_cast<Multi_Scale_ResNet18_Balanced_Layer*>(net.getLayers()[0].get());
        if (!temp_ms || !net_ms)
        {
            return false;
        }
        const bool target_spatial_mode = net_ms->getOutputSpatialMaps();
        if (temp_ms->getInputHeight() != net_ms->getInputHeight() ||
            temp_ms->getInputWidth() != net_ms->getInputWidth())
        {
            std::cerr << std::format(
                "[ERROR] loadModelWeights: Backbone spatial mismatch ({}x{} vs {}x{})\n",
                temp_ms->getInputHeight(), temp_ms->getInputWidth(),
                net_ms->getInputHeight(), net_ms->getInputWidth());
            return false;
        }

        if (temp_ms->getInputChannels() == 1 && net_ms->getInputChannels() == 2)
        {
            if (!temp_ms->expandStemFrom1To2Channels())
            {
                std::cerr << "[ERROR] loadModelWeights: Failed to expand stem 1->2 channels for transfer learning.\n";
                return false;
            }
            std::cout << "  [TRANSFER] Expanded backbone stem 1->2 channels (mask channel zero-initialized).\n";
        }
        else if (temp_ms->getInputChannels() != net_ms->getInputChannels())
        {
            std::cerr << std::format(
                "[ERROR] loadModelWeights: Incompatible backbone channel count ({} vs {})\n",
                temp_ms->getInputChannels(), net_ms->getInputChannels());
            return false;
        }

        std::cout << std::format("  [TRANSFER] Layer count changed ({} -> {}); transferring ResNet-18 backbone weights...\n",
            temp_net.getLayers().size(), net.getLayers().size());

        auto unique_id = std::chrono::steady_clock::now().time_since_epoch().count();
        std::filesystem::path tmp_transfer_path =
            std::filesystem::temp_directory_path() /
            std::format("vulkanml_backbone_transfer_{}.bin", unique_id);

        struct TempFileGuard {
            std::filesystem::path path;
            ~TempFileGuard() noexcept {
                std::error_code ec;
                std::filesystem::remove(path, ec);
            }
        } tmp_guard{tmp_transfer_path};

        try
        {
            {
                std::ofstream out(tmp_transfer_path, std::ios::binary | std::ios::trunc);
                if (!out.is_open())
                {
                    std::cerr << "[ERROR] loadModelWeights: Failed to create temp transfer file: "
                              << tmp_transfer_path.string() << "\n";
                    return false;
                }
                temp_net.getLayers()[0]->saveInference(out);
                out.flush();
                if (!out.good())
                {
                    std::cerr << "[ERROR] loadModelWeights: Failed writing temp transfer file.\n";
                    return false;
                }
            }
            {
                std::ifstream in(tmp_transfer_path, std::ios::binary);
                if (!in.is_open())
                {
                    std::cerr << "[ERROR] loadModelWeights: Failed opening temp transfer file.\n";
                    return false;
                }
                net.getLayers()[0]->loadInference(in);
                if (!in)
                {
                    std::cerr << "[ERROR] loadModelWeights: Stream error while loading backbone weights.\n";
                    return false;
                }
            }
        }
        catch (const std::exception& e)
        {
            std::cerr << "[ERROR] loadModelWeights: Transfer learning failed: " << e.what() << "\n";
            return false;
        }

        net_ms->setOutputSpatialMaps(target_spatial_mode);
        net.getLayers()[0]->setExecutionTarget(target);
        net.getLayers()[0]->invalidateWeightCache();

        if (target == Execution_Target::VULKAN_GPU)
        {
            device::executePendingTransfers();
            net.invalidateStaticGraph();
        }

        if (out_transferred_backbone)
        {
            *out_transferred_backbone = true;
        }
        std::cout << "  [TRANSFER] Backbone loaded (Stem + Stage 1-4 weights & BN stats); classification head freshly initialized.\n";
        return true;
    }

    try
    {
        net.loadInference(path, target);
        return true;
    }
    catch (const std::exception& e)
    {
        std::cerr << "[ERROR] loadModelWeights: Fallback loadInference failed: " << e.what() << "\n";
        return false;
    }
}

std::string findDefaultWeights()
{
    const std::vector<std::string> candidates = {
        "output/chexpert/chexpert_best.bin",
        "output/chexpert/chexpert_classifier_weights.bin",
        "output/chexpert/chexpert_best.nnck",
        "output/chexpert/chexpert_latest.nnck",
        "data/chexpert_classifier_weights.bin" };
    for (const auto& candidate : candidates)
    {
        const std::string resolved = resolveInputFilePath(candidate);
        if (std::filesystem::exists(resolved))
        {
            return resolved;
        }
    }
    return "";
}

void configureAdamWithScheduler(
    Neural_Network& net,
    float lr,
    float min_lr,
    size_t max_epochs,
    float weight_decay,
    bool create_if_missing,
    float max_grad_norm)
{
    auto& scheduler = net.setLearningRate<Cosine_Annealing>(
        lr, min_lr, static_cast<int>(std::max(max_epochs, size_t(1))));

    auto no_decay_vec = net.getNoDecayParameters();
    std::unordered_set<const Tensor*> no_decay_set(no_decay_vec.begin(), no_decay_vec.end());

    if (create_if_missing || !net.getTrainingContext().hasOptimizer())
    {
        auto& opt = net.setOptimizer<Adam_Optimizer>(scheduler, 0.9f, 0.999f, 1e-8f, max_grad_norm, weight_decay);
        opt.setNoDecayParameters(std::move(no_decay_set));
        return;
    }

    auto& optimizer = net.getTrainingContext().getOptimizer();
    if (auto* adam_opt = dynamic_cast<Adam_Optimizer*>(&optimizer))
    {
        adam_opt->setLearningRate(lr);
        adam_opt->setLearningRateScheduler(&scheduler);
        adam_opt->setWeightDecay(weight_decay);
        adam_opt->setMaxGradient(max_grad_norm);
        adam_opt->setNoDecayParameters(std::move(no_decay_set));
    }
}

Val_Metrics evaluateValidation(
    Neural_Network& net,
    const CheXpert_Dataset& val_dataset,
    size_t max_samples,
    size_t batch_size,
    Neural_Network* unet,
    const CheXpert_Mask_Cache* mask_cache,
    float residual_alpha,
    bool preserve_mediastinum,
    bool enable_tta)
{
    const Execution_Target target = net.getExecutionTarget();
    TrainingModeGuard mode_guard(net);
    net.setTrainingMode(false);
    size_t total_val = (max_samples > 0) ? std::min(max_samples, val_dataset.size()) : val_dataset.size();
    if (total_val == 0)
    {
        return {};
    }

    double total_loss = 0.0;
    size_t total_loss_elements = 0;
    size_t total_elements = 0;
    size_t correct_predictions = 0;

    const bool has_cost_fn = net.getTrainingContext().hasCostFunction();

    bool is_2ch = isTwoChannelClassifier(net);
    const bool can_use_cache = (mask_cache && mask_cache->isLoaded() && mask_cache->size() == val_dataset.size());
    size_t eval_batch_size = (is_2ch && can_use_cache && target == Execution_Target::VULKAN_GPU)
        ? std::clamp(batch_size, size_t(1), size_t(16))
        : (((unet != nullptr || is_2ch) && target == Execution_Target::VULKAN_GPU) ? std::min(batch_size, size_t(2)) : batch_size);
    size_t batches = (total_val + eval_batch_size - 1) / eval_batch_size;

    std::array<std::vector<float>, 10> class_scores;
    std::array<std::vector<float>, 10> class_labels;
    for (size_t c = 0; c < 10; ++c)
    {
        class_scores[c].reserve(total_val);
        class_labels[c].reserve(total_val);
    }

    for (size_t b = 0; b < batches; ++b)
    {
        size_t start_idx = b * eval_batch_size;
        size_t cur_batch = std::min(eval_batch_size, total_val - start_idx);

        auto [batch_images, batch_labels] = val_dataset.getBatch(
            start_idx, cur_batch, Uncertainty_Policy::U_ZEROS, true, target);

        if (is_2ch)
        {
            Tensor lung_mask;
            if (can_use_cache)
            {
                std::vector<size_t> idxs(cur_batch);
                for (size_t i = 0; i < cur_batch; ++i) idxs[i] = start_idx + i;
                lung_mask = mask_cache->getBatch320(idxs, target);
            }
            else if (unet)
            {
                lung_mask = generateUnetMask(unet, batch_images);
            }
            batch_images = createTwoChannelBatch(batch_images, lung_mask);
        }
        else if (unet && residual_alpha < 1.0f)
        {
            batch_images = applyUnetMask(unet, batch_images, nullptr, residual_alpha, preserve_mediastinum);
        }

        Tensor logits = net.forward(batch_images);
        Tensor probs = logits.sigmoid();
        syncGpuExecution();

        size_t batch_elements = cur_batch * 10;
        if (has_cost_fn)
        {
            float b_loss = net.getTrainingContext().getCostFunction().computeLoss(probs, batch_labels);
            syncGpuExecution();
            if (std::isfinite(b_loss))
            {
                total_loss += static_cast<double>(b_loss) * static_cast<double>(batch_elements);
                total_loss_elements += batch_elements;
            }
        }

        std::vector<float> probs_data = probs.getData();
        if (enable_tta)
        {
            net.reset();
            Tensor flipped_batch = flipHorizontal(batch_images);
            Tensor flip_logits = net.forward(flipped_batch);
            Tensor flip_probs = flip_logits.sigmoid();
            syncGpuExecution();
            const auto& flip_data = flip_probs.getData();
            if (flip_data.size() >= probs_data.size())
            {
                for (size_t i = 0; i < probs_data.size(); ++i)
                {
                    probs_data[i] = 0.5f * (probs_data[i] + flip_data[i]);
                }
            }
            flipped_batch = Tensor();
            flip_logits = Tensor();
            flip_probs = Tensor();
        }
        const auto& labels_data = batch_labels.getData();

        total_elements += batch_elements;
        for (size_t i = 0; i < batch_elements && i < probs_data.size() && i < labels_data.size(); ++i)
        {
            size_t class_idx = i % 10;
            float raw_p = probs_data[i];
            float p = std::isfinite(raw_p) ? std::clamp(raw_p, 0.0f, 1.0f) : 0.0f;
            float raw_y = labels_data[i];
            float y = std::isfinite(raw_y) ? raw_y : 0.0f;
            class_scores[class_idx].push_back(p);
            class_labels[class_idx].push_back(y);

            bool pred_pos = (p >= optimal_thresholds[class_idx]);
            bool true_pos = (y >= 0.5f);
            if (pred_pos == true_pos)
            {
                correct_predictions++;
            }
        }
        logits = Tensor();
        probs = Tensor();
        batch_images = Tensor();
        batch_labels = Tensor();
        net.reset();
        if (unet) unet->reset();
        if ((b + 1) % 10 == 0 || b + 1 == batches)
        {
            syncAndCleanGpu();
        }
    }

    float mean_loss = (total_loss_elements > 0) ? static_cast<float>(total_loss / total_loss_elements) : 0.0f;
    float accuracy = (total_elements > 0) ? (100.0f * correct_predictions / total_elements) : 0.0f;

    std::array<float, 10> auc_scores{};
    std::array<size_t, 10> pos_counts{};
    double sum_auc = 0.0;
    double reliable_sum_auc = 0.0;
    size_t reliable_class_count = 0;
    for (size_t c = 0; c < 10; ++c)
    {
        size_t pos_cnt = 0;
        for (float y : class_labels[c])
        {
            if (y >= 0.5f)
            {
                ++pos_cnt;
            }
        }
        pos_counts[c] = pos_cnt;
        float auc = class_scores[c].empty()
            ? 0.5f
            : static_cast<float>(Evaluator::computeAUROC(class_scores[c], class_labels[c]));
        auc_scores[c] = auc;
        sum_auc += auc;
        if (pos_cnt >= MIN_RELIABLE_VAL_POSITIVES)
        {
            reliable_sum_auc += auc;
            ++reliable_class_count;
        }
    }
    float macro_auc = static_cast<float>(sum_auc / 10.0);
    float reliable_macro_auc = (reliable_class_count > 0)
        ? static_cast<float>(reliable_sum_auc / static_cast<double>(reliable_class_count))
        : macro_auc;

    Val_Metrics metrics{};
    metrics.mean_loss = mean_loss;
    metrics.mean_accuracy = accuracy;
    metrics.macro_auc = macro_auc;
    metrics.auc_scores = auc_scores;
    metrics.pos_counts = pos_counts;
    metrics.reliable_macro_auc = reliable_macro_auc;
    metrics.reliable_class_count = reliable_class_count;
    return metrics;
}

Confusion_Counts computeConfusionCounts(const std::vector<float>& probs, const std::vector<float>& labels, float threshold)
{
    Confusion_Counts counts;
    size_t n = probs.size();
    if (n == 0)
    {
        return counts;
    }

    for (size_t i = 0; i < n; ++i)
    {
        bool pred = (probs[i] >= threshold);
        bool truth = (labels[i] >= 0.5f);
        if (pred && truth)
        {
            counts.tp++;
        }
        else if (pred && !truth)
        {
            counts.fp++;
        }
        else if (!pred && !truth)
        {
            counts.tn++;
        }
        else
        {
            counts.fn++;
        }
    }

    counts.accuracy = static_cast<float>(counts.tp + counts.tn) / static_cast<float>(n);
    float precision = (counts.tp + counts.fp > 0) ? (static_cast<float>(counts.tp) / static_cast<float>(counts.tp + counts.fp)) : 0.0f;
    float recall = (counts.tp + counts.fn > 0) ? (static_cast<float>(counts.tp) / static_cast<float>(counts.tp + counts.fn)) : 0.0f;
    counts.f1_score = (precision + recall > 0.0f) ? (2.0f * precision * recall / (precision + recall)) : 0.0f;
    counts.f05_score = (0.25f * precision + recall > 0.0f) ? (1.25f * precision * recall / (0.25f * precision + recall)) : 0.0f;
    float specificity = (counts.tn + counts.fp > 0) ? (static_cast<float>(counts.tn) / static_cast<float>(counts.tn + counts.fp)) : 0.0f;
    counts.youden_j = recall + specificity - 1.0f;
    return counts;
}

namespace
{

Threshold_Optimization_Result computeThresholdOptimizationFromProbs(
    const std::vector<std::vector<float>>& all_probs,
    const std::vector<std::vector<float>>& all_labels,
    size_t total_val,
    bool enable_tta,
    int start_step,
    int end_step)
{
    Threshold_Optimization_Result result;
    result.is_tta_enabled = enable_tta;
    if (total_val == 0)
    {
        return result;
    }

    size_t total_old_correct = 0;
    size_t total_new_correct = 0;
    size_t total_predictions = total_val * 10;
    double sum_auc = 0.0;
    double reliable_sum_auc = 0.0;
    size_t reliable_class_count = 0;
    double sum_old_f1 = 0.0;
    double sum_new_f1 = 0.0;
    double sum_old_f05 = 0.0;
    double sum_new_f05 = 0.0;

    for (size_t c = 0; c < 10; ++c)
    {
        const auto& probs = all_probs[c];
        const auto& labels = all_labels[c];
        size_t pos_cnt = 0;
        for (float y : labels)
        {
            if (y >= 0.5f)
            {
                ++pos_cnt;
            }
        }
        result.pos_counts[c] = pos_cnt;

        float auc = static_cast<float>(Evaluator::computeAUROC(probs, labels));
        result.auc_scores[c] = auc;
        sum_auc += auc;
        if (pos_cnt >= MIN_RELIABLE_VAL_POSITIVES)
        {
            reliable_sum_auc += auc;
            ++reliable_class_count;
        }

        float old_tau = optimal_thresholds[c];
        Confusion_Counts old_counts = computeConfusionCounts(probs, labels, old_tau);
        total_old_correct += (old_counts.tp + old_counts.tn);
        result.old_accuracies[c] = old_counts.accuracy * 100.0f;
        result.old_f1_scores[c] = old_counts.f1_score;
        result.old_f05_scores[c] = old_counts.f05_score;
        sum_old_f1 += old_counts.f1_score;
        sum_old_f05 += old_counts.f05_score;

        float best_tau = 0.50f;
        Confusion_Counts best_counts = computeConfusionCounts(probs, labels, best_tau);

        if (pos_cnt < MIN_RELIABLE_VAL_POSITIVES)
        {
            result.threshold_guarded[c] = true;
            best_tau = std::max(DEFAULT_THRESHOLDS[c], 0.45f);
            best_counts = computeConfusionCounts(probs, labels, best_tau);
        }
        else
        {
            for (int step = start_step; step <= end_step; ++step)
            {
                float tau = static_cast<float>(step) / 100.0f;
                Confusion_Counts step_counts = computeConfusionCounts(probs, labels, tau);
                if (step_counts.f05_score < 0.05f ||
                    (old_counts.accuracy >= 0.70f && step_counts.accuracy < 0.50f))
                {
                    continue;
                }

                bool is_better = false;
                if (step_counts.f05_score > best_counts.f05_score + 1e-4f)
                {
                    is_better = true;
                }
                else if (std::abs(step_counts.f05_score - best_counts.f05_score) <= 1e-4f)
                {
                    if (step_counts.accuracy > best_counts.accuracy + 1e-4f)
                    {
                        is_better = true;
                    }
                    else if (std::abs(step_counts.accuracy - best_counts.accuracy) <= 1e-4f &&
                        step_counts.youden_j > best_counts.youden_j + 1e-4f)
                    {
                        is_better = true;
                    }
                }

                if (is_better)
                {
                    best_counts = step_counts;
                    best_tau = tau;
                }
            }
        }

        total_new_correct += (best_counts.tp + best_counts.tn);
        result.optimal_thresholds[c] = best_tau;
        result.new_accuracies[c] = best_counts.accuracy * 100.0f;
        result.new_f1_scores[c] = std::max(best_counts.f1_score, 0.0f);
        result.new_f05_scores[c] = std::max(best_counts.f05_score, 0.0f);
        sum_new_f1 += result.new_f1_scores[c];
        sum_new_f05 += result.new_f05_scores[c];
    }

    result.overall_old_accuracy = 100.0f * static_cast<float>(total_old_correct) / static_cast<float>(total_predictions);
    result.overall_new_accuracy = 100.0f * static_cast<float>(total_new_correct) / static_cast<float>(total_predictions);
    result.macro_auc = static_cast<float>(sum_auc / 10.0);
    result.reliable_class_count = reliable_class_count;
    result.reliable_macro_auc = (reliable_class_count > 0)
        ? static_cast<float>(reliable_sum_auc / static_cast<double>(reliable_class_count))
        : result.macro_auc;
    result.macro_old_f1 = static_cast<float>(sum_old_f1 / 10.0);
    result.macro_new_f1 = static_cast<float>(sum_new_f1 / 10.0);
    result.macro_old_f05 = static_cast<float>(sum_old_f05 / 10.0);
    result.macro_new_f05 = static_cast<float>(sum_new_f05 / 10.0);
    return result;
}

}

Threshold_Optimization_Result optimizeThresholdsAndComputeAuc(
    Neural_Network& net,
    const CheXpert_Dataset& val_dataset,
    size_t max_samples,
    size_t batch_size,
    Neural_Network* unet,
    float residual_alpha,
    bool preserve_mediastinum,
    bool use_mask_channel,
    bool enable_tta,
    float min_tau,
    float max_tau,
    const CheXpert_Mask_Cache* val_mask_cache,
    size_t tta_views,
    bool calibrate_temp,
    float calibration_temp,
    float hierarchy_alpha,
    float hierarchy_opacity_alpha)
{
    const Execution_Target target = net.getExecutionTarget();
    TrainingModeGuard mode_guard(net);
    net.setTrainingMode(false);
    size_t total_val = (max_samples > 0) ? std::min(max_samples, val_dataset.size()) : val_dataset.size();
    const size_t eff_views = enable_tta ? std::max<size_t>(tta_views, 2) : 1;
    Threshold_Optimization_Result result;
    result.is_tta_enabled = (eff_views > 1);
    if (total_val == 0)
    {
        return result;
    }

    const float safe_min_tau = std::clamp(std::isfinite(min_tau) ? min_tau : 0.10f, 0.01f, 0.99f);
    const float safe_max_tau = std::clamp(std::isfinite(max_tau) ? max_tau : 0.90f, safe_min_tau, 0.99f);
    const int start_step = std::clamp(static_cast<int>(std::lround(safe_min_tau * 100.0f)), 1, 99);
    const int end_step = std::clamp(static_cast<int>(std::lround(safe_max_tau * 100.0f)), start_step, 99);

    std::vector<std::vector<float>> all_logits(10);
    std::vector<std::vector<float>> all_probs(10);
    std::vector<std::vector<float>> all_labels(10);
    for (size_t c = 0; c < 10; ++c)
    {
        all_logits[c].reserve(total_val);
        all_probs[c].resize(total_val, 0.0f);
        all_labels[c].reserve(total_val);
    }

    const bool is_2ch = isTwoChannelClassifier(net);
    const bool can_use_cache = (val_mask_cache && val_mask_cache->isLoaded() && val_mask_cache->size() == val_dataset.size());
    if (use_mask_channel && !is_2ch)
    {
        std::cerr << "[WARN] Classifier expects 1 input channel; ignoring 2-channel option.\n";
    }
    size_t eval_batch_size = (is_2ch && can_use_cache && target == Execution_Target::VULKAN_GPU)
        ? std::clamp(batch_size, size_t(1), size_t(16))
        : ((unet != nullptr && (residual_alpha < 1.0f || is_2ch) && target == Execution_Target::VULKAN_GPU) ? std::min(batch_size, size_t(2)) : batch_size);
    size_t batches = (total_val + eval_batch_size - 1) / eval_batch_size;
    std::cout << std::format(">> Evaluating {} validation samples ({} batches) [TTA: {} views, tau: {:.2f}-{:.2f}{}]...\n",
        total_val, batches, eff_views,
        static_cast<float>(start_step) / 100.0f, static_cast<float>(end_step) / 100.0f,
        can_use_cache ? ", mask_cache=ON" : "");

    for (size_t b = 0; b < batches; ++b)
    {
        size_t start_idx = b * eval_batch_size;
        size_t cur_batch = std::min(eval_batch_size, total_val - start_idx);

        auto [batch_images, batch_labels] = val_dataset.getBatch(
            start_idx, cur_batch, Uncertainty_Policy::U_ZEROS, true, target);

        if (is_2ch)
        {
            Tensor lung_mask;
            if (can_use_cache)
            {
                std::vector<size_t> idxs(cur_batch);
                for (size_t i = 0; i < cur_batch; ++i) idxs[i] = start_idx + i;
                lung_mask = val_mask_cache->getBatch320(idxs, target);
            }
            else if (unet)
            {
                lung_mask = generateUnetMask(unet, batch_images);
            }
            batch_images = createTwoChannelBatch(batch_images, lung_mask);
        }
        else if (unet && residual_alpha < 1.0f)
        {
            batch_images = applyUnetMask(unet, batch_images, nullptr, residual_alpha, preserve_mediastinum);
        }

        std::vector<float> logits_data = forwardWithTtaLogits(net, batch_images, eff_views);
        const auto& labels_data = batch_labels.getData();

        for (size_t s = 0; s < cur_batch; ++s)
        {
            for (size_t c = 0; c < 10; ++c)
            {
                const float raw_l = (s * 10 + c < logits_data.size()) ? logits_data[s * 10 + c] : 0.0f;
                const float l = std::isfinite(raw_l) ? raw_l : 0.0f;
                const float raw_y = labels_data[s * 10 + c];
                const float y = std::isfinite(raw_y) ? raw_y : 0.0f;
                all_logits[c].push_back(l);
                all_labels[c].push_back(y);
            }
        }

        batch_images = Tensor();
        batch_labels = Tensor();
        net.reset();
        if (unet) unet->reset();
        if ((b + 1) % 10 == 0 || b + 1 == batches)
        {
            syncAndCleanGpu();
        }

        if ((b + 1) % 5 == 0 || b + 1 == batches)
        {
            std::cout << std::format("   Progress: [{:4d}/{:4d}] batches ({:5.1f}%)\r",
                b + 1, batches, 100.0 * (b + 1) / batches)
                << std::flush;
        }
    }

    const float eff_temp = calibrate_temp
        ? fitScalarTemperature(all_logits, all_labels)
        : ((std::isfinite(calibration_temp) && calibration_temp > 0.0f) ? calibration_temp : 1.0f);
    if (calibrate_temp || std::abs(eff_temp - 1.0f) > 1e-4f)
    {
        std::cout << std::format("\n>> [TEMP] Scalar temperature T = {:.4f}{}",
            eff_temp, calibrate_temp ? " (fitted on split)" : "");
    }
    const double inv_t = 1.0 / static_cast<double>(eff_temp);
    for (size_t c = 0; c < 10; ++c)
    {
        for (size_t s = 0; s < total_val; ++s)
        {
            const double scaled = std::clamp(static_cast<double>(all_logits[c][s]) * inv_t, -30.0, 30.0);
            const float p = static_cast<float>(1.0 / (1.0 + std::exp(-scaled)));
            all_probs[c][s] = std::isfinite(p) ? std::clamp(p, 0.0f, 1.0f) : 0.0f;
        }
    }
    applyLabelHierarchyProbs(all_probs, hierarchy_alpha, hierarchy_opacity_alpha);

    std::cout << "\n>> Scanning ROC and optimal per-class thresholds (F0.5)...\n";
    std::cout << "   Note: new_* metrics below are in-sample on the threshold-tuning split.\n";

    result = computeThresholdOptimizationFromProbs(all_probs, all_labels, total_val, (eff_views > 1), start_step, end_step);
    result.fitted_temperature = eff_temp;
    result.hierarchy_alpha = hierarchy_alpha;
    result.hierarchy_opacity_alpha = hierarchy_opacity_alpha;
    return result;
}

Threshold_Optimization_Result optimizeThresholdsAndEvaluateEnsemble(
    const Train_Args& base_args,
    const std::vector<std::string>& weight_paths,
    const CheXpert_Dataset& val_dataset,
    size_t max_samples,
    size_t batch_size,
    Neural_Network* unet,
    float residual_alpha,
    bool preserve_mediastinum,
    bool enable_tta,
    float min_tau,
    float max_tau,
    const CheXpert_Mask_Cache* val_mask_cache)
{
    if (weight_paths.empty())
    {
        throw std::invalid_argument("optimizeThresholdsAndEvaluateEnsemble: weight_paths must not be empty");
    }

    const size_t num_models = weight_paths.size();
    std::vector<double> model_weights(num_models, 1.0 / static_cast<double>(num_models));
    if (!base_args.ensemble_ratios.empty())
    {
        if (base_args.ensemble_ratios.size() != num_models)
        {
            throw std::invalid_argument(std::format(
                "optimizeThresholdsAndEvaluateEnsemble: --ensemble-ratios count ({}) must match --ensemble-weights count ({})",
                base_args.ensemble_ratios.size(), num_models));
        }
        double sum_w = 0.0;
        for (float r : base_args.ensemble_ratios)
        {
            sum_w += static_cast<double>(r);
        }
        if (sum_w <= 0.0)
        {
            throw std::invalid_argument("optimizeThresholdsAndEvaluateEnsemble: sum of ensemble_ratios must be > 0");
        }
        for (size_t m = 0; m < num_models; ++m)
        {
            model_weights[m] = static_cast<double>(base_args.ensemble_ratios[m]) / sum_w;
        }
    }

    size_t total_val = (max_samples > 0) ? std::min(max_samples, val_dataset.size()) : val_dataset.size();
    const size_t eff_views = enable_tta ? std::max<size_t>(base_args.tta_views, 2) : 1;
    Threshold_Optimization_Result empty_res;
    empty_res.is_tta_enabled = (eff_views > 1);
    if (total_val == 0)
    {
        return empty_res;
    }

    const float safe_min_tau = std::clamp(std::isfinite(min_tau) ? min_tau : 0.10f, 0.01f, 0.99f);
    const float safe_max_tau = std::clamp(std::isfinite(max_tau) ? max_tau : 0.90f, safe_min_tau, 0.99f);
    const int start_step = std::clamp(static_cast<int>(std::lround(safe_min_tau * 100.0f)), 1, 99);
    const int end_step = std::clamp(static_cast<int>(std::lround(safe_max_tau * 100.0f)), start_step, 99);

    std::vector<std::vector<float>> all_labels(10);
    std::vector<std::vector<float>> model_logits(10);
    for (size_t c = 0; c < 10; ++c)
    {
        all_labels[c].reserve(total_val);
        model_logits[c].resize(total_val, 0.0f);
    }
    std::vector<double> sum_logits(total_val * 10, 0.0);
    std::vector<float> fitted_model_temps(num_models, 1.0f);

    const bool can_use_cache = (val_mask_cache && val_mask_cache->isLoaded() && val_mask_cache->size() == val_dataset.size());

    for (size_t m = 0; m < num_models; ++m)
    {
        auto net = buildClassifierModel(base_args);
        if (!loadModelWeights(*net, weight_paths[m]))
        {
            throw std::runtime_error(std::format("optimizeThresholdsAndEvaluateEnsemble: Failed loading checkpoint '{}'", weight_paths[m]));
        }
        if (base_args.lambda_gmp > 0.0f)
        {
            if (auto* ms = dynamic_cast<Multi_Scale_ResNet18_Balanced_Layer*>(net->getLayers()[0].get()))
            {
                ms->setLambdaGmp(base_args.lambda_gmp);
            }
        }

        const Execution_Target target = net->getExecutionTarget();
        TrainingModeGuard mode_guard(*net);
        net->setTrainingMode(false);

        const bool is_2ch = isTwoChannelClassifier(*net);
        if (is_2ch && !can_use_cache && !unet)
        {
            throw std::runtime_error("optimizeThresholdsAndEvaluateEnsemble: 2-channel classifier requires mask cache or U-Net");
        }

        const size_t eval_batch_size = (is_2ch && can_use_cache && target == Execution_Target::VULKAN_GPU)
            ? std::clamp(batch_size, size_t(1), size_t(16))
            : ((unet != nullptr && (residual_alpha < 1.0f || is_2ch) && target == Execution_Target::VULKAN_GPU) ? std::min(batch_size, size_t(2)) : batch_size);
        const size_t batches = (total_val + eval_batch_size - 1) / eval_batch_size;

        std::cout << std::format(">> [Ensemble {}/{}] '{}' (w={:.3f}, {} samples, {} batches, TTA: {} views)...\n",
            m + 1, num_models, weight_paths[m], model_weights[m], total_val, batches, eff_views);

        for (size_t b = 0; b < batches; ++b)
        {
            const size_t start_idx = b * eval_batch_size;
            const size_t cur_batch = std::min(eval_batch_size, total_val - start_idx);

            auto [batch_images, batch_labels] = val_dataset.getBatch(
                start_idx, cur_batch, Uncertainty_Policy::U_ZEROS, true, target);

            if (is_2ch)
            {
                Tensor lung_mask;
                if (can_use_cache)
                {
                    std::vector<size_t> idxs(cur_batch);
                    for (size_t i = 0; i < cur_batch; ++i) idxs[i] = start_idx + i;
                    lung_mask = val_mask_cache->getBatch320(idxs, target);
                }
                else if (unet)
                {
                    lung_mask = generateUnetMask(unet, batch_images);
                }
                batch_images = createTwoChannelBatch(batch_images, lung_mask);
            }
            else if (unet && residual_alpha < 1.0f)
            {
                batch_images = applyUnetMask(unet, batch_images, nullptr, residual_alpha, preserve_mediastinum);
            }

            std::vector<float> logits_data = forwardWithTtaLogits(*net, batch_images, eff_views);

            if (m == 0)
            {
                const auto& labels_data = batch_labels.getData();
                for (size_t s = 0; s < cur_batch; ++s)
                {
                    for (size_t c = 0; c < 10; ++c)
                    {
                        float raw_y = labels_data[s * 10 + c];
                        all_labels[c].push_back(std::isfinite(raw_y) ? raw_y : 0.0f);
                    }
                }
            }

            for (size_t s = 0; s < cur_batch; ++s)
            {
                for (size_t c = 0; c < 10; ++c)
                {
                    const float lval = (s * 10 + c < logits_data.size()) ? logits_data[s * 10 + c] : 0.0f;
                    model_logits[c][start_idx + s] = std::isfinite(lval) ? lval : 0.0f;
                }
            }

            batch_images = Tensor();
            batch_labels = Tensor();
            net->reset();
            if (unet) unet->reset();
            if ((b + 1) % 10 == 0 || b + 1 == batches)
            {
                syncAndCleanGpu();
            }
        }
        syncAndCleanGpu();

        float model_temp = 1.0f;
        if (base_args.calibrate_temperature)
        {
            model_temp = fitScalarTemperature(model_logits, all_labels);
            std::cout << std::format("   [TEMP] Model {}/{} temperature T_{} = {:.4f}\n",
                m + 1, num_models, m + 1, model_temp);
        }
        else if (base_args.model_temperatures.size() == num_models)
        {
            model_temp = std::max(base_args.model_temperatures[m], 1e-3f);
            std::cout << std::format("   [TEMP] Using loaded model {}/{} temperature T_{} = {:.4f}\n",
                m + 1, num_models, m + 1, model_temp);
        }
        fitted_model_temps[m] = model_temp;

        const double w_over_t = model_weights[m] / static_cast<double>(model_temp);
        for (size_t s = 0; s < total_val; ++s)
        {
            for (size_t c = 0; c < 10; ++c)
            {
                sum_logits[s * 10 + c] += w_over_t * static_cast<double>(model_logits[c][s]);
            }
        }
    }

    const float global_temp = (std::isfinite(base_args.calibration_temperature) && base_args.calibration_temperature > 0.0f)
        ? base_args.calibration_temperature
        : 1.0f;
    const double inv_global_t = 1.0 / static_cast<double>(global_temp);
    std::vector<std::vector<float>> all_probs(10);
    for (size_t c = 0; c < 10; ++c)
    {
        all_probs[c].resize(total_val);
    }
    for (size_t s = 0; s < total_val; ++s)
    {
        for (size_t c = 0; c < 10; ++c)
        {
            const double avg_logit = sum_logits[s * 10 + c] * inv_global_t;
            const double clamped = std::clamp(avg_logit, -30.0, 30.0);
            const float p = static_cast<float>(1.0 / (1.0 + std::exp(-clamped)));
            all_probs[c][s] = std::isfinite(p) ? std::clamp(p, 0.0f, 1.0f) : 0.0f;
        }
    }
    applyLabelHierarchyProbs(all_probs, base_args.hierarchy_alpha, base_args.hierarchy_opacity_alpha);

    std::cout << std::format("\n>> Scanning ROC and optimal per-class thresholds (F0.5) on {}-model Logit Ensemble...\n",
        num_models);
    std::cout << "   Note: new_* metrics below are in-sample on the threshold-tuning split.\n";
    Threshold_Optimization_Result res = computeThresholdOptimizationFromProbs(
        all_probs, all_labels, total_val, (eff_views > 1), start_step, end_step);
    res.fitted_temperature = global_temp;
    res.fitted_model_temperatures = std::move(fitted_model_temps);
    res.hierarchy_alpha = base_args.hierarchy_alpha;
    res.hierarchy_opacity_alpha = base_args.hierarchy_opacity_alpha;
    return res;
}

void printThresholdOptimizationReport(const Threshold_Optimization_Result& res)
{
    const std::string mode_str = res.is_tta_enabled ? "TTA Enabled (Horizontal Flip)" : "Standard (Single Forward)";
    std::cout << "\n=== CheXpert AUC-ROC & Per-Class Threshold Optimization (F0.5) ===\n"
        << "Mode: " << mode_str << "\n"
        << "---------------------------------------------------------------------------------------------\n"
        << " #   Pathology                    AUC      Tau (Old->New)   Acc (Old->New)        F0.5        F1\n"
        << "---------------------------------------------------------------------------------------------\n";
    Logger::info(std::format("=== CheXpert AUC-ROC & Threshold Optimization ({}) ===", mode_str), Log_Feature::NONE, false);
    for (size_t c = 0; c < 10; ++c)
    {
        float old_tau = optimal_thresholds[c];
        float new_tau = res.optimal_thresholds[c];
        float acc_diff = res.new_accuracies[c] - res.old_accuracies[c];
        std::string diff_str = (acc_diff >= 0.0f) ? std::format("(+{:4.1f}%)", acc_diff) : std::format("({:4.1f}%)", acc_diff);

        std::string row = std::format(" [{:2d}] {:<26}  {:6.4f}   {:4.2f} -> {:4.2f}     {:5.1f}% -> {:5.1f}% {:7}  {:.3f}->{:.3f} {:.3f}->{:.3f}{}",
            c + 1,
            CHEXLOCALIZE_10_NAMES[c],
            res.auc_scores[c],
            old_tau, new_tau,
            res.old_accuracies[c], res.new_accuracies[c],
            diff_str,
            res.old_f05_scores[c], res.new_f05_scores[c],
            res.old_f1_scores[c], res.new_f1_scores[c],
            res.threshold_guarded[c] ? std::format(" [GUARD pos={}]", res.pos_counts[c]) : "");
        std::cout << row << "\n";
        Logger::info(row, Log_Feature::NONE, false);
    }
    float overall_diff = res.overall_new_accuracy - res.overall_old_accuracy;
    std::string overall_diff_str = (overall_diff >= 0.0f) ? std::format("+{:4.2f}%", overall_diff) : std::format("{:4.2f}%", overall_diff);

    std::string summary = std::format(" Macro AUC: {:.4f}{} | Accuracy: {:.2f}% -> {:.2f}% ({}) | F0.5: {:.4f} -> {:.4f} | F1: {:.4f} -> {:.4f}",
        res.macro_auc,
        (res.reliable_class_count > 0 && res.reliable_class_count < 10)
            ? std::format(" | Reliable AUC ({}/10, pos>={}): {:.4f}", res.reliable_class_count, MIN_RELIABLE_VAL_POSITIVES, res.reliable_macro_auc)
            : "",
        res.overall_old_accuracy, res.overall_new_accuracy, overall_diff_str,
        res.macro_old_f05, res.macro_new_f05,
        res.macro_old_f1, res.macro_new_f1);
    std::cout << "---------------------------------------------------------------------------------------------\n"
        << summary << "\n"
        << "=============================================================================================\n";
    Logger::info(summary, Log_Feature::NONE, false);
    Logger::flush();
}

void executeGatingAblationStudy(
    Neural_Network& net,
    const CheXpert_Dataset& val_dataset,
    Neural_Network* unet,
    size_t max_samples)
{
    Logger::info("=== U-Net Gating Alpha vs 2-Channel Stem Ablation Study ===", Log_Feature::NONE, true);
    Logger::info("  Configs: 1-Ch (alpha = 1.0, 0.5, 0.2) vs 2-Ch Stem [Image, Mask]", Log_Feature::NONE, true);

    std::vector<float> alphas = { 1.0f, 0.5f, 0.2f };
    std::array<Threshold_Optimization_Result, 4> results{};
    const bool initially_2ch = isTwoChannelClassifier(net);

    if (initially_2ch)
    {
        Logger::warn("Model is already 2-channel [Image, Mask]; skipping 1-channel alpha baselines.", Log_Feature::NONE, true);
    }
    else
    {
        for (size_t i = 0; i < alphas.size(); ++i)
        {
            std::cout << std::format("\n>>> [Ablation] Evaluating 1-Ch with alpha = {:.1f}...\n", alphas[i]);
            results[i] = optimizeThresholdsAndComputeAuc(net, val_dataset, max_samples, 8, unet, alphas[i], false, false);
            syncAndCleanGpu();
        }
    }

    std::cout << "\n>>> [Ablation] Evaluating 2-Channel Stem [Image, Mask]...\n";
    const bool has_2ch = ensureTwoChannelStem(net);
    if (has_2ch)
    {
        results[3] = optimizeThresholdsAndComputeAuc(net, val_dataset, max_samples, 8, unet, 1.0f, false, true);
        syncAndCleanGpu();
    }
    else
    {
        Logger::warn("[SKIP] Current architecture does not support 1->2 channel stem expansion.", Log_Feature::NONE, true);
    }

    auto fmt_auc = [](bool valid, float val) -> std::string
    {
        return valid ? std::format("{:6.4f}", val) : "   N/A";
    };

    std::cout << "\n---------------------------------------------------------------------------------------------\n"
        << " #   Pathology                    Zone                AUC(a=1.0) AUC(a=0.5) AUC(a=0.2) AUC(2-Ch)\n"
        << "---------------------------------------------------------------------------------------------\n";

    for (size_t c = 0; c < 10; ++c)
    {
        bool is_outside = (c == 0 || c == 1 || c == 9);
        std::string zone = is_outside ? "Extrapulmonary     " : "Parenchyma/Pleura  ";

        std::string row = std::format(" [{:2d}] {:<26}  {:<19}   {}     {}     {}     {}",
            c + 1,
            CHEXLOCALIZE_10_NAMES[c],
            zone,
            fmt_auc(!initially_2ch, results[0].auc_scores[c]),
            fmt_auc(!initially_2ch, results[1].auc_scores[c]),
            fmt_auc(!initially_2ch, results[2].auc_scores[c]),
            fmt_auc(has_2ch, results[3].auc_scores[c]));
        std::cout << row << "\n";
        Logger::info(row, Log_Feature::NONE, false);
    }

    std::string macro_row = std::format("      MACRO-AVERAGE AUC           All 10 classes        {}     {}     {}     {}",
        fmt_auc(!initially_2ch, results[0].macro_auc),
        fmt_auc(!initially_2ch, results[1].macro_auc),
        fmt_auc(!initially_2ch, results[2].macro_auc),
        fmt_auc(has_2ch, results[3].macro_auc));
    std::cout << "---------------------------------------------------------------------------------------------\n"
        << macro_row << "\n"
        << "=============================================================================================\n\n";
    Logger::info(macro_row, Log_Feature::NONE, false);
    Logger::flush();
}

void saveValidationSampleVisualizations(
    Neural_Network& net,
    const CheXpert_Dataset& val_dataset,
    const std::string& out_dir,
    size_t count,
    Neural_Network* unet)
{
    if (val_dataset.size() == 0)
    {
        return;
    }
    std::filesystem::create_directories(out_dir);

    bool prev_training = net.isTrainingMode();
    net.setTrainingMode(false);

    GradcamConfig gc_cfg;
    gc_cfg.edge_blend_factor = 0.85f;
    gc_cfg.enable_multiscale_fusion = true;
    gc_cfg.smoothgrad_samples = 4;
    gc_cfg.smoothgrad_sigma = 0.05f;
    gc_cfg.input_grad_border_margin = 10;
    Gradcam_Engine gradcam(net, gc_cfg);

    BlenderConfig blender_cfg;
    blender_cfg.active_threshold = 0.30f;
    Quaternion_Blender blender(blender_cfg);

    const uint32_t val_h = val_dataset.getHeight();
    const uint32_t val_w = val_dataset.getWidth();
    size_t samples_to_save = std::min(count, val_dataset.size());

    const bool is_2ch = isTwoChannelClassifier(net);
    for (size_t i = 0; i < samples_to_save; ++i)
    {
        auto [images, labels] = val_dataset.getBatch(i, 1, Uncertainty_Policy::U_ZEROS, true, net.getExecutionTarget());
        Tensor lung_mask;
        Tensor model_input = images;
        if (is_2ch)
        {
            if (unet)
            {
                lung_mask = generateUnetMask(unet, images);
            }
            model_input = createTwoChannelBatch(images, lung_mask);
        }
        else if (unet)
        {
            model_input = applyUnetMask(unet, images, &lung_mask);
        }
        else
        {
            model_input = images.view(Shape{ 1, val_h, val_w, 1 });
        }

        Tensor logits = net.forward(model_input);
        Tensor probs_tensor = logits.sigmoid();
        syncGpuExecution();
        std::vector<float> probs_data = probs_tensor.getData();
        std::array<float, 10> probs{};
        std::vector<size_t> active_classes;
        for (size_t c = 0; c < 10; ++c)
        {
            if (c < probs_data.size() && std::isfinite(probs_data[c]))
            {
                probs[c] = std::clamp(probs_data[c], 0.0f, 1.0f);
            }
            if (probs[c] >= optimal_thresholds[c])
            {
                active_classes.push_back(c);
            }
        }
        net.reset();

        std::vector<std::vector<float>> heatmaps(10, std::vector<float>(static_cast<size_t>(val_h) * val_w, 0.0f));
        if (!active_classes.empty())
        {
            auto active_hms = gradcam.generateMultiHeatmaps(model_input, active_classes, val_h, val_w);
            for (size_t idx = 0; idx < active_classes.size(); ++idx)
            {
                const size_t c = active_classes[idx];
                if (idx < active_hms.size() && active_hms[idx].size() == static_cast<size_t>(val_h) * val_w)
                {
                    heatmaps[c] = std::move(active_hms[idx]);
                }
            }
        }

        if (unet && !lung_mask.isEmpty())
        {
            std::vector<float> lung_mask_vals = lung_mask.getData();
            std::vector<float> body_mask_vals = generateBodyMask(lung_mask_vals, val_h, val_w);
            std::vector<float> mediastinum_mask_vals = lung_mask_vals;
            if (is_2ch)
            {
                fillMediastinumAndHeart(mediastinum_mask_vals, 1, val_h, val_w);
            }

            const size_t npix = static_cast<size_t>(val_h) * val_w;
            for (size_t c = 0; c < 10; ++c)
            {
                const std::vector<float>& chosen_mask =
                    (c == 9) ? body_mask_vals : ((c == 0 || c == 1) ? mediastinum_mask_vals : lung_mask_vals);
                if (chosen_mask.size() != npix || heatmaps[c].size() != npix)
                {
                    continue;
                }
                float max_in_mask = 0.0f;
                for (size_t p = 0; p < npix; ++p)
                {
                    heatmaps[c][p] *= std::clamp(chosen_mask[p], 0.0f, 1.0f);
                    if (heatmaps[c][p] > max_in_mask)
                    {
                        max_in_mask = heatmaps[c][p];
                    }
                }
                if (max_in_mask > 1e-4f)
                {
                    for (size_t p = 0; p < npix; ++p)
                    {
                        heatmaps[c][p] /= max_in_mask;
                    }
                }
            }
        }

        std::vector<std::vector<float>> display_heatmaps = heatmaps;
        for (size_t thin_c : { size_t{7}, size_t{9} })
        {
            if (thin_c < display_heatmaps.size())
            {
                Quaternion_Blender::applyDisplayNoiseGatedGamma(display_heatmaps[thin_c], 0.12f, 0.75f);
            }
        }

        std::vector<uint8_t> orig_u8 = val_dataset.getRawImage(i);

        DashboardAnnotation annot;
        annot.sample_key = std::format("val_sample_{:03d}", i);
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

        uint32_t dash_h = 0;
        uint32_t dash_w = 0;
        auto dashboard_rgb = blender.createAnnotatedDashboard(
            display_heatmaps, orig_u8, val_h, val_w, annot, dash_h, dash_w);

        std::string jpg_path = std::format("{}/val_sample_{:03d}.jpg", out_dir, i);
        Quaternion_Blender::saveToJpg(jpg_path, dashboard_rgb, dash_h, dash_w, 90);
        net.resetGradients();
        net.reset();
        syncAndCleanGpu();
    }
    net.resetGradients();
    net.reset();
    net.setTrainingMode(prev_training);
}

void printUsage()
{
    std::cout << "CheXpert Classifier & Lung U-Net CLI (VulkanML)\n\n"
              << "Usage: train_chexpert [mode] [options] [core options]\n\n"
              << "Modes:\n"
              << "  --menu                    Interactive console menu (default when no args)\n"
              << "  --train                   Train CheXpert 10-label classifier\n"
              << "  --infer <image>           Run classifier inference + Grad-CAM dashboard\n"
              << "  --optimize-thresholds     Evaluate validation AUC-ROC & tune F0.5 thresholds\n"
              << "  --train-unet              Train lung segmentation ResEnc U-Net\n"
              << "  --infer-unet [image]      Run U-Net segmentation on image or dataset sample\n"
              << "  --ablation-gating         Run U-Net gating vs 2-channel stem ablation study\n"
              << "  --cache-masks             Precompute 80x80 uint8 lung mask cache\n"
              << "  --mode <name>             Explicit mode (menu|train|infer|optimize_thresholds|\n"
              << "                            train_unet|infer_unet|diag_unet|ablation_gating|cache_masks)\n"
              << "  -h, --help                Show this help message\n\n"
              << "CheXpert Options:\n"
              << "  --train-bin <path>        Train dataset binary (default: data/chexpert_train_320x320.bin)\n"
              << "  --val-bin <path>          Validation dataset binary (default: data/chexpert_val_internal_320x320.bin)\n"
              << "  --seg-bin <path>          Segmentation dataset binary\n"
              << "  --out-dir <dir>           Output directory (default: output/chexpert)\n"
              << "  --resume <path>           Classifier checkpoint/weights (.nnck or .bin)\n"
              << "  --ensemble-weights <list> Comma-separated checkpoints for Logit-Averaging Ensemble (--infer / --optimize-thresholds)\n"
              << "  --ensemble-ratios <list>  Comma-separated ensemble model weights (auto-normalized)\n"
              << "  --tta / --no-tta          Enable/disable horizontal-flip TTA (default: on)\n"
              << "  --tta-views <1|2|4>       Number of TTA views (1=off, 2=flip, 4=flip+center crop)\n"
              << "  --calibrate-temp          Fit scalar temperature on validation split before threshold tuning\n"
              << "  --temperature <val>       Apply explicit logit temperature divisor (default: 1.0)\n"
              << "  --hierarchy-alpha <val>   Propagate alpha*P(Cardiomegaly) to Enlarged Cardiomediastinum [0..1]\n"
              << "  --hierarchy-opacity-alpha <val> Propagate alpha*max(child) to Airspace Opacity [0..1]\n"
              << "  --epochs <N>              Epochs to run (default: 1)\n"
              << "  --batch-size <N>          Physical batch size (default: 8)\n"
              << "  --accum-steps <N>         Gradient accumulation steps (default: 4)\n"
              << "  --lr <val>                Learning rate (default: 1e-4)\n"
              << "  --weight-decay <val>      AdamW weight decay (default: 1e-4)\n"
              << "  --sampling <mode>         balanced | random | shuffle\n"
              << "  --soft / --stanford       Uncertainty policy (U-Soft / U-Stanford)\n"
              << "  --uncertainty <policy>    u-selective (default) | u-soft | u-stanford | u-zeros | u-ones\n"
              << "  --thresholds <path>       Load decision thresholds JSON\n"
              << "  --save-thresholds <path>  Save tuned thresholds JSON\n"
              << "  --unet / --no-unet        Enable/disable U-Net lung masking\n"
              << "  --mask-channel / --no-mask-channel Enable/disable 2-channel [Image, Mask] stem\n"
              << "  --mask-cache <path>       Precomputed 80x80 mask cache binary\n"
              << "  --unet-weights <path>     U-Net checkpoint (default: output/unet/unet_best.nnck)\n"
              << "  --unet-channels <N>       U-Net base channels (default: 32)\n"
              << "  --tta / --no-tta          Enable/disable horizontal-flip TTA (default: on)\n"
              << "  --augment / --no-augment  Enable/disable training data augmentation (default: on)\n"
              << "  --ema-decay <val>         GPU Weight EMA max decay (default: 0.992)\n"
              << "  --no-ema                  Disable GPU Weight EMA\n"
              << "  --lambda-csra <val>       CSRA spatial attention weight (default: 0.5)\n"
              << "  --freeze-backbone <N>     Freeze ResNet backbone for first N epochs (default: 0)\n"
              << "  --target <cpu|vulkan>     Execution backend (default: vulkan)\n\n"
              << cli::helpText();
}

Train_Args parseCommandLine(const std::vector<std::string>& cli_args)
{
    Train_Args args;
    if (cli_args.empty())
    {
        args.mode = "menu";
        validateTrainArgs(args);
        return args;
    }

    for (size_t i = 0; i < cli_args.size(); ++i)
    {
        const std::string& arg = cli_args[i];
        auto requireValue = [&](const std::string& flag) -> std::string
        {
            if (i + 1 >= cli_args.size())
            {
                throw std::invalid_argument(std::format("Missing value for argument: {}", flag));
            }
            return cli_args[++i];
        };
        auto parseUnsigned = [&](const std::string& flag) -> size_t
        {
            std::string raw = requireValue(flag);
            if (raw.empty() || raw.find('-') != std::string::npos)
            {
                throw std::invalid_argument(std::format("Invalid non-negative integer for {}: '{}'", flag, raw));
            }
            size_t pos = 0;
            size_t val = std::stoull(raw, &pos);
            if (pos != raw.size())
            {
                throw std::invalid_argument(std::format("Invalid integer trailing characters for {}: '{}'", flag, raw));
            }
            return val;
        };
        auto parseFloat = [&](const std::string& flag) -> float
        {
            std::string raw = requireValue(flag);
            if (raw.empty())
            {
                throw std::invalid_argument(std::format("Empty float argument for {}", flag));
            }
            size_t pos = 0;
            float val = std::stof(raw, &pos);
            if (pos != raw.size() || !std::isfinite(val))
            {
                throw std::invalid_argument(std::format("Invalid float value for {}: '{}'", flag, raw));
            }
            return val;
        };

        if (arg == "--help" || arg == "-h")
        {
            args.mode = "help";
            return args;
        }
        else if (arg == "--menu")
        {
            args.mode = "menu";
        }
        else if (arg == "--train")
        {
            args.mode = "train";
        }
        else if (arg == "--infer")
        {
            if (args.mode != "infer_unet" && args.mode != "unet_infer")
            {
                args.mode = "infer";
            }
            args.infer_image = requireValue(arg);
        }
        else if (arg == "--infer-image")
        {
            args.infer_image = requireValue(arg);
        }
        else if (arg == "--optimize-thresholds" || arg == "--eval-auc")
        {
            args.mode = "optimize_thresholds";
        }
        else if (arg == "--train-bin")
        {
            args.train_bin = requireValue(arg);
        }
        else if (arg == "--val-bin")
        {
            args.val_bin = requireValue(arg);
        }
        else if (arg == "--out-dir")
        {
            args.output_dir = requireValue(arg);
        }
        else if (arg == "--resume")
        {
            args.resume_path = requireValue(arg);
        }
        else if (arg == "--ensemble-weights")
        {
            std::string raw = requireValue(arg);
            size_t start = 0;
            while (start < raw.size())
            {
                size_t comma = raw.find(',', start);
                std::string token = (comma == std::string::npos) ? raw.substr(start) : raw.substr(start, comma - start);
                if (!token.empty())
                {
                    args.ensemble_weights.push_back(token);
                }
                if (comma == std::string::npos) break;
                start = comma + 1;
            }
        }
        else if (arg == "--ensemble-ratios")
        {
            std::string raw = requireValue(arg);
            args.ensemble_ratios.clear();
            size_t start = 0;
            while (start < raw.size())
            {
                size_t comma = raw.find(',', start);
                std::string token = (comma == std::string::npos) ? raw.substr(start) : raw.substr(start, comma - start);
                if (!token.empty())
                {
                    args.ensemble_ratios.push_back(std::stof(token));
                }
                if (comma == std::string::npos) break;
                start = comma + 1;
            }
        }
        else if (arg == "--tta-views")
        {
            const size_t v = parseUnsigned(arg);
            args.tta_views = v;
            args.enable_tta = (v > 1);
        }
        else if (arg == "--calibrate-temp")
        {
            args.calibrate_temperature = true;
        }
        else if (arg == "--temperature")
        {
            args.calibration_temperature = parseFloat(arg);
            args.calibration_temperature_specified = true;
        }
        else if (arg == "--hierarchy-alpha")
        {
            args.hierarchy_alpha = parseFloat(arg);
            args.hierarchy_alpha_specified = true;
        }
        else if (arg == "--hierarchy-opacity-alpha")
        {
            args.hierarchy_opacity_alpha = parseFloat(arg);
            args.hierarchy_opacity_alpha_specified = true;
        }
        else if (arg == "--epochs")
        {
            args.epochs = parseUnsigned(arg);
        }
        else if (arg == "--batch-size")
        {
            args.batch_size = parseUnsigned(arg);
        }
        else if (arg == "--accum-steps" || arg == "--accum" || arg == "--grad-accum")
        {
            args.accum_steps = parseUnsigned(arg);
        }
        else if (arg == "--lr")
        {
            args.lr = parseFloat(arg);
            args.lr_specified = true;
        }
        else if (arg == "--weight-decay" || arg == "--wd")
        {
            args.weight_decay = parseFloat(arg);
        }
        else if (arg == "--loss-scale" || arg == "--scale")
        {
            args.loss_scale = parseFloat(arg);
        }
        else if (arg == "--target")
        {
            std::string t = requireValue(arg);
            if (t == "cpu" || t == "CPU")
            {
                args.target = Execution_Target::CPU;
            }
            else if (t == "gpu" || t == "GPU" || t == "vulkan" || t == "VULKAN_GPU")
            {
                args.target = Execution_Target::VULKAN_GPU;
            }
            else
            {
                throw std::invalid_argument(std::format("Invalid target '{}' (expected 'cpu' or 'vulkan')", t));
            }
        }
        else if (arg == "--max-train-samples")
        {
            args.max_train_samples = parseUnsigned(arg);
        }
        else if (arg == "--max-val-samples")
        {
            args.max_val_samples = parseUnsigned(arg);
        }
        else if (arg == "--soft" || arg == "--strategy-a" || arg == "--soft-labeling")
        {
            args.uncertainty_policy = Uncertainty_Policy::U_SOFT_MULTI_LABEL;
        }
        else if (arg == "--uncertainty")
        {
            std::string u = requireValue(arg);
            if (u == "u-selective" || u == "u-ignore-selective" || u == "selective")
            {
                args.uncertainty_policy = Uncertainty_Policy::U_IGNORE_SELECTIVE;
            }
            else if (u == "u-soft" || u == "soft")
            {
                args.uncertainty_policy = Uncertainty_Policy::U_SOFT_MULTI_LABEL;
            }
            else if (u == "u-stanford" || u == "stanford")
            {
                args.uncertainty_policy = Uncertainty_Policy::U_STANFORD;
            }
            else if (u == "u-smooth" || u == "smooth")
            {
                args.uncertainty_policy = Uncertainty_Policy::U_SMOOTH;
            }
            else if (u == "u-zeros" || u == "zeros")
            {
                args.uncertainty_policy = Uncertainty_Policy::U_ZEROS;
            }
            else if (u == "u-ones" || u == "ones")
            {
                args.uncertainty_policy = Uncertainty_Policy::U_ONES;
            }
            else
            {
                throw std::invalid_argument(std::format("Invalid uncertainty policy '{}'", u));
            }
        }
        else if (arg == "--stanford")
        {
            args.uncertainty_policy = Uncertainty_Policy::U_STANFORD;
        }
        else if (arg == "--smooth")
        {
            args.uncertainty_policy = Uncertainty_Policy::U_SMOOTH;
        }
        else if (arg == "--zeros")
        {
            args.uncertainty_policy = Uncertainty_Policy::U_ZEROS;
        }
        else if (arg == "--ones")
        {
            args.uncertainty_policy = Uncertainty_Policy::U_ONES;
        }
        else if (arg == "--cpu")
        {
            args.target = Execution_Target::CPU;
        }
        else if (arg == "--gpu" || arg == "--vulkan")
        {
            args.target = Execution_Target::VULKAN_GPU;
        }
        else if (arg == "--gamma-pos")
        {
            args.asl_gamma_pos = parseFloat(arg);
        }
        else if (arg == "--gamma-neg")
        {
            args.asl_gamma_neg = parseFloat(arg);
        }
        else if (arg == "--clip-margin")
        {
            args.asl_clip_margin = parseFloat(arg);
        }
        else if (arg == "--lambda-gmp")
        {
            args.lambda_gmp = parseFloat(arg);
        }
        else if (arg == "--clip-grad" || arg == "--max-grad-norm")
        {
            args.max_grad_norm = parseFloat(arg);
            args.unet_max_grad_norm = args.max_grad_norm;
        }
        else if (arg == "--thresholds" || arg == "-t")
        {
            args.thresholds_file = requireValue(arg);
        }
        else if (arg == "--save-thresholds")
        {
            args.save_thresholds_file = requireValue(arg);
        }
        else if (arg == "--sampling" || arg == "--sampler")
        {
            std::string s = requireValue(arg);
            if (s == "balanced" || s == "balance" || s == "1")
            {
                args.sampling_mode = Batch_Sampling_Mode::BALANCED_CLASS;
            }
            else if (s == "random" || s == "dynamic" || s == "2")
            {
                args.sampling_mode = Batch_Sampling_Mode::DYNAMIC_RANDOM;
            }
            else if (s == "shuffle" || s == "epoch" || s == "3")
            {
                args.sampling_mode = Batch_Sampling_Mode::EPOCH_SHUFFLE;
            }
            else
            {
                throw std::invalid_argument(std::format("Invalid sampling mode '{}'", s));
            }
        }
        else if (arg == "--balanced")
        {
            args.sampling_mode = Batch_Sampling_Mode::BALANCED_CLASS;
        }
        else if (arg == "--random-batch" || arg == "--random")
        {
            args.sampling_mode = Batch_Sampling_Mode::DYNAMIC_RANDOM;
        }
        else if (arg == "--shuffle")
        {
            args.sampling_mode = Batch_Sampling_Mode::EPOCH_SHUFFLE;
        }
        else if (arg == "--use-unet" || arg == "--unet")
        {
            args.use_unet_masking = true;
        }
        else if (arg == "--no-unet")
        {
            args.use_unet_masking = false;
        }
        else if (arg == "--unet-weights")
        {
            args.unet_weights = requireValue(arg);
        }
        else if (arg == "--unet-channels" || arg == "--unet-ch")
        {
            size_t ch = parseUnsigned(arg);
            if (ch > std::numeric_limits<uint32_t>::max())
            {
                throw std::invalid_argument("parseCommandLine: unet_channels overflows uint32_t");
            }
            args.unet_channels = static_cast<uint32_t>(ch);
        }
        else if (arg == "--unet-resume" || arg == "--resume-unet")
        {
            args.unet_resume_path = requireValue(arg);
        }
        else if (arg == "--seg-bin")
        {
            args.seg_bin = requireValue(arg);
        }
        else if (arg == "--unet-batch-size" || arg == "--unet-bs")
        {
            args.unet_batch_size = parseUnsigned(arg);
        }
        else if (arg == "--unet-accum" || arg == "--unet-accum-steps")
        {
            args.unet_accum_steps = parseUnsigned(arg);
        }
        else if (arg == "--train-unet")
        {
            args.mode = "train_unet";
        }
        else if (arg == "--infer-unet" || arg == "--unet-infer")
        {
            args.mode = "infer_unet";
            if (i + 1 < cli_args.size() && !cli_args[i + 1].empty() && cli_args[i + 1][0] != '-')
            {
                args.infer_image = cli_args[++i];
            }
        }
        else if (arg == "--ablation-gating" || arg == "--ablation")
        {
            args.mode = "ablation_gating";
        }
        else if (arg == "--unet-alpha")
        {
            args.unet_residual_alpha = parseFloat(arg);
        }
        else if (arg == "--no-mediastinum" || arg == "--pure-lung")
        {
            args.unet_preserve_mediastinum = false;
        }
        else if (arg == "--preserve-mediastinum")
        {
            args.unet_preserve_mediastinum = true;
        }
        else if (arg == "--unet-threshold")
        {
            args.unet_infer_threshold = parseFloat(arg);
        }
        else if (arg == "--sample-idx")
        {
            args.unet_sample_idx = parseUnsigned(arg);
        }
        else if (arg == "--mask-channel" || arg == "--two-channel" || arg == "--use-mask-channel")
        {
            args.use_mask_channel = true;
            args.use_unet_masking = true;
        }
        else if (arg == "--no-mask-channel")
        {
            args.use_mask_channel = false;
        }
        else if (arg == "--cache-masks")
        {
            args.mode = "cache_masks";
        }
        else if (arg == "--mask-cache")
        {
            args.mask_cache_bin = requireValue(arg);
        }
        else if (arg == "--tta")
        {
            args.enable_tta = true;
            if (args.tta_views < 2) args.tta_views = 2;
        }
        else if (arg == "--no-tta")
        {
            args.enable_tta = false;
            args.tta_views = 1;
        }
        else if (arg == "--augment")
        {
            args.enable_augment = true;
        }
        else if (arg == "--no-augment")
        {
            args.enable_augment = false;
        }
        else if (arg == "--ema-decay")
        {
            args.ema_decay = parseFloat(arg);
            if (args.ema_decay < 0.0f || args.ema_decay > 1.0f)
            {
                throw std::invalid_argument("--ema-decay must be in [0.0, 1.0]");
            }
            args.enable_ema = true;
        }
        else if (arg == "--no-ema")
        {
            args.enable_ema = false;
        }
        else if (arg == "--lambda-csra")
        {
            args.lambda_csra = parseFloat(arg);
        }
        else if (arg == "--freeze-backbone")
        {
            args.freeze_backbone_epochs = parseUnsigned(arg);
        }
        else if (arg == "--mode")
        {
            args.mode = requireValue(arg);
        }
        else
        {
            throw std::invalid_argument(std::format("Unknown CLI argument: {}", arg));
        }
    }
    validateTrainArgs(args);
    return args;
}

}
