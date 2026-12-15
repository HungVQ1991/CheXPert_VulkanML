#include "chexpert_app.h"

#include "helper/stb_image.h"

namespace chexpert_app
{

Neural_Network buildUnetModel(uint32_t base_channels, uint32_t height, uint32_t width)
{
    const Execution_Target target = Tensor::getDefaultExecutionTarget();
    Neural_Network unet(target);
    unet.addLayer<NN_UNet_Layer>(height, width, 1, 1, base_channels, target);
    return unet;
}

Unet_Data_Split buildUnetTrainValSplit(size_t total_samples, size_t max_val_samples)
{
    Unet_Data_Split split;
    if (total_samples == 0)
    {
        return split;
    }

    constexpr size_t CHEST_SEG_BOUNDARY = 6810;
    const size_t boundary = std::min(total_samples, CHEST_SEG_BOUNDARY);
    split.total_cs = boundary;
    split.total_qata = total_samples - boundary;

    const size_t full_val_target = (total_samples > 1) ? std::max<size_t>(1, total_samples - (total_samples * 9) / 10) : 0;
    std::mt19937 split_rng(42);

    if (split.total_qata > 0)
    {
        const size_t val_cs_full = std::min(split.total_cs, (full_val_target * 30 + 50) / 100);
        const size_t val_qata_full = std::min(split.total_qata, full_val_target - val_cs_full);

        std::vector<size_t> cs_all(split.total_cs);
        std::iota(cs_all.begin(), cs_all.end(), 0);
        std::shuffle(cs_all.begin(), cs_all.end(), split_rng);

        std::vector<size_t> qata_all(split.total_qata);
        std::iota(qata_all.begin(), qata_all.end(), boundary);
        std::shuffle(qata_all.begin(), qata_all.end(), split_rng);

        std::vector<size_t> val_cs(cs_all.begin(), cs_all.begin() + val_cs_full);
        std::vector<size_t> val_qata(qata_all.begin(), qata_all.begin() + val_qata_full);

        split.pool_train_cs.assign(cs_all.begin() + val_cs_full, cs_all.end());
        split.pool_train_qata.assign(qata_all.begin() + val_qata_full, qata_all.end());

        if (max_val_samples > 0 && (val_cs.size() + val_qata.size()) > max_val_samples)
        {
            const size_t cs_keep = std::min(val_cs.size(), (max_val_samples * 30 + 50) / 100);
            const size_t qata_keep = std::min(val_qata.size(), max_val_samples - cs_keep);
            split.val_indices.insert(split.val_indices.end(), val_cs.begin(), val_cs.begin() + cs_keep);
            split.val_indices.insert(split.val_indices.end(), val_qata.begin(), val_qata.begin() + qata_keep);
        }
        else
        {
            split.val_indices.insert(split.val_indices.end(), val_cs.begin(), val_cs.end());
            split.val_indices.insert(split.val_indices.end(), val_qata.begin(), val_qata.end());
        }
    }
    else
    {
        std::vector<size_t> all_indices(total_samples);
        std::iota(all_indices.begin(), all_indices.end(), 0);
        std::shuffle(all_indices.begin(), all_indices.end(), split_rng);

        split.val_indices.assign(all_indices.begin(), all_indices.begin() + full_val_target);
        split.pool_train_cs.assign(all_indices.begin() + full_val_target, all_indices.end());

        if (max_val_samples > 0 && split.val_indices.size() > max_val_samples)
        {
            split.val_indices.resize(max_val_samples);
        }
    }

    return split;
}

void executeUnetTraining(
    const std::string& dataset_path,
    size_t epochs,
    size_t batch_size,
    size_t accum_steps,
    float lr,
    bool lr_specified,
    uint32_t base_channels,
    const std::string& resume_path,
    size_t max_train_samples,
    size_t max_val_samples,
    float max_grad_norm)
{
    const Execution_Target target = Tensor::getDefaultExecutionTarget();
    if (epochs == 0 || batch_size == 0 || base_channels == 0 ||
        !std::isfinite(lr) || lr <= 0.0f ||
        !std::isfinite(max_grad_norm) || max_grad_norm < 0.0f)
    {
        throw std::invalid_argument("executeUnetTraining: Invalid hyperparameters (epochs/batch_size/channels must be > 0, lr finite > 0, max_grad_norm finite >= 0)");
    }

    const std::string resolved_dataset = resolveInputFilePath(dataset_path);
    const std::string resolved_resume = resolveInputFilePath(resume_path);

    std::string out_dir = resolveOutputDirectoryPath("output/unet");
    std::filesystem::create_directories(out_dir);
    std::string unet_ckpt = out_dir + "/unet_best.nnck";
    std::string unet_latest_ckpt = out_dir + "/unet_latest.nnck";

    size_t start_epoch = 0;
    if (!resolved_resume.empty() && std::filesystem::exists(resolved_resume))
    {
        auto header_info = inspectCheckpointHeader(resolved_resume);
        if (header_info.is_nnck)
        {
            start_epoch = header_info.epoch;
            if (!lr_specified && header_info.learning_rate > 0.0f)
            {
                if (header_info.learning_rate <= 0.05f)
                {
                    lr = header_info.learning_rate;
                }
                else
                {
                    std::cout << std::format("  [WARN] Checkpoint LR too high ({:.4f}); using default: {:.6f}\n",
                        header_info.learning_rate, lr);
                }
            }
        }
    }
    size_t additional_epochs = epochs;
    size_t total_planned_epochs = start_epoch + additional_epochs;
    size_t physical_bs = (target == Execution_Target::VULKAN_GPU) ? std::min(batch_size, size_t(2)) : batch_size;
    accum_steps = std::max(accum_steps, size_t(1));
    size_t effective_bs = batch_size * accum_steps;
    size_t actual_accum_steps = std::max(size_t(1), (effective_bs + physical_bs - 1) / physical_bs);

    Logger::info("=== U-Net Lung Segmentation Training ===", Log_Feature::NONE, true);
    Logger::info(std::format("  Dataset:    {}", resolved_dataset), Log_Feature::DATASET_IO, true);
    Logger::info(std::format("  Output Dir: {}", out_dir), Log_Feature::NONE, true);
    if (start_epoch > 0)
    {
        Logger::info(std::format("  Resume:     {} (starting epoch {} -> {})", resolved_resume, start_epoch + 1, total_planned_epochs), Log_Feature::CHECKPOINT_IO, true);
    }
    else
    {
        Logger::info(std::format("  Epochs:     {}", epochs), Log_Feature::NONE, true);
    }
    Logger::info(std::format("  Batch:      {} x {} accum = {} effective (micro-batch: {})", batch_size, accum_steps, effective_bs, physical_bs), Log_Feature::NONE, true);
    Logger::info(std::format("  Channels:   {} | LR: {} | Grad Clip: {}", base_channels, lr, max_grad_norm), Log_Feature::NONE, true);
    Logger::info("  Loss:       Dice + BCE (nnU-Net)", Log_Feature::NONE, true);
    Logger::flush();

    Chest_Seg_Dataset seg_dataset;
    try
    {
        seg_dataset.open(resolved_dataset);
    }
    catch (const std::exception& e)
    {
        Logger::error(std::format("Cannot open segmentation dataset: {}", e.what()), Log_Feature::DATASET_IO, true);
        Logger::flush();
        return;
    }

    size_t total_samples = seg_dataset.size();
    if (total_samples == 0)
    {
        Logger::error("Segmentation dataset is empty.", Log_Feature::DATASET_IO, true);
        Logger::flush();
        return;
    }

    auto split = buildUnetTrainValSplit(total_samples, max_val_samples);
    const size_t total_cs = split.total_cs;
    const size_t total_qata = split.total_qata;
    std::vector<size_t> val_indices = std::move(split.val_indices);
    std::vector<size_t> pool_train_cs = std::move(split.pool_train_cs);
    std::vector<size_t> pool_train_qata = std::move(split.pool_train_qata);

    size_t val_count = val_indices.size();
    size_t total_available_train = pool_train_cs.size() + pool_train_qata.size();
    if (total_available_train == 0)
    {
        Logger::error("Segmentation training split is empty.", Log_Feature::DATASET_IO, true);
        Logger::flush();
        return;
    }

    size_t train_count = (max_train_samples > 0) ? std::min(total_available_train, max_train_samples) : total_available_train;

    std::mt19937 rng(1337);

    auto sample_epoch_train_indices = [&]() -> std::vector<size_t>
    {
        if (total_qata == 0 || train_count >= total_available_train)
        {
            std::vector<size_t> ep_train;
            ep_train.reserve(total_available_train);
            ep_train.insert(ep_train.end(), pool_train_cs.begin(), pool_train_cs.end());
            ep_train.insert(ep_train.end(), pool_train_qata.begin(), pool_train_qata.end());
            std::shuffle(ep_train.begin(), ep_train.end(), rng);
            if (ep_train.size() > train_count)
            {
                ep_train.resize(train_count);
            }
            return ep_train;
        }

        size_t target_cs = (train_count * 30 + 50) / 100;
        target_cs = std::min(target_cs, pool_train_cs.size());
        size_t target_qata = train_count - target_cs;
        if (target_qata > pool_train_qata.size())
        {
            target_qata = pool_train_qata.size();
            target_cs = std::min(train_count - target_qata, pool_train_cs.size());
        }

        std::shuffle(pool_train_cs.begin(), pool_train_cs.end(), rng);
        std::shuffle(pool_train_qata.begin(), pool_train_qata.end(), rng);

        std::vector<size_t> ep_train;
        ep_train.reserve(target_cs + target_qata);
        ep_train.insert(ep_train.end(), pool_train_cs.begin(), pool_train_cs.begin() + target_cs);
        ep_train.insert(ep_train.end(), pool_train_qata.begin(), pool_train_qata.begin() + target_qata);
        std::shuffle(ep_train.begin(), ep_train.end(), rng);
        return ep_train;
    };

    if (total_qata > 0)
    {
        size_t ep_cs = std::min(pool_train_cs.size(), (train_count * 30 + 50) / 100);
        size_t ep_qata = train_count - ep_cs;
        Logger::info(std::format("  [SPLIT] Total={} ({} Chest-Seg + {} QaTa-COV19) | Val={} | Epoch train={} ({} CS + {} QaTa)",
            total_samples, total_cs, total_qata, val_count, train_count, ep_cs, ep_qata), Log_Feature::DATASET_IO, true);
    }
    else
    {
        Logger::info(std::format("  [SPLIT] Total={} (Chest-Seg) | Val={} | Train pool={} | Epoch train={}",
            total_samples, val_count, pool_train_cs.size(), train_count), Log_Feature::DATASET_IO, true);
    }
    Logger::flush();

    std::cout << std::format("[1/3] Initializing ResEnc U-Net (160x160, 4-stage + Deep Supervision, ch={})...\n", base_channels);
    Neural_Network unet = buildUnetModel(base_channels);

    bool ckpt_loaded = false;
    if (!resolved_resume.empty() && std::filesystem::exists(resolved_resume))
    {
        std::cout << "  Loading checkpoint: " << resolved_resume << "\n";
        try
        {
            unet.loadTrainingCheckpoint(resolved_resume, total_planned_epochs);
            ckpt_loaded = true;
            std::cout << "  Checkpoint loaded.\n";
        }
        catch (const std::exception& e)
        {
            std::cout << "  [WARN] Failed to load checkpoint (" << e.what() << "); starting from scratch.\n";
            start_epoch = 0;
            additional_epochs = epochs;
            total_planned_epochs = epochs;
        }
    }
    else
    {
        std::cout << "  Initialized weights from scratch.\n";
    }

    if (ckpt_loaded && (unet.getLayers().empty() || unet.getLayers()[0]->getLayerType() != Layer_Type::NN_UNET))
    {
        std::cout << "  [INFO] Legacy checkpoint architecture detected; re-initializing NN_UNet_Layer.\n";
        unet = buildUnetModel(base_channels);
        ckpt_loaded = false;
        start_epoch = 0;
        additional_epochs = epochs;
        total_planned_epochs = epochs;
    }

    if (target == Execution_Target::VULKAN_GPU)
    {
        unet.enableMixedPrecision(true);
        if (unet.getLossScaler().isEnabled() &&
            unet.getLossScaler().getScaleFactor() <= 1.0f &&
            unet.getLossScaler().getGoodSteps() == 0)
        {
            unet.setLossScaler(Loss_Scaler(256.0f, 2.0f, 0.5f, 500, true, 1024.0f));
        }
    }

    unet.getTrainingContext().setCostFunction(std::make_unique<Dice_BCE_Cost>(1.0f, 1.0f, 1e-7f, target));

    float effective_lr = lr;
    float effective_min_lr = std::max(lr * 0.05f, 1e-6f);
    if (ckpt_loaded && !lr_specified)
    {
        effective_lr = 1.5e-5f;
        effective_min_lr = 1.0e-6f;
        std::cout << std::format("  [SCHED] Resumed at epoch {}: Cosine decay lr={:.2e} -> {:.2e} over {} epochs.\n",
            start_epoch, effective_lr, effective_min_lr, additional_epochs);
    }
    else if (ckpt_loaded && lr_specified)
    {
        std::cout << std::format("  [SCHED] User LR override: {:.2e} (min={:.2e})\n",
            effective_lr, effective_min_lr);
    }

    configureAdamWithScheduler(unet, effective_lr, effective_min_lr, additional_epochs, 1e-4f, !ckpt_loaded, max_grad_norm);

    Dice_Cost dice_eval(1e-7f, target);
    Dice_BCE_Cost cost_ds2(1.0f, 1.0f, 1e-7f, target);
    Dice_BCE_Cost cost_ds3(1.0f, 1.0f, 1e-7f, target);
    float best_val_dice = 0.0f;

    auto evaluate_unet_net = [&](Neural_Network& eval_net) -> float
        {
            if (val_count == 0)
            {
                return 0.0f;
            }
            TrainingModeGuard mode_guard(eval_net);
            eval_net.setTrainingMode(false);
            double weighted_dice_sum = 0.0;
            double total_hard_dice_sum = 0.0;
            size_t total_evaluated = 0;
            size_t val_bs = physical_bs;
            size_t val_batches = (val_count + val_bs - 1) / val_bs;
            auto v_start = std::chrono::steady_clock::now();

            for (size_t vb = 0; vb < val_batches; ++vb)
            {
                size_t start_idx = vb * val_bs;
                size_t cur_b = std::min(val_bs, val_count - start_idx);
                std::vector<size_t> b_idx(val_indices.begin() + start_idx, val_indices.begin() + start_idx + cur_b);

                auto [b_imgs, b_masks] = seg_dataset.getBatch(b_idx, target, false, nullptr, chexlocalize::LungSegAugConfig{}, 160, 160);
                Tensor pred_masks = eval_net.forward(b_imgs);
                syncGpuExecution();

                float loss_val = dice_eval.computeLoss(pred_masks, b_masks);
                syncGpuExecution();

                auto p_data = pred_masks.getData();
                auto m_data = b_masks.getData();
                constexpr size_t PIXELS_160 = 160 * 160;
                double batch_hard_dice = 0.0;
                for (size_t i = 0; i < cur_b; ++i)
                {
                    size_t off = i * PIXELS_160;
                    float inter = 0.0f, ps = 0.0f, ms = 0.0f;
                    for (size_t px = 0; px < PIXELS_160; ++px)
                    {
                        float p = (p_data[off + px] >= 0.40f) ? 1.0f : 0.0f;
                        float m = (m_data[off + px] > 0.5f) ? 1.0f : 0.0f;
                        inter += p * m;
                        ps += p;
                        ms += m;
                    }
                    batch_hard_dice += (2.0f * inter + 1e-6f) / (ps + ms + 1e-6f);
                }
                total_hard_dice_sum += batch_hard_dice;

                weighted_dice_sum += static_cast<double>(1.0f - loss_val) * static_cast<double>(cur_b);
                total_evaluated += cur_b;

                pred_masks = Tensor();
                b_imgs = Tensor();
                b_masks = Tensor();

                eval_net.reset();
                if ((vb + 1) % 4 == 0 || vb + 1 == val_batches)
                {
                    syncAndCleanGpu();
                }

                if ((vb + 1) % 10 == 0 || vb + 1 == val_batches)
                {
                    auto v_now = std::chrono::steady_clock::now();
                    double v_sec = std::chrono::duration<double>(v_now - v_start).count();
                    double v_fps = (v_sec > 0.0) ? (static_cast<double>(total_evaluated) / v_sec) : 0.0;
                    float cur_val_dice = (total_evaluated > 0) ? static_cast<float>(total_hard_dice_sum / static_cast<double>(total_evaluated)) : 0.0f;
                    float cur_soft_dice = (total_evaluated > 0) ? static_cast<float>(weighted_dice_sum / static_cast<double>(total_evaluated)) : 0.0f;
                    std::cout << std::format("  [U-Net Val] Step [{:4d}/{:4d}] ({:5.1f}%) | Dice: {:.2f}% (Soft: {:.2f}%) | {:5.1f} samples/s\r",
                        vb + 1, val_batches, 100.0 * (vb + 1) / val_batches,
                        cur_val_dice * 100.0f, cur_soft_dice * 100.0f, v_fps)
                        << std::flush;
                }
            }
            std::cout << "\n";
            return (total_evaluated > 0) ? static_cast<float>(total_hard_dice_sum / static_cast<double>(total_evaluated)) : 0.0f;
        };
    auto evaluate_unet_validation = [&]() -> float { return evaluate_unet_net(unet); };

    if (start_epoch > 0 && val_count > 0)
    {
        std::cout << "  Evaluating checkpoint validation baseline...\n";
        best_val_dice = evaluate_unet_validation();
        std::cout << std::format("  Baseline Val Dice: {:.2f}%\n", best_val_dice * 100.0f);

        std::error_code best_ec;
        if (std::filesystem::is_regular_file(unet_ckpt, best_ec) && !best_ec &&
            !std::filesystem::equivalent(unet_ckpt, resolved_resume, best_ec))
        {
            try
            {
                Neural_Network prev_best_unet = buildUnetModel(base_channels);
                if (target == Execution_Target::VULKAN_GPU)
                {
                    prev_best_unet.enableMixedPrecision(true);
                }
                if (loadModelWeights(prev_best_unet, unet_ckpt, total_planned_epochs) &&
                    !prev_best_unet.getLayers().empty() &&
                    prev_best_unet.getLayers()[0]->getLayerType() == Layer_Type::NN_UNET)
                {
                    const float existing_best_dice = evaluate_unet_net(prev_best_unet);
                    best_val_dice = std::max(best_val_dice, existing_best_dice);
                    std::cout << std::format("  Existing unet_best.nnck: {:.2f}% (Best threshold preserved: {:.2f}%)\n",
                        existing_best_dice * 100.0f, best_val_dice * 100.0f);
                }
            }
            catch (const std::exception& e)
            {
                std::cerr << "  [WARN] Failed evaluating existing unet_best.nnck (" << e.what() << ")\n";
            }
        }
    }

    std::cout << std::format("[2/3] Training U-Net (Train={}, Val={})...\n", train_count, val_count);
    size_t num_batches = (train_count + physical_bs - 1) / physical_bs;

    for (size_t ep = start_epoch; ep < total_planned_epochs; ++ep)
    {
        auto t_start = std::chrono::steady_clock::now();
        std::vector<size_t> train_indices = sample_epoch_train_indices();
        unet.setTrainingMode(true);
        double readback_loss_sum = 0.0;
        double readback_dice_sum = 0.0;
        size_t readback_count = 0;
        size_t train_samples_processed = 0;
        float last_loss_val = 0.35f;
        float last_dice_val = 0.30f;

        for (size_t b = 0; b < num_batches; ++b)
        {
            size_t start_idx = b * physical_bs;
            size_t cur_b = std::min(physical_bs, train_count - start_idx);
            std::vector<size_t> b_idx(train_indices.begin() + start_idx, train_indices.begin() + start_idx + cur_b);

            bool is_start_of_accum = (b % actual_accum_steps == 0);
            bool is_end_of_accum = ((b + 1) % actual_accum_steps == 0) || (b + 1 == num_batches);
            size_t cur_window_steps = std::min(actual_accum_steps, num_batches - (b / actual_accum_steps) * actual_accum_steps);

            unet.enableGradientAccumulation(!is_start_of_accum);

            auto [b_imgs, b_masks, mask_80, mask_40] = seg_dataset.getBatchDS(b_idx, target, true, &rng, chexlocalize::LungSegAugConfig{}, 160, 160);

            Tensor pred_masks = unet.forward(b_imgs);

            NN_UNet_Layer* unet_layer = dynamic_cast<NN_UNet_Layer*>(unet.getLayers()[0].get());

            ICost_Function& cost_fn = unet.getTrainingContext().getCostFunction();
            Tensor grad;
            float loss_val = 0.0f;
            bool need_loss_readback = ((b + 1) % 5 == 0 || b + 1 == num_batches);

            Tensor ds2_grad;
            Tensor ds3_grad;
            float loss_main = 0.0f;
            float loss_ds2 = 0.0f;
            float loss_ds3 = 0.0f;

            const bool use_loss_scaler = unet.isMixedPrecisionEnabled() && unet.getLossScaler().isEnabled();
            const float loss_scale = use_loss_scaler ? unet.getLossScaler().getScaleFactor() : 1.0f;
            const float main_scale = 1.0f / static_cast<float>(cur_window_steps);
            const float ds2_scale = 0.5f * loss_scale / static_cast<float>(cur_window_steps);
            const float ds3_scale = 0.25f * loss_scale / static_cast<float>(cur_window_steps);

            if (need_loss_readback)
            {
                loss_main = cost_fn.computeLossAndGradient(pred_masks, b_masks, grad);
                if (main_scale != 1.0f)
                {
                    grad.mulScalar(main_scale, grad);
                }
                if (unet_layer && unet_layer->isDeepSupervisionEnabled())
                {
                    loss_ds2 = cost_ds2.computeLossAndGradient(unet_layer->getDeepSupervisionOutput2(), mask_80, ds2_grad);
                    loss_ds3 = cost_ds3.computeLossAndGradient(unet_layer->getDeepSupervisionOutput3(), mask_40, ds3_grad);
                    if (ds2_scale != 1.0f)
                    {
                        ds2_grad.mulScalar(ds2_scale, ds2_grad);
                    }
                    if (ds3_scale != 1.0f)
                    {
                        ds3_grad.mulScalar(ds3_scale, ds3_grad);
                    }
                }
                loss_val = loss_main + 0.5f * loss_ds2 + 0.25f * loss_ds3;
                last_loss_val = loss_val;
                if (auto* dice_bce = dynamic_cast<Dice_BCE_Cost*>(&cost_fn))
                {
                    const auto& stats = dice_bce->getLossMatrix().getData();
                    if (stats.size() >= 4)
                    {
                        float inter = stats[1];
                        float p_sum = stats[2];
                        float t_sum = stats[3];
                        float eps = dice_bce->getEpsilon();
                        last_dice_val = std::clamp((2.0f * inter + eps) / (p_sum + t_sum + eps), 0.0f, 1.0f);
                    }
                }
                else
                {
                    last_dice_val = std::clamp(1.0f - dice_eval.computeLoss(pred_masks, b_masks), 0.0f, 1.0f);
                }

                readback_loss_sum += static_cast<double>(loss_val);
                readback_dice_sum += static_cast<double>(last_dice_val);
                readback_count++;

                if (loss_val > 1.8f)
                {
                    std::cout << std::format(" [OUTLIER Step {} Loss={:.4f} (Main={:.4f}, DS2={:.4f}, DS3={:.4f})] ",
                        b + 1, loss_val, loss_main, loss_ds2, loss_ds3) << std::flush;
                }
            }
            else
            {
                Tensor raw_grad = cost_fn.computeGradient(pred_masks, b_masks);
                grad = Tensor(target);
                raw_grad.mulScalar(main_scale, grad);

                if (unet_layer && unet_layer->isDeepSupervisionEnabled())
                {
                    Tensor raw_ds2 = cost_ds2.computeGradient(unet_layer->getDeepSupervisionOutput2(), mask_80);
                    ds2_grad = Tensor(target);
                    raw_ds2.mulScalar(ds2_scale, ds2_grad);

                    Tensor raw_ds3 = cost_ds3.computeGradient(unet_layer->getDeepSupervisionOutput3(), mask_40);
                    ds3_grad = Tensor(target);
                    raw_ds3.mulScalar(ds3_scale, ds3_grad);
                }
                loss_val = last_loss_val;
            }

            if (unet_layer && unet_layer->isDeepSupervisionEnabled())
            {
                unet_layer->setDeepSupervisionGradients(ds2_grad, ds3_grad);
            }

            unet.backward(grad, true);
            if (unet_layer)
            {
                unet_layer->clearDeepSupervisionGradients();
            }

            train_samples_processed += cur_b;

            if (is_end_of_accum)
            {
                const float effective_clip = (max_grad_norm > 0.0f)
                    ? max_grad_norm
                    : std::numeric_limits<float>::max();
                float grad_norm = unet.clipGradients(effective_clip);
                if (std::isnan(grad_norm) || std::isinf(grad_norm))
                {
                    if (use_loss_scaler)
                    {
                        unet.getLossScaler().step(true);
                    }
                    std::cout << std::format(" [OVERFLOW DETECTED: Step skipped (scale -> {:.1f})] ",
                        use_loss_scaler ? unet.getLossScaler().getScaleFactor() : 1.0f) << std::flush;
                    unet.resetGradients();
                    unet.reset();
                }
                else
                {
                    unet.getTrainingContext().getOptimizer().step(unet.getParametersAndGradients(), loss_scale);
                    if (use_loss_scaler)
                    {
                        unet.getLossScaler().step(false);
                    }
                    unet.invalidateLayerWeightCaches();
                    if (target == Execution_Target::VULKAN_GPU)
                    {
                        device::executeGraph();
                    }
                    unet.resetGradients();
                }
            }
            else if (target == Execution_Target::VULKAN_GPU)
            {
                device::executeGraph();
            }

            pred_masks = Tensor();
            grad = Tensor();
            b_imgs = Tensor();
            b_masks = Tensor();
            mask_80 = Tensor();
            mask_40 = Tensor();
            ds2_grad = Tensor();
            ds3_grad = Tensor();

            unet.reset();
            if ((b + 1) % 25 == 0 || b + 1 == num_batches)
            {
                syncAndCleanGpu();
            }

            if ((b + 1) % 5 == 0 || b + 1 == num_batches)
            {
                auto now = std::chrono::steady_clock::now();
                double elapsed_sec = std::chrono::duration<double>(now - t_start).count();
                double fps = (elapsed_sec > 0.0) ? (static_cast<double>(train_samples_processed) / elapsed_sec) : 0.0;
                float avg_l = (readback_count > 0) ? static_cast<float>(readback_loss_sum / static_cast<double>(readback_count)) : last_loss_val;
                float cur_dice = (readback_count > 0) ? static_cast<float>(readback_dice_sum / static_cast<double>(readback_count)) : last_dice_val;
                std::string mem_str;
                if (target == Execution_Target::VULKAN_GPU)
                {
                    const Device_Info dev_info = device::queryInfo();
                    mem_str = std::format(" | VRAM: {}/{}MB ({} chk, {} tpl)",
                        dev_info.used_vram_bytes / (1024 * 1024), dev_info.allocated_vram_bytes / (1024 * 1024),
                        dev_info.vram_chunk_count,
                        dev_info.cached_graph_template_count);
                }
                std::cout << std::format("  Epoch [{:2d}/{:2d}] | Step [{:5d}/{:5d}] ({:5.1f}%) | Batch Loss: {:.4f} | Avg Loss: {:.4f} | Train Dice: {:.2f}% | {:5.1f} samples/s {}\r\n",
                    ep + 1, total_planned_epochs, b + 1, num_batches,
                    100.0 * (b + 1) / num_batches,
                    loss_val, avg_l, cur_dice * 100.0f, fps, mem_str)
                    << std::flush;
            }
        }

        auto t_end = std::chrono::steady_clock::now();
        double elapsed_sec = std::chrono::duration<double>(t_end - t_start).count();

        unet.enableGradientAccumulation(false);
        float mean_val_dice = evaluate_unet_validation();
        double total_ep_sec = std::chrono::duration<double>(std::chrono::steady_clock::now() - t_start).count();
        double train_fps = (elapsed_sec > 0.0) ? (static_cast<double>(train_count) / elapsed_sec) : 0.0;
        std::cout << "\n";
        Logger::info(std::format("  --> Epoch {:2d}/{} finished in {:.2f}s ({:.1f} samples/s) | Val Dice: {:.2f}%",
            ep + 1, total_planned_epochs, total_ep_sec, train_fps, mean_val_dice * 100.0f), Log_Feature::NONE, true);

        unet.getTrainingContext().getLearningRateScheduler().step();

        if (mean_val_dice > best_val_dice)
        {
            best_val_dice = mean_val_dice;
            try
            {
                unet.saveTrainingCheckpoint(unet_ckpt, ep + 1);
                Logger::info(std::format("  [BEST] Saved U-Net checkpoint (Dice: {:.2f}%) -> {}",
                    best_val_dice * 100.0f, unet_ckpt), Log_Feature::CHECKPOINT_IO, true);
            }
            catch (const std::exception& e)
            {
                Logger::error(std::format("Failed to save best U-Net checkpoint: {}", e.what()), Log_Feature::CHECKPOINT_IO, true);
            }

            if (!val_indices.empty())
            {
                try
                {
                    std::vector<size_t> single_idx = { val_indices[0] };
                    auto [s_img, s_mask] = seg_dataset.getBatch(single_idx, target, false, nullptr, chexlocalize::LungSegAugConfig{}, 160, 160);
                    Tensor s_pred = unet.forward(s_img);
                    syncGpuExecution();
                    unet.reset();

                    std::vector<float> pred_160 = s_pred.getData();
                    std::vector<uint8_t> raw_img = seg_dataset.getRawImage(val_indices[0]);

                    uint32_t h = seg_dataset.getHeight();
                    uint32_t w = seg_dataset.getWidth();

                    std::vector<float> pred_vec(h * w);
                    resampleBilinearClamped(pred_160.data(), 160u, 160u, 1.0f, pred_vec.data(), h, w);

                    auto [s_img_320, s_mask_320] = seg_dataset.getBatch(single_idx, Execution_Target::CPU, false, nullptr, chexlocalize::LungSegAugConfig{}, h, w);
                    std::vector<float> true_vec = s_mask_320.getData();
                    uint32_t panel_w = w * 3;
                    std::vector<uint8_t> side_by_side(h * panel_w * 3, 0);

                    for (uint32_t y = 0; y < h; ++y)
                    {
                        for (uint32_t x = 0; x < w; ++x)
                        {
                            uint8_t gray = (y * w + x < raw_img.size()) ? raw_img[y * w + x] : 0;
                            size_t p1 = (y * panel_w + x) * 3;
                            side_by_side[p1 + 0] = gray;
                            side_by_side[p1 + 1] = gray;
                            side_by_side[p1 + 2] = gray;

                            float gt_v = (y * w + x < true_vec.size()) ? true_vec[y * w + x] : 0.0f;
                            uint8_t gt_u8 = static_cast<uint8_t>(std::clamp(gt_v * 255.0f, 0.0f, 255.0f));
                            size_t p2 = (y * panel_w + (x + w)) * 3;
                            side_by_side[p2 + 0] = 0;
                            side_by_side[p2 + 1] = gt_u8;
                            side_by_side[p2 + 2] = 0;

                            float pr_v = (y * w + x < pred_vec.size()) ? pred_vec[y * w + x] : 0.0f;
                            uint8_t pr_u8 = static_cast<uint8_t>(std::clamp(pr_v * 255.0f, 0.0f, 255.0f));
                            size_t p3 = (y * panel_w + (x + 2 * w)) * 3;
                            side_by_side[p3 + 0] = 0;
                            side_by_side[p3 + 1] = pr_u8;
                            side_by_side[p3 + 2] = pr_u8;
                        }
                    }
                    std::string viz_path = out_dir + "/unet_val_sample_best.jpg";
                    Quaternion_Blender::saveToJpg(viz_path, side_by_side, h, panel_w, 90);
                    Logger::info(std::format("  [VIZ] Saved validation comparison image: {}", viz_path), Log_Feature::NONE, true);
                }
                catch (const std::exception& e)
                {
                    Logger::warn(std::format("Failed exporting U-Net viz image: {}", e.what()), Log_Feature::NONE, true);
                }
            }
        }

        try
        {
            unet.saveTrainingCheckpoint(unet_latest_ckpt, ep + 1);
        }
        catch (const std::exception& e)
        {
            Logger::error(std::format("Failed saving latest U-Net checkpoint: {}", e.what()), Log_Feature::CHECKPOINT_IO, true);
        }
        Logger::flush();
    }

    Logger::info(std::format("[3/3] U-Net training complete. Best Val Dice: {:.2f}%", best_val_dice * 100.0f), Log_Feature::NONE, true);
    Logger::flush();
}

void executeUnetDiagnostic(
    const std::string& dataset_path,
    const std::string& weights_path,
    uint32_t unet_channels,
    size_t max_eval_samples)
{
    const std::string resolved_dataset = resolveInputFilePath(dataset_path);
    const std::string resolved_weights = resolveInputFilePath(weights_path);

    const Execution_Target target = Tensor::getDefaultExecutionTarget();
    std::cout << "\n=== U-Net 3-Way Diagnostic Report ===\n"
        << "  Checkpoint: " << resolved_weights << "\n"
        << "  Dataset:    " << resolved_dataset << "\n"
        << "  Target:     " << ((target == Execution_Target::CPU) ? "CPU" : "Vulkan GPU") << " (ch=" << unet_channels << ")\n\n";

    Chest_Seg_Dataset seg_dataset;
    try
    {
        seg_dataset.open(resolved_dataset);
    }
    catch (const std::exception& e)
    {
        std::cerr << "[ERROR] Cannot open segmentation dataset: " << e.what() << "\n";
        return;
    }

    size_t total_samples = seg_dataset.size();
    if (total_samples == 0)
    {
        std::cerr << "[ERROR] Dataset is empty.\n";
        return;
    }

    auto split = buildUnetTrainValSplit(total_samples, max_eval_samples);
    std::vector<size_t> val_indices = std::move(split.val_indices);
    std::vector<size_t> pool_train_all;
    pool_train_all.reserve(split.pool_train_cs.size() + split.pool_train_qata.size());
    pool_train_all.insert(pool_train_all.end(), split.pool_train_cs.begin(), split.pool_train_cs.end());
    pool_train_all.insert(pool_train_all.end(), split.pool_train_qata.begin(), split.pool_train_qata.end());

    std::mt19937 train_sub_rng(1337);
    std::vector<size_t> train_subset = std::move(pool_train_all);
    std::shuffle(train_subset.begin(), train_subset.end(), train_sub_rng);
    train_subset.resize(std::min(train_subset.size(), val_indices.size()));

    std::cout << std::format(">> Initializing ResEnc U-Net (ch={}) and loading weights...\n", unet_channels);
    Neural_Network unet = buildUnetModel(unet_channels);
    if (target == Execution_Target::VULKAN_GPU)
    {
        unet.enableMixedPrecision(true);
    }

    if (!loadModelWeights(unet, resolved_weights, 1000) ||
        unet.getLayers().empty() ||
        unet.getLayers()[0]->getLayerType() != Layer_Type::NN_UNET)
    {
        std::cerr << "[ERROR] Failed loading U-Net checkpoint or weights: " << resolved_weights << "\n";
        return;
    }
    std::cout << ">> Loaded U-Net weights.\n\n";

    unet.setTrainingMode(false);

    constexpr size_t DARWIN_END = 6106;
    constexpr size_t SHENZHEN_END = 6672;
    constexpr size_t MONTGOMERY_END = 6810;

    auto update_subdataset = [](SubdatasetDiceStats& dst, float sample_dice, float sample_iou) {
        dst.count++;
        dst.sum_dice += sample_dice;
        dst.sum_iou += sample_iou;
        dst.min_dice = std::min(dst.min_dice, sample_dice);
        dst.max_dice = std::max(dst.max_dice, sample_dice);
    };

    auto run_test_suite = [&](const std::string& name, const std::vector<size_t>& eval_indices, bool apply_aug, uint32_t seed) -> DiagnosticTestReport
    {
        DiagnosticTestReport report;
        report.test_name = name;
        report.total_samples = eval_indices.size();
        if (report.total_samples == 0) return report;

        size_t bs = (target == Execution_Target::VULKAN_GPU) ? 2 : 8;
        size_t num_batches = (eval_indices.size() + bs - 1) / bs;
        std::mt19937 aug_rng(seed);
        chexlocalize::LungSegAugConfig aug_cfg;

        auto start_t = std::chrono::steady_clock::now();

        double total_dice_sum = 0.0;
        double total_iou_sum = 0.0;

        for (size_t b = 0; b < num_batches; ++b)
        {
            size_t start_idx = b * bs;
            size_t cur_b = std::min(bs, eval_indices.size() - start_idx);
            std::vector<size_t> b_idx(eval_indices.begin() + start_idx, eval_indices.begin() + start_idx + cur_b);

            auto [b_imgs, b_masks] = seg_dataset.getBatch(
                b_idx, target, apply_aug, apply_aug ? &aug_rng : nullptr, aug_cfg, 160, 160);

            Tensor pred = unet.forward(b_imgs);
            syncGpuExecution();

            std::vector<float> p_data = pred.getData();
            std::vector<float> m_data = b_masks.getData();

            constexpr size_t PIXELS_PER_SAMPLE = 160 * 160;

            for (size_t i = 0; i < cur_b; ++i)
            {
                size_t sample_offset = i * PIXELS_PER_SAMPLE;
                float inter = 0.0f;
                float p_sum = 0.0f;
                float m_sum = 0.0f;

                for (size_t px = 0; px < PIXELS_PER_SAMPLE; ++px)
                {
                    float p = (p_data[sample_offset + px] >= 0.40f) ? 1.0f : 0.0f;
                    float m = (m_data[sample_offset + px] > 0.5f) ? 1.0f : 0.0f;
                    inter += p * m;
                    p_sum += p;
                    m_sum += m;
                }

                float sample_dice = (2.0f * inter + 1e-6f) / (p_sum + m_sum + 1e-6f);
                float sample_iou = (inter + 1e-6f) / (p_sum + m_sum - inter + 1e-6f);

                total_dice_sum += sample_dice;
                total_iou_sum += sample_iou;

                report.min_dice = std::min(report.min_dice, sample_dice);
                report.max_dice = std::max(report.max_dice, sample_dice);

                if (sample_dice < 0.70f) report.count_lt_70++;
                else if (sample_dice < 0.80f) report.count_70_80++;
                else if (sample_dice < 0.90f) report.count_80_90++;
                else report.count_gte_90++;

                size_t orig_idx = b_idx[i];
                if (orig_idx < DARWIN_END)
                {
                    update_subdataset(report.darwin, sample_dice, sample_iou);
                }
                else if (orig_idx < SHENZHEN_END)
                {
                    update_subdataset(report.shenzhen, sample_dice, sample_iou);
                }
                else if (orig_idx < MONTGOMERY_END)
                {
                    update_subdataset(report.montgomery, sample_dice, sample_iou);
                }
                else
                {
                    update_subdataset(report.qata_cov19, sample_dice, sample_iou);
                }
            }

            pred = Tensor();
            b_imgs = Tensor();
            b_masks = Tensor();
            unet.reset();
            if ((b + 1) % 4 == 0 || b + 1 == num_batches)
            {
                syncAndCleanGpu();
            }

            if ((b + 1) % 10 == 0 || b + 1 == num_batches)
            {
                size_t processed_so_far = std::min(eval_indices.size(), (b + 1) * bs);
                double cur_dice = (processed_so_far > 0) ? (total_dice_sum / processed_so_far) : 0.0;
                std::cout << std::format("  [{}] Step [{:3d}/{:3d}] ({:5.1f}%) | Dice: {:.2f}%\r",
                    name, b + 1, num_batches, 100.0 * (b + 1) / num_batches, cur_dice * 100.0) << std::flush;
            }
        }
        std::cout << "\n";

        auto end_t = std::chrono::steady_clock::now();
        report.elapsed_sec = std::chrono::duration<double>(end_t - start_t).count();
        report.mean_dice = total_dice_sum / static_cast<double>(report.total_samples);
        report.mean_iou = total_iou_sum / static_cast<double>(report.total_samples);
        return report;
    };

    std::cout << std::format("--- [1/3] Clean Validation ({} samples) ---\n", val_indices.size());
    auto rep_val_clean = run_test_suite("Clean Val", val_indices, false, 0);

    std::cout << std::format("--- [2/3] Validation + Augmentation ({} samples, seed=42) ---\n", val_indices.size());
    auto rep_val_aug = run_test_suite("Val+Aug", val_indices, true, 42);

    std::cout << std::format("--- [3/3] Clean Train Subset ({} samples) ---\n", train_subset.size());
    auto rep_train_clean = run_test_suite("Clean Train", train_subset, false, 0);

    auto log_report_row = [](const DiagnosticTestReport& r)
    {
        double fps = (r.elapsed_sec > 0.0) ? (static_cast<double>(r.total_samples) / r.elapsed_sec) : 0.0;
        std::string row = std::format("{:<16} | {:>5d} | {:>8.2f}% | {:>7.2f}% | {:>7.2f}% | {:>7.2f}% | {:>5d} | {:>6d} | {:>6d} | {:>6d} | {:>5.1f}s ({:.1f} fps)",
            r.test_name, r.total_samples,
            r.mean_dice * 100.0, r.mean_iou * 100.0,
            r.min_dice * 100.0, r.max_dice * 100.0,
            r.count_lt_70, r.count_70_80, r.count_80_90, r.count_gte_90,
            r.elapsed_sec, fps);
        std::cout << row << "\n";
        Logger::info(row, Log_Feature::NONE, false);
    };

    Logger::info("=== 3-Way Diagnostic Summary ===", Log_Feature::NONE, false);
    std::cout << "\n=== 3-Way Diagnostic Summary ===\n"
        << "----------------------------------------------------------------------------------------------------------------\n"
        << std::format("{:<16} | {:>5} | {:>9} | {:>8} | {:>8} | {:>8} | {:>5} | {:>6} | {:>6} | {:>6} | {:>15}\n",
            "Split", "N", "Mean Dice", "Mean IoU", "Min Dice", "Max Dice", "<70%", "70-80%", "80-90%", ">=90%", "Time")
        << "----------------------------------------------------------------------------------------------------------------\n";
    log_report_row(rep_val_clean);
    log_report_row(rep_val_aug);
    log_report_row(rep_train_clean);
    std::cout << "----------------------------------------------------------------------------------------------------------------\n\n";

    auto fmt_sub = [](const SubdatasetDiceStats& s) -> std::string
    {
        if (s.count == 0) return "N/A (N=0)";
        return std::format("{:5.2f}% (N={})", (s.sum_dice / s.count) * 100.0, s.count);
    };

    const std::string darwin_row = std::format("{:<24} | {:<20} | {:<20} | {:<20}",
        "Darwin (N=6,106)", fmt_sub(rep_val_clean.darwin), fmt_sub(rep_val_aug.darwin), fmt_sub(rep_train_clean.darwin));
    const std::string shenzhen_row = std::format("{:<24} | {:<20} | {:<20} | {:<20}",
        "Shenzhen (N=566)", fmt_sub(rep_val_clean.shenzhen), fmt_sub(rep_val_aug.shenzhen), fmt_sub(rep_train_clean.shenzhen));
    const std::string montgomery_row = std::format("{:<24} | {:<20} | {:<20} | {:<20}",
        "Montgomery (N=138)", fmt_sub(rep_val_clean.montgomery), fmt_sub(rep_val_aug.montgomery), fmt_sub(rep_train_clean.montgomery));

    std::cout << "Sub-Dataset Breakdown:\n"
        << "----------------------------------------------------------------------------------------------\n"
        << std::format("{:<24} | {:<20} | {:<20} | {:<20}\n",
            "Source", "(1) Clean Val", "(2) Val + Aug", "(3) Clean Train")
        << "----------------------------------------------------------------------------------------------\n"
        << darwin_row << "\n"
        << shenzhen_row << "\n"
        << montgomery_row << "\n";
    Logger::info(darwin_row, Log_Feature::NONE, false);
    Logger::info(shenzhen_row, Log_Feature::NONE, false);
    Logger::info(montgomery_row, Log_Feature::NONE, false);
    if (rep_val_clean.qata_cov19.count > 0 || rep_val_aug.qata_cov19.count > 0 || rep_train_clean.qata_cov19.count > 0)
    {
        const std::string qata_row = std::format("{:<24} | {:<20} | {:<20} | {:<20}",
            "QaTa-COV19 (N>=6,810)", fmt_sub(rep_val_clean.qata_cov19), fmt_sub(rep_val_aug.qata_cov19), fmt_sub(rep_train_clean.qata_cov19));
        std::cout << qata_row << "\n";
        Logger::info(qata_row, Log_Feature::NONE, false);
    }
    std::cout << "----------------------------------------------------------------------------------------------\n";

    double diff_domain = (rep_train_clean.mean_dice - rep_val_clean.mean_dice) * 100.0;
    double diff_aug = (rep_val_clean.mean_dice - rep_val_aug.mean_dice) * 100.0;
    Logger::info(std::format("Verdict: domain_gap(Train-Val) = {:+.2f}%, aug_drop(Val-Aug) = {:+.2f}%", diff_domain, diff_aug), Log_Feature::NONE, true);
    if (diff_domain > 5.0)
    {
        Logger::warn("Significant domain/label gap detected between training and validation sources.", Log_Feature::NONE, true);
    }
    else
    {
        Logger::info("Train and validation distributions are consistent.", Log_Feature::NONE, true);
    }
    Logger::flush();
}

void executeUnetInference(
    const std::string& input_img_path,
    const std::string& weights_path,
    const std::string& out_dir,
    uint32_t unet_channels,
    float threshold,
    const std::string& seg_bin,
    size_t sample_idx)
{
    const std::string resolved_out_dir = resolveOutputDirectoryPath(out_dir);
    const std::string resolved_img = resolveInputFilePath(input_img_path);
    const std::string resolved_seg_bin = resolveInputFilePath(seg_bin);

    const Execution_Target target = Tensor::getDefaultExecutionTarget();
    std::filesystem::create_directories(resolved_out_dir);

    std::string actual_weights = resolveInputFilePath(weights_path);
    if (actual_weights.empty() || !std::filesystem::exists(actual_weights))
    {
        const std::string fallback_best = resolveInputFilePath("output/unet/unet_best.nnck");
        const std::string fallback_latest = resolveInputFilePath("output/unet/unet_latest.nnck");
        if (std::filesystem::exists(fallback_best))
        {
            actual_weights = fallback_best;
        }
        else if (std::filesystem::exists(fallback_latest))
        {
            actual_weights = fallback_latest;
        }
    }

    if (actual_weights.empty() || !std::filesystem::exists(actual_weights))
    {
        std::cerr << "[ERROR] Valid U-Net checkpoint (.nnck) not found: " << actual_weights << "\n";
        return;
    }

    std::cout << "\n=== U-Net Lung Segmentation Inference ===\n"
        << "  Checkpoint: " << actual_weights << " (ch=" << unet_channels << ")\n"
        << "  Output Dir: " << resolved_out_dir << " | Threshold: " << threshold << " | Target: "
        << (target == Execution_Target::VULKAN_GPU ? "VULKAN_GPU" : "CPU") << "\n\n";

    std::cout << "[1/3] Loading U-Net checkpoint...\n";
    Neural_Network unet = buildUnetModel(unet_channels);
    unet.setTrainingMode(false);
    try
    {
        unet.loadTrainingCheckpoint(actual_weights, 1000);
        std::cout << "  Loaded: " << actual_weights << "\n";
    }
    catch (const std::exception& e)
    {
        std::cerr << "[ERROR] Failed loading U-Net checkpoint: " << e.what() << "\n";
        return;
    }

    std::cout << "[2/3] Preparing input image...\n";
    std::vector<uint8_t> raw_gray_320(320 * 320, 0);
    std::vector<float> norm_320(320 * 320, 0.0f);
    std::vector<float> gt_mask_vec;
    bool has_gt = false;
    std::string stem_name = "sample";

    if (!resolved_img.empty() && std::filesystem::exists(resolved_img))
    {
        stem_name = std::filesystem::path(resolved_img).stem().string();
        int raw_w = 0, raw_h = 0, raw_c = 0;
        uint8_t* raw_pixels = stbi_load(resolved_img.c_str(), &raw_w, &raw_h, &raw_c, 1);
        if (!raw_pixels || raw_w <= 0 || raw_h <= 0)
        {
            if (raw_pixels)
            {
                stbi_image_free(raw_pixels);
            }
            std::cerr << "[ERROR] Failed decoding image: " << resolved_img << "\n";
            return;
        }
        std::cout << std::format("  Loaded file: {} ({}x{})\n", resolved_img, raw_w, raw_h);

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
            raw_gray_320[idx] = u8_val;
            norm_320[idx] = (static_cast<float>(u8_val) / 255.0f - 0.485f) / 0.229f;
        }
        stbi_image_free(raw_pixels);
    }
    else
    {
        if (!std::filesystem::exists(resolved_seg_bin))
        {
            std::cerr << "[ERROR] Neither input image nor seg_bin exists: " << resolved_seg_bin << "\n";
            return;
        }
        Chest_Seg_Dataset seg_dataset;
        try
        {
            seg_dataset.open(resolved_seg_bin);
        }
        catch (const std::exception& e)
        {
            std::cerr << "[ERROR] Cannot open segmentation dataset: " << e.what() << "\n";
            return;
        }

        if (sample_idx >= seg_dataset.size())
        {
            sample_idx = 0;
        }
        std::cout << std::format("  Loaded sample {} from {} (total={})\n", sample_idx, resolved_seg_bin, seg_dataset.size());

        raw_gray_320 = seg_dataset.getRawImage(sample_idx);
        auto [s_img, s_mask] = seg_dataset.getBatch({ sample_idx }, Execution_Target::CPU, false, nullptr, chexlocalize::LungSegAugConfig{}, 320, 320);
        norm_320 = s_img.getData();
        gt_mask_vec = s_mask.getData();
        has_gt = true;
    }

    std::cout << "[3/3] Running U-Net inference...\n";
    Tensor input_320(Shape{ 1, 1, 320, 320 }, std::move(norm_320), target);
    Tensor input_160 = downsample320to160(input_320, target);
    auto t0 = std::chrono::steady_clock::now();
    Tensor pred_160 = unet.forward(input_160);
    syncGpuExecution();
    auto t1 = std::chrono::steady_clock::now();
    double infer_ms = std::chrono::duration<double, std::milli>(t1 - t0).count();
    unet.reset();

    Tensor pred_320 = upsample160to320(pred_160, Execution_Target::CPU);
    std::vector<float> pred_vec = pred_320.getData();

    size_t total_lung_pixels = 0;
    size_t total_pixels = 320 * 320;
    float sum_conf = 0.0f;
    float soft_integral = 0.0f;
    int min_x = 320, min_y = 320, max_x = 0, max_y = 0;

    for (int y = 0; y < 320; ++y)
    {
        for (int x = 0; x < 320; ++x)
        {
            size_t idx = y * 320 + x;
            float p = pred_vec[idx];
            soft_integral += p;
            if (p >= threshold)
            {
                total_lung_pixels++;
                sum_conf += p;
                min_x = std::min(min_x, x);
                min_y = std::min(min_y, y);
                max_x = std::max(max_x, x);
                max_y = std::max(max_y, y);
            }
        }
    }

    float lung_area_pct = 100.0f * static_cast<float>(total_lung_pixels) / static_cast<float>(total_pixels);
    float soft_area_pct = 100.0f * (soft_integral / static_cast<float>(total_pixels));
    float avg_conf = (total_lung_pixels > 0) ? (sum_conf / total_lung_pixels) : 0.0f;

    float adaptive_thresh = threshold;
    size_t adapt_lung_pixels = total_lung_pixels;
    int adapt_min_x = min_x, adapt_min_y = min_y, adapt_max_x = max_x, adapt_max_y = max_y;
    bool is_severe_underseg = (lung_area_pct < 12.0f);
    bool adapted = false;

    if (is_severe_underseg)
    {
        const std::array<float, 6> test_threshs = { 0.40f, 0.35f, 0.30f, 0.25f, 0.20f, 0.15f };
        for (float t_cand : test_threshs)
        {
            if (t_cand >= threshold)
            {
                continue;
            }
            adapted = true;
            size_t cnt = 0;
            int c_min_x = 320, c_min_y = 320, c_max_x = 0, c_max_y = 0;
            for (int y = 0; y < 320; ++y)
            {
                for (int x = 0; x < 320; ++x)
                {
                    if (pred_vec[y * 320 + x] >= t_cand)
                    {
                        cnt++;
                        c_min_x = std::min(c_min_x, x);
                        c_min_y = std::min(c_min_y, y);
                        c_max_x = std::max(c_max_x, x);
                        c_max_y = std::max(c_max_y, y);
                    }
                }
            }
            float a_pct = 100.0f * static_cast<float>(cnt) / static_cast<float>(total_pixels);
            adaptive_thresh = t_cand;
            adapt_lung_pixels = cnt;
            adapt_min_x = c_min_x;
            adapt_min_y = c_min_y;
            adapt_max_x = c_max_x;
            adapt_max_y = c_max_y;
            if (a_pct >= 15.0f)
            {
                break;
            }
        }
    }

    std::cout << "\n----------------------------------------------------------------------\n"
        << std::format("  Inference Latency:  {:.2f} ms ({:.1f} FPS)\n", infer_ms, (infer_ms > 0.0 ? 1000.0 / infer_ms : 0.0))
        << std::format("  Lung Area (tau={:.2f}): {:.2f}% ({}/{} pixels)\n", threshold, lung_area_pct, total_lung_pixels, total_pixels)
        << std::format("  Soft Integral Area: {:.2f}%\n", soft_area_pct)
        << std::format("  Mean Lung Conf:     {:.2f}%\n", avg_conf * 100.0f);
    if (total_lung_pixels > 0)
    {
        std::cout << std::format("  Bounding Box:       [X: {}-{}, Y: {}-{}] (W={}, H={})\n",
            min_x, max_x, min_y, max_y, max_x - min_x + 1, max_y - min_y + 1);
    }
    if (is_severe_underseg && adapted)
    {
        float adapt_area_pct = 100.0f * static_cast<float>(adapt_lung_pixels) / static_cast<float>(total_pixels);
        std::cout << std::format("  [WARN] Lung area < 12%; adaptive recovery (tau={:.2f}): {:.2f}% ([X: {}-{}, Y: {}-{}], H={})\n",
            adaptive_thresh, adapt_area_pct, adapt_min_x, adapt_max_x, adapt_min_y, adapt_max_y, adapt_max_y - adapt_min_y + 1);
    }

    if (has_gt && gt_mask_vec.size() == total_pixels)
    {
        double intersection = 0.0;
        double sum_pred = 0.0;
        double sum_gt = 0.0;
        for (size_t i = 0; i < total_pixels; ++i)
        {
            bool pr_bin = (pred_vec[i] >= threshold);
            bool gt_bin = (gt_mask_vec[i] >= 0.5f);
            if (pr_bin && gt_bin) intersection += 1.0;
            if (pr_bin) sum_pred += 1.0;
            if (gt_bin) sum_gt += 1.0;
        }
        double dice = (sum_pred + sum_gt > 0.0) ? (2.0 * intersection / (sum_pred + sum_gt)) : 1.0;
        double union_area = sum_pred + sum_gt - intersection;
        double iou = (union_area > 0.0) ? (intersection / union_area) : 1.0;
        std::cout << std::format("  Ground-Truth Dice:  {:.2f}%\n", dice * 100.0)
                  << std::format("  Ground-Truth IoU:   {:.2f}%\n", iou * 100.0);
    }
    std::cout << "----------------------------------------------------------------------\n\n";

    uint32_t panel_count = has_gt ? 4 : 3;
    uint32_t composite_w = 320 * panel_count;
    std::vector<uint8_t> composite_rgb(320 * composite_w * 3, 0);

    for (uint32_t y = 0; y < 320; ++y)
    {
        for (uint32_t x = 0; x < 320; ++x)
        {
            size_t idx = y * 320 + x;
            uint8_t gray = raw_gray_320[idx];
            float p = pred_vec[idx];
            uint8_t pr_u8 = static_cast<uint8_t>(std::clamp(p * 255.0f, 0.0f, 255.0f));

            size_t p0 = (y * composite_w + x) * 3;
            composite_rgb[p0 + 0] = gray;
            composite_rgb[p0 + 1] = gray;
            composite_rgb[p0 + 2] = gray;

            if (has_gt)
            {
                float gt_v = gt_mask_vec[idx];
                uint8_t gt_u8 = static_cast<uint8_t>(std::clamp(gt_v * 255.0f, 0.0f, 255.0f));
                size_t p1 = (y * composite_w + (x + 320)) * 3;
                composite_rgb[p1 + 0] = 0;
                composite_rgb[p1 + 1] = gt_u8;
                composite_rgb[p1 + 2] = 0;

                size_t p2 = (y * composite_w + (x + 640)) * 3;
                composite_rgb[p2 + 0] = 0;
                composite_rgb[p2 + 1] = pr_u8;
                composite_rgb[p2 + 2] = pr_u8;

                size_t p3 = (y * composite_w + (x + 960)) * 3;
                float alpha = is_severe_underseg ? std::clamp(p * 1.6f, 0.0f, 0.75f) : std::clamp(p * 0.7f, 0.0f, 0.7f);
                composite_rgb[p3 + 0] = static_cast<uint8_t>((1.0f - alpha) * gray);
                composite_rgb[p3 + 1] = static_cast<uint8_t>((1.0f - alpha) * gray + alpha * 255.0f);
                composite_rgb[p3 + 2] = static_cast<uint8_t>((1.0f - alpha) * gray + alpha * 255.0f);
            }
            else
            {
                size_t p1 = (y * composite_w + (x + 320)) * 3;
                composite_rgb[p1 + 0] = 0;
                composite_rgb[p1 + 1] = pr_u8;
                composite_rgb[p1 + 2] = pr_u8;

                size_t p2 = (y * composite_w + (x + 640)) * 3;
                float alpha = is_severe_underseg ? std::clamp(p * 1.6f, 0.0f, 0.75f) : std::clamp(p * 0.7f, 0.0f, 0.7f);
                composite_rgb[p2 + 0] = static_cast<uint8_t>((1.0f - alpha) * gray);
                composite_rgb[p2 + 1] = static_cast<uint8_t>((1.0f - alpha) * gray + alpha * 255.0f);
                composite_rgb[p2 + 2] = static_cast<uint8_t>((1.0f - alpha) * gray + alpha * 255.0f);
            }
        }
    }

    std::string composite_jpg = std::format("{}/unet_infer_{}_composite.jpg", resolved_out_dir, stem_name);
    Quaternion_Blender::saveToJpg(composite_jpg, composite_rgb, 320, composite_w, 95);
    std::cout << "  [OK] Saved U-Net composite: " << composite_jpg << "\n";
}

void executeGenerateMaskCache(
    const std::string& dataset_bin_path,
    const std::string& unet_ckpt_path,
    const std::string& output_cache_bin_path,
    uint32_t unet_channels)
{
    const std::string resolved_dataset = resolveInputFilePath(dataset_bin_path);
    const std::string resolved_unet = resolveInputFilePath(unet_ckpt_path);
    const std::string resolved_out_cache = resolveWritableFilePath(output_cache_bin_path);

    const Execution_Target target = Tensor::getDefaultExecutionTarget();
    std::cout << "\n=== Lung Mask Cache Generator (80x80 uint8) ===\n"
        << "  Dataset:    " << resolved_dataset << "\n"
        << "  U-Net Ckpt: " << resolved_unet << "\n"
        << "  Output:     " << resolved_out_cache << "\n\n";

    CheXpert_Dataset dataset;
    try
    {
        dataset.open(resolved_dataset);
    }
    catch (const std::exception& e)
    {
        std::cerr << "[ERROR] Cannot open dataset: " << e.what() << "\n";
        return;
    }

    if (!std::filesystem::exists(resolved_unet))
    {
        std::cerr << "[ERROR] U-Net checkpoint not found: " << resolved_unet << "\n";
        return;
    }

    size_t total_samples = dataset.size();
    if (total_samples == 0)
    {
        std::cerr << "[ERROR] Dataset is empty (0 samples); aborting.\n";
        return;
    }

    std::filesystem::path out_cache_fs(resolved_out_cache);
    if (!out_cache_fs.parent_path().empty())
    {
        std::filesystem::create_directories(out_cache_fs.parent_path());
    }

    std::string tmp_cache_path = resolved_out_cache + ".tmp";
    std::ofstream cache_out(tmp_cache_path, std::ios::binary | std::ios::trunc);
    if (!cache_out.is_open())
    {
        std::cerr << "[ERROR] Cannot open temporary cache file: " << tmp_cache_path << "\n";
        return;
    }

    struct TmpCacheGuard {
        std::string path;
        bool committed = false;
        ~TmpCacheGuard() noexcept {
            if (!committed)
            {
                std::error_code ec;
                std::filesystem::remove(path, ec);
            }
        }
    } tmp_guard{tmp_cache_path, false};

    Mask_Cache_Header header{};
    header.total_samples = static_cast<uint32_t>(total_samples);
    header.mask_h = 80;
    header.mask_w = 80;
    cache_out.write(reinterpret_cast<const char*>(&header), sizeof(header));

    Neural_Network unet = buildUnetModel(unet_channels);
    unet.setTrainingMode(false);
    unet.loadTrainingCheckpoint(resolved_unet, 1000);

    size_t batch_size = (target == Execution_Target::VULKAN_GPU) ? 2 : 4;
    size_t total_batches = (total_samples + batch_size - 1) / batch_size;
    auto start_t = std::chrono::high_resolution_clock::now();

    std::vector<uint8_t> batch_u8(batch_size * 80 * 80);

    for (size_t b = 0; b < total_batches; ++b)
    {
        size_t start_idx = b * batch_size;
        size_t cur_b = std::min(batch_size, total_samples - start_idx);

        auto [batch_images, _] = dataset.getBatch(start_idx, cur_b, Uncertainty_Policy::U_ZEROS, true, target);
        Tensor in_160 = downsample320to160(batch_images, target);
        Tensor mask_160 = unet.forward(in_160);
        syncGpuExecution();
        unet.reset();

        const auto& mask_data = mask_160.getData();

        for (size_t s = 0; s < cur_b; ++s)
        {
            size_t base_160 = s * (160 * 160);
            size_t base_80 = s * (80 * 80);
            for (size_t y = 0; y < 80; ++y)
            {
                for (size_t x = 0; x < 80; ++x)
                {
                    size_t y2 = y * 2;
                    size_t x2 = x * 2;
                    float p00 = mask_data[base_160 + y2 * 160 + x2];
                    float p01 = mask_data[base_160 + y2 * 160 + x2 + 1];
                    float p10 = mask_data[base_160 + (y2 + 1) * 160 + x2];
                    float p11 = mask_data[base_160 + (y2 + 1) * 160 + x2 + 1];
                    float avg = 0.25f * (p00 + p01 + p10 + p11);
                    uint8_t val = static_cast<uint8_t>(std::clamp(avg * 255.0f, 0.0f, 255.0f));
                    batch_u8[base_80 + y * 80 + x] = val;
                }
            }
        }

        cache_out.write(reinterpret_cast<const char*>(batch_u8.data()), static_cast<std::streamsize>(cur_b * 80 * 80));
        if (!cache_out.good())
        {
            std::cerr << "\n[ERROR] I/O error writing temp mask cache: " << tmp_cache_path << "\n";
            cache_out.close();
            return;
        }

        if ((b + 1) % 50 == 0)
        {
            syncAndCleanGpu();
        }

        if ((b + 1) % 10 == 0 || b + 1 == total_batches)
        {
            auto now = std::chrono::high_resolution_clock::now();
            double elapsed_s = std::chrono::duration<double>(now - start_t).count();
            double sps = (elapsed_s > 0.0) ? (static_cast<double>(start_idx + cur_b) / elapsed_s) : 0.0;
            double rem_s = (sps > 0.0) ? (static_cast<double>(total_samples - (start_idx + cur_b)) / sps) : 0.0;

            std::cout << std::format("  Progress: [{:6d}/{:6d}] ({:5.1f}%) | {:5.1f} samples/s | ETA: {:5.1f}s\r",
                start_idx + cur_b, total_samples, 100.0 * (start_idx + cur_b) / total_samples, sps, rem_s)
                << std::flush;
        }
    }

    cache_out.flush();
    if (!cache_out.good())
    {
        std::cerr << "\n[ERROR] Flush failed on temp mask cache: " << tmp_cache_path << "\n";
        cache_out.close();
        return;
    }
    cache_out.close();

    std::error_code rm_ec, rn_ec;
    std::filesystem::remove(resolved_out_cache, rm_ec);
    std::filesystem::rename(tmp_cache_path, resolved_out_cache, rn_ec);
    if (rn_ec)
    {
        std::cerr << "\n[ERROR] Failed to finalize mask cache file (" << rn_ec.message() << ")\n";
        return;
    }
    tmp_guard.committed = true;
    std::cout << "\n";
    Logger::info(std::format("[OK] Saved mask cache ({} samples) -> {}", total_samples, resolved_out_cache), Log_Feature::DATASET_IO, true);
    Logger::flush();
}

}
