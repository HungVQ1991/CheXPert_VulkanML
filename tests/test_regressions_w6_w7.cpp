#include "test_common.h"

bool testWave6Regressions()
{
    auto failStep = [](const char *msg) -> bool
    {
        return failTestStep("Wave6", msg);
    };

    {
        auto &ctx = Execution_Engine::getInstance().getContext();
        gpu::vector host_fp16(ctx);
        host_fp16.allocateHostVisible(8, Data_Type::FLOAT16);
        if (host_fp16.getDataType() != Data_Type::FLOAT16 || host_fp16.getSize() != 4)
        {
            return failStep("6 G01 gpu::vector::allocateHostVisible FLOAT16");
        }

        gpu::vector src_buf(ctx, 4, Data_Type::FLOAT32);
        gpu::vector dst_buf(ctx, 2, Data_Type::FLOAT32);
        src_buf.uploadData(std::vector<float>{1.0f, 2.0f, 3.0f, 4.0f});
        dst_buf.uploadData(std::vector<float>{0.0f, 0.0f});
        ctx.executePendingTransfers();
        ctx.copyBufferImmediate(src_buf.getBuffer(), dst_buf.getBuffer(), sizeof(float) * 2, sizeof(float) * 2, 0);
        std::vector<float> copied;
        dst_buf.downloadData(copied);
        if (copied.size() != 2 || !nearlyEqual(copied[0], 3.0f) || !nearlyEqual(copied[1], 4.0f))
        {
            return failStep("6 G01 Vulkan_Context::copyBufferImmediate source offset");
        }

        const Compute_Graph const_graph;
        {
            Scoped_Logger_Guard log_silent;
            Logger::setOnlyActiveFeatures(Log_Feature::NONE);
            Logger::setConsoleOutput(false);
            Logger::enableFileLogging(false);
            const_graph.print();
        }

        Tensor gpu_t(Shape{2, 3}, Data_Type::FLOAT32, Execution_Target::VULKAN_GPU);
        gpu_t.fill(6.0f);
        if (!verifyMatrix(gpu_t, std::vector<float>(6, 6.0f)))
        {
            return failStep("6 G07 Gpu_Tensor_Impl::fill parity");
        }
        Tensor div_out(Shape{2, 3}, Data_Type::FLOAT32, Execution_Target::VULKAN_GPU);
        gpu_t.divScalar(2.0f, div_out);
        if (!verifyMatrix(div_out, std::vector<float>(6, 3.0f)))
        {
            return failStep("6 G07 Gpu_Tensor_Impl::divScalar parity");
        }
        bool threw_div0 = false;
        try { gpu_t.divScalar(0.0f, div_out); } catch (const std::runtime_error &) { threw_div0 = true; }
        if (!threw_div0) return failStep("6 G07 Gpu_Tensor_Impl::divScalar(0) did not throw");
    }

    {
        Multi_Scale_ResNet18_Balanced_Layer ms(32, 32, 2, Execution_Target::CPU, true);
        if (ms.getOutputDimension() != 560 || !ms.getUseResNetD() ||
            ms.getStage4Height() != 1 || ms.getStage4Width() != 1)
        {
            return failStep("6 G14a Multi_Scale_ResNet18_Balanced_Layer getters");
        }
        Tensor ms_in(1, 32 * 32 * 2, Execution_Target::CPU);
        ms_in.fill(0.1f);
        Tensor ms_out = ms.forward(ms_in);
        if (ms_out.getColumns() != 560) return failStep("6 G14a Multi_Scale_ResNet18 forward output dim");
        bool threw_ms_bwd = false;
        try { (void)ms.backward(Tensor(1, 320, Execution_Target::CPU)); }
        catch (const std::invalid_argument &) { threw_ms_bwd = true; }
        if (!threw_ms_bwd) return failStep("6 G14a Multi_Scale_ResNet18 backward column guard");

        NN_UNet_Layer nn_default;
        if (nn_default.getHeight() != 160 || nn_default.getWidth() != 160)
        {
            return failStep("6 G14b NN_UNet_Layer default 160x160 dims");
        }
    }

    {
        if (Neural_Network::findSubString("hello vulkan world", "vulkan") != 6 ||
            Neural_Network::findSubString("hello", "missing") != -1 ||
            Neural_Network::findSubString("hello", "") != 0)
        {
            return failStep("6 G16 Neural_Network::findSubString");
        }
    }

    {
        Log_Feature mask = Log_Feature::DEVICE_MANAGEMENT;
        mask |= Log_Feature::SYNCHRONIZATION;
        if ((mask & Log_Feature::DEVICE_MANAGEMENT) == Log_Feature::NONE ||
            (mask & Log_Feature::SYNCHRONIZATION) == Log_Feature::NONE)
        {
            return failStep("6 G19 Log_Feature::operator|=");
        }
        mask &= Log_Feature::DEVICE_MANAGEMENT;
        if (mask != Log_Feature::DEVICE_MANAGEMENT)
        {
            return failStep("6 G19 Log_Feature::operator&=");
        }

        {
            Scoped_Logger_Guard log_guard(true);

            Logger::resetLogCounters();
            Logger::setOnlyActiveFeatures(Log_Feature::DEVICE_MANAGEMENT);
            Logger::setMinLogLevel(Log_Level::LOG_INFO);
            Logger::setConsoleOutput(false);
            Logger::enableFileLogging(false);

            const std::source_location loc = std::source_location::current();
            if (!Logger::logMessage("w6_reset_probe", Log_Level::LOG_INFO, false, 1, Log_Feature::DEVICE_MANAGEMENT, loc))
                return failStep("6 G19 Logger first logMessage");
            if (Logger::logMessage("w6_reset_probe", Log_Level::LOG_INFO, false, 1, Log_Feature::DEVICE_MANAGEMENT, loc))
                return failStep("6 G19 Logger repeat throttle");
            Logger::resetSpecificLog(loc.file_name(), loc.line());
            if (!Logger::logMessage("w6_reset_probe", Log_Level::LOG_INFO, false, 1, Log_Feature::DEVICE_MANAGEMENT, loc))
                return failStep("6 G19 Logger resetSpecificLog(file, line)");
            if (Logger::logMessage("w6_reset_probe", Log_Level::LOG_INFO, false, 1, Log_Feature::DEVICE_MANAGEMENT, loc))
                return failStep("6 G19 Logger second throttle");
            Logger::resetLogCounters();
            if (!Logger::logMessage("w6_reset_probe", Log_Level::LOG_INFO, false, 1, Log_Feature::DEVICE_MANAGEMENT, loc))
                return failStep("6 G19 Logger resetLogCounters()");
        }

        {
            struct InitOptionsRestoreGuard
            {
                Device_Init_Options prev = device::getInitOptions();
                ~InitOptionsRestoreGuard() { device::configureInit(prev); }
            } init_guard;

            Device_Init_Options zero_staging = init_guard.prev;
            zero_staging.staging_pool_mb = 0;
            device::configureInit(zero_staging);
            if (device::getInitOptions().staging_pool_mb != 64)
            {
                return failStep("6 G19 device::configureInit staging_pool_mb=0 fallback");
            }

            Device_Init_Options custom = init_guard.prev;
            custom.preferred_device_type = "INTEGRATED_GPU";
            custom.preferred_device_index = 7;
            custom.staging_pool_mb = 128;
            custom.enable_timeline_semaphore = false;
            custom.enable_push_descriptor = false;
            custom.enable_pipeline_cache = false;
            custom.pipeline_cache_path = "temp/w6_pipe.bin";
            device::configureInit(custom);

            const Device_Init_Options roundtrip = device::getInitOptions();
            if (roundtrip.preferred_device_type != "INTEGRATED_GPU" ||
                roundtrip.preferred_device_index != 7 ||
                roundtrip.staging_pool_mb != 128 ||
                roundtrip.enable_timeline_semaphore ||
                roundtrip.enable_push_descriptor ||
                roundtrip.enable_pipeline_cache ||
                roundtrip.pipeline_cache_path != "temp/w6_pipe.bin")
            {
                return failStep("6 G19 device::configureInit/getInitOptions round-trip");
            }
        }
    }

    {
        const auto empty_cm = chexlocalize::Rle_Decoder::decodeToColumnMajor("", 2, 3);
        const auto empty_rm = chexlocalize::Rle_Decoder::decodeToRowMajor("", 2, 3);
        if (empty_cm != std::vector<uint8_t>(6, 0) || empty_rm != std::vector<uint8_t>(6, 0))
        {
            return failStep("6 G20a Rle_Decoder empty string all-zeros");
        }

        bool threw_cm_sum = false;
        try { (void)chexlocalize::Rle_Decoder::decodeToColumnMajor("12", 2, 3); }
        catch (const std::invalid_argument &) { threw_cm_sum = true; }
        bool threw_rm_sum = false;
        try { (void)chexlocalize::Rle_Decoder::decodeToRowMajor("12", 2, 3); }
        catch (const std::invalid_argument &) { threw_rm_sum = true; }
        if (!threw_cm_sum || !threw_rm_sum)
        {
            return failStep("6 G20a Rle_Decoder pixel sum mismatch guard");
        }

        const auto cm = chexlocalize::Rle_Decoder::decodeToColumnMajor("231", 2, 3);
        const auto rm = chexlocalize::Rle_Decoder::decodeToRowMajor("231", 2, 3);
        const std::vector<uint8_t> expected_cm = {0, 0, 1, 1, 1, 0};
        const std::vector<uint8_t> expected_rm = {0, 1, 1, 0, 1, 0};
        if (cm != expected_cm || rm != expected_rm)
        {
            return failStep("6 G20a Rle_Decoder valid decode");
        }

        std::vector<uint8_t> canvas_utf8(24 * 16 * 3, 0);
        std::vector<uint8_t> canvas_space(24 * 16 * 3, 0);
        const chexlocalize::RgbColor white{255, 255, 255};
        chexlocalize::Bitmap_Font::drawString(canvas_utf8, 24, 16, 0, 0, "A\xC3\xA9!", white, 1);
        chexlocalize::Bitmap_Font::drawString(canvas_space, 24, 16, 0, 0, "A !", white, 1);
        if (canvas_utf8 != canvas_space)
        {
            return failStep("6 G20a Bitmap_Font UTF-8 multi-byte single advance");
        }
    }

    return true;
}

bool testWave7DeferredRegressions()
{
    auto failStep = [](const char *msg) -> bool
    {
        return failTestStep("Wave7", msg);
    };

    Execution_Engine &engine = Execution_Engine::getInstance();

    {
        const std::vector<float> loss_p = {1.0f, 3.0f, 2.0f, 4.0f};
        const std::vector<float> loss_t = {2.0f, 1.0f, 0.0f, 2.0f};
        for (Execution_Target tgt : {Execution_Target::CPU, Execution_Target::VULKAN_GPU})
        {
            Tensor tp(Shape{2, 2}, loss_p, tgt), tt(Shape{2, 2}, loss_t, tgt);
            Tensor gc(tgt);
            ops::loss::cceGradient(tp, tt, gc, &engine);
            if (tgt == Execution_Target::VULKAN_GPU)
            {
                engine.executeGraph();
            }
            const auto vgc = gc.getData();
            for (size_t i = 0; i < loss_p.size(); ++i)
            {
                const float exp_cce = (loss_p[i] - loss_t[i]) / 2.0f;
                if (!nearlyEqual(vgc[i], exp_cce, 1e-5f))
                {
                    return failStep("7 G10 cceGradient mismatch");
                }
            }
        }

        const std::vector<float> ce_logits = {1.2f, -0.4f, 0.3f, 2.1f, -1.0f, 0.8f, 0.4f, -0.2f};
        const std::vector<int32_t> ce_targets = {1, -100};
        ops::loss::Cross_Entropy_Config ce_cfg;
        ce_cfg.ignore_index = -100;
        ce_cfg.label_smoothing = 0.1f;
        ce_cfg.compute_grad = true;
        ce_cfg.readback_loss = true;
        ce_cfg.engine = &engine;

        Tensor ce_in_cpu(Shape{2, 4}, ce_logits, Execution_Target::CPU);
        Tensor ce_in_gpu(Shape{2, 4}, ce_logits, Execution_Target::VULKAN_GPU);
        Tensor ce_d_cpu(Execution_Target::CPU), ce_d_gpu(Execution_Target::VULKAN_GPU), ce_d_hard(Execution_Target::CPU);
        float ce_loss_cpu = ops::loss::fusedCrossEntropy(ce_in_cpu, ce_targets, ce_d_cpu, ce_cfg);
        float ce_loss_gpu = ops::loss::fusedCrossEntropy(ce_in_gpu, ce_targets, ce_d_gpu, ce_cfg);
        ops::loss::Cross_Entropy_Config ce_hard_cfg = ce_cfg;
        ce_hard_cfg.label_smoothing = 0.0f;
        float ce_loss_hard = ops::loss::fusedCrossEntropy(ce_in_cpu, ce_targets, ce_d_hard, ce_hard_cfg);

        if (!nearlyEqual(ce_loss_cpu, ce_loss_gpu, 1e-4f) || std::abs(ce_loss_cpu - ce_loss_hard) < 1e-3f)
        {
            return failStep("7 G10 fusedCrossEntropy label_smoothing loss mismatch");
        }
        const auto dce_c = ce_d_cpu.getData();
        const auto dce_g = ce_d_gpu.getData();
        for (size_t i = 0; i < 8; ++i)
        {
            if (!nearlyEqual(dce_c[i], dce_g[i], 1e-4f))
            {
                return failStep("7 G10 fusedCrossEntropy label_smoothing grad CPU/GPU mismatch");
            }
            if (i >= 4 && !nearlyEqual(dce_c[i], 0.0f, 1e-5f))
            {
                return failStep("7 G10 fusedCrossEntropy ignore_index grad should be zero");
            }
        }

        bool threw_bad_smooth = false;
        try
        {
            ops::loss::Cross_Entropy_Config bad_ce = ce_cfg;
            bad_ce.label_smoothing = 1.0f;
            ops::loss::fusedCrossEntropy(ce_in_cpu, ce_targets, ce_d_cpu, bad_ce);
        }
        catch (const std::invalid_argument &)
        {
            threw_bad_smooth = true;
        }
        if (!threw_bad_smooth)
        {
            return failStep("7 G10 fusedCrossEntropy invalid label_smoothing check");
        }

        if (static_cast<size_t>(ops::loss::Dice_Bce_Stats_Index::LOSS) != 0 ||
            static_cast<size_t>(ops::loss::Dice_Bce_Stats_Index::INTERSECTION) != 1 ||
            static_cast<size_t>(ops::loss::Dice_Bce_Stats_Index::PRED_SUM) != 2 ||
            static_cast<size_t>(ops::loss::Dice_Bce_Stats_Index::TARGET_SUM) != 3 ||
            static_cast<size_t>(ops::loss::Dice_Bce_Stats_Index::COUNT) != 4)
        {
            return failStep("7 G10 Dice_Bce_Stats_Index enum values");
        }
        const std::vector<float> db_p = {0.8f, 0.2f, 0.6f, 0.1f};
        const std::vector<float> db_t = {1.0f, 0.0f, 1.0f, 0.0f};
        ops::loss::Dice_Bce_Config db_cfg{1.0f, 1.0f, 1e-7f, &engine};
        Tensor db_out_cpu(Execution_Target::CPU), db_out_gpu(Execution_Target::VULKAN_GPU);
        ops::loss::diceBce(Tensor(Shape{1, 4}, db_p, Execution_Target::CPU), Tensor(Shape{1, 4}, db_t, Execution_Target::CPU), db_out_cpu, db_cfg);
        ops::loss::diceBce(Tensor(Shape{1, 4}, db_p, Execution_Target::VULKAN_GPU), Tensor(Shape{1, 4}, db_t, Execution_Target::VULKAN_GPU), db_out_gpu, db_cfg);
        engine.executeGraph();
        if (!nearlyEqual(db_out_cpu.getData()[static_cast<size_t>(ops::loss::Dice_Bce_Stats_Index::LOSS)],
                         db_out_gpu.getData()[static_cast<size_t>(ops::loss::Dice_Bce_Stats_Index::LOSS)], 1e-4f))
        {
            return failStep("7 G10 Dice_Bce_Config CPU/GPU parity");
        }
    }

    return true;
}

bool testGroup3EngineOptimizations(Execution_Target exec_target)
{
    auto failStep = [](const char* step) -> bool {
        return failTestStep("Group3", step);
    };

    {
        Memory_Planner planner;
        planner.registerTensor(10, 2048, 256, 4);
        planner.updateLastUsage(10, 6);
        planner.registerTensor(11, 1024, 256, 0);
        planner.updateLastUsage(11, 2);
        planner.registerTensor(12, 512, 256, 1);
        planner.updateLastUsage(12, 3);
        planner.planMemoryLayout();

        if (planner.getOffset(10) != 0) return failStep("Group3 Memory_Planner id10 offset");
        if (planner.getOffset(11) != 0) return failStep("Group3 Memory_Planner disjoint reuse id11");
        if (planner.getOffset(12) < 2048) return failStep("Group3 Memory_Planner overlap separation id12");
        if (planner.getTotalMemoryRequired() != 2560) return failStep("Group3 Memory_Planner total bytes");
    }

    if (exec_target == Execution_Target::VULKAN_GPU)
    {
        Vulkan_Sub_Allocator& allocator = Execution_Engine::getInstance().getContext().getAllocator();
        const size_t arena_idx = allocator.allocateDedicatedArena(4096, 0xFFFFFFFFu, VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT);
        Memory_Allocation a0 = allocator.getArenaAllocation(arena_idx, 0, 1024);
        Memory_Allocation a1 = allocator.getArenaAllocation(arena_idx, 1024, 1024);
        if (a0.memory == VK_NULL_HANDLE || a0.memory != a1.memory || a1.offset != 1024 || a0.chunk_index != arena_idx)
        {
            allocator.releaseDedicatedArena(arena_idx);
            return failStep("Group3 Vulkan_Sub_Allocator arena sub-alloc");
        }
        bool threw_oob = false;
        try
        {
            (void)allocator.getArenaAllocation(arena_idx, 3072, 2048);
        }
        catch (const std::out_of_range&)
        {
            threw_oob = true;
        }
        allocator.releaseDedicatedArena(arena_idx);
        allocator.releaseDedicatedArena(arena_idx);
        if (!threw_oob) return failStep("Group3 Vulkan_Sub_Allocator arena OOB check");
    }

    if (exec_target == Execution_Target::VULKAN_GPU)
    {
        Execution_Engine& engine = Execution_Engine::getInstance();
        engine.executeGraph();

        const Data_Type dt = (engine.getContext().isFloat16Enabled() || engine.isCooperativeMatrixEnabled())
            ? Data_Type::FLOAT16
            : Data_Type::FLOAT32;

        Tensor a0(Shape{2, 2}, dt, Execution_Target::VULKAN_GPU);
        Tensor w0(Shape{2, 2}, dt, Execution_Target::VULKAN_GPU);
        Tensor w1(Shape{2, 2}, dt, Execution_Target::VULKAN_GPU);
        Tensor b0(Shape{2, 2}, dt, Execution_Target::VULKAN_GPU);
        Tensor v0(Shape{2, 2}, dt, Execution_Target::VULKAN_GPU);
        Tensor v1(Shape{2, 2}, dt, Execution_Target::VULKAN_GPU);
        a0.uploadData({1.0f, 2.0f, 3.0f, 4.0f});
        w0.uploadData({1.0f, 0.0f, 0.0f, 2.0f});
        w1.uploadData({2.0f, 1.0f, 0.0f, 1.0f});
        b0.uploadData({2.0f, 1.0f, 0.0f, 3.0f});
        v0.uploadData({1.0f, 1.0f, 2.0f, 0.0f});
        v1.uploadData({1.0f, -1.0f, 0.0f, 2.0f});

        Tensor a_mid(Shape{2, 2}, dt, Execution_Target::VULKAN_GPU);
        Tensor out_a1(Shape{2, 2}, dt, Execution_Target::VULKAN_GPU);
        Tensor b_mid(Shape{2, 2}, dt, Execution_Target::VULKAN_GPU);
        Tensor out_b1(Shape{2, 2}, dt, Execution_Target::VULKAN_GPU);

        a0.matmul(w0, a_mid);
        a_mid.matmul(w1, out_a1);
        b0.matmul(v0, b_mid);
        b_mid.matmul(v1, out_b1);

        Compute_Graph scheduled_copy = engine.getCurrentGraph();
        Graph_Optimizer::optimize(scheduled_copy, &engine.getShaderDictionary());
        const auto& scheduled = scheduled_copy.getNodes();
        size_t barrier_count = 0;
        for (const auto& n : scheduled)
        {
            if (n.is_barrier_required_after) ++barrier_count;
        }
        engine.executeGraph();

        if (scheduled.size() != 4 || barrier_count != 2 ||
            scheduled[0].is_barrier_required_after || !scheduled[1].is_barrier_required_after ||
            scheduled[2].is_barrier_required_after || !scheduled[3].is_barrier_required_after)
        {
            return failStep("Group3 DAG schedule level barriers");
        }
        if (!verifyMatrix(out_a1, {2.0f, 5.0f, 6.0f, 11.0f}, 1e-2f)) return failStep("Group3 DAG schedule out_a1");
        if (!verifyMatrix(out_b1, {4.0f, 0.0f, 6.0f, -6.0f}, 1e-2f)) return failStep("Group3 DAG schedule out_b1");
    }

    return true;
}

bool testGroup4GpuTimestampProfiling()
{
    auto failStep = [](const char* step) -> bool {
        return failTestStep("Group4", step);
    };

    Execution_Engine& engine = Execution_Engine::getInstance();
    Scoped_Engine_Flags_Guard guard;
    struct ProfResetGuard
    {
        Execution_Engine& eng;
        ~ProfResetGuard() noexcept { eng.resetGpuProfileStats(); }
    } prof_reset{ engine };

    engine.flushGpuProfileResults();
    engine.resetGpuProfileStats();

    if (engine.isGpuProfilingEnabled())
    {
        return failStep("Group4 GPU profiling must be disabled by default");
    }

    Tensor a(Shape{ 128, 128 }, Data_Type::FLOAT32, Execution_Target::VULKAN_GPU);
    Tensor b(Shape{ 128, 128 }, Data_Type::FLOAT32, Execution_Target::VULKAN_GPU);
    Tensor c(Shape{ 128, 128 }, Data_Type::FLOAT32, Execution_Target::VULKAN_GPU);
    Tensor mid(Shape{ 128, 128 }, Data_Type::FLOAT32, Execution_Target::VULKAN_GPU);
    Tensor out(Shape{ 128, 128 }, Data_Type::FLOAT32, Execution_Target::VULKAN_GPU);
    a.uploadData(std::vector<float>(128 * 128, 0.25f));
    b.uploadData(std::vector<float>(128 * 128, 0.50f));
    c.uploadData(std::vector<float>(128 * 128, 0.125f));

    a.matmul(b, mid);
    mid.matmul(c, out);
    engine.executeGraph();
    engine.flushGpuProfileResults();

    Gpu_Profile_Summary off_summary = engine.getGpuProfileSummary();
    if (off_summary.profiled_submits != 0 || off_summary.total_dispatches != 0 || off_summary.total_kernel_ms != 0.0)
    {
        return failStep("Group4 zero-overhead when disabled");
    }

    if (!engine.isTimestampQuerySupported())
    {
        return true;
    }

    engine.setGpuProfilingEnabled(true);
    if (!engine.isGpuProfilingEnabled())
    {
        return failStep("Group4 failed to enable GPU profiling");
    }
    engine.resetGpuProfileStats();

    engine.enableStaticGraph(false);
    a.matmul(b, mid);
    mid.matmul(c, out);
    engine.executeGraph();
    engine.flushGpuProfileResults();

    Gpu_Profile_Summary dyn_summary = engine.getGpuProfileSummary();
    if (dyn_summary.profiled_submits < 1 ||
        dyn_summary.total_dispatches < 2 ||
        dyn_summary.total_barriers < 1 ||
        dyn_summary.total_kernel_ms <= 0.0 ||
        dyn_summary.total_span_ms <= 0.0 ||
        dyn_summary.kernels.empty())
    {
        return failStep("Group4 dynamic graph timestamp capture");
    }
    for (size_t i = 1; i < dyn_summary.kernels.size(); ++i)
    {
        if (dyn_summary.kernels[i - 1].total_ms < dyn_summary.kernels[i].total_ms)
        {
            return failStep("Group4 kernel summary descending sort order");
        }
    }

    std::ostringstream table_oss;
    engine.printGpuProfileTable(table_oss, 10, 1);
    const std::string table_str = table_oss.str();
    if (table_str.find("Vulkan GPU Hardware Timestamp Profile") == std::string::npos ||
        table_str.find("Sum of Kernels") == std::string::npos)
    {
        return failStep("Group4 printGpuProfileTable output format");
    }
    if (engine.formatGpuProfileTable(10, 1) != table_str)
    {
        return failStep("Group4 formatGpuProfileTable mismatch");
    }

    {
        Scoped_Logger_Guard log_guard;
        Logger::setMinLogLevel(Log_Level::LOG_INFO);
        Logger::enableFeature(Log_Feature::PROFILER, true);
        Logger::setQuietMode(false);
        Logger::setConsoleOutput(false);

        device::logGpuProfileTable(10, 1, Log_Level::LOG_INFO, false);
        auto &st = Step_Timings::getInstance();
        st.reset();
        st[Timing_Stage::TOTAL_BATCH] = 2.0;
        st.logTable(1, 1, 100.0, 1, "samples/s", Log_Level::LOG_INFO, false);
        st.reset();

        std::ostringstream dump_oss;
        Logger::dumpRecentLogs(dump_oss);
        const std::string dump_str = dump_oss.str();
        if (dump_str.find("Vulkan GPU Hardware Timestamp Profile") == std::string::npos ||
            dump_str.find("TOTAL_BATCH") == std::string::npos ||
            dump_str.find("Profiler") == std::string::npos)
        {
            return failStep("Group4 logGpuProfileTable / Step_Timings::logTable Logger routing");
        }
    }

    engine.resetGpuProfileStats();
    if (engine.getGpuProfileSummary().profiled_submits != 0)
    {
        return failStep("Group4 resetGpuProfileStats");
    }

    engine.enableStaticGraph(true);
    for (int iter = 0; iter < 4; ++iter)
    {
        a.matmul(b, mid);
        mid.matmul(c, out);
        engine.executeGraph();
    }
    engine.flushGpuProfileResults();

    Gpu_Profile_Summary static_summary = engine.getGpuProfileSummary();
    if (static_summary.profiled_submits < 4 ||
        static_summary.total_dispatches < 8 ||
        static_summary.total_barriers < 4 ||
        static_summary.total_kernel_ms <= 0.0 ||
        static_summary.total_span_ms <= 0.0)
    {
        return failStep("Group4 static graph bake + replay timestamp capture");
    }

    engine.setGpuProfilingEnabled(false);
    if (engine.isGpuProfilingEnabled())
    {
        return failStep("Group4 disable restore");
    }
    engine.resetGpuProfileStats();
    a.matmul(b, mid);
    mid.matmul(c, out);
    engine.executeGraph();
    engine.flushGpuProfileResults();

    Gpu_Profile_Summary post_off_summary = engine.getGpuProfileSummary();
    if (post_off_summary.profiled_submits != 0 || post_off_summary.total_dispatches != 0)
    {
        return failStep("Group4 no collection after disabling");
    }

    return true;
}

bool testConflictResolutions()
{
    auto failStep = [](const char *msg) {
        return failTestStep("ConflictResolutions", msg);
    };

    Execution_Engine &engine = Execution_Engine::getInstance();
    engine.waitIdle();

    if (engine.getContext().isFloat16Enabled() && engine.isCooperativeMatrixEnabled())
    {
        for (size_t dim : {size_t{16}, size_t{7}})
        {
            Tensor dy_fp16 = castTensorToFp16(Tensor(Shape{dim, dim}, std::vector<float>(dim * dim, 500.0f), Execution_Target::VULKAN_GPU));
            Tensor w_fp16 = castTensorToFp16(Tensor(Shape{dim, dim}, std::vector<float>(dim * dim, 500.0f), Execution_Target::VULKAN_GPU));
            Tensor dx_fp16(Execution_Target::VULKAN_GPU);
            ops::linear::linearBackwardInput(dy_fp16, w_fp16, dx_fp16);
            flushGpuEngine(true);
            const auto dx_vals = dx_fp16.getData();
            bool found_inf = false;
            for (float v : dx_vals)
            {
                if (std::isinf(v))
                {
                    found_inf = true;
                    break;
                }
            }
            if (!found_inf)
            {
                return failStep("Conflict1 CoopMat FP16 aligned/unaligned overflow must preserve Inf");
            }
        }
    }

    {
        Tensor p_adam(Shape{1, 4}, std::vector<float>{2.0f, -3.0f, 4.0f, -5.0f}, Execution_Target::VULKAN_GPU);
        Tensor g_nan(Shape{1, 4}, std::vector<float>{std::numeric_limits<float>::quiet_NaN(), 1.0f, 1.0f, 1.0f}, Execution_Target::VULKAN_GPU);
        Adam_Optimizer opt_adam(0.1f, 0.9f, 0.999f, 1e-8f, 0.0f, 0.25f);
        opt_adam.step({{&p_adam, &g_nan}}, 1.0f);
        engine.executeGraph();
        engine.waitIdle();
        if (!opt_adam.consumeGpuOverflowDetected())
        {
            return failStep("Conflict1 Adam GPU overflow_detected flag was not set");
        }
        if (opt_adam.consumeGpuOverflowDetected())
        {
            return failStep("Conflict1 Adam GPU overflow_detected flag was not cleared after consume");
        }
        const auto p_after = p_adam.getData();
        if (!nearlyEqual(p_after[0], 2.0f, 1e-6f))
        {
            return failStep("Conflict1 Adam GPU NaN element should leave parameter unchanged");
        }
    }

    if (engine.getContext().isFloat16Enabled())
    {
        Scoped_Engine_Flags_Guard flags_guard;
        engine.enableFusedGemmAdam(true);
        Linear_Layer lin(16, 16, Execution_Target::VULKAN_GPU);
        lin.setMixedPrecision(true);
        Adam_Optimizer opt(0.1f, 0.9f, 0.999f, 1e-8f, 0.0f, 0.5f);

        Tensor x(Shape{16, 16}, std::vector<float>(256, 0.25f), Execution_Target::VULKAN_GPU);
        Tensor dy_ok(Shape{16, 16}, std::vector<float>(256, 0.1f), Execution_Target::VULKAN_GPU);
        lin.forward(x);
        lin.backward(dy_ok);
        opt.step(lin.getParametersAndGradients(), 1.0f);
        engine.executeGraph();
        engine.waitIdle();
        (void)opt.consumeGpuOverflowDetected();

        const auto w_before_nan = lin.getWeights().getData();
        Tensor dy_nan(Shape{16, 16}, std::vector<float>(256, std::numeric_limits<float>::quiet_NaN()), Execution_Target::VULKAN_GPU);
        lin.forward(x);
        lin.backward(dy_nan);
        opt.step(lin.getParametersAndGradients(), 1.0f);
        engine.executeGraph();
        engine.waitIdle();

        const bool fused_overflow = opt.consumeGpuOverflowDetected();
        const auto w_after_nan = lin.getWeights().getData();

        if (!fused_overflow)
        {
            return failStep("Conflict2 Fused GEMM+Adam did not report GPU overflow_detected");
        }
        for (size_t i = 0; i < w_before_nan.size(); ++i)
        {
            if (!nearlyEqual(w_before_nan[i], w_after_nan[i], 1e-6f))
            {
                return failStep("Conflict2 Fused GEMM+Adam drifted weight on NaN gradient");
            }
        }
    }

    {
        Tensor a(Shape{4, 4}, std::vector<float>(16, 1.0f), Execution_Target::VULKAN_GPU);
        Tensor b(Shape{4, 4}, std::vector<float>(16, 2.0f), Execution_Target::VULKAN_GPU);
        Tensor c(Execution_Target::VULKAN_GPU);
        Tensor t_fill(Shape{8}, std::vector<float>(8, 9.0f), Execution_Target::VULKAN_GPU);
        Tensor t_zero(Shape{8}, std::vector<float>(8, 7.0f), Execution_Target::VULKAN_GPU);

        a.matmul(b, c);
        const size_t nodes_before = engine.getCurrentGraph().getNodeCount();
        if (nodes_before == 0)
        {
            return failStep("Conflict3 setup matmul did not add node to current_graph");
        }
        t_fill.fill(3.25f);
        t_zero.zero();
        const size_t nodes_after = engine.getCurrentGraph().getNodeCount();
        if (nodes_after < nodes_before + 2)
        {
            return failStep("Conflict3 in-graph fill/zero flushed or failed to append compute nodes");
        }
        engine.executeGraph();
        engine.waitIdle();
        const auto vf = t_fill.getData();
        const auto vz = t_zero.getData();
        for (size_t i = 0; i < 8; ++i)
        {
            if (!nearlyEqual(vf[i], 3.25f, 1e-5f) || !nearlyEqual(vz[i], 0.0f, 1e-6f))
            {
                return failStep("Conflict3 in-graph fill/zero output value mismatch");
            }
        }
    }

    {
        Res_Net_Block_2d_Layer res(Execution_Target::CPU);
        auto &drop_res = res.addMainLayer<Dropout_Layer>(0.2f, Execution_Target::CPU);
        drop_res.setTrainingMode(true);
        if (res.supportsStaticGraph())
        {
            return failStep("Conflict4 Res_Net_Block_2d_Layer with training Dropout should disable static graph");
        }
        drop_res.setTrainingMode(false);
        if (!res.supportsStaticGraph())
        {
            return failStep("Conflict4 Res_Net_Block_2d_Layer with eval Dropout should support static graph");
        }
    }

    {
        const bool prev_static = engine.isStaticGraphEnabled();
        engine.enableStaticGraph(true);

        Neural_Network net(Execution_Target::VULKAN_GPU);
        auto &lin = net.addLayer<Linear_Layer>(4, 4, Execution_Target::VULKAN_GPU);
        net.setCostFunction(std::make_unique<Huber_Cost>(1.0f, Execution_Target::VULKAN_GPU));
        auto opt_ptr = std::make_unique<Adam_Optimizer>(0.1f, 0.9f, 0.999f, 1e-8f, 0.0f, 0.0f);
        Adam_Optimizer *raw_opt = opt_ptr.get();
        net.setOptimizer(std::move(opt_ptr));

        Tensor x_zero(Shape{2, 4}, std::vector<float>(8, 0.0f), Execution_Target::VULKAN_GPU);
        Tensor y_zero(Shape{2, 4}, std::vector<float>(8, 0.0f), Execution_Target::VULKAN_GPU);
        lin.setWeights(Tensor(Shape{4, 4}, std::vector<float>(16, 1.0f), Execution_Target::VULKAN_GPU));
        lin.setBiases(Tensor(Shape{1, 4}, std::vector<float>(4, 0.0f), Execution_Target::VULKAN_GPU));

        net.trainStep(x_zero, y_zero);
        net.trainStep(x_zero, y_zero);
        engine.waitIdle();
        const auto w_no_decay = lin.getWeights().getData();
        if (!nearlyEqual(w_no_decay[0], 1.0f, 1e-4f))
        {
            engine.enableStaticGraph(prev_static);
            return failStep("Conflict5 baseline zero-grad zero-decay static step altered weight");
        }

        const uint64_t gen_before = raw_opt->getConfigGeneration();
        raw_opt->setWeightDecay(0.5f);
        if (raw_opt->getConfigGeneration() == gen_before)
        {
            engine.enableStaticGraph(prev_static);
            return failStep("Conflict5 Adam_Optimizer::setWeightDecay did not bump config_generation");
        }
        net.trainStep(x_zero, y_zero);
        engine.waitIdle();
        const auto w_with_decay = lin.getWeights().getData();
        engine.enableStaticGraph(prev_static);
        if (!(w_with_decay[0] < 0.98f))
        {
            return failStep("Conflict5 Static Graph Replay ignored updated weight_decay push constant");
        }
    }

    {
        Tensor m_in(Shape{2, 2}, {1.0f, 2.0f, 3.0f, 4.0f}, Execution_Target::VULKAN_GPU);
        Tensor m_ref(Execution_Target::VULKAN_GPU);
        m_in.matmul(m_in, m_ref);
        Tensor m_alias = m_in;
        m_alias.matmul(m_alias, m_alias);
        flushGpuEngine(true);
        if (!verifyTensorsClose(m_ref, m_alias, 1e-5f))
        {
            return failStep("P2 H11 self-aliased matmul output mismatch");
        }
    }

    if (engine.getContext().isFloat16Enabled())
    {
        Tensor base(Shape{2, 4}, std::vector<float>{1.0f, 2.0f, 3.0f, 4.0f, 5.0f, 6.0f, 7.0f, 8.0f}, Execution_Target::VULKAN_GPU);
        base.prewarmFp16Cache();
        auto gpu_base = std::dynamic_pointer_cast<Gpu_Tensor_Impl>(base.getImplementation());
        if (!gpu_base)
        {
            return failStep("P2 H15 failed to retrieve Gpu_Tensor_Impl");
        }

        Tensor patch(Shape{1, 4}, std::vector<float>{10.0f, 20.0f, 30.0f, 40.0f}, Execution_Target::VULKAN_GPU);
        base.updateSlice(0, 1, patch);
        flushGpuEngine(true);

        std::shared_ptr<gpu::vector> shadow_a;
        std::shared_ptr<gpu::vector> shadow_b;
        std::thread t1([&]() { shadow_a = gpu_base->getEffectiveFp16Storage(); });
        std::thread t2([&]() { shadow_b = gpu_base->getEffectiveFp16Storage(); });
        t1.join();
        t2.join();
        flushGpuEngine(true);
        if (!shadow_a || !shadow_b || shadow_a.get() != shadow_b.get())
        {
            return failStep("P2 H15 concurrent getEffectiveFp16Storage did not return shared shadow storage");
        }
        std::vector<float> fp16_vals;
        shadow_a->downloadData(fp16_vals);
        if (fp16_vals.size() != 8 || !nearlyEqual(fp16_vals[4], 10.0f, 1e-2f) || !nearlyEqual(fp16_vals[7], 40.0f, 1e-2f))
        {
            return failStep("P2 H15 FP16 shadow cache held stale data after updateSlice");
        }
    }

    {
        const std::vector<float> a_vals = generateRandomVector(24, -1.0f, 1.0f, 77);
        const std::vector<float> b_vals = generateRandomVector(16, -1.0f, 1.0f, 88);
        const std::vector<float> c_vals = generateRandomVector(4, -0.5f, 0.5f, 99);

        Tensor a_cpu(Shape{1, 3, 2, 4}, a_vals, Execution_Target::CPU);
        Tensor b_cpu(Shape{2, 1, 4, 2}, b_vals, Execution_Target::CPU);
        Tensor bias_cpu(Shape{1, 2}, c_vals.data() ? std::vector<float>{c_vals[0], c_vals[1]} : std::vector<float>{0.0f, 0.0f}, Execution_Target::CPU);
        Tensor out_cpu(Execution_Target::CPU);
        Tensor out_add_cpu(Execution_Target::CPU);
        a_cpu.matmul(b_cpu, out_cpu);
        a_cpu.matmulAdd(b_cpu, bias_cpu, out_add_cpu);

        Tensor a_gpu(Shape{1, 3, 2, 4}, a_vals, Execution_Target::VULKAN_GPU);
        Tensor b_gpu(Shape{2, 1, 4, 2}, b_vals, Execution_Target::VULKAN_GPU);
        Tensor bias_gpu(Shape{1, 2}, std::vector<float>{c_vals[0], c_vals[1]}, Execution_Target::VULKAN_GPU);
        Tensor out_gpu(Execution_Target::VULKAN_GPU);
        Tensor out_add_gpu(Execution_Target::VULKAN_GPU);
        a_gpu.matmul(b_gpu, out_gpu);
        a_gpu.matmulAdd(b_gpu, bias_gpu, out_add_gpu);
        flushGpuEngine(true);

        const float m12_tol = engine.isCooperativeMatrixEnabled() ? 5e-3f : 1e-4f;
        if (out_cpu.getShape() != Shape{2, 3, 2, 2} ||
            out_gpu.getShape() != Shape{2, 3, 2, 2} ||
            out_add_gpu.getShape() != Shape{2, 3, 2, 2} ||
            !verifyTensorsClose(out_cpu, out_gpu, m12_tol) ||
            !verifyTensorsClose(out_add_cpu, out_add_gpu, m12_tol))
        {
            return failStep("P2 M12 4D broadcast matmul/matmulAdd CPU/GPU parity mismatch");
        }
    }

    return true;
}

void runRegressionsW6W7Suite(Test_Result_Counter &counter)
{
    counter.record("  Wave 6 Regression Suite:           ", testWave6Regressions());
    counter.record("  Wave 7 Deferred Regression Suite:  ", testWave7DeferredRegressions());
    counter.record("  Group 3 Engine Optimization (CPU): ", testGroup3EngineOptimizations(Execution_Target::CPU));
    counter.record("  Group 3 Engine Optimization (GPU): ", testGroup3EngineOptimizations(Execution_Target::VULKAN_GPU));
    counter.record("  Group 4 GPU Timestamp Profiling:   ", testGroup4GpuTimestampProfiling());
    counter.record("  Conflict Resolutions Suite:        ", testConflictResolutions());
}
