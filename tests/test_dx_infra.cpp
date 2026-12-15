#include "helper/vulkan_ml.h"
#ifdef VULKAN_H_
#error "helper/vulkan_ml.h leaked <vulkan/vulkan.h>"
#endif
#include "test_common.h"
#include "engine/pipeline_cache_manager.h"
#include "helper/resource_path.h"

bool testDxAndLoggerSuite()
{
    auto failStep = [](const char *msg) -> bool
    {
        return failTestStep("DX", msg);
    };
    namespace fs = std::filesystem;
    const fs::path temp_root = fs::path("temp") / "test_dx_suite";
    Scoped_Temp_File_Guard temp_cleanup({}, {temp_root});
    temp_cleanup.clean();

    {
        Scoped_Logger_Guard log_cfg_guard(true);

        Log_Level parsed_lvl = Log_Level::LOG_INFO;
        if (!Logger::parseLevel("debug", parsed_lvl) || parsed_lvl != Log_Level::LOG_DEBUG)
            return failStep("DX Logger::parseLevel debug");
        if (!Logger::parseLevel("warn", parsed_lvl) || parsed_lvl != Log_Level::LOG_WARNING)
            return failStep("DX Logger::parseLevel warn");
        Log_Color_Mode parsed_color = Log_Color_Mode::AUTO;
        if (!Logger::parseColorMode("never", parsed_color) || parsed_color != Log_Color_Mode::NEVER)
            return failStep("DX Logger::parseColorMode never");

        const Log_Feature masked = Logger::parseFeatureMask("ALL,-GRAPH_RECORDING", Log_Feature::NONE);
        if ((masked & Log_Feature::STATIC_GRAPH) == Log_Feature::NONE ||
            (masked & Log_Feature::GRAPH_RECORDING) != Log_Feature::NONE)
        {
            return failStep("DX Logger::parseFeatureMask +/- modifiers");
        }

        Logger_Config log_cfg = Logger::getConfig();
        log_cfg.enable_logging = true;
        log_cfg.min_level = Log_Level::LOG_WARNING;
        log_cfg.console_enabled = true;
        log_cfg.console_min_level = Log_Level::LOG_ERROR;
        log_cfg.file_enabled = false;
        log_cfg.file_min_level = Log_Level::LOG_DEBUG;
        log_cfg.color_mode = Log_Color_Mode::NEVER;
        log_cfg.quiet_mode = true;
        log_cfg.errors_to_stderr = false;
        log_cfg.filter_info_by_feature = true;
        log_cfg.include_timestamp_ms = true;
        log_cfg.include_thread_id = true;
        log_cfg.include_source_location = true;
        log_cfg.active_features = Log_Feature::STATIC_GRAPH | Log_Feature::CHECKPOINT_IO;
        Logger::configure(log_cfg);
        Logger_Config applied = Logger::getConfig();
        if (applied.min_level != Log_Level::LOG_WARNING ||
            applied.console_min_level != Log_Level::LOG_ERROR ||
            !applied.quiet_mode ||
            !applied.filter_info_by_feature ||
            !applied.include_timestamp_ms ||
            !applied.include_thread_id ||
            !applied.include_source_location ||
            applied.color_mode != Log_Color_Mode::NEVER ||
            (applied.active_features & Log_Feature::STATIC_GRAPH) == Log_Feature::NONE ||
            (applied.active_features & Log_Feature::CONV2D_COMPUTE) != Log_Feature::NONE)
        {
            return failStep("DX Logger::configure state mismatch");
        }

        if (cli::logFlagArity("--log-level") != 2 ||
            cli::logFlagArity("--no-color") != 1 ||
            cli::logFlagArity("--log-level=debug") != 1 ||
            cli::logFlagArity("--unknown-flag") != 0 ||
            !cli::isLogFlag("--log-features") ||
            cli::isLogFlag("--fp16") ||
            cli::deviceFlagArity("--gpu-index") != 2 ||
            cli::deviceFlagArity("--gpu-type=integrated") != 1 ||
            cli::executionFlagArity("--no-coop") != 1 ||
            !cli::isDeviceFlag("--staging-mb") ||
            !cli::isExecutionFlag("--fp16") ||
            !cli::isCoreFlag("--log-dir") ||
            !cli::isCoreFlag("--fp16") ||
            cli::isCoreFlag("--unknown-flag") ||
            cli::helpText().find("Logger Options:") == std::string::npos)
        {
            return failStep("DX cli flag arity/predicate mismatch");
        }

        const fs::path log_dir = temp_root / "logs";
        std::string arg0 = "test.exe";
        std::string arg1 = "--log-level";
        std::string arg2 = "debug";
        std::string arg3 = "--log-console-level";
        std::string arg4 = "error";
        std::string arg5 = "--log-file-level";
        std::string arg6 = "debug";
        std::string arg7 = "--log-features";
        std::string arg8 = "STATIC_GRAPH,CONV2D_COMPUTE,CHECKPOINT_IO";
        std::string arg9 = "--log-file";
        std::string arg10 = "--log-dir";
        std::string arg11 = log_dir.string();
        std::string arg12 = "--log-quiet";
        std::string arg13 = "--no-color";
        std::string arg14 = "--log-filter-info";
        std::string arg15 = "--gpu-type=integrated";
        std::string arg16 = "--gpu-index";
        std::string arg17 = "1";
        std::string arg18 = "--staging-mb=128";
        std::string arg19 = "--no-timeline-semaphore";
        std::string arg20 = "--no-push-descriptor";
        std::string arg21 = "--fp16";
        std::string arg22 = "--no-coop";
        std::string arg23 = "--gpu-profile";
        std::string arg24 = "--pipeline-cache-path=cache.bin";
        std::string arg25 = "--custom-arg";
        std::string arg26 = "foo";
        std::string arg27 = "--staging-mb=0";
        std::string arg28 = "--";
        std::string arg29 = "--log-quiet";
        char *cli_argv[] = {
            arg0.data(), arg1.data(), arg2.data(), arg3.data(), arg4.data(),
            arg5.data(), arg6.data(), arg7.data(), arg8.data(), arg9.data(),
            arg10.data(), arg11.data(), arg12.data(), arg13.data(), arg14.data(),
            arg15.data(), arg16.data(), arg17.data(), arg18.data(), arg19.data(),
            arg20.data(), arg21.data(), arg22.data(), arg23.data(), arg24.data(),
            arg25.data(), arg26.data(), arg27.data(), arg28.data(), arg29.data()
        };

        const Device_Init_Options prev_init_opts = device::getInitOptions();
        const cli::Parsed_Cli parsed = cli::parseAndInit(30, cli_argv, true);
        const Device_Init_Options dev_opts = device::getInitOptions();
        device::configureInit(prev_init_opts);

        if (parsed.remaining_args != std::vector<std::string>{"--custom-arg", "foo", "--log-quiet"} ||
            parsed.warnings.empty())
        {
            return failStep("DX cli::parse remaining_args or warnings mismatch");
        }
        if (dev_opts.preferred_device_type != "INTEGRATED_GPU" ||
            dev_opts.preferred_device_index != 1 ||
            dev_opts.staging_pool_mb != 128 ||
            dev_opts.enable_timeline_semaphore ||
            dev_opts.enable_push_descriptor ||
            dev_opts.pipeline_cache_path != "cache.bin")
        {
            return failStep("DX cli::parseAndInit Device_Init_Options mismatch");
        }
        if (!parsed.execution.fp16.value_or(false) ||
            parsed.execution.cooperative_matrix.value_or(true) ||
            !parsed.execution.gpu_profiling.value_or(false))
        {
            return failStep("DX cli::parse Model_Execution_Options mismatch");
        }

        Neural_Network cli_nn(Execution_Target::CPU);
        cli_nn.applyExecutionOptions(parsed.execution);
        if (!cli_nn.isMixedPrecisionEnabled() ||
            !cli_nn.getExecutionOptions().gpu_profiling.value_or(false) ||
            cli_nn.getExecutionOptions().cooperative_matrix.value_or(true))
        {
            return failStep("DX Neural_Network::applyExecutionOptions mismatch");
        }

        Logger_Config cli_cfg = Logger::getConfig();
        if (cli_cfg.min_level != Log_Level::LOG_DEBUG ||
            cli_cfg.console_min_level != Log_Level::LOG_ERROR ||
            cli_cfg.file_min_level != Log_Level::LOG_DEBUG ||
            !cli_cfg.file_enabled ||
            !cli_cfg.quiet_mode ||
            cli_cfg.color_mode != Log_Color_Mode::NEVER ||
            !cli_cfg.filter_info_by_feature ||
            (cli_cfg.active_features & Log_Feature::CONV2D_COMPUTE) == Log_Feature::NONE)
        {
            return failStep("DX cli::parseAndInit logging config mismatch");
        }

        int side_effect = 0;
        Logger::setMinLogLevel(Log_Level::LOG_WARNING);
        VML_LOG_DEBUG(Log_Feature::STATIC_GRAPH, "Skipped counter={}", ++side_effect);
        if (side_effect != 0)
        {
            return failStep("DX VML_LOG_DEBUG did not short-circuit argument evaluation");
        }

        Logger::setMinLogLevel(Log_Level::LOG_DEBUG);
        VML_LOG_DEBUG(Log_Feature::STATIC_GRAPH, "DX log separation marker {}", 42);
        Logger::flush();
        const std::string written_log_path = Logger::getCurrentLogFilepath();
        Logger::enableFileLogging(false);
        if (written_log_path.empty() || !fs::exists(written_log_path))
        {
            return failStep("DX Logger did not create log file in configured directory");
        }
        std::ifstream ifs(written_log_path);
        std::string log_contents((std::istreambuf_iterator<char>(ifs)), std::istreambuf_iterator<char>());
        if (log_contents.find("DX log separation marker 42") == std::string::npos ||
            log_contents.find("\033[") != std::string::npos)
        {
            return failStep("DX Logger log file missing expected content or contained ANSI escapes");
        }
    }

    {
        Scoped_Engine_Flags_Guard flags_guard;

        const Device_Info info = device::queryInfo();
        if (info.device_name.empty())
        {
            return failStep("DX device::queryInfo device_name empty");
        }

        Neural_Network net_a(Execution_Target::VULKAN_GPU);
        net_a.addLayer<Linear_Layer>(2, 2);
        net_a.withStaticGraph(true).withSingleSubmit(true).withFusedGemmAdam(false);

        Neural_Network net_b(Execution_Target::VULKAN_GPU);
        net_b.addLayer<Linear_Layer>(2, 2);
        net_b.withStaticGraph(false).withSingleSubmit(false).withFusedGemmAdam(true);

        Tensor in_a(1, 2, std::vector<float>{1.0f, 2.0f}, Execution_Target::VULKAN_GPU);
        Tensor in_b(1, 2, std::vector<float>{0.5f, -0.5f}, Execution_Target::VULKAN_GPU);

        (void)net_a.predict(in_a);
        auto &engine = Execution_Engine::getInstance();
        if (!engine.isStaticGraphEnabled() || !engine.isSingleSubmitEnabled() || engine.isFusedGemmAdamEnabled())
        {
            return failStep("DX multi-model sync failed after net_a");
        }

        (void)net_b.predict(in_b);
        if (engine.isStaticGraphEnabled() || engine.isSingleSubmitEnabled() || !engine.isFusedGemmAdamEnabled())
        {
            return failStep("DX multi-model sync failed after net_b");
        }

        (void)net_a.predict(in_a);
        if (!net_a.isStaticGraphEnabled() || net_b.isStaticGraphEnabled() ||
            !engine.isStaticGraphEnabled() || !engine.isSingleSubmitEnabled() || engine.isFusedGemmAdamEnabled())
        {
            return failStep("DX multi-model interleaved isolation failed");
        }
    }

    {
        Neural_Network nn;
        nn.withTarget(Execution_Target::CPU)
          .withStepLrPerBatch(true);
        nn.addLayer<Linear_Layer>(2, 4, Execution_Target::CPU);
        nn.addLayer<Relu_Layer>(Execution_Target::CPU);
        nn.addLayer<Linear_Layer>(4, 1, Execution_Target::CPU);
        nn.setCostFunction<Huber_Cost>(1.0f, Execution_Target::CPU);
        nn.setLearningRate<Cosine_Annealing>(0.01f, 0.01f, 10);
        nn.setOptimizer<Adam_Optimizer>(nn.getLearningRate());

        struct Inline_Test_Pipeline final : public Async_Data_Pipeline
        {
            size_t batch_count = 4;
            explicit Inline_Test_Pipeline(Execution_Target target) : Async_Data_Pipeline(target) {}
            ~Inline_Test_Pipeline() override { stop(); }
            void prepareBatchHost(size_t, std::vector<float> &output_inputs, std::vector<float> &output_targets) override
            {
                output_inputs = {1.0f, 0.5f, 0.25f, 1.0f};
                output_targets = {1.5f, 1.25f};
            }
            size_t getBatchSize() const override { return batch_count; }
        };
        Inline_Test_Pipeline pipeline(Execution_Target::CPU);
        pipeline.initializeBuffers(2, 2, 1, Execution_Target::CPU);

        size_t step_cb_count = 0;
        size_t epoch_cb_count = 0;
        Fit_Config fcfg;
        fcfg.epochs = 3;
        fcfg.steps_per_epoch = 4;
        fcfg.batch_size = 2;
        fcfg.input_dim = 2;
        fcfg.output_dim = 1;
        fcfg.compute_step_loss = true;

        Fit_Callbacks fcbs;
        fcbs.on_step = [&](const Fit_Progress &p)
        {
            if (std::isfinite(p.batch_loss))
            {
                ++step_cb_count;
            }
        };
        fcbs.on_epoch_end = [&](const Fit_Progress &)
        {
            ++epoch_cb_count;
        };
        fcbs.should_stop = [](const Fit_Progress &p)
        {
            return (p.epoch == 1 && p.step >= 2);
        };

        nn.fit(pipeline, fcfg, fcbs);
        if (epoch_cb_count != 2 || step_cb_count != 6)
        {
            return failStep("DX Neural_Network::fit Fit_Callbacks / should_stop mismatch");
        }

        nn.setTrainingMode(true);
        Tensor sample_in(1, 2, std::vector<float>{1.0f, 0.5f}, Execution_Target::CPU);
        std::vector<float> pred = nn.predictData(sample_in);
        if (pred.size() != 1 || !std::isfinite(pred[0]) || !nn.isTrainingMode())
        {
            return failStep("DX Neural_Network::predictData output or training-mode restore mismatch");
        }
    }

    return true;
}

bool testVramEmptyChunkReclamation()
{
    Execution_Engine &engine = Execution_Engine::getInstance();
    engine.waitIdle();
    Vulkan_Sub_Allocator &allocator = engine.getContext().getAllocator();

    device::reclaimEmptyVram(false);
    const Allocator_Stats baseline = allocator.getStats();
    if (baseline.empty_chunk_count != 0)
    {
        return false;
    }

    const VkDeviceSize oversized_bytes = allocator.getDefaultChunkSize() + 4096;
    VkMemoryRequirements req{
        .size = oversized_bytes,
        .alignment = 256,
        .memoryTypeBits = 0xFFFFFFFF};
    Memory_Allocation oversized_alloc = allocator.allocate(req, VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT);
    if (oversized_alloc.memory == VK_NULL_HANDLE)
    {
        return false;
    }
    const Allocator_Stats during = allocator.getStats();
    if (during.active_chunk_count < baseline.active_chunk_count + 1)
    {
        allocator.free(oversized_alloc);
        return false;
    }
    allocator.free(oversized_alloc);

    const Allocator_Stats after_free = allocator.getStats();
    const Device_Info dev_info = device::queryInfo();
    return (after_free.empty_chunk_count == 0) &&
           (after_free.reclaimed_chunk_count >= baseline.reclaimed_chunk_count + 1) &&
           (after_free.reclaimed_bytes >= baseline.reclaimed_bytes + oversized_bytes) &&
           (dev_info.empty_vram_chunk_count == 0) &&
           (dev_info.active_vram_chunk_count == after_free.active_chunk_count);
}

bool testResourcePathResolver()
{
    namespace fs = std::filesystem;

    const std::string exe_dir = Resource_Path::getExecutableDirectory();
    const std::string project_root = Resource_Path::getProjectRootDirectory();
    const std::string shader_dir = Resource_Path::resolveDirectory(
        "compute_shader/spv", "VULKANML_SHADER_DIR", "compute_shader/spv");
    const std::string dict_file = Resource_Path::resolveFile(
        "compute_shader/shader_dictionary.json", "VULKANML_SHADER_DICTIONARY", "compute_shader/shader_dictionary.json");
    const std::string fallback_dir = Resource_Path::resolveDirectory(
        "", nullptr, "compute_shader/spv");
    const std::string missing_file = Resource_Path::resolveFile(
        "nonexistent_file_xyz_test.json", nullptr, "compute_shader/shader_dictionary.json");
    const std::string writable_tmp = Resource_Path::resolveWritableDirectory(
        "temp", "VULKANML_PIPELINE_CACHE_DIR", "temp");

    std::error_code ec;
    if (exe_dir.empty() || !fs::is_directory(exe_dir, ec) ||
        project_root.empty() || !fs::is_directory(project_root, ec) ||
        !fs::is_regular_file(fs::path(project_root) / "compute_shader" / "shader_dictionary.json", ec) ||
        shader_dir.empty() || !fs::is_directory(shader_dir, ec) ||
        dict_file.empty() || !fs::is_regular_file(dict_file, ec) ||
        fallback_dir.empty() || !fs::is_directory(fallback_dir, ec) ||
        fs::exists(missing_file, ec) ||
        writable_tmp.empty())
    {
        return false;
    }

    struct ScopedCwdGuard
    {
        fs::path original = fs::current_path();
        ~ScopedCwdGuard() noexcept
        {
            std::error_code restore_ec;
            if (!original.empty())
            {
                fs::current_path(original, restore_ec);
            }
        }
    } cwd_guard;

    fs::current_path(exe_dir, ec);
    if (ec)
    {
        return false;
    }
    const std::string out_chexpert = Resource_Path::resolveWritableDirectory("output/chexpert");
    const fs::path expected_out = fs::weakly_canonical(fs::path(project_root) / "output" / "chexpert", ec);
    const fs::path actual_out = fs::weakly_canonical(fs::path(out_chexpert), ec);
    if (expected_out.empty() || actual_out != expected_out)
    {
        return false;
    }
    if (!Resource_Path::ensureProjectRootWorkingDirectory())
    {
        return false;
    }
    const fs::path anchored_cwd = fs::weakly_canonical(fs::current_path(ec), ec);
    const fs::path expected_root = fs::weakly_canonical(fs::path(project_root), ec);
    return !ec && anchored_cwd == expected_root;
}

bool testUnifiedDeviceKeyedPipelineCache()
{
    auto &engine = Execution_Engine::getInstance();
    const std::string keyed_path = Pipeline_Cache_Manager::buildDeviceKeyedCachePath(engine.getContext(), "");
    const std::string explicit_path = Pipeline_Cache_Manager::buildDeviceKeyedCachePath(engine.getContext(), "temp/custom_test.bin");
    if (keyed_path.find("pipeline_cache_") == std::string::npos ||
        !keyed_path.ends_with(".bin") ||
        keyed_path == "pipeline_cache.bin" ||
        explicit_path != "temp/custom_test.bin")
    {
        return false;
    }

    VkPipeline relu_pipe = engine.getNetwork().getPipeline(Compute_Pipeline::RELU);
    if (relu_pipe == VK_NULL_HANDLE)
    {
        return false;
    }

    auto &cache_mgr = engine.getPipelineCacheManager();
    cache_mgr.savePipelineCache();
    const std::string active_cache_path = cache_mgr.getCacheFilePath();
    std::error_code ec;
    return !active_cache_path.empty() &&
           std::filesystem::is_regular_file(active_cache_path, ec) &&
           std::filesystem::file_size(active_cache_path, ec) > 0;
}

bool testDefaultExecutionTarget()
{
    struct DefaultTargetGuard
    {
        Execution_Target prev = Tensor::getDefaultExecutionTarget();
        ~DefaultTargetGuard() noexcept
        {
            try
            {
                Tensor::setDefaultExecutionTarget(prev);
            }
            catch (...)
            {
            }
        }
    } guard;

    Tensor::setDefaultExecutionTarget(Execution_Target::CPU);
    if (Tensor::getDefaultExecutionTarget() != Execution_Target::CPU)
    {
        return false;
    }
    {
        Tensor cpu_t;
        Linear_Layer cpu_def;
        Linear_Layer cpu_fc(4, 2);
        Neural_Network cpu_nn;
        if (cpu_t.getExecutionTarget() != Execution_Target::CPU ||
            cpu_def.getExecutionTarget() != Execution_Target::CPU ||
            cpu_fc.getExecutionTarget() != Execution_Target::CPU ||
            cpu_nn.getExecutionTarget() != Execution_Target::CPU)
        {
            return false;
        }
    }

    if (device::isGpuAvailable())
    {
        Tensor::setDefaultExecutionTarget(Execution_Target::VULKAN_GPU);
        if (Tensor::getDefaultExecutionTarget() != Execution_Target::VULKAN_GPU)
        {
            return false;
        }
        Tensor gpu_t;
        Linear_Layer gpu_def;
        Linear_Layer gpu_fc(4, 2);
        Neural_Network gpu_nn;
        if (gpu_t.getExecutionTarget() != Execution_Target::VULKAN_GPU ||
            gpu_def.getExecutionTarget() != Execution_Target::VULKAN_GPU ||
            gpu_fc.getExecutionTarget() != Execution_Target::VULKAN_GPU ||
            gpu_nn.getExecutionTarget() != Execution_Target::VULKAN_GPU)
        {
            return false;
        }
    }

    Tensor::setDefaultExecutionTarget(Execution_Target::CPU);
    return Tensor().getExecutionTarget() == Execution_Target::CPU;
}

void runDxInfraSuite(Test_Result_Counter &counter)
{
    counter.record("  DX Facades & Logger Suite:         ", testDxAndLoggerSuite());
    counter.record("  VRAM Empty Chunk Reclamation:      ", testVramEmptyChunkReclamation());
    counter.record("  Resource Path Layered Resolver:    ", testResourcePathResolver());
    counter.record("  Device-Keyed Unified Pipe Cache:   ", testUnifiedDeviceKeyedPipelineCache());
    counter.record("  Default Execution Target Sync:     ", testDefaultExecutionTarget());
}
