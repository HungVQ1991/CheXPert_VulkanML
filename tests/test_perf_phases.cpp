#include "test_common.h"

bool testPhase1KernelOptimizations()
{
    auto failStep = [](const char *name) -> bool {
        return failTestStep("Phase1KernelOptimizations", name);
    };

    Execution_Engine &engine = Execution_Engine::getInstance();
    const bool prev_coop = engine.isCooperativeMatrixEnabled();
    Scoped_Coop_Mat_Guard coop_guard;

    {
        constexpr size_t N = 1539;
        std::vector<float> p_init(N), g_init(N), m_init(N, 0.0f), v_init(N, 0.0f);
        for (size_t i = 0; i < N; ++i)
        {
            p_init[i] = 0.25f * static_cast<float>(static_cast<int>(i % 11) - 5);
            g_init[i] = 0.04f * static_cast<float>(static_cast<int>((i * 5) % 13) - 6);
        }

        for (bool use_fp16 : {false, true})
        {
            engine.setCooperativeMatrixEnabled(use_fp16 ? prev_coop : false);
            Tensor p_cpu(Shape{1, N}, p_init, Execution_Target::CPU);
            Tensor g_cpu(Shape{1, N}, g_init, Execution_Target::CPU);
            Tensor m_cpu(Shape{1, N}, m_init, Execution_Target::CPU);
            Tensor v_cpu(Shape{1, N}, v_init, Execution_Target::CPU);
            ops::optimizer::adamStep(p_cpu, g_cpu, m_cpu, v_cpu, 1e-2f, 0.9f, 0.999f, 1e-8f, 3, 1.0f, 1.0f, 0.01f);

            Tensor p_gpu(Shape{1, N}, p_init, Execution_Target::VULKAN_GPU);
            Tensor g_gpu(Shape{1, N}, g_init, Execution_Target::VULKAN_GPU);
            Tensor m_gpu(Shape{1, N}, m_init, Execution_Target::VULKAN_GPU);
            Tensor v_gpu(Shape{1, N}, v_init, Execution_Target::VULKAN_GPU);
            ops::optimizer::adamStep(p_gpu, g_gpu, m_gpu, v_gpu, 1e-2f, 0.9f, 0.999f, 1e-8f, 3, 1.0f, 1.0f, 0.01f);
            flushGpuEngine(true);

            if (!verifyMatrix(p_gpu, p_cpu.getData(), 1e-4f))
            {
                return failStep(use_fp16 ? "Phase1 AdamW FP16 boundary parity mismatch" : "Phase1 AdamW FP32 boundary parity mismatch");
            }
        }

        engine.setCooperativeMatrixEnabled(prev_coop);
        std::vector<float> g_ovf = g_init;
        g_ovf[257] = std::numeric_limits<float>::infinity();
        Tensor p_gpu(Shape{1, N}, p_init, Execution_Target::VULKAN_GPU);
        Tensor g_gpu(Shape{1, N}, g_ovf, Execution_Target::VULKAN_GPU);
        Adam_Optimizer opt_ovf(1e-2f, 0.9f, 0.999f, 1e-8f, 1.0f, 0.0f);
        opt_ovf.step({{&p_gpu, &g_gpu}}, 1.0f);
        engine.executeGraph();
        engine.waitIdle();
        if (!opt_ovf.consumeGpuOverflowDetected())
        {
            return failStep("Phase1 AdamW single-element overflow flag not set");
        }
        const auto p_after = p_gpu.getData();
        if (!nearlyEqual(p_after[257], p_init[257], 1e-6f))
        {
            return failStep("Phase1 AdamW overflowed element was modified");
        }
        if (nearlyEqual(p_after[1], p_init[1], 1e-6f) || nearlyEqual(p_after[513], p_init[513], 1e-6f))
        {
            return failStep("Phase1 AdamW finite sibling elements were not updated");
        }
    }

    return true;
}

bool testPhaseBCoopMatGemm()
{
    auto failStep = [](const char *name) -> bool {
        return failTestStep("PhaseBCoopMatGemm", name);
    };

    Execution_Engine &engine = Execution_Engine::getInstance();
    if (!engine.isCooperativeMatrixSupported())
    {
        return true;
    }

    Scoped_Engine_Flags_Guard guard;
    engine.setCooperativeMatrixEnabled(true);

    struct GemmCase { size_t M; size_t K; size_t N; float tol_fp16; };
    const GemmCase cases[] = {
        {128, 256, 192, 6e-2f},
        {130, 128, 128, 5e-2f},
        {67,  71,  73,  5e-2f},
        {5,   7,   9,   2e-2f}
    };

    for (const auto &gc : cases)
    {
        std::vector<float> x_vals(gc.M * gc.K);
        std::vector<float> w_vals(gc.K * gc.N);
        std::vector<float> b1_vals(gc.N);
        std::vector<float> b2_vals(gc.M * gc.N);
        std::vector<float> dy_vals(gc.M * gc.N);

        for (size_t i = 0; i < x_vals.size(); ++i)
            x_vals[i] = 0.04f * static_cast<float>(static_cast<int>(i % 13) - 6);
        for (size_t i = 0; i < w_vals.size(); ++i)
            w_vals[i] = 0.03f * static_cast<float>(static_cast<int>((i * 5) % 11) - 5);
        for (size_t i = 0; i < b1_vals.size(); ++i)
            b1_vals[i] = 0.02f * static_cast<float>(static_cast<int>(i % 9) - 4);
        for (size_t i = 0; i < b2_vals.size(); ++i)
            b2_vals[i] = 0.015f * static_cast<float>(static_cast<int>((i * 3) % 7) - 3);
        for (size_t i = 0; i < dy_vals.size(); ++i)
            dy_vals[i] = 0.035f * static_cast<float>(static_cast<int>((i * 7) % 15) - 7);

        Tensor x_cpu(Shape{gc.M, gc.K}, x_vals, Execution_Target::CPU);
        Tensor w_cpu(Shape{gc.K, gc.N}, w_vals, Execution_Target::CPU);
        Tensor b1_cpu(Shape{1, gc.N}, b1_vals, Execution_Target::CPU);
        Tensor b2_cpu(Shape{gc.M, gc.N}, b2_vals, Execution_Target::CPU);
        Tensor dy_cpu(Shape{gc.M, gc.N}, dy_vals, Execution_Target::CPU);

        Tensor mm_cpu(Execution_Target::CPU);
        x_cpu.matmul(w_cpu, mm_cpu);
        Tensor y1_cpu(Execution_Target::CPU), y2_cpu(Execution_Target::CPU);
        ops::linear::linearForward(x_cpu, w_cpu, b1_cpu, y1_cpu);
        y2_cpu = x_cpu.matmulAdd(w_cpu, b2_cpu);
        Tensor dx_cpu(Execution_Target::CPU), dw_cpu(Execution_Target::CPU), db_cpu(Execution_Target::CPU);
        ops::linear::linearBackwardInput(dy_cpu, w_cpu, dx_cpu);
        ops::linear::linearBackwardWeightBias(x_cpu, dy_cpu, dw_cpu, db_cpu, false);
        ops::linear::linearBackwardWeightBias(x_cpu, dy_cpu, dw_cpu, db_cpu, true);

        Tensor x16 = castTensorToFp16(Tensor(Shape{gc.M, gc.K}, x_vals, Execution_Target::VULKAN_GPU));
        Tensor w16 = castTensorToFp16(Tensor(Shape{gc.K, gc.N}, w_vals, Execution_Target::VULKAN_GPU));
        Tensor b1_16 = castTensorToFp16(Tensor(Shape{1, gc.N}, b1_vals, Execution_Target::VULKAN_GPU));
        Tensor b2_16 = castTensorToFp16(Tensor(Shape{gc.M, gc.N}, b2_vals, Execution_Target::VULKAN_GPU));
        Tensor dy16 = castTensorToFp16(Tensor(Shape{gc.M, gc.N}, dy_vals, Execution_Target::VULKAN_GPU));

        Tensor mm_gpu(Execution_Target::VULKAN_GPU);
        x16.matmul(w16, mm_gpu);
        Tensor y1_gpu(Execution_Target::VULKAN_GPU), y2_gpu(Execution_Target::VULKAN_GPU);
        ops::linear::linearForward(x16, w16, b1_16, y1_gpu);
        y2_gpu = x16.matmulAdd(w16, b2_16);
        Tensor dx_gpu(Execution_Target::VULKAN_GPU), dw_gpu(Execution_Target::VULKAN_GPU), db_gpu(Execution_Target::VULKAN_GPU);
        ops::linear::linearBackwardInput(dy16, w16, dx_gpu);
        ops::linear::linearBackwardWeightBias(x16, dy16, dw_gpu, db_gpu, false);
        ops::linear::linearBackwardWeightBias(x16, dy16, dw_gpu, db_gpu, true);

        flushGpuEngine(true);

        if (gc.K % 8 == 0 && gc.N % 8 == 0)
        {
            if (!verifyMatrix(mm_gpu, mm_cpu.getData(), gc.tol_fp16))
            {
                return failStep("PhaseB 2D matmul CoopMat mismatch");
            }
        }
        if (!verifyMatrix(y1_gpu, y1_cpu.getData(), gc.tol_fp16))
        {
            return failStep("PhaseB linearForward 1D bias CoopMat mismatch");
        }
        if (!verifyMatrix(y2_gpu, y2_cpu.getData(), gc.tol_fp16))
        {
            return failStep("PhaseB matmulAdd 2D bias CoopMat mismatch");
        }
        if (!verifyMatrix(dx_gpu, dx_cpu.getData(), gc.tol_fp16))
        {
            return failStep("PhaseB linearBackwardInput CoopMat mismatch");
        }
        if (!verifyMatrix(dw_gpu, dw_cpu.getData(), gc.tol_fp16 * 2.0f))
        {
            return failStep("PhaseB linearBackwardWeightBias dW (accumulate=true) CoopMat mismatch");
        }
        if (!verifyMatrix(db_gpu, db_cpu.getData(), gc.tol_fp16 * 2.0f))
        {
            return failStep("PhaseB linearBackwardWeightBias dB (accumulate=true) CoopMat mismatch");
        }
    }

    {
        constexpr size_t B = 2, M = 70, K = 64, N = 72;
        std::vector<float> a_vals(B * M * K), w_vals(B * K * N), b1_vals(N), b3_vals(B * M * N);
        for (size_t i = 0; i < a_vals.size(); ++i) a_vals[i] = 0.03f * static_cast<float>(static_cast<int>(i % 11) - 5);
        for (size_t i = 0; i < w_vals.size(); ++i) w_vals[i] = 0.025f * static_cast<float>(static_cast<int>((i * 5) % 13) - 6);
        for (size_t i = 0; i < b1_vals.size(); ++i) b1_vals[i] = 0.04f * static_cast<float>(static_cast<int>(i % 7) - 3);
        for (size_t i = 0; i < b3_vals.size(); ++i) b3_vals[i] = 0.02f * static_cast<float>(static_cast<int>((i * 3) % 9) - 4);

        Tensor a_cpu(Shape{B, M, K}, a_vals, Execution_Target::CPU);
        Tensor w_cpu(Shape{B, K, N}, w_vals, Execution_Target::CPU);
        Tensor b1_cpu(Shape{1, N}, b1_vals, Execution_Target::CPU);
        Tensor b3_cpu(Shape{B, M, N}, b3_vals, Execution_Target::CPU);

        Tensor mm_cpu(Execution_Target::CPU);
        a_cpu.matmul(w_cpu, mm_cpu);
        Tensor y1_cpu = a_cpu.matmulAdd(w_cpu, b1_cpu);
        Tensor y3_cpu = a_cpu.matmulAdd(w_cpu, b3_cpu);

        Tensor a16 = castTensorToFp16(Tensor(Shape{B, M, K}, a_vals, Execution_Target::VULKAN_GPU));
        Tensor w16 = castTensorToFp16(Tensor(Shape{B, K, N}, w_vals, Execution_Target::VULKAN_GPU));
        Tensor b1_16 = castTensorToFp16(Tensor(Shape{1, N}, b1_vals, Execution_Target::VULKAN_GPU));
        Tensor b3_16 = castTensorToFp16(Tensor(Shape{B, M, N}, b3_vals, Execution_Target::VULKAN_GPU));

        Tensor mm_gpu(Execution_Target::VULKAN_GPU);
        a16.matmul(w16, mm_gpu);
        Tensor y1_gpu = a16.matmulAdd(w16, b1_16);
        Tensor y3_gpu = a16.matmulAdd(w16, b3_16);
        flushGpuEngine(true);

        if (!verifyMatrix(mm_gpu, mm_cpu.getData(), 5e-2f) ||
            !verifyMatrix(y1_gpu, y1_cpu.getData(), 5e-2f) ||
            !verifyMatrix(y3_gpu, y3_cpu.getData(), 5e-2f))
        {
            return failStep("PhaseB 3D Batched matmul/matmulAdd CoopMat mismatch");
        }
    }

    for (const auto &fc : {GemmCase{128, 128, 128, 2e-3f}, GemmCase{70, 67, 71, 2e-3f}})
    {
        std::vector<float> x_vals(fc.M * fc.K), dy_vals(fc.M * fc.N), w_vals(fc.K * fc.N), b_vals(fc.N);
        for (size_t i = 0; i < x_vals.size(); ++i) x_vals[i] = 0.05f * static_cast<float>(static_cast<int>(i % 9) - 4);
        for (size_t i = 0; i < dy_vals.size(); ++i) dy_vals[i] = 0.04f * static_cast<float>(static_cast<int>((i * 5) % 11) - 5);
        for (size_t i = 0; i < w_vals.size(); ++i) w_vals[i] = 0.1f * static_cast<float>(static_cast<int>((i * 3) % 7) - 3);
        for (size_t i = 0; i < b_vals.size(); ++i) b_vals[i] = 0.05f * static_cast<float>(static_cast<int>(i % 5) - 2);

        engine.enableFusedGemmAdam(false);
        Linear_Layer lin_ref(fc.K, fc.N, Execution_Target::VULKAN_GPU);
        lin_ref.setMixedPrecision(true);
        lin_ref.setWeights(Tensor(Shape{fc.K, fc.N}, w_vals, Execution_Target::VULKAN_GPU));
        lin_ref.setBiases(Tensor(Shape{1, fc.N}, b_vals, Execution_Target::VULKAN_GPU));
        Adam_Optimizer opt_ref(1e-2f, 0.9f, 0.999f, 1e-8f, 1.0f, 0.01f);
        Tensor x_ref(Shape{fc.M, fc.K}, x_vals, Execution_Target::VULKAN_GPU);
        Tensor dy_ref(Shape{fc.M, fc.N}, dy_vals, Execution_Target::VULKAN_GPU);
        lin_ref.forward(x_ref);
        lin_ref.backward(dy_ref);
        opt_ref.step(lin_ref.getParametersAndGradients(), 1.0f);
        flushGpuEngine(true);

        engine.enableFusedGemmAdam(true);
        Linear_Layer lin_fused(fc.K, fc.N, Execution_Target::VULKAN_GPU);
        lin_fused.setMixedPrecision(true);
        lin_fused.setWeights(Tensor(Shape{fc.K, fc.N}, w_vals, Execution_Target::VULKAN_GPU));
        lin_fused.setBiases(Tensor(Shape{1, fc.N}, b_vals, Execution_Target::VULKAN_GPU));
        Adam_Optimizer opt_fused(1e-2f, 0.9f, 0.999f, 1e-8f, 1.0f, 0.01f);
        Tensor x_fused(Shape{fc.M, fc.K}, x_vals, Execution_Target::VULKAN_GPU);
        Tensor dy_fused(Shape{fc.M, fc.N}, dy_vals, Execution_Target::VULKAN_GPU);
        lin_fused.forward(x_fused);
        lin_fused.backward(dy_fused);
        opt_fused.step(lin_fused.getParametersAndGradients(), 1.0f);
        flushGpuEngine(true);

        if (!verifyMatrix(lin_fused.getWeights(), lin_ref.getWeights().getData(), fc.tol_fp16) ||
            !verifyMatrix(lin_fused.getBiases(), lin_ref.getBiases().getData(), fc.tol_fp16))
        {
            return failStep("PhaseB Fused GEMM+AdamW parity vs unfused mismatch");
        }

        const auto w_before_nan = lin_fused.getWeights().getData();
        Tensor dy_nan(Shape{fc.M, fc.N}, std::vector<float>(fc.M * fc.N, std::numeric_limits<float>::quiet_NaN()), Execution_Target::VULKAN_GPU);
        lin_fused.forward(x_fused);
        lin_fused.backward(dy_nan);
        opt_fused.step(lin_fused.getParametersAndGradients(), 1.0f);
        flushGpuEngine(true);

        if (!opt_fused.consumeGpuOverflowDetected())
        {
            return failStep("PhaseB Fused GEMM+AdamW did not report GPU overflow_detected");
        }
        if (!verifyVectorsClose(w_before_nan, lin_fused.getWeights().getData(), 1e-6f))
        {
            return failStep("PhaseB Fused GEMM+AdamW drifted weight on NaN gradient");
        }
    }

    return true;
}

bool testPhaseDOptimizations()
{
    auto failStep = [](const char *name) -> bool {
        return failTestStep("PhaseDOptimizations", name);
    };

    Execution_Engine &engine = Execution_Engine::getInstance();
    if (!engine.isCooperativeMatrixSupported())
    {
        return true;
    }

    Scoped_Engine_Flags_Guard guard;
    struct AsyncStaticGuard
    {
        Execution_Engine &eng;
        bool async_l;
        ~AsyncStaticGuard()
        {
            eng.invalidateStaticGraph();
            eng.setAsyncLossEnabled(async_l);
        }
    } async_guard{engine, engine.isAsyncLossEnabled()};

    Scoped_Engine_Flags_Guard flags_guard;
    engine.invalidateStaticGraph();
    engine.setCooperativeMatrixEnabled(true);
    engine.enableFusedGemmAdam(false);
    engine.enableStaticGraph(false);

    {
        const std::vector<size_t> tail_sizes = {1, 3, 7, 13, 256, 259};
        for (size_t n : tail_sizes)
        {
            std::vector<float> p_vals(n), g_vals(n), m_vals(n), v_vals(n);
            for (size_t i = 0; i < n; ++i)
            {
                p_vals[i] = 0.05f * static_cast<float>(static_cast<int>(i % 11) - 5);
                g_vals[i] = 0.25f * static_cast<float>(static_cast<int>((i * 7 + 1) % 9) - 4);
                m_vals[i] = 0.01f * static_cast<float>(static_cast<int>(i % 5) - 2);
                v_vals[i] = 0.02f * static_cast<float>((i % 4) + 1);
            }

            Tensor p_cpu(Shape{1, n}, p_vals, Execution_Target::CPU);
            Tensor g_cpu(Shape{1, n}, g_vals, Execution_Target::CPU);
            Tensor m_cpu(Shape{1, n}, m_vals, Execution_Target::CPU);
            Tensor v_cpu(Shape{1, n}, v_vals, Execution_Target::CPU);
            ops::optimizer::adamStep(p_cpu, g_cpu, m_cpu, v_cpu, 1e-2f, 0.9f, 0.999f, 1e-8f, 3, 0.5f, 1.0f, 0.01f);

            Tensor p_gpu(Shape{1, n}, p_vals, Execution_Target::VULKAN_GPU);
            Tensor g_gpu(Shape{1, n}, g_vals, Execution_Target::VULKAN_GPU);
            Tensor m_gpu(Shape{1, n}, m_vals, Execution_Target::VULKAN_GPU);
            Tensor v_gpu(Shape{1, n}, v_vals, Execution_Target::VULKAN_GPU);
            p_gpu.prewarmFp16Cache();
            engine.executeGraph();

            ops::optimizer::adamStep(p_gpu, g_gpu, m_gpu, v_gpu, 1e-2f, 0.9f, 0.999f, 1e-8f, 3, 0.5f, 1.0f, 0.01f);
            flushGpuEngine(true);

            if (!verifyMatrix(p_gpu, p_cpu.getData(), 1e-4f) ||
                !verifyMatrix(m_gpu, m_cpu.getData(), 1e-4f) ||
                !verifyMatrix(v_gpu, v_cpu.getData(), 1e-4f))
            {
                return failStep("D1 vectorized adamStep CPU vs GPU parity mismatch");
            }
            const auto &p_gpu_impl = Gpu_Tensor_Impl::castToGpu(*p_gpu.getImplementation());
            if (!p_gpu_impl.getCachedFp16Storage() || p_gpu_impl.isFp16CacheDirty())
            {
                return failStep("D1 adamStep did not sync FP16 shadow cache");
            }
            std::vector<float> fp16_shadow(n, 0.0f);
            p_gpu_impl.getCachedFp16Storage()->downloadData(fp16_shadow);
            for (size_t i = 0; i < n; ++i)
            {
                if (!nearlyEqual(fp16_shadow[i], p_cpu.getData()[i], 2e-3f))
                {
                    return failStep("D1 adamStep FP16 shadow cache value mismatch");
                }
            }
        }

        const std::array<size_t, 4> m4_sizes = {13, 256, 7, 259};
        std::array<Tensor, 4> ps_cpu = {Tensor(Execution_Target::CPU), Tensor(Execution_Target::CPU), Tensor(Execution_Target::CPU), Tensor(Execution_Target::CPU)};
        std::array<Tensor, 4> gs_cpu = {Tensor(Execution_Target::CPU), Tensor(Execution_Target::CPU), Tensor(Execution_Target::CPU), Tensor(Execution_Target::CPU)};
        std::array<Tensor, 4> ms_cpu = {Tensor(Execution_Target::CPU), Tensor(Execution_Target::CPU), Tensor(Execution_Target::CPU), Tensor(Execution_Target::CPU)};
        std::array<Tensor, 4> vs_cpu = {Tensor(Execution_Target::CPU), Tensor(Execution_Target::CPU), Tensor(Execution_Target::CPU), Tensor(Execution_Target::CPU)};
        std::array<Tensor, 4> ps_gpu = {Tensor(Execution_Target::VULKAN_GPU), Tensor(Execution_Target::VULKAN_GPU), Tensor(Execution_Target::VULKAN_GPU), Tensor(Execution_Target::VULKAN_GPU)};
        std::array<Tensor, 4> gs_gpu = {Tensor(Execution_Target::VULKAN_GPU), Tensor(Execution_Target::VULKAN_GPU), Tensor(Execution_Target::VULKAN_GPU), Tensor(Execution_Target::VULKAN_GPU)};
        std::array<Tensor, 4> ms_gpu = {Tensor(Execution_Target::VULKAN_GPU), Tensor(Execution_Target::VULKAN_GPU), Tensor(Execution_Target::VULKAN_GPU), Tensor(Execution_Target::VULKAN_GPU)};
        std::array<Tensor, 4> vs_gpu = {Tensor(Execution_Target::VULKAN_GPU), Tensor(Execution_Target::VULKAN_GPU), Tensor(Execution_Target::VULKAN_GPU), Tensor(Execution_Target::VULKAN_GPU)};
        std::array<ops::optimizer::Adam_Multi_Item, 4> multi_items{};

        for (size_t s = 0; s < 4; ++s)
        {
            const size_t n = m4_sizes[s];
            std::vector<float> p_vals(n), g_vals(n), m_vals(n), v_vals(n);
            for (size_t i = 0; i < n; ++i)
            {
                p_vals[i] = 0.04f * static_cast<float>(static_cast<int>((i + s) % 9) - 4);
                g_vals[i] = 0.15f * static_cast<float>(static_cast<int>((i * 3 + s) % 7) - 3);
                m_vals[i] = 0.005f * static_cast<float>(static_cast<int>(i % 5) - 2);
                v_vals[i] = 0.01f * static_cast<float>((i % 3) + 1);
            }
            ps_cpu[s] = Tensor(Shape{1, n}, p_vals, Execution_Target::CPU);
            gs_cpu[s] = Tensor(Shape{1, n}, g_vals, Execution_Target::CPU);
            ms_cpu[s] = Tensor(Shape{1, n}, m_vals, Execution_Target::CPU);
            vs_cpu[s] = Tensor(Shape{1, n}, v_vals, Execution_Target::CPU);
            ops::optimizer::adamStep(ps_cpu[s], gs_cpu[s], ms_cpu[s], vs_cpu[s], 1e-2f, 0.9f, 0.999f, 1e-8f, 4, 0.5f, 1.0f, 0.02f);

            ps_gpu[s] = Tensor(Shape{1, n}, p_vals, Execution_Target::VULKAN_GPU);
            gs_gpu[s] = Tensor(Shape{1, n}, g_vals, Execution_Target::VULKAN_GPU);
            ms_gpu[s] = Tensor(Shape{1, n}, m_vals, Execution_Target::VULKAN_GPU);
            vs_gpu[s] = Tensor(Shape{1, n}, v_vals, Execution_Target::VULKAN_GPU);
            multi_items[s] = ops::optimizer::Adam_Multi_Item{&ps_gpu[s], &gs_gpu[s], &ms_gpu[s], &vs_gpu[s]};
        }

        const uint32_t frame = engine.getContext().getCurrentFrame();
        auto dyn_buf = engine.allocateDynamicOptimizerParamsBuffer(1e-2f, 1.0f / (1.0f - std::pow(0.9f, 4.0f)), 1.0f / std::sqrt(1.0f - std::pow(0.999f, 4.0f)), 1.0f, frame);
        ops::optimizer::adamStepMulti4Fp16(multi_items, 4, 1e-2f, 0.9f, 0.999f, 1e-8f, 4, 0.5f, 1.0f, 0.02f, dyn_buf);
        flushGpuEngine(true);

        for (size_t s = 0; s < 4; ++s)
        {
            if (!verifyMatrix(ps_gpu[s], ps_cpu[s].getData(), 1e-4f) ||
                !verifyMatrix(ms_gpu[s], ms_cpu[s].getData(), 1e-4f) ||
                !verifyMatrix(vs_gpu[s], vs_cpu[s].getData(), 1e-4f))
            {
                return failStep("D1 ADAM_UPDATE_MULTI4_FP16 parity mismatch");
            }
        }

        std::array<std::vector<float>, 4> before_nan;
        for (size_t s = 0; s < 4; ++s)
        {
            before_nan[s] = ps_gpu[s].getData();
        }
        std::vector<float> nan_grad(m4_sizes[2], 0.0f);
        nan_grad[m4_sizes[2] - 1] = std::numeric_limits<float>::quiet_NaN();
        gs_gpu[2].uploadData(nan_grad);
        const uint32_t nan_frame = engine.getContext().getCurrentFrame();
        auto nan_dyn = engine.allocateDynamicOptimizerParamsBuffer(1e-2f, 1.0f, 1.0f, 1.0f, nan_frame);
        ops::optimizer::adamStepMulti4Fp16(multi_items, 4, 1e-2f, 0.9f, 0.999f, 1e-8f, 5, 0.5f, 1.0f, 0.02f, nan_dyn);
        flushGpuEngine(true);

        if (!nan_dyn->isHostMapped())
        {
            return failStep("D1 MULTI4 dynamic buffer not host mapped");
        }
        Graph_Executor::Adam_Dynamic_Params snapshot{};
        std::memcpy(&snapshot, nan_dyn->getHostMappedPointer(), sizeof(snapshot));
        if (snapshot.overflow_detected == 0u)
        {
            return failStep("D1 MULTI4 did not set overflow_detected on NaN slot");
        }
        const std::vector<float> after_nan_2 = ps_gpu[2].getData();
        if (after_nan_2.size() != before_nan[2].size())
        {
            return failStep("D1 MULTI4 NaN slot size mismatch");
        }
        for (float v : after_nan_2)
        {
            if (!std::isfinite(v))
            {
                return failStep("D1 MULTI4 produced non-finite weight on partial-NaN slot");
            }
        }
        if (std::fabs(after_nan_2[m4_sizes[2] - 1] - before_nan[2][m4_sizes[2] - 1]) > 1e-6f)
        {
            return failStep("D1 MULTI4 modified weight at NaN element");
        }
        for (size_t s : {size_t{0}, size_t{1}, size_t{3}})
        {
            const std::vector<float> after_other = ps_gpu[s].getData();
            if (after_other.size() != m4_sizes[s])
            {
                return failStep("D1 MULTI4 non-NaN slot size mismatch");
            }
            for (float v : after_other)
            {
                if (!std::isfinite(v))
                {
                    return failStep("D1 MULTI4 produced non-finite weight on finite slot");
                }
            }
        }

        const std::vector<float> before_full_nan_2 = after_nan_2;
        std::fill(nan_grad.begin(), nan_grad.end(), std::numeric_limits<float>::quiet_NaN());
        gs_gpu[2].uploadData(nan_grad);
        const uint32_t full_nan_frame = engine.getContext().getCurrentFrame();
        auto full_nan_dyn = engine.allocateDynamicOptimizerParamsBuffer(1e-2f, 1.0f, 1.0f, 1.0f, full_nan_frame);
        ops::optimizer::adamStepMulti4Fp16(multi_items, 4, 1e-2f, 0.9f, 0.999f, 1e-8f, 6, 0.5f, 1.0f, 0.02f, full_nan_dyn);
        flushGpuEngine(true);

        Graph_Executor::Adam_Dynamic_Params full_snapshot{};
        std::memcpy(&full_snapshot, full_nan_dyn->getHostMappedPointer(), sizeof(full_snapshot));
        if (full_snapshot.overflow_detected == 0u)
        {
            return failStep("D1 MULTI4 did not set overflow_detected on full-NaN slot");
        }
        if (!verifyMatrix(ps_gpu[2], before_full_nan_2, 1e-6f))
        {
            return failStep("D1 MULTI4 modified weights on full-NaN slot");
        }
    }

    {
        constexpr size_t M = 64, K = 128, N = 128;
        std::vector<float> w_init(K * N), b_init(N);
        for (size_t i = 0; i < w_init.size(); ++i) w_init[i] = 0.05f * static_cast<float>(static_cast<int>(i % 9) - 4);
        for (size_t i = 0; i < b_init.size(); ++i) b_init[i] = 0.02f * static_cast<float>(static_cast<int>(i % 7) - 3);

        Linear_Layer lin_unfused(K, N, Execution_Target::VULKAN_GPU);
        Linear_Layer lin_fused(K, N, Execution_Target::VULKAN_GPU);
        lin_unfused.setMixedPrecision(true);
        lin_fused.setMixedPrecision(true);
        lin_unfused.setWeights(Tensor(Shape{K, N}, w_init, Execution_Target::VULKAN_GPU));
        lin_unfused.setBiases(Tensor(Shape{1, N}, b_init, Execution_Target::VULKAN_GPU));
        lin_fused.setWeights(Tensor(Shape{K, N}, w_init, Execution_Target::VULKAN_GPU));
        lin_fused.setBiases(Tensor(Shape{1, N}, b_init, Execution_Target::VULKAN_GPU));

        Adam_Optimizer opt_unfused(5e-3f, 0.9f, 0.999f, 1e-8f, 1.0f, 0.01f);
        Adam_Optimizer opt_fused(5e-3f, 0.9f, 0.999f, 1e-8f, 1.0f, 0.01f);
        Tensor x_g(Shape{M, K}, Execution_Target::VULKAN_GPU);
        Tensor dy_g(Shape{M, N}, Execution_Target::VULKAN_GPU);
        std::vector<float> xv(M * K), dyv(M * N);

        for (int step = 0; step < 3; ++step)
        {
            for (size_t i = 0; i < xv.size(); ++i) xv[i] = 0.04f * static_cast<float>(static_cast<int>((i + step * 3) % 11) - 5);
            for (size_t i = 0; i < dyv.size(); ++i) dyv[i] = 0.03f * static_cast<float>(static_cast<int>((i * 5 + step) % 9) - 4);
            x_g.uploadData(xv);
            dy_g.uploadData(dyv);

            engine.enableFusedGemmAdam(false);
            lin_unfused.forward(x_g);
            lin_unfused.backward(dy_g);
            opt_unfused.step(lin_unfused.getParametersAndGradients(), 1.0f);
            engine.executeGraph();

            engine.enableFusedGemmAdam(true);
            lin_fused.forward(x_g);
            lin_fused.backward(dy_g);
            opt_fused.step(lin_fused.getParametersAndGradients(), 1.0f);
            engine.executeGraph();
        }
        engine.waitIdle();
        engine.enableFusedGemmAdam(false);

        if (!verifyMatrix(lin_fused.getWeights(), lin_unfused.getWeights().getData(), 2e-2f) ||
            !verifyMatrix(lin_fused.getBiases(), lin_unfused.getBiases().getData(), 2e-2f))
        {
            return failStep("D1 multi-step cached fused GEMM+AdamW parity mismatch");
        }
    }

    return true;
}

bool testPhase2KernelOptimizations()
{
    auto failStep = [](const char *name) -> bool {
        return failTestStep("Phase2KernelOptimizations", name);
    };

    Execution_Engine &engine = Execution_Engine::getInstance();
    Scoped_Engine_Flags_Guard flag_guard;
    if (engine.isCooperativeMatrixSupported())
    {
        engine.setCooperativeMatrixEnabled(true);
    }

    if (engine.isCooperativeMatrixSupported())
    {
        constexpr size_t M = 256, K = 64, N = 64;
        std::vector<float> x_vals(M * K), dy_vals(M * N);
        for (size_t i = 0; i < x_vals.size(); ++i) x_vals[i] = 0.04f * static_cast<float>(static_cast<int>(i % 11) - 5);
        for (size_t i = 0; i < dy_vals.size(); ++i) dy_vals[i] = 0.03f * static_cast<float>(static_cast<int>((i * 5) % 13) - 6);

        Tensor x_cpu(Shape{M, K}, x_vals, Execution_Target::CPU);
        Tensor dy_cpu(Shape{M, N}, dy_vals, Execution_Target::CPU);
        Tensor dw_cpu(Execution_Target::CPU), db_cpu(Execution_Target::CPU);
        ops::linear::linearBackwardWeightBias(x_cpu, dy_cpu, dw_cpu, db_cpu, false);

        Tensor x_gpu = castTensorToFp16(Tensor(Shape{M, K}, x_vals, Execution_Target::VULKAN_GPU));
        Tensor dy_gpu = castTensorToFp16(Tensor(Shape{M, N}, dy_vals, Execution_Target::VULKAN_GPU));
        Tensor dw_gpu(Execution_Target::VULKAN_GPU), db_gpu(Execution_Target::VULKAN_GPU);
        ops::linear::linearBackwardWeightBias(x_gpu, dy_gpu, dw_gpu, db_gpu, false);
        flushGpuEngine(true);

        if (!verifyMatrix(dw_gpu, dw_cpu.getData(), 5e-2f) ||
            !verifyMatrix(db_gpu, db_cpu.getData(), 5e-2f))
        {
            return failStep("Split-K linearBackwardWeightBias (accumulate=false) mismatch");
        }

        ops::linear::linearBackwardWeightBias(x_cpu, dy_cpu, dw_cpu, db_cpu, true);
        ops::linear::linearBackwardWeightBias(x_gpu, dy_gpu, dw_gpu, db_gpu, true);
        flushGpuEngine(true);

        if (!verifyMatrix(dw_gpu, dw_cpu.getData(), 1e-1f) ||
            !verifyMatrix(db_gpu, db_cpu.getData(), 1e-1f))
        {
            return failStep("Split-K linearBackwardWeightBias (accumulate=true) mismatch");
        }
    }

    return true;
}

bool testPhase3And4UnifiedFusion()
{
    auto failStep = [](const char *name) -> bool {
        return failTestStep("Phase3And4UnifiedFusion", name);
    };

    Execution_Engine &engine = Execution_Engine::getInstance();
    Scoped_Engine_Flags_Guard flag_guard;
    auto &pcm = engine.getPipelineCacheManager();

    struct SpirvDirResetGuard
    {
        Pipeline_Cache_Manager &mgr;
        Execution_Engine &eng;
        ~SpirvDirResetGuard()
        {
            eng.waitIdle();
            eng.invalidateGraphCache();
            mgr.clearMemoryPipelines();
            mgr.setSpirvCacheDir("");
        }
    };

    {
        const std::filesystem::path tmp_dir = std::filesystem::temp_directory_path() / "vml_phase3_spirv_test";
        std::error_code ec;
        std::filesystem::remove_all(tmp_dir, ec);
        std::filesystem::create_directories(tmp_dir, ec);
        Scoped_Temp_File_Guard temp_guard({}, {tmp_dir});
        SpirvDirResetGuard spirv_reset{pcm, engine};

        constexpr size_t N = 515;
        std::vector<float> a_v(N, 0.25f), b_v(N, 0.5f);
        Tensor a_g = castTensorToFp16(Tensor(Shape{1, N}, a_v, Execution_Target::VULKAN_GPU));
        Tensor b_g = castTensorToFp16(Tensor(Shape{1, N}, b_v, Execution_Target::VULKAN_GPU));
        flushGpuEngine(true);

        engine.waitIdle();
        engine.invalidateGraphCache();
        pcm.clearMemoryPipelines();
        pcm.setSpirvCacheDir(tmp_dir.string());
        pcm.resetCacheStats();
        {
            Tensor t1(Execution_Target::VULKAN_GPU), t2(Execution_Target::VULKAN_GPU), t3(Execution_Target::VULKAN_GPU);
            a_g.add(b_g, t1);
            t1.mulScalar(0.5f, t2);
            ops::activation::gelu(t2, t3);
            flushGpuEngine(true);
        }
        const uint64_t comp1 = pcm.getShadercCompileCount();
        const uint64_t hits1 = pcm.getSpirvDiskHits();
        if (comp1 == 0 || hits1 != 0)
        {
            return failStep("SPIR-V disk cache miss pass did not compile via shaderc");
        }

        engine.waitIdle();
        engine.invalidateGraphCache();
        pcm.clearMemoryPipelines();
        pcm.resetCacheStats();
        {
            Tensor t1(Execution_Target::VULKAN_GPU), t2(Execution_Target::VULKAN_GPU), t3(Execution_Target::VULKAN_GPU);
            a_g.add(b_g, t1);
            t1.mulScalar(0.5f, t2);
            ops::activation::gelu(t2, t3);
            flushGpuEngine(true);
        }
        const uint64_t comp2 = pcm.getShadercCompileCount();
        const uint64_t hits2 = pcm.getSpirvDiskHits();
        if (hits2 == 0 || comp2 != 0)
        {
            size_t spv_count = 0;
            for (const auto &entry : std::filesystem::directory_iterator(tmp_dir, ec))
            {
                if (entry.is_regular_file()) ++spv_count;
            }
            const std::string detail = std::format("SPIR-V disk cache hit pass mismatch (c1={}, h1={}, c2={}, h2={}, files={})",
                                                   comp1, hits1, comp2, hits2, spv_count);
            return failStep(detail.c_str());
        }
    }

    if (engine.isCooperativeMatrixSupported())
    {
        engine.setCooperativeMatrixEnabled(true);

        constexpr size_t M = 64, K = 64, N = 64;
        std::vector<float> x_v(M * K), w_v(K * N), b_v(N), res_v(M * N);
        for (size_t i = 0; i < x_v.size(); ++i) x_v[i] = 0.04f * static_cast<float>(static_cast<int>(i % 9) - 4);
        for (size_t i = 0; i < w_v.size(); ++i) w_v[i] = 0.03f * static_cast<float>(static_cast<int>((i * 3) % 7) - 3);
        for (size_t i = 0; i < b_v.size(); ++i) b_v[i] = 0.02f * static_cast<float>(static_cast<int>(i % 5) - 2);
        for (size_t i = 0; i < res_v.size(); ++i) res_v[i] = 0.05f * static_cast<float>(static_cast<int>((i * 7) % 11) - 5);

        Tensor x_c(Shape{M, K}, x_v, Execution_Target::CPU), w_c(Shape{K, N}, w_v, Execution_Target::CPU);
        Tensor b_c(Shape{1, N}, b_v, Execution_Target::CPU), r_c(Shape{M, N}, res_v, Execution_Target::CPU);
        Tensor yg_c(Execution_Target::CPU), yo_c(Execution_Target::CPU), yr_c(Execution_Target::CPU);
        ops::linear::linearForward(x_c, w_c, b_c, yg_c);
        yg_c.add(r_c, yo_c);
        ops::activation::relu(yg_c, yr_c);

        Tensor x_g = castTensorToFp16(Tensor(Shape{M, K}, x_v, Execution_Target::VULKAN_GPU));
        Tensor w_g = castTensorToFp16(Tensor(Shape{K, N}, w_v, Execution_Target::VULKAN_GPU));
        Tensor b_g = castTensorToFp16(Tensor(Shape{1, N}, b_v, Execution_Target::VULKAN_GPU));
        Tensor r_g = castTensorToFp16(Tensor(Shape{M, N}, res_v, Execution_Target::VULKAN_GPU));
        flushGpuEngine(true);

        engine.waitIdle();
        engine.invalidateGraphCache();
        pcm.clearMemoryPipelines();
        pcm.resetCacheStats();

        Tensor yg_g(Execution_Target::VULKAN_GPU), yo_g(Execution_Target::VULKAN_GPU);
        ops::linear::linearForward(x_g, w_g, b_g, yg_g);
        yg_g.add(r_g, yo_g);
        {
            Compute_Graph copy = engine.getCurrentGraph();
            Graph_Optimizer::optimize(copy, &engine.getShaderDictionary());
            if (copy.getNodeCount() != 1 || !copy.getNode(0).is_fused || !copy.getNode(0).fusion_plan ||
                copy.getNode(0).fusion_plan->anchor_role != Fused_Anchor_Role::GEMM_COOPMAT ||
                copy.getNode(0).fusion_plan->materialized_buffer_indices.empty())
            {
                return failStep("Phase3A GEMM+ADD fusion plan or materialization invalid");
            }
        }
        flushGpuEngine(true);

        if ((pcm.getShadercCompileCount() + pcm.getSpirvDiskHits()) == 0)
        {
            return failStep("Phase3A GEMM+ADD did not compile or load fused pipeline");
        }
        if (!verifyMatrix(yg_g, yg_c.getData(), 5e-2f) || !verifyMatrix(yo_g, yo_c.getData(), 5e-2f))
        {
            return failStep("Phase3A GEMM+ADD numeric parity mismatch");
        }

        Tensor yg2_g(Execution_Target::VULKAN_GPU), yr_g(Execution_Target::VULKAN_GPU);
        ops::linear::linearForward(x_g, w_g, b_g, yg2_g);
        ops::activation::relu(yg2_g, yr_g);
        {
            Compute_Graph copy = engine.getCurrentGraph();
            Graph_Optimizer::optimize(copy, &engine.getShaderDictionary());
            if (copy.getNodeCount() != 1 || !copy.getNode(0).fusion_plan ||
                copy.getNode(0).fusion_plan->anchor_role != Fused_Anchor_Role::GEMM_COOPMAT)
            {
                return failStep("Phase3A GEMM+RELU fusion plan invalid");
            }
        }
        flushGpuEngine(true);

        if (!verifyMatrix(yg2_g, yg_c.getData(), 5e-2f) || !verifyMatrix(yr_g, yr_c.getData(), 5e-2f))
        {
            return failStep("Phase3A GEMM+RELU numeric parity mismatch");
        }
    }

    {
        constexpr size_t N = 1027;
        std::vector<float> a_v(N), b_v(N);
        for (size_t i = 0; i < N; ++i)
        {
            a_v[i] = 0.12f * static_cast<float>(static_cast<int>(i % 15) - 7);
            b_v[i] = 0.09f * static_cast<float>(static_cast<int>((i * 5) % 13) - 6);
        }

        Tensor a_c(Shape{1, N}, a_v, Execution_Target::CPU), b_c(Shape{1, N}, b_v, Execution_Target::CPU);
        Tensor t1_c(Execution_Target::CPU), t2_c(Execution_Target::CPU), t3_c(Execution_Target::CPU);
        a_c.add(b_c, t1_c);
        t1_c.mulScalar(0.5f, t2_c);
        ops::activation::gelu(t2_c, t3_c);

        Tensor a_g = castTensorToFp16(Tensor(Shape{1, N}, a_v, Execution_Target::VULKAN_GPU));
        Tensor b_g = castTensorToFp16(Tensor(Shape{1, N}, b_v, Execution_Target::VULKAN_GPU));
        flushGpuEngine(true);

        Tensor t1_g(Execution_Target::VULKAN_GPU), t2_g(Execution_Target::VULKAN_GPU), t3_g(Execution_Target::VULKAN_GPU);
        a_g.add(b_g, t1_g);
        t1_g.mulScalar(0.5f, t2_g);
        ops::activation::gelu(t2_g, t3_g);
        {
            Compute_Graph copy = engine.getCurrentGraph();
            Graph_Optimizer::optimize(copy, &engine.getShaderDictionary());
            if (copy.getNodeCount() != 1 || !copy.getNode(0).fusion_plan ||
                copy.getNode(0).fusion_plan->anchor_role != Fused_Anchor_Role::POINTWISE_CHAIN ||
                !copy.getNode(0).fusion_plan->use_vec4)
            {
                return failStep("Phase3B Pointwise vec4 tail fusion plan invalid");
            }
        }
        flushGpuEngine(true);

        if (!verifyMatrix(t1_g, t1_c.getData(), 2e-2f) ||
            !verifyMatrix(t2_g, t2_c.getData(), 2e-2f) ||
            !verifyMatrix(t3_g, t3_c.getData(), 2e-2f))
        {
            return failStep("Phase3B Pointwise vec4 tail numeric parity mismatch");
        }
    }

    {
        constexpr size_t rows = 17, cols = 32;
        std::vector<float> m_v(rows * cols), rv_v(cols);
        for (size_t i = 0; i < m_v.size(); ++i) m_v[i] = 0.08f * static_cast<float>(static_cast<int>(i % 11) - 5);
        for (size_t c = 0; c < cols; ++c) rv_v[c] = 0.05f * static_cast<float>(static_cast<int>(c % 9) - 4);

        Tensor m_c(Shape{rows, cols}, m_v, Execution_Target::CPU), rv_c(Shape{1, cols}, rv_v, Execution_Target::CPU);
        Tensor b1_c(Execution_Target::CPU), b2_c(Execution_Target::CPU), b3_c(Execution_Target::CPU);
        m_c.add(rv_c, b1_c);
        b1_c.mulScalar(0.75f, b2_c);
        ops::activation::relu(b2_c, b3_c);

        Tensor m_g = castTensorToFp16(Tensor(Shape{rows, cols}, m_v, Execution_Target::VULKAN_GPU));
        Tensor rv_g = castTensorToFp16(Tensor(Shape{1, cols}, rv_v, Execution_Target::VULKAN_GPU));
        flushGpuEngine(true);

        Tensor b1_g(Execution_Target::VULKAN_GPU), b2_g(Execution_Target::VULKAN_GPU), b3_g(Execution_Target::VULKAN_GPU);
        m_g.add(rv_g, b1_g);
        b1_g.mulScalar(0.75f, b2_g);
        ops::activation::relu(b2_g, b3_g);
        {
            Compute_Graph copy = engine.getCurrentGraph();
            Graph_Optimizer::optimize(copy, &engine.getShaderDictionary());
            if (copy.getNodeCount() != 1 || !copy.getNode(0).fusion_plan ||
                copy.getNode(0).fusion_plan->anchor_role != Fused_Anchor_Role::POINTWISE_CHAIN ||
                copy.getNode(0).fusion_plan->use_vec4)
            {
                return failStep("Phase3B Pointwise broadcast fusion plan invalid");
            }
        }
        flushGpuEngine(true);

        if (!verifyMatrix(b1_g, b1_c.getData(), 2e-2f) ||
            !verifyMatrix(b2_g, b2_c.getData(), 2e-2f) ||
            !verifyMatrix(b3_g, b3_c.getData(), 2e-2f))
        {
            return failStep("Phase3B Pointwise broadcast numeric parity mismatch");
        }
    }

    {
        Scoped_Engine_Flags_Guard flags_guard;
        if (engine.isCooperativeMatrixSupported())
        {
            engine.setCooperativeMatrixEnabled(true);
        }
        engine.waitIdle();
        engine.invalidateGraphCache();
        engine.enableStaticGraph(true);

        const std::array<Shape, 6> lane_shapes = {
            Shape{8, 130},
            Shape{5, 37},
            Shape{4, 64},
            Shape{6, 51},
            Shape{3, 45},
            Shape{7, 19}
        };

        std::vector<Tensor> p_cpu, g_cpu, p_gpu, g_gpu;
        p_cpu.reserve(6);
        g_cpu.reserve(6);
        p_gpu.reserve(6);
        g_gpu.reserve(6);

        for (size_t k = 0; k < 6; ++k)
        {
            const size_t n = lane_shapes[k].getTotalElements();
            std::vector<float> pv(n), gv(n);
            for (size_t i = 0; i < n; ++i)
            {
                pv[i] = 0.05f * static_cast<float>(static_cast<int>((i + k * 3) % 13) - 6);
                gv[i] = 0.04f * static_cast<float>(static_cast<int>((i * 5 + k) % 11) - 5);
            }
            p_cpu.emplace_back(lane_shapes[k], pv, Execution_Target::CPU);
            g_cpu.emplace_back(lane_shapes[k], gv, Execution_Target::CPU);
            p_gpu.emplace_back(lane_shapes[k], pv, Execution_Target::VULKAN_GPU);
            g_gpu.emplace_back(lane_shapes[k], gv, Execution_Target::VULKAN_GPU);
            auto &pg = Gpu_Tensor_Impl::castToGpu(*p_gpu.back().getImplementation());
            if (!pg.getCachedFp16Storage() || pg.getCachedFp16Storage()->getSize() < n)
            {
                pg.setCachedFp16Storage(std::make_shared<gpu::vector>(engine.getContext(), n, Data_Type::FLOAT16));
            }
        }

        std::vector<std::pair<Tensor *, Tensor *>> cpu_pairs, gpu_pairs;
        for (size_t k = 0; k < 6; ++k)
        {
            cpu_pairs.emplace_back(&p_cpu[k], &g_cpu[k]);
            gpu_pairs.emplace_back(&p_gpu[k], &g_gpu[k]);
        }

        Adam_Optimizer opt_cpu(1e-3f, 0.9f, 0.999f, 1e-8f, 1.0f, 0.01f);
        Adam_Optimizer opt_gpu(1e-3f, 0.9f, 0.999f, 1e-8f, 1.0f, 0.01f);
        opt_cpu.addNoDecayParameter(&p_cpu[1]);
        opt_cpu.addNoDecayParameter(&p_cpu[4]);
        opt_gpu.addNoDecayParameter(&p_gpu[1]);
        opt_gpu.addNoDecayParameter(&p_gpu[4]);

        uint64_t replay_hits = 0;
        for (int step = 0; step < 4; ++step)
        {
            opt_cpu.step(cpu_pairs, 1.0f);
            opt_gpu.step(gpu_pairs, 1.0f);
            if (step == 0)
            {
                Compute_Graph copy = engine.getCurrentGraph();
                Graph_Optimizer::optimize(copy, &engine.getShaderDictionary());
                if (copy.getNodeCount() != 1 || !copy.getNode(0).is_fused || !copy.getNode(0).fusion_plan ||
                    copy.getNode(0).fusion_plan->anchor_role != Fused_Anchor_Role::HORIZONTAL_MULTI_LANE ||
                    copy.getNode(0).fusion_plan->horizontal_lanes.size() != 6)
                {
                    return failStep("Phase4B Horizontal Multi-Lane Adam did not fuse 6 lanes into 1 node");
                }
            }
            const uint32_t cur_f = engine.getContext().getCurrentFrame();
            const bool baked_before = engine.getGraphExecutor().isStaticBaked(cur_f);
            const uint64_t gen_before = engine.getGraphExecutor().getStaticBakeGeneration(cur_f);
            engine.executeGraph();
            const uint64_t gen_after = engine.getGraphExecutor().getStaticBakeGeneration(cur_f);
            if (step >= 2 && baked_before && gen_before == gen_after)
            {
                ++replay_hits;
            }
        }
        engine.waitIdle();

        if (replay_hits != 2)
        {
            return failStep("Phase4B Horizontal Multi-Lane Adam static graph replay failed on steps 2..3");
        }

        for (size_t k = 0; k < 6; ++k)
        {
            const auto expected = p_cpu[k].getData();
            if (!verifyMatrix(p_gpu[k], expected, 1e-3f))
            {
                return failStep("Phase4B Horizontal Multi-Lane Adam FP32 parameter parity mismatch");
            }
            const auto &pg = Gpu_Tensor_Impl::castToGpu(*p_gpu[k].getImplementation());
            const auto fp16_buf = pg.getCachedFp16Storage();
            if (!fp16_buf)
            {
                return failStep("Phase4B Horizontal Multi-Lane Adam missing FP16 cache buffer");
            }
            std::vector<float16_t> h16(expected.size());
            fp16_buf->downloadData(h16);
            std::vector<float> h32(expected.size());
            convertFp16ToFp32(h16.data(), h32.data(), expected.size());
            if (!verifyVectorsClose(h32, expected, 5e-3f))
            {
                return failStep("Phase4B Horizontal Multi-Lane Adam FP16 cache parity mismatch");
            }
        }
    }

    return true;
}

bool testDiscriminativeLrAdam()
{
    auto failStep = [](const char *name) -> bool {
        return failTestStep("DiscriminativeLrAdam", name);
    };

    Execution_Engine &engine = Execution_Engine::getInstance();
    Scoped_Engine_Flags_Guard guard;

    const std::array<Shape, 5> shapes = {
        Shape{1, 64},
        Shape{1, 64},
        Shape{1, 64},
        Shape{1, 64},
        Shape{4, 64}
    };
    const std::array<float, 5> scales = { 0.0f, 0.25f, 1.0f, 3.0f, 0.5f };

    std::vector<Tensor> p_cpu, g_cpu, p_gpu, g_gpu;
    std::vector<std::vector<float>> init_vals(5);
    for (size_t k = 0; k < 5; ++k)
    {
        const size_t n = shapes[k].getTotalElements();
        init_vals[k].resize(n);
        std::vector<float> gv(n);
        for (size_t i = 0; i < n; ++i)
        {
            init_vals[k][i] = 0.2f + 0.01f * static_cast<float>((i + k * 7) % 13);
            gv[i] = 0.05f * static_cast<float>(static_cast<int>((i * 3 + k) % 9) - 4);
        }
        p_cpu.emplace_back(shapes[k], init_vals[k], Execution_Target::CPU);
        g_cpu.emplace_back(shapes[k], gv, Execution_Target::CPU);
        p_gpu.emplace_back(shapes[k], init_vals[k], Execution_Target::VULKAN_GPU);
        g_gpu.emplace_back(shapes[k], gv, Execution_Target::VULKAN_GPU);
    }

    std::vector<std::pair<Tensor *, Tensor *>> cpu_pairs, gpu_pairs;
    std::unordered_map<const Tensor *, float> cpu_scales, gpu_scales;
    for (size_t k = 0; k < 5; ++k)
    {
        cpu_pairs.emplace_back(&p_cpu[k], &g_cpu[k]);
        gpu_pairs.emplace_back(&p_gpu[k], &g_gpu[k]);
        cpu_scales[&p_cpu[k]] = scales[k];
        gpu_scales[&p_gpu[k]] = scales[k];
    }

    Adam_Optimizer opt_cpu(1e-2f, 0.9f, 0.999f, 1e-8f, 1.0f, 0.01f);
    Adam_Optimizer opt_gpu(1e-2f, 0.9f, 0.999f, 1e-8f, 1.0f, 0.01f);
    opt_cpu.setParameterLrScales(cpu_scales);
    opt_gpu.setParameterLrScales(gpu_scales);
    opt_cpu.addNoDecayParameter(&p_cpu[1]);
    opt_gpu.addNoDecayParameter(&p_gpu[1]);

    for (int step = 0; step < 3; ++step)
    {
        opt_cpu.step(cpu_pairs, 1.0f);
        opt_gpu.step(gpu_pairs, 1.0f);
        engine.executeGraph();
    }
    engine.waitIdle();
    if (opt_gpu.consumeGpuOverflowDetected())
    {
        return failStep("Unexpected GPU overflow on finite discriminative LR test");
    }

    if (!verifyMatrix(p_cpu[0], init_vals[0], 1e-6f) || !verifyMatrix(p_gpu[0], init_vals[0], 1e-6f))
    {
        return failStep("Scale=0.0 parameter did not stay frozen");
    }
    for (size_t k = 1; k < 5; ++k)
    {
        if (!verifyMatrix(p_gpu[k], p_cpu[k].getData(), 1e-3f))
        {
            return failStep("Discriminative LR CPU vs GPU parity mismatch");
        }
    }

    Tensor p_ovf(Shape{1, 64}, init_vals[1], Execution_Target::VULKAN_GPU);
    std::vector<float> g_ovf_vals(64, 0.05f);
    g_ovf_vals[17] = std::numeric_limits<float>::infinity();
    Tensor g_ovf(Shape{1, 64}, g_ovf_vals, Execution_Target::VULKAN_GPU);
    Adam_Optimizer opt_ovf(1e-2f, 0.9f, 0.999f, 1e-8f, 1.0f, 0.0f);
    opt_ovf.addParameterLrScale(&p_ovf, 0.25f);
    opt_ovf.step({{&p_ovf, &g_ovf}}, 1.0f);
    engine.executeGraph();
    engine.waitIdle();
    if (!opt_ovf.consumeGpuOverflowDetected())
    {
        return failStep("Overflow on scaled lr_scale=0.25 buffer was not detected");
    }
    return true;
}

void runPerfPhasesSuite(Test_Result_Counter &counter)
{
    counter.record("  Phase 1 Kernel Optimizations:      ", testPhase1KernelOptimizations());
    counter.record("  Phase B CoopMat GEMM (64x64x32):   ", testPhaseBCoopMatGemm());
    counter.record("  Phase D Optimizations Suite:       ", testPhaseDOptimizations());
    counter.record("  Phase 2 Kernel Optimizations:      ", testPhase2KernelOptimizations());
    counter.record("  Phase 3&4 Unified Fusion & Cache:  ", testPhase3And4UnifiedFusion());
    counter.record("  Discriminative LR Adam Suite:      ", testDiscriminativeLrAdam());
}
