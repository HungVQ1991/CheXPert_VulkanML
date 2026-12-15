#include "test_common.h"

bool testFusedCrossEntropy(Execution_Target exec_target)
{
    Fused_Cross_Entropy cce(-1);
    if (!cce.isFused() || !cce.supportsIntegerTargets() || cce.getType() != Cost_Type::FUSED_CCE)
    {
        return false;
    }

    constexpr size_t batch_size = 2;
    constexpr size_t seq_len = 3;
    constexpr size_t vocab_size = 4;
    constexpr size_t total_tokens = batch_size * seq_len;

    std::vector<float> logits_data = {
        2.0f,  1.0f,  0.1f, -1.0f,
       -0.5f,  3.0f,  1.2f,  0.0f,
        0.0f,  0.0f,  2.5f,  0.1f,

        1.5f,  0.2f, -0.1f,  2.0f,
        0.1f,  0.5f,  0.2f,  0.3f,
       -1.0f,  2.0f, -0.5f,  0.1f
    };

    Tensor logits(Shape{ batch_size, seq_len, vocab_size }, logits_data, exec_target);
    std::vector<int32_t> targets = { 0, 1, 2, 3, 1, 1 };

    Tensor grad_indices;
    float loss_indices = cce.computeLossAndGradient(logits, targets, grad_indices);
    flushIfGpu(exec_target);

    if (std::isnan(loss_indices) || std::isinf(loss_indices) || loss_indices <= 0.0f)
    {
        return false;
    }
    if (grad_indices.getShape() != logits.getShape())
    {
        return false;
    }

    std::vector<float> grad_data = grad_indices.getData();
    for (size_t t = 0; t < total_tokens; ++t)
    {
        float row_sum = 0.0f;
        for (size_t v = 0; v < vocab_size; ++v)
        {
            row_sum += grad_data[t * vocab_size + v];
        }
        if (std::abs(row_sum) > 1e-4f)
        {
            return false;
        }
    }

    std::vector<float> target_tensor_data(total_tokens);
    for (size_t i = 0; i < total_tokens; ++i)
    {
        target_tensor_data[i] = static_cast<float>(targets[i]);
    }
    Tensor target_tensor(Shape{ batch_size, seq_len }, target_tensor_data, exec_target);

    Tensor grad_tensor;
    float loss_tensor = cce.computeLossAndGradient(logits, target_tensor, grad_tensor);
    flushIfGpu(exec_target);

    if (!nearlyEqual(loss_indices, loss_tensor, 1e-3f))
    {
        return false;
    }
    if (!verifyMatrix(grad_tensor, grad_data, 1e-3f))
    {
        return false;
    }

    Fused_Cross_Entropy cce_ignore(2);
    if (cce_ignore.getIgnoreIndex() != 2)
    {
        return false;
    }
    Tensor grad_ignored;
    float loss_ignored = cce_ignore.computeLossAndGradient(logits, targets, grad_ignored);
    flushIfGpu(exec_target);
    if (std::isnan(loss_ignored) || std::isinf(loss_ignored) || loss_ignored <= 0.0f)
    {
        return false;
    }

    std::vector<int32_t> all_ignored = { 2, 2, 2, 2, 2, 2 };
    Tensor grad_all_ignored;
    float loss_all_ignored = cce_ignore.computeLossAndGradient(logits, all_ignored, grad_all_ignored);
    flushIfGpu(exec_target);
    if (loss_all_ignored != 0.0f)
    {
        return false;
    }
    for (float v : grad_all_ignored.getData())
    {
        if (v != 0.0f)
        {
            return false;
        }
    }

    return true;
}

bool testMatrixAddition(Execution_Target exec_target)
{
    Tensor mat_a(2, 2, { 1.0f, 2.0f, 3.0f, 4.0f }, exec_target);
    Tensor mat_b(2, 2, { 5.0f, 6.0f, 7.0f, 8.0f }, exec_target);
    Tensor res = mat_a + mat_b;
    bool standard_ok = verifyMatrix(res, { 6.0f, 8.0f, 10.0f, 12.0f });

    Tensor mat_broadcast(1, 2, { 10.0f, 20.0f }, exec_target);
    Tensor broadcast_res = mat_a + mat_broadcast;
    bool broadcast_ok = verifyMatrix(broadcast_res, { 11.0f, 22.0f, 13.0f, 24.0f });

    return standard_ok && broadcast_ok;
}

bool testMatrixSubtraction(Execution_Target exec_target)
{
    Tensor mat_a(2, 2, { 5.0f, 6.0f, 7.0f, 8.0f }, exec_target);
    Tensor mat_b(2, 2, { 1.0f, 2.0f, 3.0f, 4.0f }, exec_target);
    Tensor res = mat_a - mat_b;
    bool standard_ok = verifyMatrix(res, { 4.0f, 4.0f, 4.0f, 4.0f });

    Tensor mat_broadcast(1, 2, { 1.0f, 2.0f }, exec_target);
    Tensor broadcast_res = mat_a - mat_broadcast;
    bool broadcast_ok = verifyMatrix(broadcast_res, { 4.0f, 4.0f, 6.0f, 6.0f });

    return standard_ok && broadcast_ok;
}

bool testMatrixMultiplication(Execution_Target exec_target)
{
    Tensor mat_a(2, 2, { 1.0f, 2.0f, 3.0f, 4.0f }, exec_target);
    Tensor mat_b(2, 2, { 2.0f, 0.0f, 1.0f, 2.0f }, exec_target);
    Tensor res = mat_a * mat_b;
    return verifyMatrix(res, { 4.0f, 4.0f, 10.0f, 8.0f });
}

bool testScalarOperations(Execution_Target exec_target)
{
    Tensor mat_a(2, 2, { 1.0f, 2.0f, 3.0f, 4.0f }, exec_target);
    Tensor mul_res = mat_a * 2.0f;
    Tensor div_res = mat_a / 2.0f;

    bool mul_ok = verifyMatrix(mul_res, { 2.0f, 4.0f, 6.0f, 8.0f });
    bool div_ok = verifyMatrix(div_res, { 0.5f, 1.0f, 1.5f, 2.0f });

    return mul_ok && div_ok;
}

bool testHadamardOperations(Execution_Target exec_target)
{
    Tensor mat_a(2, 2, { 1.0f, 2.0f, 3.0f, 4.0f }, exec_target);
    Tensor mat_b(2, 2, { 2.0f, 0.0f, 1.0f, 2.0f }, exec_target);

    Tensor mul_res = mat_a.hadamardMul(mat_b);
    Tensor div_res = mat_a.hadamardDiv(mat_a);

    bool mul_ok = verifyMatrix(mul_res, { 2.0f, 0.0f, 3.0f, 8.0f });
    bool div_ok = verifyMatrix(div_res, { 1.0f, 1.0f, 1.0f, 1.0f });

    Tensor mat_broadcast(1, 2, { 2.0f, 4.0f }, exec_target);
    Tensor mul_bcast = mat_a.hadamardMul(mat_broadcast);
    Tensor div_bcast = mat_a.hadamardDiv(mat_broadcast);

    bool mul_bcast_ok = verifyMatrix(mul_bcast, { 2.0f, 8.0f, 6.0f, 16.0f });
    bool div_bcast_ok = verifyMatrix(div_bcast, { 0.5f, 0.5f, 1.5f, 1.0f });

    return mul_ok && div_ok && mul_bcast_ok && div_bcast_ok;
}

bool testTransposeAndInverse(Execution_Target exec_target)
{
    Tensor mat_a(2, 2, { 1.0f, 2.0f, 3.0f, 4.0f }, exec_target);
    Tensor trans_res = mat_a.transpose();
    bool trans_ok = verifyMatrix(trans_res, { 1.0f, 3.0f, 2.0f, 4.0f });

    Tensor mat_inv_target(2, 2, { 4.0f, 7.0f, 2.0f, 6.0f }, exec_target);
    Tensor inv_res = mat_inv_target.inverse();
    bool inv_ok = verifyMatrix(inv_res, { 0.6f, -0.7f, -0.2f, 0.4f });

    return trans_ok && inv_ok;
}

bool testNormalize(Execution_Target exec_target)
{
    Tensor vec_mat(1, 2, { 3.0f, 4.0f }, exec_target);
    Tensor norm_res = vec_mat.normalize();
    return verifyMatrix(norm_res, { 0.6f, 0.8f });
}

bool testMatmulAdd(Execution_Target exec_target)
{
    Tensor mat_a(2, 2, { 1.0f, 2.0f, 3.0f, 4.0f }, exec_target);
    Tensor mat_b(2, 2, { 2.0f, 0.0f, 1.0f, 2.0f }, exec_target);
    Tensor mat_bias(1, 2, { 5.0f, 6.0f }, exec_target);

    Tensor res = mat_a.matmulAdd(mat_b, mat_bias);
    return verifyMatrix(res, { 9.0f, 10.0f, 15.0f, 14.0f });
}

bool testBatchedTensorMatmul(Execution_Target exec_target)
{
    Tensor t_a(Shape{ 2, 2, 3 }, {
        1.0f, 2.0f, 1.0f,
        0.0f, 1.0f, 2.0f,
        2.0f, 0.0f, 1.0f,
        1.0f, 1.0f, 0.0f
        }, exec_target);

    Tensor t_b(Shape{ 2, 3, 2 }, {
        1.0f, 0.0f,
        2.0f, 1.0f,
        1.0f, 1.0f,
        0.0f, 2.0f,
        1.0f, 0.0f,
        2.0f, 1.0f
        }, exec_target);

    Tensor res = t_a * t_b;
    bool ok_3d = verifyMatrix(res, { 6.0f, 3.0f, 4.0f, 3.0f, 2.0f, 5.0f, 1.0f, 2.0f });
    bool shape_3d_ok = (res.getShape() == Shape{ 2, 2, 2 });

    Tensor t_b_bcast(Shape{ 3, 2 }, {
        1.0f, 2.0f,
        0.0f, 1.0f,
        1.0f, 0.0f
        }, exec_target);

    Tensor res_bcast = t_a * t_b_bcast;
    bool ok_bcast = verifyMatrix(res_bcast, { 2.0f, 4.0f, 2.0f, 1.0f, 3.0f, 4.0f, 1.0f, 3.0f });
    bool shape_bcast_ok = (res_bcast.getShape() == Shape{ 2, 2, 2 });

    return ok_3d && shape_3d_ok && ok_bcast && shape_bcast_ok;
}

bool testBatchedTensorMatmulAdd(Execution_Target exec_target)
{
    Tensor t_a(Shape{ 2, 2, 2 }, {
        1.0f, 2.0f,
        3.0f, 4.0f,
        5.0f, 6.0f,
        7.0f, 8.0f
        }, exec_target);

    Tensor t_w(Shape{ 2, 2 }, {
        1.0f, 0.0f,
        0.0f, 2.0f
        }, exec_target);

    Tensor t_b_broadcast(Shape{ 1, 2 }, { 10.0f, 20.0f }, exec_target);

    Tensor res_bcast = t_a.matmulAdd(t_w, t_b_broadcast);
    bool ok_bcast = verifyMatrix(res_bcast, { 11.0f, 24.0f, 13.0f, 28.0f, 15.0f, 32.0f, 17.0f, 36.0f });

    Tensor t_b_full(Shape{ 2, 2, 2 }, {
        1.0f, 2.0f,
        3.0f, 4.0f,
        5.0f, 6.0f,
        7.0f, 8.0f
        }, exec_target);

    Tensor res_full = t_a.matmulAdd(t_w, t_b_full);
    bool ok_full = verifyMatrix(res_full, { 2.0f, 6.0f, 6.0f, 12.0f, 10.0f, 18.0f, 14.0f, 24.0f });

    return ok_bcast && ok_full;
}

bool testRelu(Execution_Target exec_target)
{
    Tensor act_mat(2, 2, { -1.0f, 2.0f, 0.0f, -3.0f }, exec_target);
    Tensor relu_res = act_mat.relu();
    bool fwd_ok = verifyMatrix(relu_res, { 0.0f, 2.0f, 0.0f, 0.0f });

    Tensor grad_out(2, 2, { 1.0f, 2.0f, 3.0f, 4.0f }, exec_target);
    Tensor grad_in = act_mat.reluBackward(grad_out);
    bool bwd_ok = verifyMatrix(grad_in, { 0.0f, 2.0f, 0.0f, 0.0f });

    return fwd_ok && bwd_ok;
}

bool testGelu(Execution_Target exec_target)
{
    Tensor input_mat(1, 4, { 0.0f, 1.0f, -1.0f, 2.0f }, exec_target);
    Tensor gelu_res = input_mat.gelu();
    bool fwd_ok = verifyMatrix(gelu_res, { 0.0f, 0.8412316f, -0.1587684f, 1.9546059f });

    Tensor grad_in = input_mat.geluBackward(Tensor(1, 4, { 1.0f, 1.0f, 1.0f, 1.0f }, exec_target));
    bool bwd_ok = verifyMatrix(grad_in, { 0.5f, 1.0829548f, -0.0829548f, 1.085999f });

    return fwd_ok && bwd_ok;
}

bool testSoftmax(Execution_Target exec_target)
{
    Tensor softmax_in(1, 2, { 0.0f, 0.0f }, exec_target);
    Tensor softmax_res = softmax_in.softmax();
    bool fwd_ok = verifyMatrix(softmax_res, { 0.5f, 0.5f });

    Tensor grad_out(1, 2, { 1.0f, -1.0f }, exec_target);
    Tensor grad_in = softmax_res.softmaxBackward(grad_out);
    bool bwd_ok = verifyMatrix(grad_in, { 0.5f, -0.5f });

    return fwd_ok && bwd_ok;
}

bool testBceLoss(Execution_Target exec_target)
{
    Bce_Cost cost_func(1e-7f, exec_target);
    Tensor pred(1, 2, { 0.8f, 0.2f }, exec_target);
    Tensor target(1, 2, { 1.0f, 0.0f }, exec_target);

    float loss_val = cost_func.computeLoss(pred, target);
    bool loss_ok = nearlyEqual(loss_val, 0.22314355f);

    Tensor grad_matrix = cost_func.computeGradient(pred, target);
    bool grad_ok = verifyMatrix(grad_matrix, { -0.625f, 0.625f });

    return loss_ok && grad_ok;
}

bool testCceLoss(Execution_Target exec_target)
{
    Cce_Cost cost_func(1e-7f, exec_target);
    Tensor pred(1, 3, { 0.7f, 0.2f, 0.1f }, exec_target);
    Tensor target(1, 3, { 1.0f, 0.0f, 0.0f }, exec_target);

    float loss_val = cost_func.computeLoss(pred, target);
    bool loss_ok = nearlyEqual(loss_val, 0.356675f);

    Tensor grad_matrix = cost_func.computeGradient(pred, target);
    bool grad_ok = verifyMatrix(grad_matrix, { -0.3f, 0.2f, 0.1f });

    return loss_ok && grad_ok;
}

bool testHuberLoss(Execution_Target exec_target)
{
    Huber_Cost cost_func(1.0f, exec_target);
    Tensor pred(1, 3, { 1.0f, 2.0f, 5.0f }, exec_target);
    Tensor target(1, 3, { 1.5f, 4.0f, 2.0f }, exec_target);

    float loss_val = cost_func.computeLoss(pred, target);
    bool loss_ok = nearlyEqual(loss_val, 1.375f);

    Tensor grad_matrix = cost_func.computeGradient(pred, target);
    bool grad_ok = verifyMatrix(grad_matrix, { -0.166667f, -0.333333f, 0.333333f });

    return loss_ok && grad_ok;
}

bool testLinearLayer(Execution_Target exec_target)
{
    Linear_Layer layer(2, 3, exec_target);
    layer.setWeights(Tensor(2, 3, { 1.0f, 2.0f, 3.0f, 4.0f, 5.0f, 6.0f }, exec_target));
    layer.setBiases(Tensor(1, 3, { 0.1f, 0.2f, 0.3f }, exec_target));

    Tensor input_x(1, 2, { 1.0f, 2.0f }, exec_target);
    Tensor output_y = layer.forward(input_x);
    bool fwd_ok = verifyMatrix(output_y, { 9.1f, 12.2f, 15.3f }, 0.02f);
    output_y.print();

    Tensor grad_out(1, 3, { 1.0f, 1.0f, 1.0f }, exec_target);
    Tensor grad_in = layer.backward(grad_out);
    bool bwd_input_ok = verifyMatrix(grad_in, { 6.0f, 15.0f }, 0.02f);
    grad_in.print();

    bool bwd_w_ok = verifyMatrix(layer.getWeightsGradient(), { 1.0f, 1.0f, 1.0f, 2.0f, 2.0f, 2.0f }, 0.02f);
    layer.getWeightsGradient().print();
    bool bwd_b_ok = verifyMatrix(layer.getBiasesGradient(), { 1.0f, 1.0f, 1.0f }, 0.02f);
    layer.getBiasesGradient().print();
    return fwd_ok && bwd_input_ok && bwd_w_ok && bwd_b_ok;
}

bool testConv2dLayer(Execution_Target exec_target)
{
    Conv2d_Layer layer(3, 3, 1, 1, 2, 1, 0, exec_target);
    auto params = layer.getParametersAndGradients();
    params[0].first->uploadData({ 1.0f, 0.0f, 0.0f, 1.0f });
    params[1].first->uploadData({ 0.0f });

    Tensor input_mat(1, 9, { 1.0f, 2.0f, 3.0f, 4.0f, 5.0f, 6.0f, 7.0f, 8.0f, 9.0f }, exec_target);
    Tensor out_mat = layer.forward(input_mat);
    bool fwd_ok = verifyMatrix(out_mat, { 6.0f, 8.0f, 12.0f, 14.0f });

    Tensor grad_out(1, 4, { 1.0f, 1.0f, 1.0f, 1.0f }, exec_target);
    Tensor grad_in = layer.backward(grad_out);

    bool grad_in_ok = verifyMatrix(grad_in, { 1.0f, 1.0f, 0.0f, 1.0f, 2.0f, 1.0f, 0.0f, 1.0f, 1.0f });
    bool grad_w_ok = verifyMatrix(layer.getWeightsGradient(), { 12.0f, 16.0f, 24.0f, 28.0f });

    return fwd_ok && grad_in_ok && grad_w_ok;
}

bool testConv2dLayerFp16(Execution_Target exec_target)
{
    if (exec_target != Execution_Target::VULKAN_GPU)
    {
        return true;
    }
    const auto &context = Execution_Engine::getInstance().getContext();
    if (!context.isFloat16Supported() || !context.isFloat16Enabled())
    {
        return true;
    }

    Conv2d_Layer layer(3, 3, 1, 1, 2, 1, 0, exec_target);
    layer.setMixedPrecision(true);
    auto params = layer.getParametersAndGradients();
    params[0].first->uploadData({ 1.0f, 0.0f, 0.0f, 1.0f });
    params[1].first->uploadData({ 0.0f });

    Tensor input_mat(1, 9, { 1.0f, 2.0f, 3.0f, 4.0f, 5.0f, 6.0f, 7.0f, 8.0f, 9.0f }, exec_target);
    Tensor out_mat = layer.forward(input_mat);
    bool fwd_ok = verifyMatrix(out_mat, { 6.0f, 8.0f, 12.0f, 14.0f }, 1e-2f);

    Tensor grad_out(1, 4, { 1.0f, 1.0f, 1.0f, 1.0f }, exec_target);
    Tensor grad_in = layer.backward(grad_out);

    bool grad_in_ok = verifyMatrix(grad_in, { 1.0f, 1.0f, 0.0f, 1.0f, 2.0f, 1.0f, 0.0f, 1.0f, 1.0f }, 1e-2f);
    bool grad_w_ok = verifyMatrix(layer.getWeightsGradient(), { 12.0f, 16.0f, 24.0f, 28.0f }, 1e-2f);

    return fwd_ok && grad_in_ok && grad_w_ok;
}

bool testConv2dFp16CoopMatMultiChannelParity(Execution_Target exec_target)
{
    if (exec_target != Execution_Target::VULKAN_GPU)
    {
        return true;
    }
    const auto &context = Execution_Engine::getInstance().getContext();
    if (!context.isFloat16Supported() || !context.isFloat16Enabled())
    {
        return true;
    }

    Scoped_Engine_Flags_Guard flags_guard;
    auto &engine = Execution_Engine::getInstance();
    if (engine.isCooperativeMatrixSupported())
    {
        engine.setCooperativeMatrixEnabled(true);
    }

    {
        Linear_Layer warmup_lin(16, 16, Execution_Target::VULKAN_GPU);
        warmup_lin.setMixedPrecision(true);
        Tensor warmup_in(Shape{2, 16}, generateRandomVector(32, -0.5f, 0.5f, 101), Execution_Target::VULKAN_GPU);
        (void)warmup_lin.forward(warmup_in);
        flushGpuEngine(true);
    }

    constexpr uint32_t H = 8;
    constexpr uint32_t W = 8;
    constexpr uint32_t C_IN = 16;
    constexpr uint32_t C_OUT = 32;
    constexpr uint32_t K = 3;
    constexpr uint32_t S = 1;
    constexpr uint32_t P = 1;
    constexpr size_t B = 2;

    const std::vector<float> w_vals = generateRandomVector(static_cast<size_t>(K) * K * C_IN * C_OUT, -0.25f, 0.25f, 202);
    const std::vector<float> b_vals = generateRandomVector(C_OUT, -0.2f, 0.2f, 303);
    const std::vector<float> in_vals = generateRandomVector(B * H * W * C_IN, -0.5f, 0.5f, 404);
    const std::vector<float> grad_vals = generateRandomVector(B * H * W * C_OUT, -0.25f, 0.25f, 505);

    Conv2d_Layer cpu_layer(H, W, C_IN, C_OUT, K, S, P, Execution_Target::CPU);
    auto cpu_params = cpu_layer.getParametersAndGradients();
    cpu_params[0].first->uploadData(w_vals);
    cpu_params[1].first->uploadData(b_vals);
    Tensor cpu_in(Shape{B, H * W * C_IN}, in_vals, Execution_Target::CPU);
    Tensor cpu_out = cpu_layer.forward(cpu_in);
    Tensor cpu_grad_out(Shape{B, H * W * C_OUT}, grad_vals, Execution_Target::CPU);
    Tensor cpu_grad_in = cpu_layer.backward(cpu_grad_out);

    Conv2d_Layer gpu_layer(H, W, C_IN, C_OUT, K, S, P, Execution_Target::VULKAN_GPU);
    auto gpu_params = gpu_layer.getParametersAndGradients();
    gpu_params[0].first->uploadData(w_vals);
    gpu_params[1].first->uploadData(b_vals);
    gpu_layer.setMixedPrecision(true);

    Tensor gpu_in(Shape{B, H * W * C_IN}, in_vals, Execution_Target::VULKAN_GPU);
    Tensor gpu_out = gpu_layer.forward(gpu_in);
    Tensor gpu_grad_out(Shape{B, H * W * C_OUT}, grad_vals, Execution_Target::VULKAN_GPU);
    Tensor gpu_grad_in = gpu_layer.backward(gpu_grad_out);
    flushGpuEngine(true);

    const auto &gpu_out_data = gpu_out.getData();
    if (gpu_out_data.size() != B * H * W * C_OUT)
    {
        return failTestStep("Conv2dFp16CoopMatMultiCh", "output size mismatch");
    }
    auto [min_it, max_it] = std::minmax_element(gpu_out_data.begin(), gpu_out_data.end());
    if ((*max_it - *min_it) <= 1e-2f)
    {
        return failTestStep("Conv2dFp16CoopMatMultiCh", "output collapsed to constant values");
    }

    if (!verifyMatrix(gpu_out, cpu_out.getData(), 5e-2f))
    {
        return failTestStep("Conv2dFp16CoopMatMultiCh", "forward CPU/GPU parity mismatch");
    }
    if (!verifyMatrix(gpu_grad_in, cpu_grad_in.getData(), 5e-2f))
    {
        return failTestStep("Conv2dFp16CoopMatMultiCh", "input gradient CPU/GPU parity mismatch");
    }
    if (!verifyMatrix(gpu_layer.getWeightsGradient(), cpu_layer.getWeightsGradient().getData(), 1e-1f))
    {
        return failTestStep("Conv2dFp16CoopMatMultiCh", "weight gradient CPU/GPU parity mismatch");
    }
    if (!verifyMatrix(*gpu_params[1].second, cpu_params[1].second->getData(), 1e-1f))
    {
        return failTestStep("Conv2dFp16CoopMatMultiCh", "bias gradient CPU/GPU parity mismatch");
    }

    return true;
}

bool testNativeFp16ZeroCastPipeline(Execution_Target exec_target)
{
    if (exec_target != Execution_Target::VULKAN_GPU)
    {
        return true;
    }
    const auto &context = Execution_Engine::getInstance().getContext();
    if (!context.isFloat16Supported() || !context.isFloat16Enabled())
    {
        return true;
    }

    Neural_Network nn(exec_target);
    nn.addLayer<Conv2d_Layer>(4, 4, 1, 2, 2, 1, 0, exec_target);
    nn.addLayer<Batch_Norm_2d_Layer>(3, 3, 2, 1e-5f, 0.1f, exec_target);
    nn.addLayer<Gelu_Layer>(exec_target);
    nn.addLayer<Max_Pool_2d_Layer>(3, 3, 2, 2, 1, 0, exec_target);
    nn.addLayer<Linear_Layer>(2 * 2 * 2, 2, exec_target);
    nn.setOptimizer<Adam_Optimizer>(0.01f);
    nn.enableMixedPrecision(true);

    std::vector<float> in_data(16, 1.0f);
    for (size_t i = 0; i < 16; ++i) in_data[i] = static_cast<float>(i + 1) * 0.1f;
    Tensor input(1, 16, in_data, exec_target);
    Tensor target(1, 2, std::vector<float>{1.0f, 0.0f}, exec_target);

    Tensor out = nn.forward(input);
    const auto &out_data = out.getData();
    if (out_data.size() != 2) return false;
    for (float v : out_data)
    {
        if (std::isnan(v) || std::isinf(v)) return false;
    }

    nn.trainStep(input, target);

    Tensor out_after = nn.forward(input);
    const auto &out_after_data = out_after.getData();
    if (out_after_data.size() != 2) return false;
    for (float v : out_after_data)
    {
        if (std::isnan(v) || std::isinf(v)) return false;
    }

    return true;
}

bool testMaxPool2dLayer(Execution_Target exec_target)
{
    Max_Pool_2d_Layer layer(4, 4, 1, 2, 2, 0, exec_target);
    Tensor input_mat(1, 16, { 1.0f, 2.0f, 3.0f, 4.0f, 5.0f, 6.0f, 7.0f, 8.0f, 9.0f, 10.0f, 11.0f, 12.0f, 13.0f, 14.0f, 15.0f, 16.0f }, exec_target);

    Tensor out_mat = layer.forward(input_mat);
    bool fwd_ok = verifyMatrix(out_mat, { 6.0f, 8.0f, 14.0f, 16.0f });

    Tensor grad_out(1, 4, { 1.0f, 2.0f, 3.0f, 4.0f }, exec_target);
    Tensor grad_in = layer.backward(grad_out);
    bool bwd_ok = verifyMatrix(grad_in, { 0.0f, 0.0f, 0.0f, 0.0f,
                                         0.0f, 1.0f, 0.0f, 2.0f,
                                         0.0f, 0.0f, 0.0f, 0.0f,
                                         0.0f, 3.0f, 0.0f, 4.0f });

    return fwd_ok && bwd_ok;
}

bool testGlobalAvgPool2dLayer(Execution_Target exec_target)
{
    Global_Avg_Pool_2d_Layer layer(2, 2, 2, exec_target);
    Tensor input_mat(1, 8, { 1.0f, 2.0f, 3.0f, 4.0f, 5.0f, 6.0f, 7.0f, 8.0f }, exec_target);

    Tensor out_mat = layer.forward(input_mat);
    bool fwd_ok = verifyMatrix(out_mat, { 4.0f, 5.0f });

    Tensor grad_out(1, 2, { 4.0f, 8.0f }, exec_target);
    Tensor grad_in = layer.backward(grad_out);
    bool bwd_ok = verifyMatrix(grad_in, { 1.0f, 2.0f, 1.0f, 2.0f, 1.0f, 2.0f, 1.0f, 2.0f });

    return fwd_ok && bwd_ok;
}

bool testBatchNormLayer(Execution_Target exec_target)
{
    Batch_Norm_Layer layer(1, 1e-5f, 0.1f, exec_target);
    layer.setTrainingMode(true);

    Tensor input_mat(3, 1, { 1.0f, 2.0f, 3.0f }, exec_target);
    Tensor out_mat = layer.forward(input_mat);
    bool fwd_ok = verifyMatrix(out_mat, { -1.2247f, 0.0f, 1.2247f });

    Tensor grad_out(3, 1, { 1.0f, 2.0f, 1.0f }, exec_target);
    Tensor grad_in = layer.backward(grad_out);
    bool bwd_ok = verifyMatrix(grad_in, { -0.4082f, 0.8165f, -0.4082f });

    return fwd_ok && bwd_ok;
}

bool testBatchNorm2dLayer(Execution_Target exec_target)
{
    Batch_Norm_2d_Layer layer(1, 2, 1, 1e-5f, 0.1f, exec_target);
    layer.setTrainingMode(true);

    Tensor input_mat(2, 2, { 1.0f, 3.0f, 5.0f, 7.0f }, exec_target);
    Tensor out_mat = layer.forward(input_mat);
    bool fwd_ok = verifyMatrix(out_mat, { -1.34164f, -0.44721f, 0.44721f, 1.34164f });

    Tensor grad_out(2, 2, { 1.0f, 0.0f, 0.0f, 0.0f }, exec_target);
    Tensor grad_in = layer.backward(grad_out);
    bool bwd_ok = verifyMatrix(grad_in, { 0.13416f, -0.17889f, -0.04472f, 0.08944f });

    return fwd_ok && bwd_ok;
}

bool testResNetBlock2dLayer(Execution_Target exec_target)
{
    auto validateTensor = [](const Tensor& tensor, size_t expected_rows, size_t expected_columns, bool require_nonzero = false) -> bool
        {
            if (tensor.getExecutionTarget() == Execution_Target::VULKAN_GPU)
            {
                Execution_Engine::getInstance().executeGraph();
            }

            if (tensor.getRows() != expected_rows || tensor.getColumns() != expected_columns)
            {
                return false;
            }

            std::vector<float> tensor_data = tensor.getData();
            if (tensor_data.size() != expected_rows * expected_columns)
            {
                return false;
            }

            bool has_nonzero_value = false;
            for (float value : tensor_data)
            {
                if (std::isnan(value) || std::isinf(value))
                {
                    return false;
                }
                if (std::abs(value) > 1e-7f)
                {
                    has_nonzero_value = true;
                }
            }
            return require_nonzero ? has_nonzero_value : true;
        };

    auto validateParameters = [&validateTensor](const std::vector<std::pair<Tensor*, Tensor*>>& parameters, size_t expected_count) -> bool
        {
            if (parameters.size() != expected_count)
            {
                return false;
            }

            for (const auto& [param, grad] : parameters)
            {
                if (!param || !grad)
                {
                    return false;
                }
                if (!validateTensor(*param, param->getRows(), param->getColumns(), false))
                {
                    return false;
                }
                if (!validateTensor(*grad, grad->getRows(), grad->getColumns(), false))
                {
                    return false;
                }
            }
            return true;
        };

    constexpr size_t batch_size = 1;
    constexpr size_t input_height = 4;
    constexpr size_t input_width = 4;
    constexpr size_t input_channels = 16;
    constexpr size_t input_features = input_height * input_width * input_channels;

    std::vector<float> input_data(input_features);
    for (size_t i = 0; i < input_features; ++i)
    {
        input_data[i] = 0.01f * static_cast<float>((i % 17) + 1);
    }

    std::vector<float> grad_identity_data(input_features);
    for (size_t i = 0; i < input_features; ++i)
    {
        grad_identity_data[i] = 0.02f * static_cast<float>((i % 13) + 1);
    }

    Res_Net_Block_2d_Layer block_identity(input_height, input_width, input_channels, input_channels, 1, exec_target);
    Tensor input_identity(batch_size, input_features, input_data, exec_target);
    Tensor out_identity = block_identity.forward(input_identity);
    bool identity_fwd_ok = validateTensor(out_identity, batch_size, input_features, true);

    Tensor grad_output_identity(batch_size, input_features, grad_identity_data, exec_target);
    Tensor grad_in_identity = block_identity.backward(grad_output_identity);
    bool identity_bwd_ok = validateTensor(grad_in_identity, batch_size, input_features, true);
    bool identity_params_ok = validateParameters(block_identity.getParametersAndGradients(), 8);
    block_identity.resetGradient();

    constexpr size_t proj_out_channels = 32;
    constexpr size_t proj_stride = 2;
    constexpr size_t proj_out_height = (input_height + proj_stride - 1) / proj_stride;
    constexpr size_t proj_out_width = (input_width + proj_stride - 1) / proj_stride;
    constexpr size_t proj_out_features = proj_out_height * proj_out_width * proj_out_channels;

    std::vector<float> grad_proj_data(proj_out_features);
    for (size_t i = 0; i < proj_out_features; ++i)
    {
        grad_proj_data[i] = 0.02f * static_cast<float>((i % 11) + 1);
    }

    Res_Net_Block_2d_Layer block_proj(input_height, input_width, input_channels, proj_out_channels, proj_stride, exec_target);
    Tensor input_proj(batch_size, input_features, input_data, exec_target);
    Tensor out_proj = block_proj.forward(input_proj);
    bool proj_fwd_ok = validateTensor(out_proj, batch_size, proj_out_features, true);

    Tensor grad_output_proj(batch_size, proj_out_features, grad_proj_data, exec_target);
    Tensor grad_in_proj = block_proj.backward(grad_output_proj);
    bool proj_bwd_ok = validateTensor(grad_in_proj, batch_size, input_features, true);
    bool proj_params_ok = validateParameters(block_proj.getParametersAndGradients(), 12);
    block_proj.resetGradient();

    return identity_fwd_ok && identity_bwd_ok && identity_params_ok &&
        proj_fwd_ok && proj_bwd_ok && proj_params_ok;
}

bool testSigmoidLayer(Execution_Target exec_target)
{
    Sigmoid_Layer layer(exec_target);
    if (layer.getLayerType() != Layer_Type::SIGMOID ||
        layer.hasParameters() ||
        layer.isForwardCompleted())
    {
        return false;
    }

    Tensor unready_grad(1, 3, {1.0f, 1.0f, 1.0f}, exec_target);
    if (!expectThrows<std::logic_error>([&]() { (void)layer.backward(unready_grad); }))
    {
        return false;
    }

    Tensor input_mat(1, 3, {-1.0f, 0.0f, 1.0f}, exec_target);
    Tensor out_mat = layer.forward(input_mat);
    flushIfGpu(exec_target);
    if (!layer.isForwardCompleted() || !verifyMatrix(out_mat, {0.26894142f, 0.5f, 0.73105858f}, 1e-3f))
    {
        return false;
    }

    Tensor grad_out(1, 3, {1.0f, -2.0f, 0.5f}, exec_target);
    Tensor grad_in = layer.backward(grad_out);
    flushIfGpu(exec_target);
    if (!verifyMatrix(grad_in, {0.19661193f, -0.5f, 0.09830597f}, 1e-3f))
    {
        return false;
    }

    auto cloned = layer.clone();
    if (!cloned || cloned->getLayerType() != Layer_Type::SIGMOID)
    {
        return false;
    }
    layer.resetGradient();
    return !layer.isForwardCompleted();
}

bool testAslLoss(Execution_Target exec_target)
{
    if (!expectThrows<std::invalid_argument>([&]() { Asl_Cost(-0.1f, 4.0f, 0.05f, 1e-7f, exec_target); }) ||
        !expectThrows<std::invalid_argument>([&]() { Asl_Cost(1.0f, -1.0f, 0.05f, 1e-7f, exec_target); }) ||
        !expectThrows<std::invalid_argument>([&]() { Asl_Cost(1.0f, 4.0f, 1.0f, 1e-7f, exec_target); }) ||
        !expectThrows<std::invalid_argument>([&]() { Asl_Cost(1.0f, 4.0f, 0.05f, 0.0f, exec_target); }))
    {
        return false;
    }

    Asl_Cost asl(1.0f, 4.0f, 0.05f, 1e-7f, exec_target);
    if (asl.getType() != Cost_Type::ASL)
    {
        return false;
    }

    std::stringstream ss(std::ios::in | std::ios::out | std::ios::binary);
    asl.setGammaPos(2.0f);
    asl.setGammaNeg(3.0f);
    asl.setClipMargin(0.10f);
    asl.saveCheckpoint(ss);
    Asl_Cost loaded(0.0f, 0.0f, 0.0f, 1e-5f, exec_target);
    ss.seekg(0);
    loaded.loadCheckpoint(ss);
    if (!nearlyEqual(loaded.getGammaPos(), 2.0f, 1e-6f) ||
        !nearlyEqual(loaded.getGammaNeg(), 3.0f, 1e-6f) ||
        !nearlyEqual(loaded.getClipMargin(), 0.10f, 1e-6f))
    {
        return false;
    }

    Asl_Cost cost_fn(1.0f, 4.0f, 0.05f, 1e-7f, exec_target);
    Tensor pred_clipped(1, 2, {0.02f, 0.05f}, exec_target);
    Tensor tgt_clipped(1, 2, {0.0f, 0.0f}, exec_target);
    float clipped_loss = cost_fn.computeLoss(pred_clipped, tgt_clipped);
    Tensor clipped_grad = cost_fn.computeGradient(pred_clipped, tgt_clipped);
    flushIfGpu(exec_target);
    if (!nearlyEqual(clipped_loss, 0.0f, 1e-6f) || !verifyMatrix(clipped_grad, {0.0f, 0.0f}, 1e-6f))
    {
        return false;
    }

    const std::vector<float> pred_vals = {0.80f, 0.25f, 0.45f, 0.70f};
    const std::vector<float> tgt_vals = {1.0f, 0.0f, 1.0f, 0.0f};
    Tensor pred(Shape{2, 2}, pred_vals, exec_target);
    Tensor target(Shape{2, 2}, tgt_vals, exec_target);

    float loss_separate = cost_fn.computeLoss(pred, target);
    Tensor grad_separate = cost_fn.computeGradient(pred, target);
    Tensor grad_fused(exec_target);
    float loss_fused = cost_fn.computeLossAndGradient(pred, target, grad_fused);
    flushIfGpu(exec_target);
    if (!std::isfinite(loss_separate) || loss_separate <= 0.0f ||
        !nearlyEqual(loss_separate, loss_fused, 1e-5f) ||
        !verifyTensorsClose(grad_separate, grad_fused, 1e-4f))
    {
        return false;
    }

    Tensor grad_enqueued(exec_target);
    Tensor loss_enqueued(exec_target);
    cost_fn.enqueueLossAndGradient(pred, target, grad_enqueued, loss_enqueued);
    flushIfGpu(exec_target);
    const float loss_enqueued_val = loss_enqueued.getScalar() / static_cast<float>(pred.getTotalElements());
    if (!std::isfinite(loss_enqueued_val) ||
        !nearlyEqual(loss_separate, loss_enqueued_val, 1e-5f) ||
        !verifyTensorsClose(grad_separate, grad_enqueued, 1e-4f))
    {
        return false;
    }

    const auto grad_vec = grad_separate.getData();
    const double rel_err = computeNumericalGradientMaxRelErr(
        pred_vals,
        1e-3f,
        grad_vec,
        [&](const std::vector<float> &perturbed) {
            Tensor p(Shape{2, 2}, perturbed, exec_target);
            return cost_fn.computeLoss(p, target);
        });
    if (rel_err >= 1e-2)
    {
        return false;
    }

    Asl_Cost asl_ignore(0.0f, 2.0f, 0.05f, 1e-7f, exec_target);
    const std::vector<float> ign_pred_vals = {0.80f, 0.25f, 0.60f, 0.15f};
    const std::vector<float> ign_tgt_vals  = {1.0f, -1.0f, 0.0f, -1.0f};
    const std::vector<float> clean_pred_vals = {0.80f, 0.60f};
    const std::vector<float> clean_tgt_vals  = {1.0f, 0.0f};

    Tensor ign_pred(Shape{1, 4}, ign_pred_vals, exec_target);
    Tensor ign_tgt(Shape{1, 4}, ign_tgt_vals, exec_target);
    Tensor clean_pred(Shape{1, 2}, clean_pred_vals, exec_target);
    Tensor clean_tgt(Shape{1, 2}, clean_tgt_vals, exec_target);

    Tensor ign_grad(exec_target);
    Tensor clean_grad(exec_target);
    const float ign_loss = asl_ignore.computeLossAndGradient(ign_pred, ign_tgt, ign_grad, 2);
    const float clean_loss = asl_ignore.computeLossAndGradient(clean_pred, clean_tgt, clean_grad);

    Tensor ign_grad_enq(exec_target);
    Tensor ign_loss_enq_t(exec_target);
    asl_ignore.enqueueLossAndGradient(ign_pred, ign_tgt, ign_grad_enq, ign_loss_enq_t, 2);
    flushIfGpu(exec_target);
    const float ign_loss_enq = ign_loss_enq_t.getScalar() / 2.0f;

    const auto ign_g = ign_grad.getData();
    const auto ign_ge = ign_grad_enq.getData();
    const auto clean_g = clean_grad.getData();
    if (!nearlyEqual(ign_loss, clean_loss, 1e-5f) ||
        !nearlyEqual(ign_loss_enq, clean_loss, 1e-5f) ||
        !nearlyEqual(ign_g[1], 0.0f, 1e-7f) || !nearlyEqual(ign_g[3], 0.0f, 1e-7f) ||
        !nearlyEqual(ign_ge[1], 0.0f, 1e-7f) || !nearlyEqual(ign_ge[3], 0.0f, 1e-7f) ||
        !nearlyEqual(ign_g[0], clean_g[0], 1e-5f) || !nearlyEqual(ign_g[2], clean_g[1], 1e-5f) ||
        !nearlyEqual(ign_ge[0], clean_g[0], 1e-5f) || !nearlyEqual(ign_ge[2], clean_g[1], 1e-5f))
    {
        return false;
    }

    if (exec_target == Execution_Target::VULKAN_GPU)
    {
        Tensor fp16_pred(Shape{1, 4}, ign_pred_vals, Data_Type::FLOAT16, Execution_Target::VULKAN_GPU);
        Tensor fp16_tgt(Shape{1, 4}, ign_tgt_vals, Data_Type::FLOAT16, Execution_Target::VULKAN_GPU);
        Tensor fp16_grad(Execution_Target::VULKAN_GPU);
        const float fp16_loss = asl_ignore.computeLossAndGradient(fp16_pred, fp16_tgt, fp16_grad, 2);
        flushIfGpu(exec_target);
        const auto fp16_g = fp16_grad.getData();
        if (!nearlyEqual(fp16_loss, clean_loss, 5e-3f) ||
            !nearlyEqual(fp16_g[1], 0.0f, 1e-6f) || !nearlyEqual(fp16_g[3], 0.0f, 1e-6f) ||
            !nearlyEqual(fp16_g[0], clean_g[0], 5e-3f) || !nearlyEqual(fp16_g[2], clean_g[1], 5e-3f))
        {
            return false;
        }
    }

    return true;
}

bool testAvgPool2dLayer(Execution_Target exec_target)
{
    Avg_Pool_2d_Layer layer(4, 4, 1, 2, 2, 0, exec_target);
    Tensor input_mat(1, 16, {
        1.0f, 2.0f, 3.0f, 4.0f,
        5.0f, 6.0f, 7.0f, 8.0f,
        9.0f, 10.0f, 11.0f, 12.0f,
        13.0f, 14.0f, 15.0f, 16.0f}, exec_target);

    Tensor out_mat = layer.forward(input_mat);
    flushIfGpu(exec_target);
    if (!verifyMatrix(out_mat, {3.5f, 5.5f, 11.5f, 13.5f}, 1e-3f))
    {
        return false;
    }

    Tensor grad_out(1, 4, {1.0f, 2.0f, 3.0f, 4.0f}, exec_target);
    Tensor grad_in = layer.backward(grad_out);
    flushIfGpu(exec_target);
    if (!verifyMatrix(grad_in, {
        0.25f, 0.25f, 0.5f, 0.5f,
        0.25f, 0.25f, 0.5f, 0.5f,
        0.75f, 0.75f, 1.0f, 1.0f,
        0.75f, 0.75f, 1.0f, 1.0f}, 1e-3f))
    {
        return false;
    }

    Tensor pad_in(Shape{1, 2, 2, 1}, std::vector<float>{4.0f, 8.0f, 12.0f, 16.0f}, exec_target);
    Tensor pad_out(exec_target);
    ops::vision::avgpool2d(pad_in, pad_out, 2, 2, 1, 2, 1, 1);
    Tensor pad_grad_out(Shape{1, 3, 3, 1}, std::vector<float>(9, 4.0f), exec_target);
    Tensor pad_grad_in(exec_target);
    ops::vision::avgpool2dBackward(pad_grad_out, pad_grad_in, 2, 2, 1, 3, 3, 2, 1, 1);
    flushIfGpu(exec_target);

    if (pad_out.getShape() != Shape{1, 3, 3, 1} ||
        !verifyMatrix(pad_out, {1.0f, 3.0f, 2.0f, 4.0f, 10.0f, 6.0f, 3.0f, 7.0f, 4.0f}, 1e-3f) ||
        !verifyMatrix(pad_grad_in, {4.0f, 4.0f, 4.0f, 4.0f}, 1e-3f))
    {
        return false;
    }

    auto cloned = layer.clone();
    layer.resetGradient();
    return cloned != nullptr && expectThrows<std::logic_error>([&]() { (void)layer.backward(grad_out); });
}

bool testGlobalMaxPool2d(Execution_Target exec_target)
{
    const std::vector<float> in_vals = {
        1.0f, 8.0f, 5.0f, 2.0f, 3.0f, 6.0f, 4.0f, 7.0f,
        -3.0f, 0.0f, -1.0f, -4.0f, -5.0f, -2.0f, -2.0f, -1.0f};
    Tensor in_r4(Shape{2, 2, 2, 2}, in_vals, exec_target);
    Tensor out_r4(exec_target);
    Tensor mask_r4(exec_target);
    ops::vision::globalMaxPool2d(in_r4, out_r4, mask_r4, 2, 2, 2);

    Tensor dy_r4(Shape{2, 1, 1, 2}, std::vector<float>{1.5f, -2.0f, 3.0f, 4.0f}, exec_target);
    Tensor dx_r4(exec_target);
    ops::vision::globalMaxPool2dBackward(dy_r4, mask_r4, dx_r4, 2, 2, 2);
    flushIfGpu(exec_target);

    const std::vector<float> expected_out = {5.0f, 8.0f, -1.0f, 0.0f};
    const std::vector<float> expected_dx = {
        0.0f, -2.0f, 1.5f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f,
        0.0f, 4.0f, 3.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
    if (out_r4.getShape() != Shape{2, 2} ||
        dx_r4.getShape() != Shape{2, 2, 2, 2} ||
        !verifyMatrix(out_r4, expected_out, 1e-4f) ||
        !verifyMatrix(dx_r4, expected_dx, 1e-4f))
    {
        return false;
    }

    Tensor in_r2(Shape{2, 8}, in_vals, exec_target);
    Tensor out_r2(exec_target);
    Tensor mask_r2(exec_target);
    ops::vision::globalMaxPool2d(in_r2, out_r2, mask_r2, 2, 2, 2);
    Tensor dy_r2(Shape{2, 2}, std::vector<float>{1.5f, -2.0f, 3.0f, 4.0f}, exec_target);
    Tensor dx_r2(exec_target);
    ops::vision::globalMaxPool2dBackward(dy_r2, mask_r2, dx_r2, 2, 2, 2);
    flushIfGpu(exec_target);
    if (out_r2.getShape() != Shape{2, 2} ||
        dx_r2.getShape() != Shape{2, 8} ||
        !verifyMatrix(out_r2, expected_out, 1e-4f) ||
        !verifyMatrix(dx_r2, expected_dx, 1e-4f))
    {
        return false;
    }

    Tensor empty_in(Shape{0, 2, 2, 2}, exec_target);
    Tensor empty_out(exec_target), empty_mask(exec_target);
    ops::vision::globalMaxPool2d(empty_in, empty_out, empty_mask, 2, 2, 2);
    flushIfGpu(exec_target);
    return empty_out.getShape() == Shape{0, 2};
}
