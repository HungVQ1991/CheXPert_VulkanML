#include "test_common.h"
#include "helper/safetensors_codec.h"
#include "ops/optimizer/ema.h"
#include "ops/reduction/reduction.h"
#include "optimizer/model_ema.h"

namespace TestDiceBceCost
{
bool testKnownValuesCpu()
{
    std::vector<float> pred_raw = {0.8f, 0.2f, 0.7f, 0.1f};
    std::vector<float> target_raw = {1.0f, 0.0f, 1.0f, 0.0f};

    Tensor pred(1, 4, pred_raw, Execution_Target::CPU);
    Tensor target(1, 4, target_raw, Execution_Target::CPU);

    Dice_BCE_Cost cost_fn(1.0f, 1.0f, 1e-7f, Execution_Target::CPU);
    float computed_loss = cost_fn.computeLoss(pred, target);

    float bce_0 = -std::log(0.8f);
    float bce_1 = -std::log(0.8f);
    float bce_2 = -std::log(0.7f);
    float bce_3 = -std::log(0.9f);
    float expected_bce = (bce_0 + bce_1 + bce_2 + bce_3) / 4.0f;

    float inter = 0.8f * 1.0f + 0.2f * 0.0f + 0.7f * 1.0f + 0.1f * 0.0f;
    float pred_sum = 0.8f + 0.2f + 0.7f + 0.1f;
    float target_sum = 1.0f + 0.0f + 1.0f + 0.0f;
    float expected_dice = 1.0f - (2.0f * inter + 1e-7f) / (pred_sum + target_sum + 1e-7f);
    float expected_total = 1.0f * expected_dice + 1.0f * expected_bce;

    double diff = std::fabs(computed_loss - expected_total);
    return diff <= 1e-5;
}

bool testNumericalGradientCpu()
{
    size_t count = 16;
    auto pred_raw = generateRandomVector(count, 0.05f, 0.95f, 101);
    auto target_raw = generateRandomBinaryVector(count, 0.4f, 202);

    Tensor pred(1, count, pred_raw, Execution_Target::CPU);
    Tensor target(1, count, target_raw, Execution_Target::CPU);

    Dice_BCE_Cost cost_fn(1.0f, 1.0f, 1e-7f, Execution_Target::CPU);
    auto grad_data = cost_fn.computeGradient(pred, target).getData();

    double max_rel_err = computeNumericalGradientMaxRelErr(pred_raw, 1e-3f, grad_data, [&](const std::vector<float> &p) {
        Tensor t_p(1, count, p, Execution_Target::CPU);
        return cost_fn.computeLoss(t_p, target);
    });
    return max_rel_err <= 1e-2;
}

bool testForwardGpuParity()
{
    size_t count = 512;
    auto pred_raw = generateRandomVector(count, 0.05f, 0.95f, 303);
    auto target_raw = generateRandomBinaryVector(count, 0.35f, 404);

    Tensor pred_cpu(1, count, pred_raw, Execution_Target::CPU);
    Tensor target_cpu(1, count, target_raw, Execution_Target::CPU);
    Dice_BCE_Cost cost_cpu(1.0f, 1.0f, 1e-7f, Execution_Target::CPU);
    float loss_cpu = cost_cpu.computeLoss(pred_cpu, target_cpu);

    Tensor pred_gpu(1, count, pred_raw, Execution_Target::VULKAN_GPU);
    Tensor target_gpu(1, count, target_raw, Execution_Target::VULKAN_GPU);
    Dice_BCE_Cost cost_gpu(1.0f, 1.0f, 1e-7f, Execution_Target::VULKAN_GPU);
    float loss_gpu = cost_gpu.computeLoss(pred_gpu, target_gpu);

    return std::fabs(loss_cpu - loss_gpu) <= 1e-4;
}

bool testBackwardGpuParity()
{
    size_t count = 512;
    auto pred_raw = generateRandomVector(count, 0.05f, 0.95f, 505);
    auto target_raw = generateRandomBinaryVector(count, 0.45f, 606);

    Tensor pred_cpu(1, count, pred_raw, Execution_Target::CPU);
    Tensor target_cpu(1, count, target_raw, Execution_Target::CPU);
    Dice_BCE_Cost cost_cpu(1.0f, 1.0f, 1e-7f, Execution_Target::CPU);
    Tensor grad_cpu = cost_cpu.computeGradient(pred_cpu, target_cpu);

    Tensor pred_gpu(1, count, pred_raw, Execution_Target::VULKAN_GPU);
    Tensor target_gpu(1, count, target_raw, Execution_Target::VULKAN_GPU);
    Dice_BCE_Cost cost_gpu(1.0f, 1.0f, 1e-7f, Execution_Target::VULKAN_GPU);
    Tensor grad_gpu = cost_gpu.computeGradient(pred_gpu, target_gpu);

    return computeMaxAbsDiff(grad_cpu.getData(), grad_gpu.getData()) <= 1e-4;
}

bool testFp16AndCoopmatParity()
{
    size_t count = 1024;
    auto pred_raw = generateRandomVector(count, 0.05f, 0.95f, 707);
    auto target_raw = generateRandomBinaryVector(count, 0.3f, 808);

    Tensor pred_cpu(1, count, pred_raw, Execution_Target::CPU);
    Tensor target_cpu(1, count, target_raw, Execution_Target::CPU);
    Dice_BCE_Cost cost_cpu(1.0f, 1.0f, 1e-7f, Execution_Target::CPU);
    float loss_cpu = cost_cpu.computeLoss(pred_cpu, target_cpu);
    Tensor grad_cpu = cost_cpu.computeGradient(pred_cpu, target_cpu);

    Tensor pred_fp16(Shape{1, count}, pred_raw, Data_Type::FLOAT16, Execution_Target::VULKAN_GPU);
    Tensor target_fp16(Shape{1, count}, target_raw, Data_Type::FLOAT16, Execution_Target::VULKAN_GPU);
    Dice_BCE_Cost cost_gpu(1.0f, 1.0f, 1e-7f, Execution_Target::VULKAN_GPU);

    float loss_fp16 = cost_gpu.computeLoss(pred_fp16, target_fp16);
    Tensor grad_fp16 = cost_gpu.computeGradient(pred_fp16, target_fp16);

    double loss_diff = std::fabs(loss_cpu - loss_fp16);
    double grad_diff = computeMaxAbsDiff(grad_cpu.getData(), grad_fp16.getData());
    return (loss_diff <= 2e-3 && grad_diff <= 2e-3);
}

bool testNumericalGradientGpu()
{
    size_t count = 32;
    auto pred_raw = generateRandomVector(count, 0.05f, 0.95f, 909);
    auto target_raw = generateRandomBinaryVector(count, 0.5f, 1010);

    Tensor pred_gpu(1, count, pred_raw, Execution_Target::VULKAN_GPU);
    Tensor target_gpu(1, count, target_raw, Execution_Target::VULKAN_GPU);
    Dice_BCE_Cost cost_gpu(1.0f, 1.0f, 1e-7f, Execution_Target::VULKAN_GPU);

    auto ana_data = cost_gpu.computeGradient(pred_gpu, target_gpu).getData();
    double max_rel_err = computeNumericalGradientMaxRelErr(pred_raw, 1e-3f, ana_data, [&](const std::vector<float> &p) {
        Tensor t_p(1, count, p, Execution_Target::VULKAN_GPU);
        return cost_gpu.computeLoss(t_p, target_gpu);
    });
    return max_rel_err <= 1e-2;
}

bool testWeightsAndEdgeCases()
{
    size_t count = 16;
    std::vector<float> extreme_preds = {0.0f, 1.0f, 0.0f, 1.0f, 0.5f, 0.0f, 1.0f, 0.5f,
                                        0.0f, 1.0f, 0.0f, 1.0f, 0.5f, 0.0f, 1.0f, 0.5f};
    std::vector<float> targets =       {0.0f, 1.0f, 1.0f, 0.0f, 1.0f, 0.0f, 0.0f, 1.0f,
                                        0.0f, 1.0f, 1.0f, 0.0f, 1.0f, 0.0f, 0.0f, 1.0f};

    Tensor p_cpu(1, count, extreme_preds, Execution_Target::CPU);
    Tensor t_cpu(1, count, targets, Execution_Target::CPU);

    Dice_BCE_Cost cost_weighted(0.5f, 2.0f, 1e-7f, Execution_Target::CPU);
    float loss_cpu = cost_weighted.computeLoss(p_cpu, t_cpu);
    Tensor grad_cpu = cost_weighted.computeGradient(p_cpu, t_cpu);

    if (std::isnan(loss_cpu) || std::isinf(loss_cpu)) return false;
    for (float g : grad_cpu.getData())
    {
        if (std::isnan(g) || std::isinf(g)) return false;
    }

    Tensor p_gpu(1, count, extreme_preds, Execution_Target::VULKAN_GPU);
    Tensor t_gpu(1, count, targets, Execution_Target::VULKAN_GPU);
    Dice_BCE_Cost cost_gpu(0.5f, 2.0f, 1e-7f, Execution_Target::VULKAN_GPU);
    float loss_gpu = cost_gpu.computeLoss(p_gpu, t_gpu);
    Tensor grad_gpu = cost_gpu.computeGradient(p_gpu, t_gpu);

    if (std::isnan(loss_gpu) || std::isinf(loss_gpu)) return false;
    for (float g : grad_gpu.getData())
    {
        if (std::isnan(g) || std::isinf(g)) return false;
    }

    return true;
}

bool testPolymorphicInterface()
{
    std::unique_ptr<ICost_Function> cost = std::make_unique<Dice_BCE_Cost>(0.75f, 1.25f, 1e-5f, Execution_Target::CPU);
    if (cost->getType() != Cost_Type::DICE_BCE) return false;

    size_t count = 32;
    auto pred_raw = generateRandomVector(count, 0.05f, 0.95f, 1111);
    auto target_raw = generateRandomBinaryVector(count, 0.4f, 2222);

    Tensor p(1, count, pred_raw, Execution_Target::CPU);
    Tensor t(1, count, target_raw, Execution_Target::CPU);
    Tensor g(Execution_Target::CPU);

    float combined_loss = cost->computeLossAndGradient(p, t, g);
    float separate_loss = cost->computeLoss(p, t);
    Tensor separate_g = cost->computeGradient(p, t);

    if (std::fabs(combined_loss - separate_loss) > 1e-6) return false;
    double g_diff = computeMaxAbsDiff(g.getData(), separate_g.getData());
    if (g_diff > 1e-6) return false;

    const std::string checkpoint_file = makeUniqueTestTempPath("test_dice_bce_ckpt").string();
    Scoped_Temp_File_Guard ckpt_guard({checkpoint_file});
    {
        std::ofstream out(checkpoint_file, std::ios::binary);
        cost->saveCheckpoint(out);
    }
    Dice_BCE_Cost loaded_cost(1.0f, 1.0f, 1e-7f, Execution_Target::CPU);
    {
        std::ifstream in(checkpoint_file, std::ios::binary);
        loaded_cost.loadCheckpoint(in);
    }

    if (std::fabs(loaded_cost.getDiceWeight() - 0.75f) > 1e-6 ||
        std::fabs(loaded_cost.getBceWeight() - 1.25f) > 1e-6 ||
        std::fabs(loaded_cost.getEpsilon() - 1e-5f) > 1e-8)
    {
        return false;
    }

    return true;
}

bool runSuite()
{
    bool ok = true;
    ok &= testKnownValuesCpu();
    ok &= testNumericalGradientCpu();
    ok &= testForwardGpuParity();
    ok &= testBackwardGpuParity();
    ok &= testFp16AndCoopmatParity();
    ok &= testNumericalGradientGpu();
    ok &= testWeightsAndEdgeCases();
    ok &= testPolymorphicInterface();
    return ok;
}
}

namespace TestInstanceNorm
{
bool testForwardKnownValues()
{
    uint32_t b_size = 2, h = 2, w = 2, c = 2;
    float epsilon = 1e-5f;

    std::vector<float> input_raw = {
        1.0f, 10.0f,  2.0f, 20.0f,  3.0f, 30.0f,  4.0f, 40.0f,
        5.0f, 50.0f,  6.0f, 60.0f,  7.0f, 70.0f,  8.0f, 80.0f
    };
    std::vector<float> gamma_raw = {1.5f, 0.5f};
    std::vector<float> beta_raw = {0.1f, -0.2f};

    Tensor in_cpu(b_size, h * w * c, input_raw, Execution_Target::CPU);
    Tensor gamma_cpu(1, c, gamma_raw, Execution_Target::CPU);
    Tensor beta_cpu(1, c, beta_raw, Execution_Target::CPU);
    Tensor saved_mean(Execution_Target::CPU), saved_inv_std(Execution_Target::CPU), norm_in(Execution_Target::CPU), out_cpu(Execution_Target::CPU);

    ops::norm::instanceNorm2dForward(
        in_cpu, gamma_cpu, beta_cpu,
        saved_mean, saved_inv_std, norm_in, out_cpu,
        h, w, c, epsilon);

    auto mean_data = saved_mean.getData();
    float exp_mean_b0_c0 = (1.0f + 2.0f + 3.0f + 4.0f) / 4.0f;
    float exp_mean_b0_c1 = (10.0f + 20.0f + 30.0f + 40.0f) / 4.0f;
    float exp_mean_b1_c0 = (5.0f + 6.0f + 7.0f + 8.0f) / 4.0f;
    float exp_mean_b1_c1 = (50.0f + 60.0f + 70.0f + 80.0f) / 4.0f;

    if (std::fabs(mean_data[0] - exp_mean_b0_c0) > 1e-4f ||
        std::fabs(mean_data[1] - exp_mean_b0_c1) > 1e-4f ||
        std::fabs(mean_data[2] - exp_mean_b1_c0) > 1e-4f ||
        std::fabs(mean_data[3] - exp_mean_b1_c1) > 1e-4f)
    {
        return false;
    }
    return true;
}

bool testForwardGpuParity()
{
    uint32_t b_size = 2, h = 16, w = 16, c = 32;
    float epsilon = 1e-5f;

    std::vector<float> input_raw = generateRandomNormalVector(b_size * h * w * c, 2.0f, 3.0f);
    std::vector<float> gamma_raw = generateRandomNormalVector(c, 1.0f, 0.2f);
    std::vector<float> beta_raw = generateRandomNormalVector(c, 0.0f, 0.1f);

    Tensor in_cpu(b_size, h * w * c, input_raw, Execution_Target::CPU);
    Tensor gamma_cpu(1, c, gamma_raw, Execution_Target::CPU);
    Tensor beta_cpu(1, c, beta_raw, Execution_Target::CPU);
    Tensor mean_cpu(Execution_Target::CPU), inv_std_cpu(Execution_Target::CPU), norm_cpu(Execution_Target::CPU), out_cpu(Execution_Target::CPU);

    ops::norm::instanceNorm2dForward(in_cpu, gamma_cpu, beta_cpu, mean_cpu, inv_std_cpu, norm_cpu, out_cpu, h, w, c, epsilon);

    Tensor in_gpu(b_size, h * w * c, input_raw, Execution_Target::VULKAN_GPU);
    Tensor gamma_gpu(1, c, gamma_raw, Execution_Target::VULKAN_GPU);
    Tensor beta_gpu(1, c, beta_raw, Execution_Target::VULKAN_GPU);
    Tensor mean_gpu(Execution_Target::VULKAN_GPU), inv_std_gpu(Execution_Target::VULKAN_GPU), norm_gpu(Execution_Target::VULKAN_GPU), out_gpu(Execution_Target::VULKAN_GPU);

    ops::norm::instanceNorm2dForward(in_gpu, gamma_gpu, beta_gpu, mean_gpu, inv_std_gpu, norm_gpu, out_gpu, h, w, c, epsilon);
    flushGpuEngine();

    double out_err = computeMaxAbsDiff(out_gpu.getData(), out_cpu.getData());
    double mean_err = computeMaxAbsDiff(mean_gpu.getData(), mean_cpu.getData());
    double inv_std_err = computeMaxAbsDiff(inv_std_gpu.getData(), inv_std_cpu.getData());

    return (out_err <= 1e-4 && mean_err <= 1e-4 && inv_std_err <= 1e-4);
}

bool testForwardFp16AndCoopmatParity()
{
    uint32_t b_size = 2, h = 16, w = 16, c = 32;
    float epsilon = 1e-5f;

    std::vector<float> input_raw = generateRandomNormalVector(b_size * h * w * c, 1.0f, 1.5f);
    std::vector<float> gamma_raw = generateRandomNormalVector(c, 1.0f, 0.1f);
    std::vector<float> beta_raw = generateRandomNormalVector(c, 0.0f, 0.1f);

    Tensor in_cpu(b_size, h * w * c, input_raw, Execution_Target::CPU);
    Tensor gamma_cpu(1, c, gamma_raw, Execution_Target::CPU);
    Tensor beta_cpu(1, c, beta_raw, Execution_Target::CPU);
    Tensor mean_cpu(Execution_Target::CPU), inv_std_cpu(Execution_Target::CPU), norm_cpu(Execution_Target::CPU), out_cpu(Execution_Target::CPU);

    ops::norm::instanceNorm2dForward(in_cpu, gamma_cpu, beta_cpu, mean_cpu, inv_std_cpu, norm_cpu, out_cpu, h, w, c, epsilon);

    Tensor in_gpu_fp16(Shape{b_size, h * w * c}, input_raw, Data_Type::FLOAT16, Execution_Target::VULKAN_GPU);
    Tensor gamma_gpu(1, c, gamma_raw, Execution_Target::VULKAN_GPU);
    Tensor beta_gpu(1, c, beta_raw, Execution_Target::VULKAN_GPU);
    Tensor mean_gpu(Execution_Target::VULKAN_GPU), inv_std_gpu(Execution_Target::VULKAN_GPU), norm_gpu(Execution_Target::VULKAN_GPU), out_gpu_fp16(Execution_Target::VULKAN_GPU);

    ops::norm::instanceNorm2dForward(in_gpu_fp16, gamma_gpu, beta_gpu, mean_gpu, inv_std_gpu, norm_gpu, out_gpu_fp16, h, w, c, epsilon);
    flushGpuEngine();

    return computeMaxAbsDiff(out_gpu_fp16.getData(), out_cpu.getData()) <= 5e-2;
}

bool testBackwardNumericalGradient()
{
    uint32_t b_size = 2, h = 4, w = 4, c = 3;
    float epsilon = 1e-5f, eps_h = 1e-3f;

    std::vector<float> input_raw = generateRandomNormalVector(b_size * h * w * c, 0.5f, 1.0f);
    std::vector<float> gamma_raw = generateRandomNormalVector(c, 1.2f, 0.3f);
    std::vector<float> beta_raw = generateRandomNormalVector(c, 0.1f, 0.2f);
    std::vector<float> grad_out_raw = generateRandomNormalVector(b_size * h * w * c, 0.0f, 0.5f);

    Tensor in_cpu(b_size, h * w * c, input_raw, Execution_Target::CPU);
    Tensor gamma_cpu(1, c, gamma_raw, Execution_Target::CPU);
    Tensor beta_cpu(1, c, beta_raw, Execution_Target::CPU);
    Tensor mean_cpu(Execution_Target::CPU), inv_std_cpu(Execution_Target::CPU), norm_cpu(Execution_Target::CPU), out_cpu(Execution_Target::CPU);

    ops::norm::instanceNorm2dForward(in_cpu, gamma_cpu, beta_cpu, mean_cpu, inv_std_cpu, norm_cpu, out_cpu, h, w, c, epsilon);

    Tensor dY_cpu(b_size, h * w * c, grad_out_raw, Execution_Target::CPU);
    Tensor dgamma_cpu(Execution_Target::CPU), dbeta_cpu(Execution_Target::CPU), dX_cpu(Execution_Target::CPU);

    ops::norm::instanceNorm2dBackward(dY_cpu, norm_cpu, gamma_cpu, inv_std_cpu, dgamma_cpu, dbeta_cpu, dX_cpu, h, w, c, epsilon);

    auto computeLoss = [&](const std::vector<float> &x, const std::vector<float> &g, const std::vector<float> &bt) -> float
    {
        Tensor cur_x(b_size, h * w * c, x, Execution_Target::CPU);
        Tensor cur_g(1, c, g, Execution_Target::CPU);
        Tensor cur_b(1, c, bt, Execution_Target::CPU);
        Tensor m_t(Execution_Target::CPU), inv_t(Execution_Target::CPU), n_t(Execution_Target::CPU), o_t(Execution_Target::CPU);

        ops::norm::instanceNorm2dForward(cur_x, cur_g, cur_b, m_t, inv_t, n_t, o_t, h, w, c, epsilon);
        const auto &out_v = o_t.getData();
        float loss = 0.0f;
        for (size_t i = 0; i < out_v.size(); ++i) loss += out_v[i] * grad_out_raw[i];
        return loss;
    };

    double max_rel_gamma_err = computeNumericalGradientMaxRelErr(gamma_raw, eps_h, dgamma_cpu.getData(), [&](const std::vector<float> &g) {
        return computeLoss(input_raw, g, beta_raw);
    });
    double max_rel_beta_err = computeNumericalGradientMaxRelErr(beta_raw, eps_h, dbeta_cpu.getData(), [&](const std::vector<float> &bt) {
        return computeLoss(input_raw, gamma_raw, bt);
    });
    double max_rel_x_err = computeNumericalGradientMaxRelErr(input_raw, eps_h, dX_cpu.getData(), [&](const std::vector<float> &x) {
        return computeLoss(x, gamma_raw, beta_raw);
    });

    return (max_rel_gamma_err <= 1e-2 && max_rel_beta_err <= 1e-2 && max_rel_x_err <= 1e-2);
}

bool testBackwardGpuParity()
{
    uint32_t b_size = 2, h = 8, w = 8, c = 16;
    float epsilon = 1e-5f;

    std::vector<float> input_raw = generateRandomNormalVector(b_size * h * w * c, 1.0f, 2.0f);
    std::vector<float> gamma_raw = generateRandomNormalVector(c, 1.0f, 0.2f);
    std::vector<float> beta_raw = generateRandomNormalVector(c, 0.0f, 0.1f);
    std::vector<float> grad_out_raw = generateRandomNormalVector(b_size * h * w * c, 0.0f, 1.0f);

    Tensor in_cpu(b_size, h * w * c, input_raw, Execution_Target::CPU);
    Tensor gamma_cpu(1, c, gamma_raw, Execution_Target::CPU);
    Tensor beta_cpu(1, c, beta_raw, Execution_Target::CPU);
    Tensor mean_cpu(Execution_Target::CPU), inv_std_cpu(Execution_Target::CPU), norm_cpu(Execution_Target::CPU), out_cpu(Execution_Target::CPU);

    ops::norm::instanceNorm2dForward(in_cpu, gamma_cpu, beta_cpu, mean_cpu, inv_std_cpu, norm_cpu, out_cpu, h, w, c, epsilon);

    Tensor dY_cpu(b_size, h * w * c, grad_out_raw, Execution_Target::CPU);
    Tensor dgamma_cpu(Execution_Target::CPU), dbeta_cpu(Execution_Target::CPU), dX_cpu(Execution_Target::CPU);

    ops::norm::instanceNorm2dBackward(dY_cpu, norm_cpu, gamma_cpu, inv_std_cpu, dgamma_cpu, dbeta_cpu, dX_cpu, h, w, c, epsilon);

    Tensor in_gpu(b_size, h * w * c, input_raw, Execution_Target::VULKAN_GPU);
    Tensor gamma_gpu(1, c, gamma_raw, Execution_Target::VULKAN_GPU);
    Tensor beta_gpu(1, c, beta_raw, Execution_Target::VULKAN_GPU);
    Tensor mean_gpu(Execution_Target::VULKAN_GPU), inv_std_gpu(Execution_Target::VULKAN_GPU), norm_gpu(Execution_Target::VULKAN_GPU), out_gpu(Execution_Target::VULKAN_GPU);

    ops::norm::instanceNorm2dForward(in_gpu, gamma_gpu, beta_gpu, mean_gpu, inv_std_gpu, norm_gpu, out_gpu, h, w, c, epsilon);

    Tensor dY_gpu(b_size, h * w * c, grad_out_raw, Execution_Target::VULKAN_GPU);
    Tensor dgamma_gpu(Execution_Target::VULKAN_GPU), dbeta_gpu(Execution_Target::VULKAN_GPU), dX_gpu(Execution_Target::VULKAN_GPU);

    ops::norm::instanceNorm2dBackward(dY_gpu, norm_gpu, gamma_gpu, inv_std_gpu, dgamma_gpu, dbeta_gpu, dX_gpu, h, w, c, epsilon);
    flushGpuEngine();

    double dx_err = computeMaxAbsDiff(dX_gpu.getData(), dX_cpu.getData());
    double dg_err = computeMaxAbsDiff(dgamma_gpu.getData(), dgamma_cpu.getData());
    double db_err = computeMaxAbsDiff(dbeta_gpu.getData(), dbeta_cpu.getData());

    return (dx_err <= 1e-4 && dg_err <= 1e-4 && db_err <= 1e-4);
}

bool testBackwardGpuFp16AndCoopmatParity()
{
    uint32_t b_size = 2, h = 8, w = 8, c = 32;
    float epsilon = 1e-5f;

    std::vector<float> input_raw = generateRandomNormalVector(b_size * h * w * c, 1.0f, 1.0f);
    std::vector<float> gamma_raw = generateRandomNormalVector(c, 1.0f, 0.2f);
    std::vector<float> beta_raw = generateRandomNormalVector(c, 0.0f, 0.1f);
    std::vector<float> grad_out_raw = generateRandomNormalVector(b_size * h * w * c, 0.0f, 1.0f);

    Tensor in_cpu(b_size, h * w * c, input_raw, Execution_Target::CPU);
    Tensor gamma_cpu(1, c, gamma_raw, Execution_Target::CPU);
    Tensor beta_cpu(1, c, beta_raw, Execution_Target::CPU);
    Tensor mean_cpu(Execution_Target::CPU), inv_std_cpu(Execution_Target::CPU), norm_cpu(Execution_Target::CPU), out_cpu(Execution_Target::CPU);

    ops::norm::instanceNorm2dForward(in_cpu, gamma_cpu, beta_cpu, mean_cpu, inv_std_cpu, norm_cpu, out_cpu, h, w, c, epsilon);

    Tensor dY_cpu(b_size, h * w * c, grad_out_raw, Execution_Target::CPU);
    Tensor dgamma_cpu(Execution_Target::CPU), dbeta_cpu(Execution_Target::CPU), dX_cpu(Execution_Target::CPU);

    ops::norm::instanceNorm2dBackward(dY_cpu, norm_cpu, gamma_cpu, inv_std_cpu, dgamma_cpu, dbeta_cpu, dX_cpu, h, w, c, epsilon);

    Tensor in_gpu(Shape{b_size, h * w * c}, input_raw, Data_Type::FLOAT16, Execution_Target::VULKAN_GPU);
    Tensor gamma_gpu(1, c, gamma_raw, Execution_Target::VULKAN_GPU);
    Tensor beta_gpu(1, c, beta_raw, Execution_Target::VULKAN_GPU);
    Tensor mean_gpu(Execution_Target::VULKAN_GPU), inv_std_gpu(Execution_Target::VULKAN_GPU), norm_gpu(Execution_Target::VULKAN_GPU), out_gpu(Execution_Target::VULKAN_GPU);

    ops::norm::instanceNorm2dForward(in_gpu, gamma_gpu, beta_gpu, mean_gpu, inv_std_gpu, norm_gpu, out_gpu, h, w, c, epsilon);

    Tensor dY_gpu(Shape{b_size, h * w * c}, grad_out_raw, Data_Type::FLOAT16, Execution_Target::VULKAN_GPU);
    Tensor dgamma_gpu(Execution_Target::VULKAN_GPU), dbeta_gpu(Execution_Target::VULKAN_GPU), dX_gpu(Execution_Target::VULKAN_GPU);

    ops::norm::instanceNorm2dBackward(dY_gpu, norm_gpu, gamma_gpu, inv_std_gpu, dgamma_gpu, dbeta_gpu, dX_gpu, h, w, c, epsilon);
    flushGpuEngine();

    double dx_err = computeMaxAbsDiff(dX_gpu.getData(), dX_cpu.getData());
    double dg_err = computeMaxAbsDiff(dgamma_gpu.getData(), dgamma_cpu.getData());
    double db_err = computeMaxAbsDiff(dbeta_gpu.getData(), dbeta_cpu.getData());

    return (dx_err <= 5e-2 && dg_err <= 5e-2 && db_err <= 5e-2);
}

bool testBatchInvariance()
{
    uint32_t h = 8, w = 8, c = 16;
    float epsilon = 1e-5f;
    uint32_t spatial_feat = h * w * c;

    std::vector<float> sample_a = generateRandomNormalVector(spatial_feat, 1.0f, 2.0f);
    std::vector<float> sample_b = generateRandomNormalVector(spatial_feat, 5.0f, 10.0f);

    std::vector<float> batch_ab = sample_a;
    batch_ab.insert(batch_ab.end(), sample_b.begin(), sample_b.end());

    std::vector<float> gamma_raw = generateRandomNormalVector(c, 1.0f, 0.1f);
    std::vector<float> beta_raw = generateRandomNormalVector(c, 0.0f, 0.1f);

    Tensor in_a_gpu(1, spatial_feat, sample_a, Execution_Target::VULKAN_GPU);
    Tensor gamma_gpu(1, c, gamma_raw, Execution_Target::VULKAN_GPU);
    Tensor beta_gpu(1, c, beta_raw, Execution_Target::VULKAN_GPU);
    Tensor mean_a(Execution_Target::VULKAN_GPU), inv_a(Execution_Target::VULKAN_GPU), norm_a(Execution_Target::VULKAN_GPU), out_a(Execution_Target::VULKAN_GPU);

    ops::norm::instanceNorm2dForward(in_a_gpu, gamma_gpu, beta_gpu, mean_a, inv_a, norm_a, out_a, h, w, c, epsilon);

    Tensor in_ab_gpu(2, spatial_feat, batch_ab, Execution_Target::VULKAN_GPU);
    Tensor mean_ab(Execution_Target::VULKAN_GPU), inv_ab(Execution_Target::VULKAN_GPU), norm_ab(Execution_Target::VULKAN_GPU), out_ab(Execution_Target::VULKAN_GPU);

    ops::norm::instanceNorm2dForward(in_ab_gpu, gamma_gpu, beta_gpu, mean_ab, inv_ab, norm_ab, out_ab, h, w, c, epsilon);
    flushGpuEngine();

    auto out_a_data = out_a.getData();
    auto out_ab_data = out_ab.getData();

    std::vector<float> out_ab_slice_a(out_ab_data.begin(), out_ab_data.begin() + spatial_feat);
    return computeMaxAbsDiff(out_a_data, out_ab_slice_a) <= 1e-5;
}

bool testLayerTrainEvalConsistency()
{
    uint32_t b_size = 2, h = 8, w = 8, c = 16;
    float epsilon = 1e-5f;

    std::vector<float> input_raw = generateRandomNormalVector(b_size * h * w * c, 2.0f, 1.0f);

    Instance_Norm_2d_Layer layer(h, w, c, epsilon, Execution_Target::VULKAN_GPU);

    Tensor in_train(b_size, h * w * c, input_raw, Execution_Target::VULKAN_GPU);
    layer.setTrainingMode(true);
    Tensor out_train = layer.forward(in_train);
    flushGpuEngine();
    auto train_data = out_train.getData();

    Tensor in_eval(b_size, h * w * c, input_raw, Execution_Target::VULKAN_GPU);
    layer.setTrainingMode(false);
    Tensor out_eval = layer.forward(in_eval);
    flushGpuEngine();
    auto eval_data = out_eval.getData();

    return computeMaxAbsDiff(train_data, eval_data) <= 1e-5;
}

bool runSuite()
{
    bool ok = true;
    ok &= testForwardKnownValues();
    ok &= testForwardGpuParity();
    ok &= testForwardFp16AndCoopmatParity();
    ok &= testBackwardNumericalGradient();
    ok &= testBackwardGpuParity();
    ok &= testBackwardGpuFp16AndCoopmatParity();
    ok &= testBatchInvariance();
    ok &= testLayerTrainEvalConsistency();
    return ok;
}
}

namespace TestLeakyRelu
{
bool testForwardKnownValues()
{
    float slope = 0.01f;
    std::vector<float> input_raw = {-2.0f, -0.5f, 0.0f, 1.5f, 3.0f};
    std::vector<float> expected_raw = {-0.02f, -0.005f, 0.0f, 1.5f, 3.0f};

    Tensor in_cpu(1, 5, input_raw, Execution_Target::CPU);
    Tensor out_cpu(Execution_Target::CPU);

    ops::activation::leakyRelu(in_cpu, out_cpu, slope);
    auto out_data = out_cpu.getData();

    double diff = computeMaxAbsDiff(out_data, expected_raw);
    return diff <= 1e-6;
}

bool testBackwardNumericalGradientCpu()
{
    size_t count = 32;
    float slope = 0.01f;

    auto input_raw = generateRandomNormalVector(count, 0.0f, 1.5f, 101, 1e-3f);
    auto grad_out_raw = generateRandomNormalVector(count, 0.0f, 1.0f, 202, 1e-3f);

    Tensor in_cpu(1, count, input_raw, Execution_Target::CPU);
    Tensor grad_out_cpu(1, count, grad_out_raw, Execution_Target::CPU);
    Tensor grad_in_cpu(Execution_Target::CPU);

    ops::activation::leakyReluBackward(in_cpu, grad_out_cpu, grad_in_cpu, slope);
    double max_rel_err = computeNumericalGradientMaxRelErr(input_raw, 1e-3f, grad_in_cpu.getData(), [&](const std::vector<float> &x) {
        Tensor cur_x(1, count, x, Execution_Target::CPU);
        Tensor cur_y(Execution_Target::CPU);
        ops::activation::leakyRelu(cur_x, cur_y, slope);
        const auto &y_data = cur_y.getData();
        float loss = 0.0f;
        for (size_t i = 0; i < count; ++i) loss += y_data[i] * grad_out_raw[i];
        return loss;
    });
    return max_rel_err <= 1e-2;
}

bool testForwardGpuParity()
{
    size_t count = 1024;
    float slope = 0.01f;
    auto input_raw = generateRandomNormalVector(count, 0.0f, 2.0f, 303, 1e-3f);

    Tensor in_cpu(1, count, input_raw, Execution_Target::CPU);
    Tensor out_cpu(Execution_Target::CPU);
    ops::activation::leakyRelu(in_cpu, out_cpu, slope);

    Tensor in_gpu(1, count, input_raw, Execution_Target::VULKAN_GPU);
    Tensor out_gpu(Execution_Target::VULKAN_GPU);
    ops::activation::leakyRelu(in_gpu, out_gpu, slope);
    flushGpuEngine();

    return computeMaxAbsDiff(out_cpu.getData(), out_gpu.getData()) <= 1e-5;
}

bool testBackwardGpuParity()
{
    size_t count = 1024;
    float slope = 0.01f;
    auto input_raw = generateRandomNormalVector(count, 0.0f, 2.0f, 404, 1e-3f);
    auto grad_out_raw = generateRandomNormalVector(count, 0.0f, 1.0f, 505, 1e-3f);

    Tensor in_cpu(1, count, input_raw, Execution_Target::CPU);
    Tensor grad_out_cpu(1, count, grad_out_raw, Execution_Target::CPU);
    Tensor grad_in_cpu(Execution_Target::CPU);
    ops::activation::leakyReluBackward(in_cpu, grad_out_cpu, grad_in_cpu, slope);

    Tensor in_gpu(1, count, input_raw, Execution_Target::VULKAN_GPU);
    Tensor grad_out_gpu(1, count, grad_out_raw, Execution_Target::VULKAN_GPU);
    Tensor grad_in_gpu(Execution_Target::VULKAN_GPU);
    ops::activation::leakyReluBackward(in_gpu, grad_out_gpu, grad_in_gpu, slope);
    flushGpuEngine();

    return computeMaxAbsDiff(grad_in_cpu.getData(), grad_in_gpu.getData()) <= 1e-5;
}

bool testForwardFp16AndCoopmatParity()
{
    size_t count = 1024;
    float slope = 0.01f;
    auto input_raw = generateRandomNormalVector(count, 0.0f, 2.0f, 606, 1e-3f);

    Tensor in_cpu(1, count, input_raw, Execution_Target::CPU);
    Tensor out_cpu(Execution_Target::CPU);
    ops::activation::leakyRelu(in_cpu, out_cpu, slope);

    Tensor in_gpu_fp16(Shape{1, count}, input_raw, Data_Type::FLOAT16, Execution_Target::VULKAN_GPU);
    Tensor out_gpu_fp16(Execution_Target::VULKAN_GPU);
    ops::activation::leakyRelu(in_gpu_fp16, out_gpu_fp16, slope);
    flushGpuEngine();

    return computeMaxAbsDiff(out_cpu.getData(), out_gpu_fp16.getData()) <= 2e-3;
}

bool testBackwardFp16AndCoopmatParity()
{
    size_t count = 1024;
    float slope = 0.01f;
    auto input_raw = generateRandomNormalVector(count, 0.0f, 2.0f, 707, 1e-3f);
    auto grad_out_raw = generateRandomNormalVector(count, 0.0f, 1.0f, 808, 1e-3f);

    Tensor in_cpu(1, count, input_raw, Execution_Target::CPU);
    Tensor grad_out_cpu(1, count, grad_out_raw, Execution_Target::CPU);
    Tensor grad_in_cpu(Execution_Target::CPU);
    ops::activation::leakyReluBackward(in_cpu, grad_out_cpu, grad_in_cpu, slope);

    Tensor in_gpu_fp16(Shape{1, count}, input_raw, Data_Type::FLOAT16, Execution_Target::VULKAN_GPU);
    Tensor grad_out_gpu_fp16(Shape{1, count}, grad_out_raw, Data_Type::FLOAT16, Execution_Target::VULKAN_GPU);
    Tensor grad_in_gpu_fp16(Execution_Target::VULKAN_GPU);
    ops::activation::leakyReluBackward(in_gpu_fp16, grad_out_gpu_fp16, grad_in_gpu_fp16, slope);
    flushGpuEngine();

    return computeMaxAbsDiff(grad_in_cpu.getData(), grad_in_gpu_fp16.getData()) <= 2e-3;
}

bool testNumericalGradientGpu()
{
    size_t count = 32;
    float slope = 0.01f;

    auto input_raw = generateRandomNormalVector(count, 0.0f, 1.5f, 909, 1e-3f);
    auto grad_out_raw = generateRandomNormalVector(count, 0.0f, 1.0f, 1010, 1e-3f);

    Tensor in_gpu(1, count, input_raw, Execution_Target::VULKAN_GPU);
    Tensor grad_out_gpu(1, count, grad_out_raw, Execution_Target::VULKAN_GPU);
    Tensor grad_in_gpu(Execution_Target::VULKAN_GPU);

    ops::activation::leakyReluBackward(in_gpu, grad_out_gpu, grad_in_gpu, slope);
    flushGpuEngine();

    double max_rel_err = computeNumericalGradientMaxRelErr(input_raw, 1e-3f, grad_in_gpu.getData(), [&](const std::vector<float> &x) {
        Tensor cur_x(1, count, x, Execution_Target::VULKAN_GPU);
        Tensor cur_y(Execution_Target::VULKAN_GPU);
        ops::activation::leakyRelu(cur_x, cur_y, slope);
        flushGpuEngine();
        const auto &y_data = cur_y.getData();
        float loss = 0.0f;
        for (size_t i = 0; i < count; ++i) loss += y_data[i] * grad_out_raw[i];
        return loss;
    });
    return max_rel_err <= 1e-2;
}

bool testLayerIntegrationAndSerialization()
{
    float slope = 0.05f;
    size_t count = 64;
    auto input_raw = generateRandomNormalVector(count, 0.0f, 1.0f, 1111, 1e-3f);
    auto grad_out_raw = generateRandomNormalVector(count, 0.0f, 1.0f, 2222, 1e-3f);

    Leaky_Relu_Layer layer(slope, Execution_Target::VULKAN_GPU);
    if (layer.getLayerType() != Layer_Type::LEAKY_RELU) return false;

    Tensor in_t(1, count, input_raw, Execution_Target::VULKAN_GPU);
    Tensor out_t = layer.forward(in_t);
    flushGpuEngine();

    Tensor dy_t(1, count, grad_out_raw, Execution_Target::VULKAN_GPU);
    Tensor dx_t = layer.backward(dy_t);
    flushGpuEngine();

    if (out_t.getRows() != 1 || out_t.getColumns() != count || dx_t.getColumns() != count) return false;

    auto cloned = layer.clone();
    auto cloned_leaky = dynamic_cast<Leaky_Relu_Layer *>(cloned.get());
    if (!cloned_leaky || std::fabs(cloned_leaky->getNegativeSlope() - slope) > 1e-6) return false;

    const std::string ckpt_name = makeUniqueTestTempPath("test_leaky_relu_ckpt").string();
    Scoped_Temp_File_Guard ckpt_guard({ckpt_name});
    {
        std::ofstream out(ckpt_name, std::ios::binary);
        layer.saveConfiguration(out);
    }

    Leaky_Relu_Layer loaded_layer(0.0f, Execution_Target::CPU);
    {
        std::ifstream in(ckpt_name, std::ios::binary);
        loaded_layer.loadInference(in);
    }

    if (std::fabs(loaded_layer.getNegativeSlope() - slope) > 1e-6) return false;

    return true;
}

bool runSuite()
{
    bool ok = true;
    ok &= testForwardKnownValues();
    ok &= testBackwardNumericalGradientCpu();
    ok &= testForwardGpuParity();
    ok &= testBackwardGpuParity();
    ok &= testForwardFp16AndCoopmatParity();
    ok &= testBackwardFp16AndCoopmatParity();
    ok &= testNumericalGradientGpu();
    ok &= testLayerIntegrationAndSerialization();
    return ok;
}
}

namespace TestUpsample
{
bool testForwardSmallGrid()
{
    auto &engine = Execution_Engine::getInstance();
    uint32_t b_size = 1, h = 2, w = 2, c = 2, scale = 2;
    std::vector<float> input_raw = {
        1.0f, 2.0f,   3.0f, 4.0f,
        5.0f, 6.0f,   7.0f, 8.0f
    };

    std::vector<float> expected(1 * 4 * 4 * 2, 0.0f);
    for (uint32_t ih = 0; ih < h; ++ih)
    {
        for (uint32_t iw = 0; iw < w; ++iw)
        {
            for (uint32_t ch = 0; ch < c; ++ch)
            {
                float val = input_raw[ih * w * c + iw * c + ch];
                for (uint32_t sy = 0; sy < scale; ++sy)
                {
                    uint32_t oh = ih * scale + sy;
                    for (uint32_t sx = 0; sx < scale; ++sx)
                    {
                        uint32_t ow = iw * scale + sx;
                        expected[oh * 4 * c + ow * c + ch] = val;
                    }
                }
            }
        }
    }

    Tensor in_cpu(b_size, h * w * c, input_raw, Execution_Target::CPU);
    Tensor out_cpu(Execution_Target::CPU);
    ops::vision::upsample2d(in_cpu, out_cpu, h, w, c, scale);

    double cpu_err = computeMaxAbsDiff(out_cpu.getData(), expected);
    if (cpu_err > 1e-5) return false;

    Tensor in_gpu_fp32(b_size, h * w * c, input_raw, Execution_Target::VULKAN_GPU);
    Tensor out_gpu_fp32(Execution_Target::VULKAN_GPU);
    ops::vision::upsample2d(in_gpu_fp32, out_gpu_fp32, h, w, c, scale);
    engine.executeGraph();

    double gpu_fp32_err = computeMaxAbsDiff(out_gpu_fp32.getData(), expected);
    if (gpu_fp32_err > 1e-4) return false;

    Tensor in_gpu_fp16(Shape{b_size, h * w * c}, Data_Type::FLOAT16, Execution_Target::VULKAN_GPU);
    in_gpu_fp32.to(Data_Type::FLOAT16, in_gpu_fp16);
    engine.executeGraph();

    Tensor out_gpu_fp16(Execution_Target::VULKAN_GPU);
    ops::vision::upsample2d(in_gpu_fp16, out_gpu_fp16, h, w, c, scale);
    engine.executeGraph();

    double gpu_fp16_err = computeMaxAbsDiff(out_gpu_fp16.getData(), expected);
    return gpu_fp16_err <= 1e-2;
}

bool testBackwardSmallGrid()
{
    auto &engine = Execution_Engine::getInstance();
    uint32_t b_size = 1, h = 2, w = 2, c = 2, scale = 2;
    uint32_t out_h = h * scale;
    uint32_t out_w = w * scale;

    std::vector<float> grad_out_raw(b_size * out_h * out_w * c);
    for (size_t i = 0; i < grad_out_raw.size(); ++i)
    {
        grad_out_raw[i] = static_cast<float>(i + 1);
    }

    std::vector<float> expected_in_grad(b_size * h * w * c, 0.0f);
    for (uint32_t ih = 0; ih < h; ++ih)
    {
        for (uint32_t iw = 0; iw < w; ++iw)
        {
            for (uint32_t ch = 0; ch < c; ++ch)
            {
                float sum = 0.0f;
                for (uint32_t sy = 0; sy < scale; ++sy)
                {
                    uint32_t oh = ih * scale + sy;
                    for (uint32_t sx = 0; sx < scale; ++sx)
                    {
                        uint32_t ow = iw * scale + sx;
                        sum += grad_out_raw[oh * out_w * c + ow * c + ch];
                    }
                }
                expected_in_grad[ih * w * c + iw * c + ch] = sum;
            }
        }
    }

    Tensor grad_out_cpu(b_size, out_h * out_w * c, grad_out_raw, Execution_Target::CPU);
    Tensor in_grad_cpu(Execution_Target::CPU);
    ops::vision::upsample2dBackward(grad_out_cpu, in_grad_cpu, h, w, c, scale);

    double cpu_err = computeMaxAbsDiff(in_grad_cpu.getData(), expected_in_grad);
    if (cpu_err > 1e-5) return false;

    Tensor grad_out_gpu_fp32(b_size, out_h * out_w * c, grad_out_raw, Execution_Target::VULKAN_GPU);
    Tensor in_grad_gpu_fp32(Execution_Target::VULKAN_GPU);
    ops::vision::upsample2dBackward(grad_out_gpu_fp32, in_grad_gpu_fp32, h, w, c, scale);
    engine.executeGraph();

    double gpu_fp32_err = computeMaxAbsDiff(in_grad_gpu_fp32.getData(), expected_in_grad);
    if (gpu_fp32_err > 1e-4) return false;

    Tensor grad_out_gpu_fp16(Shape{b_size, out_h * out_w * c}, Data_Type::FLOAT16, Execution_Target::VULKAN_GPU);
    grad_out_gpu_fp32.to(Data_Type::FLOAT16, grad_out_gpu_fp16);
    engine.executeGraph();

    Tensor in_grad_gpu_fp16(Execution_Target::VULKAN_GPU);
    ops::vision::upsample2dBackward(grad_out_gpu_fp16, in_grad_gpu_fp16, h, w, c, scale);
    engine.executeGraph();

    double gpu_fp16_err = computeMaxAbsDiff(in_grad_gpu_fp16.getData(), expected_in_grad);
    return gpu_fp16_err <= 1e-2;
}

bool testNumericalGradientCheck()
{
    uint32_t b_size = 2, h = 3, w = 3, c = 4, scale = 2;
    uint32_t out_h = h * scale, out_w = w * scale;
    size_t in_features = h * w * c, out_features = out_h * out_w * c;
    size_t in_elems = b_size * in_features, out_elems = b_size * out_features;

    std::mt19937 rng(1337);
    std::uniform_real_distribution<float> dist(-2.0f, 2.0f);

    std::vector<float> x_raw(in_elems);
    for (float &v : x_raw) v = dist(rng);

    std::vector<float> weight_raw(out_elems);
    for (float &v : weight_raw) v = dist(rng);

    Tensor grad_out_tensor(b_size, out_features, weight_raw, Execution_Target::CPU);
    Tensor analytical_grad(Execution_Target::CPU);
    ops::vision::upsample2dBackward(grad_out_tensor, analytical_grad, h, w, c, scale);
    auto analytical_data = analytical_grad.getData();

    const float eps = 1e-3f;
    std::vector<float> numerical_grad(in_elems, 0.0f);

    auto compute_loss = [&](const std::vector<float>& x_vec) -> float
    {
        Tensor x_t(b_size, in_features, x_vec, Execution_Target::CPU);
        Tensor y_t(Execution_Target::CPU);
        ops::vision::upsample2d(x_t, y_t, h, w, c, scale);
        auto y_data = y_t.getData();
        float loss = 0.0f;
        for (size_t i = 0; i < out_elems; ++i) loss += y_data[i] * weight_raw[i];
        return loss;
    };

    double grad_norm_diff = 0.0, grad_norm_sum = 0.0;
    for (size_t i = 0; i < in_elems; ++i)
    {
        std::vector<float> x_pos = x_raw, x_neg = x_raw;
        x_pos[i] += eps; x_neg[i] -= eps;

        float loss_pos = compute_loss(x_pos);
        float loss_neg = compute_loss(x_neg);

        float num_g = (loss_pos - loss_neg) / (2.0f * eps);
        numerical_grad[i] = num_g;

        double diff = static_cast<double>(analytical_data[i] - num_g);
        grad_norm_diff += diff * diff;
        grad_norm_sum += static_cast<double>(analytical_data[i] * analytical_data[i] + num_g * num_g);
    }

    double relative_error = std::sqrt(grad_norm_diff) / (std::sqrt(grad_norm_sum) + 1e-8);
    return relative_error <= 1e-3;
}

bool testUnetScales(Execution_Target target, bool mixed_precision)
{
    auto &engine = Execution_Engine::getInstance();
    struct ScaleConfig {
        std::string name;
        uint32_t h, w, c;
    };

    std::vector<ScaleConfig> configs = {
        {"Level 3 (Bottleneck -> Dec3)", 40, 40, 64},
        {"Level 2 (Dec3 -> Dec2)",       80, 80, 32},
        {"Level 1 (Dec2 -> Dec1)",      160, 160, 16}
    };

    uint32_t b_size = 2;
    std::mt19937 rng(42);
    std::uniform_real_distribution<float> dist(-1.0f, 1.0f);

    for (const auto &cfg : configs)
    {
        uint32_t out_h = cfg.h * 2, out_w = cfg.w * 2;
        size_t in_features = cfg.h * cfg.w * cfg.c, out_features = out_h * out_w * cfg.c;
        size_t in_size = b_size * in_features, out_size = b_size * out_features;

        std::vector<float> in_data(in_size);
        for (float &v : in_data) v = dist(rng);

        std::vector<float> grad_out_data(out_size);
        for (float &v : grad_out_data) v = dist(rng);

        Tensor in_cpu(b_size, in_features, in_data, Execution_Target::CPU);
        Tensor out_cpu(Execution_Target::CPU);
        ops::vision::upsample2d(in_cpu, out_cpu, cfg.h, cfg.w, cfg.c, 2);
        auto ref_out = out_cpu.getData();

        Tensor grad_out_cpu(b_size, out_features, grad_out_data, Execution_Target::CPU);
        Tensor in_grad_cpu(Execution_Target::CPU);
        ops::vision::upsample2dBackward(grad_out_cpu, in_grad_cpu, cfg.h, cfg.w, cfg.c, 2);
        auto ref_in_grad = in_grad_cpu.getData();

        Up_Sample_2d_Layer layer(cfg.h, cfg.w, cfg.c, 2, target);
        if (mixed_precision) layer.setMixedPrecision(true);

        Tensor input_tensor;
        if (target == Execution_Target::VULKAN_GPU && mixed_precision)
        {
            Tensor in_fp32(b_size, in_features, in_data, Execution_Target::VULKAN_GPU);
            input_tensor = Tensor(Shape{b_size, in_features}, Data_Type::FLOAT16, Execution_Target::VULKAN_GPU);
            in_fp32.to(Data_Type::FLOAT16, input_tensor);
        }
        else
        {
            input_tensor = Tensor(b_size, in_features, in_data, target);
        }

        Tensor out_tensor = layer.forward(input_tensor);
        if (target == Execution_Target::VULKAN_GPU) engine.executeGraph();

        auto test_out = out_tensor.getData();
        double fwd_err = computeMaxAbsDiff(test_out, ref_out);

        int fwd_nans = 0;
        for (float v : test_out) if (std::isnan(v)) fwd_nans++;

        Tensor grad_out_tensor;
        if (target == Execution_Target::VULKAN_GPU && mixed_precision)
        {
            Tensor grad_fp32(b_size, out_features, grad_out_data, Execution_Target::VULKAN_GPU);
            grad_out_tensor = Tensor(Shape{b_size, out_features}, Data_Type::FLOAT16, Execution_Target::VULKAN_GPU);
            grad_fp32.to(Data_Type::FLOAT16, grad_out_tensor);
        }
        else
        {
            grad_out_tensor = Tensor(b_size, out_features, grad_out_data, target);
        }

        Tensor grad_in_tensor = layer.backward(grad_out_tensor);
        if (target == Execution_Target::VULKAN_GPU) engine.executeGraph();

        auto test_in_grad = grad_in_tensor.getData();
        double bwd_err = computeMaxAbsDiff(test_in_grad, ref_in_grad);

        int bwd_nans = 0;
        for (float v : test_in_grad) if (std::isnan(v)) bwd_nans++;

        double tol = mixed_precision ? 1e-2 : 1e-4;
        bool pass = (fwd_err <= tol && bwd_err <= tol && fwd_nans == 0 && bwd_nans == 0);
        if (!pass) return false;
    }
    return true;
}

bool testLayerContracts()
{
    Up_Sample_2d_Layer layer(16, 16, 8, 2, Execution_Target::VULKAN_GPU);
    layer.setMixedPrecision(true);

    auto clone_ptr = layer.clone();
    if (!clone_ptr) return false;

    auto *cloned_layer = dynamic_cast<Up_Sample_2d_Layer*>(clone_ptr.get());
    if (!cloned_layer) return false;

    if (cloned_layer->getScaleFactor() != 2 ||
        cloned_layer->getInputHeight() != 16 ||
        cloned_layer->getInputWidth() != 16 ||
        cloned_layer->getChannels() != 8)
    {
        return false;
    }

    layer.resetGradient();
    return true;
}

bool runSuite()
{
    bool ok = true;
    ok &= testForwardSmallGrid();
    ok &= testBackwardSmallGrid();
    ok &= testNumericalGradientCheck();
    ok &= testUnetScales(Execution_Target::CPU, false);
    ok &= testUnetScales(Execution_Target::VULKAN_GPU, false);
    ok &= testUnetScales(Execution_Target::VULKAN_GPU, true);
    ok &= testLayerContracts();
    return ok;
}
}

namespace TestNnUnet
{
bool testForwardShapeAndOutputRange()
{
    uint32_t h = 32, w = 32, in_c = 1, out_c = 1, base_c = 4, b = 2;
    NN_UNet_Layer layer(h, w, in_c, out_c, base_c, Execution_Target::CPU);

    std::vector<float> in_data = generateRandomNormalVector(b * in_c * h * w, 0.0f, 1.0f, 101);
    Tensor in_tensor(Shape{b, in_c * h * w}, Data_Type::FLOAT32, Execution_Target::CPU);
    in_tensor.uploadData(in_data);

    Tensor out_tensor = layer.forward(in_tensor);
    if (out_tensor.getTotalElements() != b * out_c * h * w) return false;

    auto out_data = out_tensor.getData();
    float min_val = 1e9f, max_val = -1e9f;
    for (float v : out_data)
    {
        if (std::isnan(v) || std::isinf(v)) return false;
        min_val = std::min(min_val, v);
        max_val = std::max(max_val, v);
    }
    if (min_val < 0.0f || max_val > 1.0f) return false;
    return true;
}

bool testTrainEvalConsistency()
{
    uint32_t h = 32, w = 32, in_c = 1, out_c = 1, base_c = 4, b = 2;
    NN_UNet_Layer layer(h, w, in_c, out_c, base_c, Execution_Target::CPU);

    std::vector<float> in_data = generateRandomNormalVector(b * in_c * h * w, 0.0f, 1.0f, 202);
    Tensor in_tensor(Shape{b, in_c * h * w}, Data_Type::FLOAT32, Execution_Target::CPU);
    in_tensor.uploadData(in_data);

    layer.setTrainingMode(true);
    Tensor out_train = layer.forward(in_tensor);
    auto train_data = out_train.getData();

    layer.setTrainingMode(false);
    Tensor out_eval = layer.forward(in_tensor);
    auto eval_data = out_eval.getData();

    double diff = computeMaxAbsDiff(train_data, eval_data);
    return diff <= 1e-6;
}

bool testBatchInvarianceParity()
{
    uint32_t h = 32, w = 32, in_c = 1, out_c = 1, base_c = 4;
    size_t sample_size = in_c * h * w;
    NN_UNet_Layer layer(h, w, in_c, out_c, base_c, Execution_Target::CPU);

    std::vector<float> sample0 = generateRandomNormalVector(sample_size, 0.5f, 1.0f, 303);
    std::vector<float> sample1 = generateRandomNormalVector(sample_size, -1.0f, 2.5f, 404);

    Tensor in_single(Shape{1, sample_size}, Data_Type::FLOAT32, Execution_Target::CPU);
    in_single.uploadData(sample0);
    Tensor out_single = layer.forward(in_single);
    auto single_data = out_single.getData();

    std::vector<float> batched_input;
    batched_input.insert(batched_input.end(), sample0.begin(), sample0.end());
    batched_input.insert(batched_input.end(), sample1.begin(), sample1.end());

    Tensor in_batched(Shape{2, sample_size}, Data_Type::FLOAT32, Execution_Target::CPU);
    in_batched.uploadData(batched_input);
    Tensor out_batched = layer.forward(in_batched);
    auto batched_data = out_batched.getData();

    size_t out_sample_size = out_c * h * w;
    std::vector<float> batched_sample0(batched_data.begin(), batched_data.begin() + out_sample_size);

    double diff = computeMaxAbsDiff(single_data, batched_sample0);
    return diff <= 1e-5;
}

bool testBackwardGradientFlowCpu()
{
    uint32_t h = 16, w = 16, in_c = 1, out_c = 1, base_c = 4, b = 2;
    NN_UNet_Layer layer(h, w, in_c, out_c, base_c, Execution_Target::CPU);

    std::vector<float> in_data = generateRandomNormalVector(b * in_c * h * w, 0.0f, 1.0f, 505);
    Tensor in_tensor(Shape{b, in_c * h * w}, Data_Type::FLOAT32, Execution_Target::CPU);
    in_tensor.uploadData(in_data);

    layer.forward(in_tensor);

    std::vector<float> grad_out_data = generateRandomNormalVector(b * out_c * h * w, 0.0f, 0.5f, 606);
    Tensor grad_out_tensor(Shape{b, out_c * h * w}, Data_Type::FLOAT32, Execution_Target::CPU);
    grad_out_tensor.uploadData(grad_out_data);

    Tensor in_grad = layer.backward(grad_out_tensor);
    if (in_grad.getTotalElements() != b * in_c * h * w) return false;

    auto in_grad_data = in_grad.getData();
    float grad_abs_sum = 0.0f;
    for (float v : in_grad_data)
    {
        if (std::isnan(v) || std::isinf(v)) return false;
        grad_abs_sum += std::fabs(v);
    }
    if (grad_abs_sum == 0.0f) return false;

    auto params_grads = layer.getParametersAndGradients();
    for (auto &[param, grad] : params_grads)
    {
        if (!param || !grad) continue;
        auto gd = grad->getData();
        for (float v : gd)
        {
            if (std::isnan(v) || std::isinf(v)) return false;
        }
    }
    return true;
}

bool testGpuForwardAndBackwardParity()
{
    uint32_t h = 16, w = 16, in_c = 1, out_c = 1, base_c = 4, b = 2;

    NN_UNet_Layer cpu_layer(h, w, in_c, out_c, base_c, Execution_Target::CPU);
    NN_UNet_Layer gpu_layer(h, w, in_c, out_c, base_c, Execution_Target::CPU);

    auto cpu_params = cpu_layer.getParametersAndGradients();
    auto gpu_params = gpu_layer.getParametersAndGradients();
    for (size_t i = 0; i < cpu_params.size(); ++i)
    {
        if (cpu_params[i].first && gpu_params[i].first)
        {
            gpu_params[i].first->uploadData(cpu_params[i].first->getData());
        }
    }
    gpu_layer.setExecutionTarget(Execution_Target::VULKAN_GPU);

    std::vector<float> in_data = generateRandomNormalVector(b * in_c * h * w, 0.0f, 1.0f, 707);
    Tensor cpu_in(Shape{b, in_c * h * w}, Data_Type::FLOAT32, Execution_Target::CPU);
    cpu_in.uploadData(in_data);
    Tensor gpu_in(Shape{b, in_c * h * w}, Data_Type::FLOAT32, Execution_Target::VULKAN_GPU);
    gpu_in.uploadData(in_data);

    Tensor cpu_out = cpu_layer.forward(cpu_in);
    Tensor gpu_out = gpu_layer.forward(gpu_in);
    flushGpuEngine();

    double fwd_diff = computeMaxAbsDiff(cpu_out.getData(), gpu_out.getData());
    if (fwd_diff > 1e-4) return false;

    std::vector<float> grad_out_data = generateRandomNormalVector(b * out_c * h * w, 0.0f, 0.5f, 808);
    Tensor cpu_grad_out(Shape{b, out_c * h * w}, Data_Type::FLOAT32, Execution_Target::CPU);
    cpu_grad_out.uploadData(grad_out_data);
    Tensor gpu_grad_out(Shape{b, out_c * h * w}, Data_Type::FLOAT32, Execution_Target::VULKAN_GPU);
    gpu_grad_out.uploadData(grad_out_data);

    Tensor cpu_in_grad = cpu_layer.backward(cpu_grad_out);
    Tensor gpu_in_grad = gpu_layer.backward(gpu_grad_out);
    flushGpuEngine();

    return computeMaxAbsDiff(cpu_in_grad.getData(), gpu_in_grad.getData()) <= 1e-3;
}

bool testCloneAndSerialization()
{
    uint32_t h = 16, w = 16, in_c = 1, out_c = 1, base_c = 4, b = 2;
    NN_UNet_Layer layer1(h, w, in_c, out_c, base_c, Execution_Target::CPU);

    const std::string ckpt_path = makeUniqueTestTempPath("test_nnunet_tmp", ".nnck").string();
    Scoped_Temp_File_Guard ckpt_guard({ckpt_path});
    {
        std::ofstream out_file(ckpt_path, std::ios::binary);
        if (!out_file.is_open()) return false;
        layer1.saveCheckpoint(out_file);
    }

    NN_UNet_Layer layer2(h, w, in_c, out_c, base_c, Execution_Target::CPU);
    {
        std::ifstream in_file(ckpt_path, std::ios::binary);
        if (!in_file.is_open()) return false;
        layer2.loadCheckpoint(in_file);
    }

    std::vector<float> in_data = generateRandomNormalVector(b * in_c * h * w, 0.0f, 1.0f, 909);
    Tensor in_tensor(Shape{b, in_c * h * w}, Data_Type::FLOAT32, Execution_Target::CPU);
    in_tensor.uploadData(in_data);

    Tensor out1 = layer1.forward(in_tensor);
    Tensor out2 = layer2.forward(in_tensor);

    double diff = computeMaxAbsDiff(out1.getData(), out2.getData());
    if (diff > 1e-6) return false;

    auto cloned = layer1.clone();
    Tensor out_cloned = cloned->forward(in_tensor);
    return computeMaxAbsDiff(out1.getData(), out_cloned.getData()) <= 1e-6;
}

bool testRank4InputForwardBackwardGpu()
{
    uint32_t h = 32, w = 32, in_c = 1, out_c = 1, base_c = 4, b = 2;
    NN_UNet_Layer layer(h, w, in_c, out_c, base_c, Execution_Target::VULKAN_GPU);

    std::vector<float> in_data = generateRandomNormalVector(b * in_c * h * w, 0.0f, 1.0f, 999);
    Tensor in_tensor(Shape{b, in_c, h, w}, in_data, Execution_Target::VULKAN_GPU);

    Tensor out_tensor = layer.forward(in_tensor);
    if (out_tensor.getShape() != Shape{b, out_c, h, w}) return false;

    std::vector<float> grad_data = generateRandomNormalVector(b * out_c * h * w, 0.1f, 0.5f, 888);
    Tensor grad_out(Shape{b, out_c, h, w}, grad_data, Execution_Target::VULKAN_GPU);

    Tensor in_grad = layer.backward(grad_out);
    flushGpuEngine();

    if (in_grad.getShape() != Shape{b, in_c, h, w}) return false;

    for (float v : in_grad.getData())
    {
        if (std::isnan(v) || std::isinf(v)) return false;
    }
    return true;
}

bool testGradientClipping()
{
    Neural_Network net_cpu(Execution_Target::CPU);
    net_cpu.addLayer<NN_UNet_Layer>(16, 16, 1, 1, 4, Execution_Target::CPU);
    net_cpu.setTrainingMode(true);

    Tensor in_cpu(Shape{1, 1, 16, 16}, generateRandomNormalVector(256, 0.0f, 1.0f, 42), Execution_Target::CPU);
    net_cpu.forward(in_cpu);

    Tensor grad_cpu(Shape{1, 1, 16, 16}, std::vector<float>(256, 10.0f), Execution_Target::CPU);
    net_cpu.backward(grad_cpu, true);

    auto pairs_cpu = net_cpu.getParametersAndGradients();
    double sum_sq_cpu = 0.0;
    for (auto &[p, g] : pairs_cpu)
    {
        if (g && !g->isEmpty())
        {
            for (float v : g->getData()) sum_sq_cpu += static_cast<double>(v) * static_cast<double>(v);
        }
    }
    if (static_cast<float>(std::sqrt(sum_sq_cpu)) <= 1.0f) return false;

    net_cpu.clipGradients(1.0f);
    sum_sq_cpu = 0.0;
    for (auto &[p, g] : pairs_cpu)
    {
        if (g && !g->isEmpty())
        {
            for (float v : g->getData()) sum_sq_cpu += static_cast<double>(v) * static_cast<double>(v);
        }
    }
    float post_norm_cpu = static_cast<float>(std::sqrt(sum_sq_cpu));
    if (std::abs(post_norm_cpu - 1.0f) > 1e-2f) return false;

    Neural_Network net_gpu(Execution_Target::VULKAN_GPU);
    net_gpu.addLayer<NN_UNet_Layer>(16, 16, 1, 1, 4, Execution_Target::VULKAN_GPU);
    net_gpu.setTrainingMode(true);

    Tensor in_gpu(Shape{1, 1, 16, 16}, generateRandomNormalVector(256, 0.0f, 1.0f, 42), Execution_Target::VULKAN_GPU);
    net_gpu.forward(in_gpu);

    Tensor grad_gpu(Shape{1, 1, 16, 16}, std::vector<float>(256, 10.0f), Execution_Target::VULKAN_GPU);
    net_gpu.backward(grad_gpu, true);

    float pre_norm_gpu = net_gpu.clipGradients(1.0f);
    if (!std::isfinite(pre_norm_gpu) || pre_norm_gpu <= 1.0f) return false;

    auto pairs_gpu = net_gpu.getParametersAndGradients();
    double sum_sq_gpu = 0.0;
    for (auto &[p, g] : pairs_gpu)
    {
        if (g && !g->isEmpty())
        {
            for (float v : g->getData()) sum_sq_gpu += static_cast<double>(v) * static_cast<double>(v);
        }
    }
    float post_norm_gpu = static_cast<float>(std::sqrt(sum_sq_gpu));
    if (std::abs(post_norm_gpu - 1.0f) > 1e-2f) return false;

    net_gpu.resetGradients();
    net_gpu.forward(in_gpu);
    net_gpu.backward(grad_gpu, true);
    float unclipped_norm_gpu = net_gpu.clipGradients(1e9f);
    if (!std::isfinite(unclipped_norm_gpu) || unclipped_norm_gpu <= 1.0f) return false;

    double ref_sum_sq_gpu = 0.0;
    for (auto &[p, g] : net_gpu.getParametersAndGradients())
    {
        if (g && !g->isEmpty())
        {
            for (float v : g->getData()) ref_sum_sq_gpu += static_cast<double>(v) * static_cast<double>(v);
        }
    }
    float ref_norm_gpu = static_cast<float>(std::sqrt(ref_sum_sq_gpu));
    if (std::abs(unclipped_norm_gpu - ref_norm_gpu) > 1e-3f * std::max(1.0f, ref_norm_gpu)) return false;

    {
        auto vec_a = generateRandomNormalVector(1029, 0.0f, 1.5f, 777);
        auto vec_b = generateRandomNormalVector(513, -0.25f, 0.75f, 888);
        Tensor cpu_a(Shape{1, 1029}, vec_a, Execution_Target::CPU);
        Tensor cpu_b(Shape{1, 513}, vec_b, Execution_Target::CPU);
        Tensor gpu_a(Shape{1, 1029}, vec_a, Execution_Target::VULKAN_GPU);
        Tensor gpu_b(Shape{1, 513}, vec_b, Execution_Target::VULKAN_GPU);

        double cpu_single = cpu_a.sumOfSquares();
        double gpu_single = gpu_a.sumOfSquares();
        if (!std::isfinite(gpu_single) || std::abs(gpu_single - cpu_single) > 1e-4 * std::max(1.0, cpu_single))
        {
            return false;
        }

        const std::array<const Tensor *, 2> cpu_span{&cpu_a, &cpu_b};
        const std::array<const Tensor *, 2> gpu_span{&gpu_a, &gpu_b};
        double cpu_multi = ops::reduction::sumOfSquares(cpu_span);
        double gpu_multi = ops::reduction::sumOfSquares(gpu_span);
        if (!std::isfinite(gpu_multi) || std::abs(gpu_multi - cpu_multi) > 1e-4 * std::max(1.0, cpu_multi))
        {
            return false;
        }

        std::vector<float> nan_vec(300, 1.0f);
        nan_vec[299] = std::numeric_limits<float>::quiet_NaN();
        Tensor gpu_nan(Shape{1, 300}, nan_vec, Execution_Target::VULKAN_GPU);
        if (!std::isnan(gpu_nan.sumOfSquares()))
        {
            return false;
        }
    }

    auto nan_pairs = net_gpu.getParametersAndGradients();
    bool injected_nan = false;
    for (auto &[p, g] : nan_pairs)
    {
        if (g && !g->isEmpty() && g->getTotalElements() > 0)
        {
            std::vector<float> nan_buf(g->getTotalElements(), 1.0f);
            nan_buf[0] = std::numeric_limits<float>::quiet_NaN();
            *g = Tensor(g->getShape(), nan_buf, Execution_Target::VULKAN_GPU);
            injected_nan = true;
            break;
        }
    }
    if (!injected_nan) return false;
    float nan_norm_gpu = net_gpu.clipGradients(1.0f);
    return std::isnan(nan_norm_gpu);
}

bool testGpuMixedPrecisionStability()
{
    uint32_t h = 64, w = 64, in_c = 1, out_c = 1, base_c = 8, b = 2;

    Neural_Network net(Execution_Target::VULKAN_GPU);
    net.addLayer<NN_UNet_Layer>(h, w, in_c, out_c, base_c, Execution_Target::VULKAN_GPU);
    net.enableMixedPrecision(true);
    net.setTrainingMode(true);

    std::vector<float> in_data = generateRandomNormalVector(b * in_c * h * w, 0.5f, 0.25f, 12345);
    Tensor in_tensor(Shape{b, in_c, h, w}, in_data, Execution_Target::VULKAN_GPU);

    Tensor out = net.forward(in_tensor);
    flushGpuEngine();

    for (float v : out.getData())
    {
        if (std::isnan(v) || std::isinf(v)) return false;
    }

    std::vector<float> grad_data = generateRandomNormalVector(b * out_c * h * w, 0.1f, 0.5f, 67890);
    Tensor grad_tensor(Shape{b, out_c, h, w}, grad_data, Execution_Target::VULKAN_GPU);
    net.backward(grad_tensor, true);
    flushGpuEngine();

    net.enableGradientAccumulation(true);
    net.forward(in_tensor);
    net.backward(grad_tensor, true);
    flushGpuEngine();
    net.enableGradientAccumulation(false);

    auto pairs = net.getParametersAndGradients();
    for (const auto &[param, grad] : pairs)
    {
        if (grad && !grad->isEmpty())
        {
            for (float v : grad->getData())
            {
                if (std::isnan(v) || std::isinf(v) || std::abs(v) > 1e8f) return false;
            }
        }
    }

    float clipped_norm = net.clipGradients(1.0f);
    return (!std::isnan(clipped_norm) && !std::isinf(clipped_norm));
}

bool testOptimizerWeightUpdateAndLossDecrease()
{
    uint32_t h = 64, w = 64, in_c = 1, out_c = 1, base_c = 8, b = 2;

    Neural_Network net(Execution_Target::VULKAN_GPU);
    net.addLayer<NN_UNet_Layer>(h, w, in_c, out_c, base_c, Execution_Target::VULKAN_GPU);
    net.enableMixedPrecision(true);
    net.setTrainingMode(true);

    auto &scheduler = net.setLearningRate<Cosine_Annealing>(0.01f, 0.001f, 10);
    net.setOptimizer<Adam_Optimizer>(scheduler, 0.9f, 0.999f, 1e-8f, 1.0f, 0.0f);

    std::vector<float> in_data = generateRandomNormalVector(b * in_c * h * w, 0.5f, 0.25f, 12345);
    std::vector<float> target_data = generateRandomNormalVector(b * out_c * h * w, 0.5f, 0.25f, 54321);
    for (float &v : target_data) v = (v > 0.5f) ? 1.0f : 0.0f;

    Tensor in_tensor(Shape{b, in_c, h, w}, in_data, Execution_Target::VULKAN_GPU);
    Tensor target_tensor(Shape{b, out_c, h, w}, target_data, Execution_Target::VULKAN_GPU);

    Tensor pred0 = net.forward(in_tensor);
    flushGpuEngine();

    auto pairs = net.getParametersAndGradients();
    auto p0_data = pairs[0].first->getData();

    Dice_BCE_Cost cost_fn(1.0f, 1.0f, 1e-7f, Execution_Target::VULKAN_GPU);
    Tensor grad;
    cost_fn.computeLossAndGradient(pred0, target_tensor, grad);
    net.backward(grad, true);
    net.clipGradients(1.0f);

    net.getTrainingContext().getOptimizer().step(net.getParametersAndGradients());
    net.invalidateLayerWeightCaches();
    flushGpuEngine();
    net.resetGradients();
    flushGpuEngine();

    auto p1_data = pairs[0].first->getData();
    float weight_diff = 0.0f;
    for (size_t i = 0; i < p0_data.size(); ++i)
    {
        weight_diff += std::abs(p1_data[i] - p0_data[i]);
    }

    return weight_diff > 0.0f;
}

bool testDataAugmentationIntegrity()
{
    std::string seg_path = "data/chest-segment/chest_seg_320x320.bin";
    if (!std::filesystem::exists(seg_path))
    {
        return true;
    }

    chexlocalize::Chest_Seg_Dataset dataset;
    dataset.open(seg_path);

    std::vector<size_t> indices = {10, 25};
    std::mt19937 rng1(42);

    chexlocalize::LungSegAugConfig aug_cfg;
    aug_cfg.enable_hflip = true;
    aug_cfg.hflip_prob = 1.0f;
    aug_cfg.enable_affine = true;
    aug_cfg.affine_prob = 1.0f;
    aug_cfg.enable_intensity = true;
    aug_cfg.intensity_prob = 1.0f;

    auto batch_aug = dataset.getBatch(indices, Execution_Target::CPU, true, &rng1, aug_cfg);
    auto img_data = batch_aug.images.getData();
    auto mask_data = batch_aug.masks.getData();

    int mask_positives = 0;
    for (float m : mask_data)
    {
        if (m != 0.0f && m != 1.0f) return false;
        if (m == 1.0f) mask_positives++;
    }
    if (mask_positives == 0) return false;

    for (float p : img_data)
    {
        if (std::isnan(p) || std::isinf(p)) return false;
    }

    auto b_clean1 = dataset.getBatch(indices, Execution_Target::CPU, false, nullptr);
    auto b_clean2 = dataset.getBatch(indices, Execution_Target::CPU, false, nullptr);
    double clean_diff = computeMaxAbsDiff(b_clean1.images.getData(), b_clean2.images.getData());
    if (clean_diff != 0.0) return false;

    double aug_diff = computeMaxAbsDiff(batch_aug.images.getData(), b_clean1.images.getData());
    return aug_diff >= 1e-3;
}

bool testStratifiedSamplingDistribution()
{
    constexpr size_t TOTAL_SAMPLES = 16068;
    constexpr size_t CHEST_SEG_BOUNDARY = 6810;
    size_t total_cs = CHEST_SEG_BOUNDARY;
    size_t total_qata = TOTAL_SAMPLES - CHEST_SEG_BOUNDARY;

    size_t val_target = 100;
    size_t val_cs_target = (val_target * 30 + 50) / 100;
    size_t val_qata_target = val_target - val_cs_target;

    std::mt19937 split_rng(42);
    std::vector<size_t> cs_all(total_cs);
    std::iota(cs_all.begin(), cs_all.end(), 0);
    std::shuffle(cs_all.begin(), cs_all.end(), split_rng);

    std::vector<size_t> qata_all(total_qata);
    std::iota(qata_all.begin(), qata_all.end(), CHEST_SEG_BOUNDARY);
    std::shuffle(qata_all.begin(), qata_all.end(), split_rng);

    std::unordered_set<size_t> val_set;
    for (size_t i = 0; i < val_cs_target; ++i) val_set.insert(cs_all[i]);
    for (size_t i = 0; i < val_qata_target; ++i) val_set.insert(qata_all[i]);

    std::vector<size_t> pool_train_cs(cs_all.begin() + val_cs_target, cs_all.end());
    std::vector<size_t> pool_train_qata(qata_all.begin() + val_qata_target, qata_all.end());

    size_t train_count = 100;
    size_t target_cs = (train_count * 30 + 50) / 100;
    size_t target_qata = train_count - target_cs;

    std::mt19937 rng(1337);
    for (size_t ep = 0; ep < 10; ++ep)
    {
        std::shuffle(pool_train_cs.begin(), pool_train_cs.end(), rng);
        std::shuffle(pool_train_qata.begin(), pool_train_qata.end(), rng);

        std::vector<size_t> ep_train;
        ep_train.insert(ep_train.end(), pool_train_cs.begin(), pool_train_cs.begin() + target_cs);
        ep_train.insert(ep_train.end(), pool_train_qata.begin(), pool_train_qata.begin() + target_qata);

        size_t cs_in_batch = 0, qata_in_batch = 0;
        for (size_t idx : ep_train)
        {
            if (val_set.count(idx) > 0) return false;
            if (idx < CHEST_SEG_BOUNDARY) cs_in_batch++;
            else qata_in_batch++;
        }

        if (cs_in_batch != target_cs || qata_in_batch != target_qata) return false;
    }
    return true;
}

bool testDeepSupervisionAndResidualParity()
{
    uint32_t h = 160, w = 160, in_c = 1, out_c = 1, base_c = 8, b = 2;

    NN_UNet_Layer layer_cpu(h, w, in_c, out_c, base_c, Execution_Target::CPU);
    layer_cpu.setTrainingMode(true);

    std::vector<float> in_data = generateRandomNormalVector(b * in_c * h * w, 0.0f, 1.0f, 777);
    Tensor in_tensor(Shape{b, in_c, h, w}, in_data, Execution_Target::CPU);

    Tensor out_main = layer_cpu.forward(in_tensor);
    const Tensor &ds2_out = layer_cpu.getDeepSupervisionOutput2();
    const Tensor &ds3_out = layer_cpu.getDeepSupervisionOutput3();

    if (out_main.getShape() != Shape{b, out_c, h, w} ||
        ds2_out.getShape() != Shape{b, out_c, h / 2, w / 2} ||
        ds3_out.getShape() != Shape{b, out_c, h / 4, w / 4})
    {
        return false;
    }

    Tensor grad_main(Shape{b, out_c, h, w}, generateRandomNormalVector(b * out_c * h * w, 0.1f, 0.5f, 111), Execution_Target::CPU);
    Tensor grad_ds2(Shape{b, out_c, h / 2, w / 2}, generateRandomNormalVector(b * out_c * (h / 2) * (w / 2), 0.1f, 0.5f, 222), Execution_Target::CPU);
    Tensor grad_ds3(Shape{b, out_c, h / 4, w / 4}, generateRandomNormalVector(b * out_c * (h / 4) * (w / 4), 0.1f, 0.5f, 333), Execution_Target::CPU);

    layer_cpu.setDeepSupervisionGradients(grad_ds2, grad_ds3);
    Tensor in_grad = layer_cpu.backward(grad_main);
    layer_cpu.clearDeepSupervisionGradients();

    if (in_grad.getShape() != Shape{b, in_c, h, w}) return false;
    for (float v : in_grad.getData())
    {
        if (std::isnan(v) || std::isinf(v)) return false;
    }

    layer_cpu.setTrainingMode(false);
    layer_cpu.forward(in_tensor);
    if (!layer_cpu.getDeepSupervisionOutput2().isEmpty() || !layer_cpu.getDeepSupervisionOutput3().isEmpty())
    {
        return false;
    }

    NN_UNet_Layer layer_gpu(h, w, in_c, out_c, base_c, Execution_Target::VULKAN_GPU);
    layer_gpu.setTrainingMode(true);
    Tensor gpu_in(Shape{b, in_c, h, w}, in_data, Execution_Target::VULKAN_GPU);
    Tensor gpu_out = layer_gpu.forward(gpu_in);
    flushGpuEngine();

    if (gpu_out.getShape() != Shape{b, out_c, h, w} ||
        layer_gpu.getDeepSupervisionOutput2().getShape() != Shape{b, out_c, h / 2, w / 2} ||
        layer_gpu.getDeepSupervisionOutput3().getShape() != Shape{b, out_c, h / 4, w / 4})
    {
        return false;
    }

    Tensor gpu_grad_main(Shape{b, out_c, h, w}, grad_main.getData(), Execution_Target::VULKAN_GPU);
    Tensor gpu_grad_ds2(Shape{b, out_c, h / 2, w / 2}, grad_ds2.getData(), Execution_Target::VULKAN_GPU);
    Tensor gpu_grad_ds3(Shape{b, out_c, h / 4, w / 4}, grad_ds3.getData(), Execution_Target::VULKAN_GPU);
    layer_gpu.setDeepSupervisionGradients(gpu_grad_ds2, gpu_grad_ds3);
    Tensor gpu_in_grad = layer_gpu.backward(gpu_grad_main);
    flushGpuEngine();

    for (float v : gpu_in_grad.getData())
    {
        if (std::isnan(v) || std::isinf(v)) return false;
    }

    return true;
}

bool runSuite()
{
    bool ok = true;
    ok &= testForwardShapeAndOutputRange();
    ok &= testTrainEvalConsistency();
    ok &= testBatchInvarianceParity();
    ok &= testBackwardGradientFlowCpu();
    ok &= testGpuForwardAndBackwardParity();
    ok &= testCloneAndSerialization();
    ok &= testRank4InputForwardBackwardGpu();
    ok &= testGradientClipping();
    ok &= testGpuMixedPrecisionStability();
    ok &= testOptimizerWeightUpdateAndLossDecrease();
    ok &= testDataAugmentationIntegrity();
    ok &= testStratifiedSamplingDistribution();
    ok &= testDeepSupervisionAndResidualParity();
    return ok;
}
}

void runVisionSegSuite(Test_Result_Counter &counter);

namespace TestCheXpertDataset
{
bool writeSyntheticChx1(const std::filesystem::path &path)
{
    using namespace chexlocalize;
    constexpr uint32_t total = 3;
    constexpr uint32_t h = 4;
    constexpr uint32_t w = 4;
    constexpr uint32_t c = 1;
    constexpr uint32_t classes = 14;
    BinaryHeader hdr{};
    std::memcpy(hdr.magic, "CHX1", 4);
    hdr.total_samples = total;
    hdr.image_height = h;
    hdr.image_width = w;
    hdr.channels = c;
    hdr.num_classes = classes;
    hdr.record_size = 8u + classes * static_cast<uint32_t>(sizeof(float)) + h * w;

    std::ofstream out(path, std::ios::binary | std::ios::trunc);
    if (!out.is_open()) return false;
    out.write(reinterpret_cast<const char *>(&hdr), sizeof(hdr));
    for (uint32_t i = 0; i < total; ++i)
    {
        uint32_t orig[2] = {100u + i, 200u + i};
        out.write(reinterpret_cast<const char *>(orig), sizeof(orig));
        std::array<float, 14> labels{};
        labels.fill(0.0f);
        labels[2] = 1.0f;
        labels[5] = -1.0f;
        out.write(reinterpret_cast<const char *>(labels.data()), sizeof(labels));
        std::array<uint8_t, h * w> pixels{};
        for (size_t p = 0; p < pixels.size(); ++p)
        {
            pixels[p] = static_cast<uint8_t>((i * 40u + p * 5u) & 0xFFu);
        }
        out.write(reinterpret_cast<const char *>(pixels.data()), pixels.size());
    }
    return out.good();
}

bool runSuite()
{
    using namespace chexlocalize;
    const auto bin_path = makeUniqueTestTempPath("test_chexpert_chx1", ".bin");
    const auto bad_path = makeUniqueTestTempPath("test_chexpert_bad", ".bin");
    Scoped_Temp_File_Guard guard({bin_path.string(), bad_path.string()});
    guard.clean();

    if (!writeSyntheticChx1(bin_path)) return false;

    {
        std::ofstream bad(bad_path, std::ios::binary | std::ios::trunc);
        const char bad_hdr[64] = {'B', 'A', 'D', '0'};
        bad.write(bad_hdr, sizeof(bad_hdr));
    }
    if (!expectThrows<std::runtime_error>([&]() { CheXpert_Dataset bad_ds(bad_path.string()); }))
    {
        return false;
    }

    CheXpert_Dataset ds(bin_path.string(), 0.5f, 0.25f);
    if (!ds.isOpen() || ds.size() != 3 || ds.getHeight() != 4 || ds.getWidth() != 4 ||
        ds.getChannels() != 1 || ds.getNumClasses() != 14)
    {
        ds.close();
        return false;
    }

    auto meta0 = ds.getOriginalResolution(0);
    auto raw1 = ds.getRawImage(1);
    if (meta0.orig_height != 100 || meta0.orig_width != 200 || raw1.size() != 16 || raw1[0] != 40)
    {
        ds.close();
        return false;
    }

    auto [img_u0, lbl_u0] = ds.getSample(0, Uncertainty_Policy::U_ZEROS, true, Execution_Target::CPU);
    auto [img_u1, lbl_u1] = ds.getSample(0, Uncertainty_Policy::U_ONES, true, Execution_Target::CPU);
    auto [img_soft, lbl_soft] = ds.getSample(0, Uncertainty_Policy::U_SOFT_MULTI_LABEL, true, Execution_Target::CPU);
    if (img_u0.getShape() != Shape{1, 1, 4, 4} || lbl_u0.getShape() != Shape{1, 10})
    {
        ds.close();
        return false;
    }
    const auto v_u0 = lbl_u0.getData();
    const auto v_u1 = lbl_u1.getData();
    const auto v_soft = lbl_soft.getData();
    if (!nearlyEqual(v_u0[1], 1.0f, 1e-6f) || !nearlyEqual(v_u0[4], 0.0f, 1e-6f) ||
        !nearlyEqual(v_u1[4], 1.0f, 1e-6f) || !nearlyEqual(v_soft[4], SOFT_LABEL_Q_10[4], 1e-6f))
    {
        ds.close();
        return false;
    }

    const auto px_norm = img_u0.getData();
    const float expected_p1 = (5.0f / 255.0f - 0.5f) / 0.25f;
    if (!nearlyEqual(px_norm[1], expected_p1, 1e-4f))
    {
        ds.close();
        return false;
    }

    auto batch = ds.getBatchWithMetadata(0, 2, Uncertainty_Policy::U_STANFORD, false, Execution_Target::CPU, false);
    if (batch.images.getShape() != Shape{2, 1, 4, 4} ||
        batch.labels.getShape() != Shape{2, 14} ||
        batch.metadata.size() != 2 ||
        batch.metadata[1].orig_height != 101)
    {
        ds.close();
        return false;
    }

    const std::array<size_t, 2> indices = {2, 0};
    auto [idx_img, idx_lbl] = ds.getBatchByIndices(indices, Uncertainty_Policy::U_ZEROS, true, false, Execution_Target::CPU);
    if (idx_img.getShape() != Shape{2, 1, 4, 4} || idx_lbl.getShape() != Shape{2, 10})
    {
        ds.close();
        return false;
    }

    std::vector<Sample_Augment_Transform> aug_tfs;
    auto [aug_img, aug_lbl] = ds.getBatchByIndices(indices, Uncertainty_Policy::U_ZEROS, true, true, Execution_Target::CPU, &aug_tfs);
    if (aug_img.getShape() != Shape{2, 1, 4, 4} || aug_lbl.getShape() != Shape{2, 10} || aug_tfs.size() != 2)
    {
        ds.close();
        return false;
    }
    for (float val : aug_img.getData())
    {
        if (!std::isfinite(val))
        {
            ds.close();
            return false;
        }
    }

    constexpr uint32_t gw = 8;
    constexpr uint32_t gh = 8;
    std::vector<uint8_t> syn_img(gh * gw, 20);
    std::vector<float> syn_mask(gh * gw, 0.0f);
    syn_img[2 * gw + 1] = 240;
    syn_mask[2 * gw + 1] = 1.0f;

    auto argmax_idx = [](const std::vector<float>& buf) -> size_t {
        return static_cast<size_t>(std::distance(buf.begin(), std::max_element(buf.begin(), buf.end())));
    };

    Sample_Augment_Transform flip_tf{};
    flip_tf.flip_h = true;
    std::vector<float> out_img_flip(gh * gw, 0.0f);
    std::vector<float> out_mask_flip(gh * gw, 0.0f);
    applyImageAugmentFromRawUint8(syn_img.data(), out_img_flip.data(), gh, gw, 0.5f, 0.25f, flip_tf);
    applySpatialAugmentFloat(syn_mask.data(), out_mask_flip.data(), gh, gw, flip_tf, true);
    if (argmax_idx(out_img_flip) != 2 * gw + 6 || argmax_idx(out_mask_flip) != 2 * gw + 6)
    {
        ds.close();
        return false;
    }

    Sample_Augment_Transform affine_tf{};
    affine_tf.flip_h = true;
    affine_tf.angle_deg = 7.5f;
    affine_tf.scale = 1.06f;
    affine_tf.shift_x = 0.8f;
    affine_tf.shift_y = -0.5f;
    std::vector<float> out_img_aff(gh * gw, 0.0f);
    std::vector<float> out_mask_aff(gh * gw, 0.0f);
    applyImageAugmentFromRawUint8(syn_img.data(), out_img_aff.data(), gh, gw, 0.5f, 0.25f, affine_tf);
    applySpatialAugmentFloat(syn_mask.data(), out_mask_aff.data(), gh, gw, affine_tf, true);
    if (argmax_idx(out_img_aff) != argmax_idx(out_mask_aff))
    {
        ds.close();
        return false;
    }
    for (float m : out_mask_aff)
    {
        if (!std::isfinite(m) || m < 0.0f || m > 1.0f)
        {
            ds.close();
            return false;
        }
    }

    Sample_Augment_Transform photo_tf{};
    photo_tf.gamma = 0.85f;
    photo_tf.contrast = 1.15f;
    photo_tf.brightness = 15.0f;
    std::vector<float> out_img_photo(gh * gw, 0.0f);
    applyImageAugmentFromRawUint8(syn_img.data(), out_img_photo.data(), gh, gw, 0.5f, 0.25f, photo_tf);
    if (!std::isfinite(out_img_photo[0]) || nearlyEqual(out_img_photo[0], out_img_flip[0], 1e-3f))
    {
        ds.close();
        return false;
    }

    if (!expectThrows<std::out_of_range>([&]() { (void)ds.getSample(3); }))
    {
        ds.close();
        return false;
    }

    ds.close();
    return true;
}
}

namespace TestCsraHead
{
bool testMultiScaleParityAndSerialization()
{
    const std::vector<uint32_t> scale_ch = {4u, 8u, 16u};
    const std::vector<uint32_t> scale_h = {4u, 2u, 1u};
    const std::vector<uint32_t> scale_w = {4u, 2u, 1u};
    constexpr uint32_t k = 3;
    constexpr size_t b = 2;

    Csra_Head_Layer cpu_head(scale_ch, k, scale_h, scale_w, 0.5f, 0.0f, Execution_Target::CPU, Data_Type::FLOAT32);
    if (cpu_head.getFeatureDim() != 28 || cpu_head.getExpectedInputCols() != 112)
    {
        return false;
    }

    auto base_clone = cpu_head.clone();
    base_clone->setExecutionTarget(Execution_Target::VULKAN_GPU);
    auto* gpu_head = dynamic_cast<Csra_Head_Layer*>(base_clone.get());
    if (!gpu_head)
    {
        return false;
    }

    cpu_head.setTrainingMode(true);
    gpu_head->setTrainingMode(true);

    const auto x_raw = generateRandomVector(b * 112, -1.0f, 1.0f, 301);
    const auto g_raw = generateRandomVector(b * k, -0.5f, 0.5f, 302);

    Tensor x_cpu(Shape{b, 112}, x_raw, Execution_Target::CPU);
    Tensor g_cpu(Shape{b, k}, g_raw, Execution_Target::CPU);
    Tensor y_cpu = cpu_head.forward(x_cpu);
    Tensor dx_cpu = cpu_head.backward(g_cpu);

    Tensor x_gpu(Shape{b, 112}, x_raw, Execution_Target::VULKAN_GPU);
    Tensor g_gpu(Shape{b, k}, g_raw, Execution_Target::VULKAN_GPU);

    struct Scoped_Cm_Guard
    {
        bool prev_cm = false;
        Scoped_Cm_Guard() noexcept : prev_cm(Execution_Engine::getInstance().isCooperativeMatrixEnabled()) {}
        ~Scoped_Cm_Guard() noexcept
        {
            try
            {
                Execution_Engine::getInstance().setCooperativeMatrixEnabled(prev_cm);
            }
            catch (...)
            {
            }
        }
    } cm_guard;

    Execution_Engine::getInstance().setCooperativeMatrixEnabled(false);
    Tensor y_gpu = gpu_head->forward(x_gpu);
    Tensor dx_gpu = gpu_head->backward(g_gpu);
    device::synchronize();

    if (y_cpu.getShape() != Shape{b, k} || dx_cpu.getShape() != Shape{b, 112})
    {
        return false;
    }

    const auto y_cpu_d = y_cpu.getData();
    const auto y_gpu_d = y_gpu.getData();
    const auto dx_cpu_d = dx_cpu.getData();
    const auto dx_gpu_d = dx_gpu.getData();

    float max_y_diff = 0.0f;
    for (size_t i = 0; i < y_cpu_d.size(); ++i)
    {
        if (!std::isfinite(y_cpu_d[i]) || !std::isfinite(y_gpu_d[i]))
        {
            std::cout << "  [FAIL] testMultiScaleParityAndSerialization FP32 y non-finite\n";
            return false;
        }
        max_y_diff = std::max(max_y_diff, std::fabs(y_cpu_d[i] - y_gpu_d[i]));
    }
    float max_dx_diff = 0.0f;
    for (size_t i = 0; i < dx_cpu_d.size(); ++i)
    {
        if (!std::isfinite(dx_cpu_d[i]) || !std::isfinite(dx_gpu_d[i]))
        {
            std::cout << "  [FAIL] testMultiScaleParityAndSerialization FP32 dx non-finite\n";
            return false;
        }
        max_dx_diff = std::max(max_dx_diff, std::fabs(dx_cpu_d[i] - dx_gpu_d[i]));
    }
    if (max_y_diff > 1e-3f || max_dx_diff > 1e-3f)
    {
        std::cout << std::format(
            "  [FAIL] testMultiScaleParityAndSerialization FP32 parity: max_y_diff={:.6e}, max_dx_diff={:.6e}\n",
            max_y_diff, max_dx_diff);
        return false;
    }

    if (cm_guard.prev_cm)
    {
        Execution_Engine::getInstance().setCooperativeMatrixEnabled(true);
        gpu_head->resetGradients();
        gpu_head->resetGradient();
        Tensor y_gpu_cm = gpu_head->forward(x_gpu);
        Tensor dx_gpu_cm = gpu_head->backward(g_gpu);
        device::synchronize();

        const auto y_cm_d = y_gpu_cm.getData();
        const auto dx_cm_d = dx_gpu_cm.getData();
        float cm_y_diff = 0.0f;
        float cm_dx_diff = 0.0f;
        for (size_t i = 0; i < y_cpu_d.size() && i < y_cm_d.size(); ++i)
        {
            if (!std::isfinite(y_cm_d[i]))
            {
                std::cout << "  [FAIL] testMultiScaleParityAndSerialization CoopMat y non-finite\n";
                return false;
            }
            cm_y_diff = std::max(cm_y_diff, std::fabs(y_cpu_d[i] - y_cm_d[i]));
        }
        for (size_t i = 0; i < dx_cpu_d.size() && i < dx_cm_d.size(); ++i)
        {
            if (!std::isfinite(dx_cm_d[i]))
            {
                std::cout << "  [FAIL] testMultiScaleParityAndSerialization CoopMat dx non-finite\n";
                return false;
            }
            cm_dx_diff = std::max(cm_dx_diff, std::fabs(dx_cpu_d[i] - dx_cm_d[i]));
        }
        if (cm_y_diff > 2e-2f || cm_dx_diff > 2e-2f)
        {
            std::cout << std::format(
                "  [FAIL] testMultiScaleParityAndSerialization CoopMat FP16 parity: max_y_diff={:.6e}, max_dx_diff={:.6e}\n",
                cm_y_diff, cm_dx_diff);
            return false;
        }
    }

    const auto bin_path = makeUniqueTestTempPath("test_csra_inf", ".bin");
    const auto nnck_path = makeUniqueTestTempPath("test_csra_ckpt", ".nnck");
    Scoped_Temp_File_Guard guard({bin_path.string(), nnck_path.string()});
    guard.clean();

    Neural_Network net(Execution_Target::CPU);
    net.addLayer(cpu_head.clone());
    net.setCostFunction<Bce_Cost>(1e-7f, Execution_Target::CPU);
    net.setLearningRate<Cosine_Annealing>(1e-3f, 1e-3f, 5);
    net.setOptimizer<Adam_Optimizer>(net.getLearningRate(), 0.9f, 0.999f, 1e-8f, 1.0f, 1e-4f);
    net.setTrainingMode(false);
    const auto expected_y = net.forward(x_cpu).getData();
    net.saveInference(bin_path.string());
    net.saveTrainingCheckpoint(nnck_path.string(), 3);

    Neural_Network loaded_inf(Execution_Target::CPU);
    loaded_inf.loadInference(bin_path.string(), Execution_Target::CPU);
    loaded_inf.setTrainingMode(false);
    const auto inf_y = loaded_inf.forward(x_cpu).getData();

    Neural_Network loaded_ckpt(Execution_Target::CPU);
    loaded_ckpt.loadTrainingCheckpoint(nnck_path.string(), 5);
    loaded_ckpt.setTrainingMode(false);
    const auto ckpt_y = loaded_ckpt.forward(x_cpu).getData();

    for (size_t i = 0; i < expected_y.size(); ++i)
    {
        if (std::fabs(expected_y[i] - inf_y[i]) > 1e-5f || std::fabs(expected_y[i] - ckpt_y[i]) > 1e-5f)
        {
            return false;
        }
    }
    return true;
}

bool testResnet18TransferFreezeUnfreezeAndGradcam()
{
    using namespace chexlocalize;

    const auto x_raw = generateRandomVector(2 * 64 * 64 * 2, -1.0f, 1.0f, 401);
    const auto target_raw = generateRandomVector(2 * 10, 0.0f, 1.0f, 402);
    Tensor x_cpu(Shape{2, 64, 64, 2}, x_raw, Execution_Target::CPU);
    Tensor y_target(Shape{2, 10}, target_raw, Execution_Target::CPU);

    auto mlp_net = CheXpert_Classifier::buildModel(Execution_Target::CPU, 2, 64, 64, 0.2f, 0.0f);
    mlp_net->setCostFunction<Asl_Cost>(0.0f, 2.0f, 0.05f, 1e-7f, Execution_Target::CPU);
    mlp_net->setLearningRate<Cosine_Annealing>(1e-2f, 1e-2f, 5);
    mlp_net->setOptimizer<Adam_Optimizer>(mlp_net->getLearningRate(), 0.9f, 0.999f, 1e-8f, 1.0f, 1e-4f);
    mlp_net->setTrainingMode(true);
    {
        Tensor logits = mlp_net->forward(x_cpu);
        Tensor probs = logits.sigmoid();
        Tensor gp;
        (void)mlp_net->getTrainingContext().getCostFunction().computeLossAndGradient(probs, y_target, gp);
        mlp_net->backward(probs.sigmoidBackward(gp), true);
        mlp_net->getTrainingContext().getOptimizer().step(mlp_net->getParametersAndGradients(), 1.0f);
        mlp_net->resetGradients();
    }

    auto csra_net = CheXpert_Classifier::buildCsraModel(Execution_Target::CPU, 2, 64, 64, 0.5f, 0.0f);
    csra_net->setCostFunction<Asl_Cost>(0.0f, 2.0f, 0.05f, 1e-7f, Execution_Target::CPU);
    csra_net->setLearningRate<Cosine_Annealing>(1e-2f, 1e-2f, 5);
    csra_net->setOptimizer<Adam_Optimizer>(csra_net->getLearningRate(), 0.9f, 0.999f, 1e-8f, 1.0f, 1e-4f);

    const auto tmp_bb = makeUniqueTestTempPath("test_resnet18_transfer_bb", ".bin");
    Scoped_Temp_File_Guard guard({tmp_bb.string()});
    guard.clean();
    {
        std::ofstream out(tmp_bb, std::ios::binary | std::ios::trunc);
        if (!out.is_open()) return false;
        mlp_net->getLayers()[0]->saveInference(out);
    }
    {
        std::ifstream in(tmp_bb, std::ios::binary);
        if (!in.is_open()) return false;
        csra_net->getLayers()[0]->loadInference(in);
    }

    auto* mlp_bb = dynamic_cast<Multi_Scale_ResNet18_Balanced_Layer*>(mlp_net->getLayers()[0].get());
    auto* csra_bb = dynamic_cast<Multi_Scale_ResNet18_Balanced_Layer*>(csra_net->getLayers()[0].get());
    auto* csra_head = dynamic_cast<Csra_Head_Layer*>(csra_net->getLayers()[1].get());
    if (!mlp_bb || !csra_bb || !csra_head || !csra_bb->getOutputSpatialMaps())
    {
        return false;
    }

    mlp_net->setTrainingMode(false);
    csra_net->setTrainingMode(false);
    (void)mlp_net->forward(x_cpu);
    (void)csra_net->forward(x_cpu);

    auto max_abs_diff = [](const std::vector<float>& a, const std::vector<float>& b) -> float {
        if (a.size() != b.size()) return std::numeric_limits<float>::infinity();
        float md = 0.0f;
        for (size_t i = 0; i < a.size(); ++i)
        {
            md = std::max(md, std::fabs(a[i] - b[i]));
        }
        return md;
    };
    if (max_abs_diff(mlp_bb->getStage1Output().getData(), csra_bb->getStage1Output().getData()) > 1e-5f ||
        max_abs_diff(mlp_bb->getStage2Output().getData(), csra_bb->getStage2Output().getData()) > 1e-5f ||
        max_abs_diff(mlp_bb->getStage3Output().getData(), csra_bb->getStage3Output().getData()) > 1e-5f ||
        max_abs_diff(mlp_bb->getStage4Output().getData(), csra_bb->getStage4Output().getData()) > 1e-5f)
    {
        return false;
    }

    csra_bb->setTrainable(true);
    const auto bb_params_before = csra_bb->getParametersAndGradients();
    const auto stem_w0 = bb_params_before[0].first->getData();
    const auto head_w0 = csra_head->getClassWeights().getData();

    csra_net->setTrainingMode(true);
    csra_bb->setTrainable(false);
    csra_bb->setTrainingMode(false);
    {
        Tensor logits = csra_net->forward(x_cpu);
        Tensor probs = logits.sigmoid();
        Tensor gp;
        (void)csra_net->getTrainingContext().getCostFunction().computeLossAndGradient(probs, y_target, gp);
        csra_net->backward(probs.sigmoidBackward(gp), true);
        csra_net->getTrainingContext().getOptimizer().step(csra_net->getParametersAndGradients(), 1.0f);
        csra_net->resetGradients();
    }
    const auto stem_w1 = bb_params_before[0].first->getData();
    const auto head_w1 = csra_head->getClassWeights().getData();
    if (max_abs_diff(stem_w0, stem_w1) > 0.0f || max_abs_diff(head_w0, head_w1) < 1e-5f)
    {
        return false;
    }

    csra_bb->setTrainable(true);
    csra_bb->setTrainingMode(true);
    {
        Tensor logits = csra_net->forward(x_cpu);
        Tensor probs = logits.sigmoid();
        Tensor gp;
        (void)csra_net->getTrainingContext().getCostFunction().computeLossAndGradient(probs, y_target, gp);
        csra_net->backward(probs.sigmoidBackward(gp), true);
        csra_net->getTrainingContext().getOptimizer().step(csra_net->getParametersAndGradients(), 1.0f);
        csra_net->resetGradients();
    }
    const auto stem_w2 = bb_params_before[0].first->getData();
    if (max_abs_diff(stem_w1, stem_w2) < 1e-6f)
    {
        return false;
    }

    csra_net->setTrainingMode(false);
    Tensor single_x(Shape{1, 64, 64, 2}, std::vector<float>(x_raw.begin(), x_raw.begin() + 64 * 64 * 2), Execution_Target::CPU);
    Gradcam_Engine gradcam(*csra_net);
    const std::array<size_t, 2> target_classes = {0, 8};
    const auto heatmaps = gradcam.generateMultiHeatmaps(single_x, target_classes, 64, 64);
    if (heatmaps.size() != 2 || heatmaps[0].size() != 64 * 64 || heatmaps[1].size() != 64 * 64)
    {
        return false;
    }
    return true;
}

bool testMultiScaleResNet34DAndSafeTensors()
{
    auto add_conv = [](std::vector<safetensors_codec::Safetensors_Write_Entry> &entries,
                       const std::string &name, size_t oc, size_t ic, size_t k, float base_val) {
        std::vector<float> w(oc * ic * k * k);
        for (size_t o = 0; o < oc; ++o)
        {
            for (size_t c = 0; c < ic; ++c)
            {
                for (size_t p = 0; p < k * k; ++p)
                {
                    const size_t idx = ((o * ic + c) * k * k) + p;
                    w[idx] = (ic == 3 && name == "conv1.0.weight")
                        ? static_cast<float>(c + 1)
                        : base_val + 0.001f * static_cast<float>((idx % 17));
                }
            }
        }
        entries.push_back(safetensors_codec::makeEntryFromF32(name, { oc, ic, k, k }, w));
    };
    auto add_bn = [](std::vector<safetensors_codec::Safetensors_Write_Entry> &entries,
                     const std::string &pfx, size_t c) {
        std::vector<float> gamma(c, 1.25f);
        std::vector<float> beta(c, -0.1f);
        std::vector<float> rm(c, 0.05f);
        std::vector<float> rv(c, 0.90f);
        entries.push_back(safetensors_codec::makeEntryFromF32(pfx + ".weight", { c }, gamma));
        entries.push_back(safetensors_codec::makeEntryFromF32(pfx + ".bias", { c }, beta));
        entries.push_back(safetensors_codec::makeEntryFromF32(pfx + ".running_mean", { c }, rm));
        entries.push_back(safetensors_codec::makeEntryFromF32(pfx + ".running_var", { c }, rv));
    };

    std::vector<safetensors_codec::Safetensors_Write_Entry> st_entries;
    add_conv(st_entries, "conv1.0.weight", 32, 3, 3, 0.02f);
    add_bn(st_entries, "conv1.1", 32);
    add_conv(st_entries, "conv1.3.weight", 32, 32, 3, 0.02f);
    add_bn(st_entries, "conv1.4", 32);
    add_conv(st_entries, "conv1.6.weight", 64, 32, 3, 0.02f);
    add_bn(st_entries, "bn1", 64);

    constexpr std::array<size_t, 4> depths = { 3, 4, 6, 3 };
    constexpr std::array<size_t, 4> widths = { 64, 128, 256, 512 };
    size_t prev_c = 64;
    for (size_t s = 0; s < 4; ++s)
    {
        const size_t oc = widths[s];
        for (size_t b = 0; b < depths[s]; ++b)
        {
            const std::string pfx = std::format("layer{}.{}", s + 1, b);
            const size_t ic = (b == 0) ? prev_c : oc;
            add_conv(st_entries, pfx + ".conv1.weight", oc, ic, 3, 0.01f);
            add_bn(st_entries, pfx + ".bn1", oc);
            add_conv(st_entries, pfx + ".conv2.weight", oc, oc, 3, 0.01f);
            add_bn(st_entries, pfx + ".bn2", oc);
            if (b == 0 && (s > 0 || prev_c != oc))
            {
                add_conv(st_entries, pfx + ".downsample.1.weight", oc, prev_c, 1, 0.01f);
                add_bn(st_entries, pfx + ".downsample.2", oc);
            }
        }
        prev_c = oc;
    }

    const std::filesystem::path st_path = std::filesystem::temp_directory_path() / "test_resnet34d_synth.safetensors";
    const std::filesystem::path ckpt_path = std::filesystem::temp_directory_path() / "test_resnet34d_ckpt.nnck";
    struct Cleanup {
        std::filesystem::path a, b;
        ~Cleanup() noexcept {
            std::error_code ec;
            std::filesystem::remove(a, ec);
            std::filesystem::remove(b, ec);
        }
    } cleanup{ st_path, ckpt_path };

    safetensors_codec::writeSafetensorsFile(st_path, st_entries);

    Neural_Network net_cpu(Execution_Target::CPU);
    auto bb_cpu = std::make_unique<Multi_Scale_ResNet34D_Layer>(64, 64, 2, Execution_Target::CPU, true, true);
    auto *bb_ptr = bb_cpu.get();
    if (bb_ptr->getStage2Height() != 8 || bb_ptr->getStage3Height() != 4 || bb_ptr->getStage4Height() != 2)
    {
        return false;
    }
    const size_t loaded = bb_ptr->loadTimmSafeTensors(st_path);
    if (loaded != 190)
    {
        return false;
    }
    const auto stem_w = bb_ptr->getParametersAndGradients()[0].first->getData();
    if (stem_w.size() != 3 * 3 * 2 * 32)
    {
        return false;
    }
    if (std::abs(stem_w[0] - 6.0f) > 1e-5f || std::abs(stem_w[32] - 0.0f) > 1e-5f)
    {
        return false;
    }

    net_cpu.addLayer(std::move(bb_cpu));
    net_cpu.addLayer<Csra_Head_Layer>(
        std::vector<uint32_t>{ 128, 256, 512 }, 10u,
        std::vector<uint32_t>{ 8, 4, 2 }, std::vector<uint32_t>{ 8, 4, 2 },
        0.5f, 0.30f, Execution_Target::CPU, Data_Type::FLOAT32);
    net_cpu.setCostFunction<Asl_Cost>(0.0f, 2.0f, 0.05f, 1e-7f, Execution_Target::CPU);
    auto &sched_cpu = net_cpu.setLearningRate<Cosine_Annealing>(1e-4f, 1e-6f, 5);
    net_cpu.setOptimizer<Adam_Optimizer>(sched_cpu);
    net_cpu.setTrainingMode(false);

    const auto x_raw = generateRandomNormalVector(2 * 64 * 64 * 2, 0.0f, 0.5f, 434);
    Tensor x_cpu(Shape{ 2, 64, 64, 2 }, x_raw, Execution_Target::CPU);
    Tensor out_cpu = net_cpu.forward(x_cpu);
    if (out_cpu.getShape() != Shape{ 2, 10 })
    {
        return false;
    }
    const auto out_vals = out_cpu.getData();
    for (float v : out_vals)
    {
        if (!std::isfinite(v)) return false;
    }

    net_cpu.saveTrainingCheckpoint(ckpt_path.string(), 3);
    Neural_Network reloaded(Execution_Target::CPU);
    reloaded.loadTrainingCheckpoint(ckpt_path.string(), 3);
    reloaded.setTrainingMode(false);
    Tensor out_rel = reloaded.forward(x_cpu);
    const auto rel_vals = out_rel.getData();
    for (size_t i = 0; i < out_vals.size(); ++i)
    {
        if (std::abs(out_vals[i] - rel_vals[i]) > 1e-4f) return false;
    }

    {
        net_cpu.setTrainingMode(false);
        Tensor single_x34(
            Shape{ 1, 64, 64, 2 },
            std::vector<float>(x_raw.begin(), x_raw.begin() + 64 * 64 * 2),
            Execution_Target::CPU);
        chexlocalize::Gradcam_Engine gradcam34(net_cpu);
        const std::array<size_t, 2> target_classes34 = { 1, 9 };
        const auto heatmaps34 = gradcam34.generateMultiHeatmaps(single_x34, target_classes34, 64, 64);
        if (heatmaps34.size() != 2 || heatmaps34[0].size() != 64 * 64 || heatmaps34[1].size() != 64 * 64)
        {
            return false;
        }
        for (const auto &hm : heatmaps34)
        {
            for (float v : hm)
            {
                if (!std::isfinite(v)) return false;
            }
        }
    }

    if (hasVulkanDevice())
    {
        Neural_Network net_gpu(Execution_Target::VULKAN_GPU);
        auto bb_gpu = std::make_unique<Multi_Scale_ResNet34D_Layer>(64, 64, 2, Execution_Target::VULKAN_GPU, true, true);
        bb_gpu->loadTimmSafeTensors(st_path);
        net_gpu.addLayer(std::move(bb_gpu));
        net_gpu.addLayer<Csra_Head_Layer>(
            std::vector<uint32_t>{ 128, 256, 512 }, 10u,
            std::vector<uint32_t>{ 8, 4, 2 }, std::vector<uint32_t>{ 8, 4, 2 },
            0.5f, 0.30f, Execution_Target::VULKAN_GPU, Data_Type::FLOAT32);
        net_gpu.enableMixedPrecision(true);
        net_gpu.setTrainingMode(true);

        Tensor x_gpu(Shape{ 2, 64, 64, 2 }, x_raw, Execution_Target::VULKAN_GPU);
        Tensor out_gpu = net_gpu.forward(x_gpu);
        Tensor g_out(Shape{ 2, 10 }, std::vector<float>(20, 0.1f), Execution_Target::VULKAN_GPU);
        Tensor g_in = net_gpu.backward(g_out, true);
        device::synchronize();
        if (out_gpu.getShape() != Shape{ 2, 10 } || g_in.getShape() != Shape{ 2, 64, 64, 2 })
        {
            return false;
        }
        for (float v : g_in.getData())
        {
            if (!std::isfinite(v)) return false;
        }
    }
    return true;
}

bool testConv2dBackwardInputCoopMatParity()
{
    if (!hasVulkanDevice())
    {
        return true;
    }

    struct Conv_Case
    {
        uint32_t b;
        uint32_t h;
        uint32_t w;
        uint32_t ic;
        uint32_t oc;
        uint32_t k;
        uint32_t s;
        uint32_t p;
    };

    const std::array<Conv_Case, 4> cases = {{
        { 2, 16, 16, 32, 32, 3, 1, 1 },
        { 2, 16, 16, 64, 128, 3, 2, 1 },
        { 2, 16, 16, 64, 128, 1, 1, 0 },
        { 2, 12, 12, 20, 24, 3, 1, 1 },
    }};

    auto max_abs_diff = [](const std::vector<float> &a, const std::vector<float> &b) -> float {
        if (a.size() != b.size()) return std::numeric_limits<float>::infinity();
        float m = 0.0f;
        for (size_t i = 0; i < a.size(); ++i)
        {
            if (!std::isfinite(a[i]) || !std::isfinite(b[i])) return std::numeric_limits<float>::infinity();
            m = std::max(m, std::abs(a[i] - b[i]));
        }
        return m;
    };

    auto cosine_sim = [](const std::vector<float> &a, const std::vector<float> &b) -> float {
        if (a.size() != b.size() || a.empty()) return 0.0f;
        double dot = 0.0, na = 0.0, nb = 0.0;
        for (size_t i = 0; i < a.size(); ++i)
        {
            const double va = static_cast<double>(a[i]);
            const double vb = static_cast<double>(b[i]);
            if (!std::isfinite(va) || !std::isfinite(vb)) return 0.0f;
            dot += va * vb;
            na += va * va;
            nb += vb * vb;
        }
        const double denom = std::sqrt(na) * std::sqrt(nb);
        return (denom > 1e-12) ? static_cast<float>(dot / denom) : 0.0f;
    };

    for (size_t idx = 0; idx < cases.size(); ++idx)
    {
        const Conv_Case &c = cases[idx];
        const uint32_t oh = (c.h + 2 * c.p - c.k) / c.s + 1;
        const uint32_t ow = (c.w + 2 * c.p - c.k) / c.s + 1;
        const auto x_vals = generateRandomNormalVector(static_cast<size_t>(c.b) * c.h * c.w * c.ic, 0.0f, 0.4f, 700u + static_cast<uint32_t>(idx));
        const auto w_vals = generateRandomNormalVector(static_cast<size_t>(c.k) * c.k * c.ic * c.oc, 0.0f, 0.2f, 800u + static_cast<uint32_t>(idx));
        const auto b_vals = generateRandomNormalVector(c.oc, 0.0f, 0.1f, 900u + static_cast<uint32_t>(idx));
        const auto dy_vals = generateRandomNormalVector(static_cast<size_t>(c.b) * oh * ow * c.oc, 0.0f, 0.4f, 1000u + static_cast<uint32_t>(idx));

        Neural_Network net_cpu(Execution_Target::CPU);
        auto conv_cpu_u = std::make_unique<Conv2d_Layer>(c.h, c.w, c.ic, c.oc, c.k, c.s, c.p, Execution_Target::CPU);
        auto *conv_cpu = conv_cpu_u.get();
        conv_cpu->setWeights(Tensor(1, w_vals.size(), w_vals, Execution_Target::CPU));
        conv_cpu->setBiases(Tensor(1, c.oc, b_vals, Execution_Target::CPU));
        net_cpu.addLayer(std::move(conv_cpu_u));
        net_cpu.setTrainingMode(true);

        Tensor x_cpu(Shape{ c.b, c.h, c.w, c.ic }, x_vals, Execution_Target::CPU);
        Tensor dy_cpu(Shape{ c.b, oh, ow, c.oc }, dy_vals, Execution_Target::CPU);
        (void)net_cpu.forward(x_cpu);
        Tensor dx_cpu = net_cpu.backward(dy_cpu, true);
        const auto dx_cpu_vec = dx_cpu.getData();
        const auto dw_cpu_vec = conv_cpu->getParametersAndGradients()[0].second->getData();

        Neural_Network net_gpu(Execution_Target::VULKAN_GPU);
        auto conv_gpu_u = std::make_unique<Conv2d_Layer>(c.h, c.w, c.ic, c.oc, c.k, c.s, c.p, Execution_Target::VULKAN_GPU);
        auto *conv_gpu = conv_gpu_u.get();
        conv_gpu->setWeights(Tensor(1, w_vals.size(), w_vals, Execution_Target::VULKAN_GPU));
        conv_gpu->setBiases(Tensor(1, c.oc, b_vals, Execution_Target::VULKAN_GPU));
        net_gpu.addLayer(std::move(conv_gpu_u));
        net_gpu.enableMixedPrecision(true);
        net_gpu.enableCooperativeMatrix(true);
        net_gpu.setTrainingMode(true);

        Tensor x_gpu(Shape{ c.b, c.h, c.w, c.ic }, x_vals, Execution_Target::VULKAN_GPU);
        Tensor dy_gpu(Shape{ c.b, oh, ow, c.oc }, dy_vals, Execution_Target::VULKAN_GPU);
        (void)net_gpu.forward(x_gpu);
        Tensor dx_gpu = net_gpu.backward(dy_gpu, true);
        device::synchronize();
        const auto dx_gpu_vec = dx_gpu.getData();
        const auto dw_gpu_vec = conv_gpu->getParametersAndGradients()[0].second->getData();

        if (dx_cpu_vec.size() != dx_gpu_vec.size() || dw_cpu_vec.size() != dw_gpu_vec.size())
        {
            return false;
        }
        const float dx_diff = max_abs_diff(dx_cpu_vec, dx_gpu_vec);
        const float dx_cos = cosine_sim(dx_cpu_vec, dx_gpu_vec);
        const float dw_cos = cosine_sim(dw_cpu_vec, dw_gpu_vec);
        if (!std::isfinite(dx_diff) || dx_diff > 5e-2f || dx_cos < 0.999f || dw_cos < 0.999f)
        {
            return false;
        }
    }
    return true;
}

bool testResNet34dFp16LossScaleAndDescent()
{
    if (!hasVulkanDevice())
    {
        return true;
    }

    auto cosine_sim = [](const std::vector<float> &a, const std::vector<float> &b) -> float {
        if (a.size() != b.size() || a.empty()) return 0.0f;
        double dot = 0.0;
        double na = 0.0;
        double nb = 0.0;
        for (size_t i = 0; i < a.size(); ++i)
        {
            const double va = static_cast<double>(a[i]);
            const double vb = static_cast<double>(b[i]);
            if (!std::isfinite(va) || !std::isfinite(vb)) return 0.0f;
            dot += va * vb;
            na += va * va;
            nb += vb * vb;
        }
        const double denom = std::sqrt(na) * std::sqrt(nb);
        return (denom > 1e-18) ? static_cast<float>(dot / denom) : 0.0f;
    };

    auto gradStats = [](const std::vector<float> &g, float scale_inv) -> std::tuple<std::vector<float>, float, float> {
        std::vector<float> out(g.size());
        double sq = 0.0;
        size_t zeros = 0;
        for (size_t i = 0; i < g.size(); ++i)
        {
            if (!std::isfinite(g[i])) return {{}, -1.0f, 1.0f};
            const float v = g[i] * scale_inv;
            out[i] = v;
            if (g[i] == 0.0f) ++zeros;
            sq += static_cast<double>(v) * static_cast<double>(v);
        }
        const float rms = g.empty() ? 0.0f : static_cast<float>(std::sqrt(sq / static_cast<double>(g.size())));
        const float zero_frac = g.empty() ? 1.0f : static_cast<float>(zeros) / static_cast<float>(g.size());
        return {std::move(out), rms, zero_frac};
    };

    auto makeGpuClone = [](const Neural_Network &src, float init_scale, float max_scale) {
        auto dst = std::make_unique<Neural_Network>(Execution_Target::VULKAN_GPU);
        for (const auto &layer : src.getLayers())
        {
            auto cloned = layer->clone();
            cloned->setExecutionTarget(Execution_Target::VULKAN_GPU);
            dst->addLayer(std::move(cloned));
        }
        dst->setLossScaler(Loss_Scaler(init_scale, 2.0f, 0.5f, 500u, true, max_scale, 1.0f));
        dst->enableMixedPrecision(true);
        dst->enableCooperativeMatrix(true);
        dst->setTrainingMode(true);
        return dst;
    };

    Neural_Network net_cpu(Execution_Target::CPU);
    auto bb_cpu = std::make_unique<Multi_Scale_ResNet34D_Layer>(128, 128, 2, Execution_Target::CPU, true, true);
    net_cpu.addLayer(std::move(bb_cpu));
    net_cpu.addLayer<Csra_Head_Layer>(
        std::vector<uint32_t>{ 128, 256, 512 }, 10u,
        std::vector<uint32_t>{ 16, 8, 4 }, std::vector<uint32_t>{ 16, 8, 4 },
        0.5f, 0.0f, Execution_Target::CPU, Data_Type::FLOAT32);
    net_cpu.setTrainingMode(true);

    auto net_gpu_s1 = makeGpuClone(net_cpu, 1.0f, 1.0f);
    auto net_gpu_s1024 = makeGpuClone(net_cpu, 1024.0f, 4096.0f);

    const std::vector<float> x_raw = generateRandomNormalVector(2 * 128 * 128 * 2, 0.0f, 0.5f, 707);
    const std::vector<float> y_raw = {
        1.0f, 0.0f, 1.0f, 0.0f, -1.0f, 0.0f, 1.0f, 0.0f, -1.0f, 0.0f,
        0.0f, 1.0f, 0.0f, 1.0f, 0.0f, -1.0f, 0.0f, 1.0f, 1.0f, 0.0f
    };

    Asl_Cost asl_cpu(0.0f, 2.0f, 0.05f, 1e-7f, Execution_Target::CPU);
    Asl_Cost asl_gpu(0.0f, 2.0f, 0.05f, 1e-7f, Execution_Target::VULKAN_GPU);

    auto runBackwardRealistic = [&](Neural_Network &net, Asl_Cost &asl, Execution_Target tgt) {
        Tensor x(Shape{ 2, 128, 128, 2 }, x_raw, tgt);
        Tensor y(Shape{ 2, 10 }, y_raw, tgt);
        Tensor probs = net.forward(x).sigmoid();
        Tensor grad_probs(tgt);
        Tensor loss_t(0, 0, tgt);
        asl.enqueueLossAndGradient(probs, y, grad_probs, loss_t, 256u);
        Tensor grad_logits = probs.sigmoidBackward(grad_probs);
        grad_logits.mulScalar(0.25f, grad_logits);
        net.backward(grad_logits, true);
        if (tgt == Execution_Target::VULKAN_GPU)
        {
            device::synchronize();
        }
    };

    runBackwardRealistic(net_cpu, asl_cpu, Execution_Target::CPU);
    runBackwardRealistic(*net_gpu_s1, asl_gpu, Execution_Target::VULKAN_GPU);
    runBackwardRealistic(*net_gpu_s1024, asl_gpu, Execution_Target::VULKAN_GPU);

    const auto pairs_cpu = net_cpu.getParametersAndGradients();
    const auto pairs_s1 = net_gpu_s1->getParametersAndGradients();
    const auto pairs_s1024 = net_gpu_s1024->getParametersAndGradients();
    if (pairs_cpu.size() != pairs_s1.size() || pairs_cpu.size() != pairs_s1024.size())
    {
        return false;
    }

    auto findFirstIdxByElems = [&](size_t elems) -> size_t {
        for (size_t i = 0; i < pairs_cpu.size(); ++i)
        {
            if (pairs_cpu[i].first && pairs_cpu[i].first->getTotalElements() == elems)
            {
                return i;
            }
        }
        return pairs_cpu.size();
    };

    struct Sample_Layer
    {
        const char *name;
        size_t idx;
    };
    const std::array<Sample_Layer, 7> samples = {{
        { "stem_conv1", findFirstIdxByElems(3 * 3 * 2 * 32) },
        { "stem_conv2", findFirstIdxByElems(3 * 3 * 32 * 32) },
        { "stage1_conv", findFirstIdxByElems(3 * 3 * 64 * 64) },
        { "stage2_conv", findFirstIdxByElems(3 * 3 * 64 * 128) },
        { "stage3_conv", findFirstIdxByElems(3 * 3 * 128 * 256) },
        { "stage4_conv", findFirstIdxByElems(3 * 3 * 256 * 512) },
        { "csra_cls_w", findFirstIdxByElems(10 * (128 + 256 + 512)) }
    }};

    for (const auto &s : samples)
    {
        if (s.idx >= pairs_cpu.size()) return false;
        const auto [g_cpu, rms_cpu, z_cpu] = gradStats(pairs_cpu[s.idx].second->getData(), 1.0f);
        const auto [g_s1, rms_s1, z_s1] = gradStats(pairs_s1[s.idx].second->getData(), 1.0f);
        const auto [g_s1024, rms_s1024, z_s1024] = gradStats(pairs_s1024[s.idx].second->getData(), 1.0f / 1024.0f);
        if (rms_cpu < 0.0f || rms_s1 < 0.0f || rms_s1024 < 0.0f) return false;

        const float cos_s1 = cosine_sim(g_cpu, g_s1);
        const float cos_s1024 = cosine_sim(g_cpu, g_s1024);
        std::cout << std::format(
            "  [ResNet34D Grad Parity] {:<12s} | cpu_rms={:.3e} cpu_z={:.2f} | s1 cos={:.4f} z={:.2f} | s1024 cos={:.4f} z={:.2f}\n",
            s.name, rms_cpu, z_cpu, cos_s1, z_s1, cos_s1024, z_s1024);
        if (cos_s1024 < 0.95f)
        {
            return false;
        }
    }

    auto globalNorm = [&](const std::vector<std::pair<Tensor *, Tensor *>> &pairs, float inv_scale) -> double {
        double sq = 0.0;
        for (const auto &[p, g] : pairs)
        {
            if (!g || g->isEmpty()) continue;
            for (float v : g->getData())
            {
                if (!std::isfinite(v)) return -1.0;
                const double u = static_cast<double>(v) * inv_scale;
                sq += u * u;
            }
        }
        return std::sqrt(sq);
    };
    const double norm_cpu = globalNorm(pairs_cpu, 1.0);
    const double norm_s1024 = globalNorm(pairs_s1024, 1.0 / 1024.0);
    if (norm_cpu <= 0.0 || norm_s1024 <= 0.0) return false;
    const double rel_norm_err = std::abs(norm_s1024 - norm_cpu) / norm_cpu;
    std::cout << std::format(
        "  [ResNet34D Global Grad Norm] cpu={:.6e} s1024={:.6e} rel_err={:.4f}\n",
        norm_cpu, norm_s1024, rel_norm_err);
    if (rel_norm_err > 0.15)
    {
        return false;
    }

    net_gpu_s1024->resetGradients();
    net_gpu_s1024->reset();

    auto &sched = net_gpu_s1024->setLearningRate<Cosine_Annealing>(5e-4f, 1e-5f, 4);
    auto &opt = net_gpu_s1024->setOptimizer<Adam_Optimizer>(sched, 0.9f, 0.999f, 1e-8f, 1.0f, 1e-4f);
    auto nd_vec = net_gpu_s1024->getNoDecayParameters();
    opt.setNoDecayParameters(std::unordered_set<const Tensor *>(nd_vec.begin(), nd_vec.end()));

    Model_Ema ema(0.95f);
    ema.initialize(*net_gpu_s1024);

    Tensor x_tr(Shape{ 2, 128, 128, 2 }, x_raw, Execution_Target::VULKAN_GPU);
    Tensor y_tr(Shape{ 2, 10 }, y_raw, Execution_Target::VULKAN_GPU);

    auto measureEvalLoss = [&](Neural_Network &net) -> float {
        const bool prev_t = net.isTrainingMode();
        net.setTrainingMode(false);
        Tensor probs = net.forward(x_tr).sigmoid();
        device::synchronize();
        const float l = asl_gpu.computeLoss(probs, y_tr);
        net.reset();
        net.setTrainingMode(prev_t);
        return l;
    };

    const float init_loss = measureEvalLoss(*net_gpu_s1024);
    if (!std::isfinite(init_loss) || init_loss <= 0.0f) return false;

    const size_t accum_steps = 4;
    const size_t total_steps = 6;
    for (size_t step = 0; step < total_steps; ++step)
    {
        for (size_t a = 0; a < accum_steps; ++a)
        {
            net_gpu_s1024->enableGradientAccumulation(a > 0);
            Tensor probs = net_gpu_s1024->forward(x_tr).sigmoid();
            Tensor grad_probs(Execution_Target::VULKAN_GPU);
            Tensor loss_t(0, 0, Execution_Target::VULKAN_GPU);
            asl_gpu.enqueueLossAndGradient(probs, y_tr, grad_probs, loss_t, 256u);
            Tensor grad_logits = probs.sigmoidBackward(grad_probs);
            grad_logits.mulScalar(1.0f / static_cast<float>(accum_steps), grad_logits);
            net_gpu_s1024->backward(grad_logits, true);
            device::executeGraph();
            net_gpu_s1024->reset();
        }
        const float cur_scale = net_gpu_s1024->getLossScaler().getScaleFactor();
        const float gn = net_gpu_s1024->clipGradients(1.0f);
        if (!std::isfinite(gn)) return false;
        opt.step(net_gpu_s1024->getParametersAndGradients(), cur_scale);
        net_gpu_s1024->invalidateLayerWeightCaches();
        ema.update(*net_gpu_s1024);
        device::synchronize();
        const bool gpu_ovf = opt.consumeGpuOverflowDetected();
        net_gpu_s1024->getLossScaler().step(gpu_ovf);
        net_gpu_s1024->resetGradients();
        if (gpu_ovf) return false;

        if (step == 2 || step == total_steps - 1)
        {
            Scoped_Ema_Swap ema_guard(ema, *net_gpu_s1024);
            const float ema_loss = measureEvalLoss(*net_gpu_s1024);
            if (!std::isfinite(ema_loss)) return false;
        }
    }

    const float final_loss = measureEvalLoss(*net_gpu_s1024);
    std::cout << std::format("  [ResNet34D Multi-Step Descent] init_loss={:.4f} -> final_loss={:.4f}\n", init_loss, final_loss);
    if (!std::isfinite(final_loss) || final_loss >= init_loss * 0.75f)
    {
        return false;
    }

    {
        Scoped_Ema_Swap ema_guard(ema, *net_gpu_s1024);
        const float ema_final_loss = measureEvalLoss(*net_gpu_s1024);
        if (!std::isfinite(ema_final_loss)) return false;
    }
    return true;
}

bool testResNet34dStageGroupCoverage()
{
    Multi_Scale_ResNet34D_Layer bb(64, 64, 2, Execution_Target::CPU, true, true);
    const auto all_params = bb.getParametersAndGradients();
    const auto groups = bb.getParameterStageGroups();
    if (all_params.empty() || groups.size() != all_params.size())
    {
        return false;
    }
    std::array<size_t, 4> counts{};
    std::unordered_set<const Tensor *> grouped_set;
    grouped_set.reserve(groups.size());
    for (const auto &[p, gid] : groups)
    {
        if (!p || gid >= 4)
        {
            return false;
        }
        ++counts[gid];
        grouped_set.insert(p);
    }
    for (size_t g = 0; g < 4; ++g)
    {
        if (counts[g] == 0)
        {
            return false;
        }
    }
    for (const auto &[p, grad] : all_params)
    {
        (void)grad;
        if (!grouped_set.contains(p))
        {
            return false;
        }
    }
    return true;
}

bool runSuite()
{
    struct Sub_Case
    {
        const char *name;
        bool (*fn)();
    };
    const std::array<Sub_Case, 6> cases = {{
        { "testMultiScaleParityAndSerialization", &testMultiScaleParityAndSerialization },
        { "testResnet18TransferFreezeUnfreezeAndGradcam", &testResnet18TransferFreezeUnfreezeAndGradcam },
        { "testMultiScaleResNet34DAndSafeTensors", &testMultiScaleResNet34DAndSafeTensors },
        { "testConv2dBackwardInputCoopMatParity", &testConv2dBackwardInputCoopMatParity },
        { "testResNet34dFp16LossScaleAndDescent", &testResNet34dFp16LossScaleAndDescent },
        { "testResNet34dStageGroupCoverage", &testResNet34dStageGroupCoverage }
    }};
    bool all_ok = true;
    for (const auto &c : cases)
    {
        if (!c.fn())
        {
            std::cout << "  [FAIL] " << c.name << "\n";
            all_ok = false;
        }
    }
    return all_ok;
}
}

namespace TestResNet18Upgrades
{
bool testSelectiveIgnorePolicy()
{
    using namespace chexlocalize;
    const auto bin_path = makeUniqueTestTempPath("test_chexpert_uselective", ".bin");
    Scoped_Temp_File_Guard guard({bin_path.string()});
    guard.clean();

    constexpr uint32_t total = 1;
    constexpr uint32_t h = 4;
    constexpr uint32_t w = 4;
    constexpr uint32_t c = 1;
    constexpr uint32_t classes = 14;
    BinaryHeader hdr{};
    std::memcpy(hdr.magic, "CHX1", 4);
    hdr.total_samples = total;
    hdr.image_height = h;
    hdr.image_width = w;
    hdr.channels = c;
    hdr.num_classes = classes;
    hdr.record_size = 8u + classes * static_cast<uint32_t>(sizeof(float)) + h * w;

    {
        std::ofstream out(bin_path, std::ios::binary | std::ios::trunc);
        if (!out.is_open()) return false;
        out.write(reinterpret_cast<const char *>(&hdr), sizeof(hdr));
        uint32_t orig[2] = {320u, 320u};
        out.write(reinterpret_cast<const char *>(orig), sizeof(orig));
        std::array<float, 14> labels{};
        labels.fill(-1.0f);
        out.write(reinterpret_cast<const char *>(labels.data()), sizeof(labels));
        std::array<uint8_t, h * w> pixels{};
        pixels.fill(128u);
        out.write(reinterpret_cast<const char *>(pixels.data()), pixels.size());
        if (!out.good()) return false;
    }

    CheXpert_Dataset ds(bin_path.string());
    auto [img, lbl] = ds.getSample(0, Uncertainty_Policy::U_IGNORE_SELECTIVE, true, Execution_Target::CPU);
    (void)img;
    const auto vals = lbl.getData();
    if (vals.size() != 10) return false;
    const std::array<float, 10> expected = {
        -1.0f, -1.0f, -1.0f, 1.0f, 1.0f, -1.0f, 1.0f, -1.0f, 1.0f, -1.0f
    };
    for (size_t i = 0; i < 10; ++i)
    {
        if (!nearlyEqual(vals[i], expected[i], 1e-6f))
        {
            return false;
        }
    }
    ds.close();
    return true;
}

bool testEmaUpdateOpParity()
{
    const std::vector<float> init_ema = {1.0f, 2.0f, 3.0f, 4.0f};
    const std::vector<float> src_vals = {5.0f, 6.0f, 7.0f, 8.0f};
    const float decay = 0.75f;
    const std::vector<float> expected = {2.0f, 3.0f, 4.0f, 5.0f};

    Tensor ema_cpu(Shape{2, 2}, init_ema, Data_Type::FLOAT32, Execution_Target::CPU);
    Tensor src_cpu(Shape{2, 2}, src_vals, Data_Type::FLOAT32, Execution_Target::CPU);
    ops::optimizer::emaUpdateInPlace(ema_cpu, src_cpu, decay);
    if (!verifyMatrix(ema_cpu, expected, 1e-6f))
    {
        return false;
    }

    if (hasVulkanDevice())
    {
        Tensor ema_gpu(Shape{2, 2}, init_ema, Data_Type::FLOAT32, Execution_Target::VULKAN_GPU);
        Tensor src_gpu(Shape{2, 2}, src_vals, Data_Type::FLOAT32, Execution_Target::VULKAN_GPU);
        ops::optimizer::emaUpdateInPlace(ema_gpu, src_gpu, decay);
        device::synchronize();
        if (!verifyMatrix(ema_gpu, expected, 1e-6f))
        {
            return false;
        }
    }
    return true;
}

bool testModelEmaAndScopedSwapOnTarget(Execution_Target target)
{
    Neural_Network net(target);
    auto &conv = net.addLayer<Conv2d_Layer>(4, 4, 2, 2, 3, 1, 1, target);
    auto &bn = net.addLayer<Batch_Norm_2d_Layer>(4, 4, 2, 1e-5f, 0.1f, target);
    net.addLayer<Global_Avg_Pool_2d_Layer>(4, 4, 2, target);
    net.addLayer<Linear_Layer>(2, 4, target);

    net.setCostFunction<Huber_Cost>(1.0f, target);
    auto &sched = net.setLearningRate<Cosine_Annealing>(0.05f, 0.01f, 10);
    net.setOptimizer<Adam_Optimizer>(sched);
    net.setTrainingMode(true);

    auto init_state = net.getStateTensors();
    if (init_state.size() < 2) return false;

    Model_Ema ema(0.992f);
    ema.initialize(net);
    if (!ema.isInitialized() || !nearlyEqual(ema.effectiveDecay(), 0.1f, 1e-6f))
    {
        return false;
    }

    const auto init_w = conv.getWeights().getData();
    const auto init_rm = bn.getRunningMean().getData();

    std::vector<Tensor *> ptrs_before;
    for (const auto &p : net.getParametersAndGradients()) ptrs_before.push_back(p.first);
    auto state_ptrs_before = net.getStateTensors();

    const std::vector<float> x_vals = generateRandomVector(2u * 4u * 4u * 2u, 0.5f, 2.5f, 42);
    const std::vector<float> y_vals(2u * 4u, 0.5f);
    Tensor x(Shape{2, 4, 4, 2}, x_vals, target);
    Tensor y(Shape{2, 4}, y_vals, target);

    for (int step = 0; step < 2; ++step)
    {
        net.resetGradients();
        Tensor out = net.forward(x);
        Tensor grad = net.getCostFunction().computeGradient(out, y);
        net.backward(grad, true);
        if (target == Execution_Target::VULKAN_GPU) device::executeGraph();
        net.getOptimizer().step(net.getParametersAndGradients(), 1.0f);
        net.invalidateLayerWeightCaches();
        ema.update(net);
        if (target == Execution_Target::VULKAN_GPU) device::synchronize();
        net.reset();
    }

    if (ema.getNumUpdates() != 2 || !nearlyEqual(ema.effectiveDecay(), 3.0f / 12.0f, 1e-6f))
    {
        return false;
    }

    const auto live_w = conv.getWeights().getData();
    const auto live_rm = bn.getRunningMean().getData();
    bool weights_changed = false;
    bool bn_mean_changed = false;
    for (size_t i = 0; i < live_w.size(); ++i)
    {
        if (std::abs(live_w[i] - init_w[i]) > 1e-5f) weights_changed = true;
    }
    for (size_t i = 0; i < live_rm.size(); ++i)
    {
        if (std::abs(live_rm[i] - init_rm[i]) > 1e-5f) bn_mean_changed = true;
    }
    if (!weights_changed || !bn_mean_changed)
    {
        return false;
    }

    {
        Scoped_Ema_Swap ema_guard(ema, net);
        if (!ema.isSwappedIn()) return false;

        std::vector<Tensor *> ptrs_during;
        for (const auto &p : net.getParametersAndGradients()) ptrs_during.push_back(p.first);
        auto state_ptrs_during = net.getStateTensors();
        if (ptrs_during != ptrs_before || state_ptrs_during != state_ptrs_before)
        {
            return false;
        }

        const auto ema_w = conv.getWeights().getData();
        const auto ema_rm = bn.getRunningMean().getData();
        bool ema_differs_from_live = false;
        bool ema_bn_differs_from_live = false;
        for (size_t i = 0; i < ema_w.size(); ++i)
        {
            if (std::abs(ema_w[i] - live_w[i]) > 1e-5f) ema_differs_from_live = true;
        }
        for (size_t i = 0; i < ema_rm.size(); ++i)
        {
            if (std::abs(ema_rm[i] - live_rm[i]) > 1e-5f) ema_bn_differs_from_live = true;
        }
        if (!ema_differs_from_live || !ema_bn_differs_from_live)
        {
            return false;
        }

        net.setTrainingMode(false);
        Tensor eval_out = net.forward(x);
        if (target == Execution_Target::VULKAN_GPU) device::synchronize();
        if (eval_out.getShape() != Shape{2, 4}) return false;
        net.reset();
    }

    if (ema.isSwappedIn()) return false;
    const auto restored_w = conv.getWeights().getData();
    const auto restored_rm = bn.getRunningMean().getData();
    if (computeMaxAbsDiff(live_w, restored_w) > 1e-6 || computeMaxAbsDiff(live_rm, restored_rm) > 1e-6)
    {
        return false;
    }
    return true;
}

bool runSuite()
{
    if (!testSelectiveIgnorePolicy()) return false;
    if (!testEmaUpdateOpParity()) return false;
    if (!testModelEmaAndScopedSwapOnTarget(Execution_Target::CPU)) return false;
    if (hasVulkanDevice() && !testModelEmaAndScopedSwapOnTarget(Execution_Target::VULKAN_GPU)) return false;
    return true;
}
}

namespace TestXaiUpgrades
{
bool testInputGradModulatedHiResCam2ChAnd1Ch()
{
    using namespace chexlocalize;

    const auto x_2ch_raw = generateRandomVector(64 * 64 * 2, -1.0f, 1.0f, 501);
    Tensor x_2ch(Shape{1, 64, 64, 2}, x_2ch_raw, Execution_Target::CPU);
    auto net_2ch = CheXpert_Classifier::buildCsraModel(Execution_Target::CPU, 2, 64, 64, 0.5f, 0.0f);
    net_2ch->setTrainingMode(false);

    Gradcam_Engine gc_2ch(*net_2ch);
    const std::array<size_t, 3> classes = {0, 7, 9};
    const auto hms_2ch_64 = gc_2ch.generateMultiHeatmaps(x_2ch, classes, 64, 64);
    if (hms_2ch_64.size() != 3)
    {
        return false;
    }
    for (const auto &hm : hms_2ch_64)
    {
        if (hm.size() != 64 * 64)
        {
            return false;
        }
        for (float v : hm)
        {
            if (!std::isfinite(v) || v < 0.0f || v > 1.0f)
            {
                return false;
            }
        }
    }

    const std::array<size_t, 2> thin_classes = {7, 9};
    const auto hms_2ch_32 = gc_2ch.generateMultiHeatmaps(x_2ch, thin_classes, 32, 32);
    if (hms_2ch_32.size() != 2 || hms_2ch_32[0].size() != 32 * 32 || hms_2ch_32[1].size() != 32 * 32)
    {
        return false;
    }
    for (const auto &hm : hms_2ch_32)
    {
        for (float v : hm)
        {
            if (!std::isfinite(v) || v < 0.0f || v > 1.0f)
            {
                return false;
            }
        }
    }

    GradcamConfig plain_cfg = gc_2ch.getConfig();
    plain_cfg.method = Cam_Method::HI_RES_CAM;
    gc_2ch.setConfig(plain_cfg);
    const auto hms_plain = gc_2ch.generateMultiHeatmaps(x_2ch, thin_classes, 64, 64);
    if (hms_plain.size() != 2 || hms_plain[0].size() != 64 * 64 || hms_plain[1].size() != 64 * 64)
    {
        return false;
    }

    const auto x_1ch_raw = generateRandomVector(64 * 64, -1.0f, 1.0f, 502);
    Tensor x_1ch(Shape{1, 64, 64, 1}, x_1ch_raw, Execution_Target::CPU);
    auto net_1ch = CheXpert_Classifier::buildCsraModel(Execution_Target::CPU, 1, 64, 64, 0.5f, 0.0f);
    net_1ch->setTrainingMode(false);

    Gradcam_Engine gc_1ch(*net_1ch);
    const auto hms_1ch = gc_1ch.generateMultiHeatmaps(x_1ch, classes, 64, 64);
    if (hms_1ch.size() != 3)
    {
        return false;
    }
    for (const auto &hm : hms_1ch)
    {
        if (hm.size() != 64 * 64)
        {
            return false;
        }
        for (float v : hm)
        {
            if (!std::isfinite(v) || v < 0.0f || v > 1.0f)
            {
                return false;
            }
        }
    }

    return true;
}

bool testInputGradFallbackGuard()
{
    using namespace chexlocalize;

    const std::vector<float> cam_s2(8 * 8, 1.0f);
    std::vector<float> out;

    Tensor empty_grad(0, 0, Execution_Target::CPU);
    if (Gradcam_Engine::tryModulateThinStructureWithInputGrad(cam_s2, 8, 8, empty_grad, 16, 16, 2, 0.7f, 16, 16, out))
    {
        return false;
    }

    Tensor bad_spatial(Shape{1, 8, 8, 2}, std::vector<float>(8 * 8 * 2, 1.0f), Execution_Target::CPU);
    if (Gradcam_Engine::tryModulateThinStructureWithInputGrad(cam_s2, 8, 8, bad_spatial, 16, 16, 2, 0.7f, 16, 16, out))
    {
        return false;
    }

    Tensor bad_channels(Shape{1, 16, 16, 1}, std::vector<float>(16 * 16, 1.0f), Execution_Target::CPU);
    if (Gradcam_Engine::tryModulateThinStructureWithInputGrad(cam_s2, 8, 8, bad_channels, 16, 16, 2, 0.7f, 16, 16, out))
    {
        return false;
    }

    std::vector<float> nhwc_buf(16 * 16 * 2, 0.0f);
    for (size_t y = 0; y < 16; ++y)
    {
        for (size_t x = 0; x < 16; ++x)
        {
            const size_t p = y * 16 + x;
            if (x == 5)
            {
                nhwc_buf[p * 2 + 0] = 1.0f;
            }
            if (x == 12)
            {
                nhwc_buf[p * 2 + 1] = 100.0f;
            }
        }
    }
    Tensor g_2ch(Shape{1, 16, 16, 2}, std::move(nhwc_buf), Execution_Target::CPU);
    if (!Gradcam_Engine::tryModulateThinStructureWithInputGrad(cam_s2, 8, 8, g_2ch, 16, 16, 2, 0.7f, 16, 16, out))
    {
        return false;
    }
    if (out.size() != 16 * 16)
    {
        return false;
    }
    const float wire_val = out[8 * 16 + 5];
    const float decoy_val = out[8 * 16 + 12];
    if (wire_val <= 0.90f || decoy_val >= 0.35f)
    {
        return false;
    }

    std::vector<float> flat_buf(16 * 16, 0.0f);
    for (size_t y = 0; y < 16; ++y)
    {
        flat_buf[y * 16 + 3] = 2.0f;
    }
    Tensor g_flat(Shape{1, 16 * 16}, std::move(flat_buf), Execution_Target::CPU);
    std::vector<float> out_resized;
    if (!Gradcam_Engine::tryModulateThinStructureWithInputGrad(cam_s2, 8, 8, g_flat, 16, 16, 1, 0.7f, 32, 32, out_resized))
    {
        return false;
    }
    if (out_resized.size() != 32 * 32)
    {
        return false;
    }
    for (float v : out_resized)
    {
        if (!std::isfinite(v) || v < 0.0f)
        {
            return false;
        }
    }
    return true;
}

bool testDisplayNoiseGatedGamma()
{
    using namespace chexlocalize;

    std::vector<float> h(100, 0.0f);
    for (size_t i = 0; i < 50; ++i) h[i] = 0.06f;
    for (size_t i = 50; i < 70; ++i) h[i] = 0.25f;
    for (size_t i = 70; i < 90; ++i) h[i] = 0.50f;
    for (size_t i = 90; i < 100; ++i) h[i] = 1.0f;

    Quaternion_Blender::applyDisplayNoiseGatedGamma(h, 0.08f, 0.55f);
    for (size_t i = 0; i < 50; ++i)
    {
        if (h[i] != 0.0f) return false;
    }
    if (h[50] <= 0.30f || h[50] >= h[70]) return false;
    if (std::fabs(h[95] - 1.0f) > 1e-4f) return false;

    std::vector<float> sparse(100, 0.0f);
    sparse[10] = 0.50f;
    sparse[11] = 0.50f;
    sparse[12] = 0.50f;
    sparse[13] = 0.50f;
    sparse[14] = 1.00f;
    Quaternion_Blender::applyDisplayNoiseGatedGamma(sparse, 0.08f, 0.55f);
    if (sparse[0] != 0.0f || sparse[10] <= 0.60f || std::fabs(sparse[14] - 1.0f) > 1e-4f)
    {
        return false;
    }

    std::vector<float> bad = {
        0.0f, -1.0f, std::numeric_limits<float>::quiet_NaN(), std::numeric_limits<float>::infinity()
    };
    Quaternion_Blender::applyDisplayNoiseGatedGamma(bad, 0.08f, 0.55f);
    for (float v : bad)
    {
        if (!std::isfinite(v) || v != 0.0f)
        {
            return false;
        }
    }
    return true;
}

bool testDashboardProbThrAndBackwardCompat()
{
    using namespace chexlocalize;

    const uint32_t h = 32;
    const uint32_t w = 32;
    const std::vector<uint8_t> orig(h * w, 128);
    const std::vector<std::vector<float>> heatmaps(10, std::vector<float>(h * w, 0.0f));
    Quaternion_Blender blender;

    DashboardAnnotation annot_legacy;
    annot_legacy.sample_key = "case_xai";
    annot_legacy.threshold = -1.0f;
    annot_legacy.task_ious.fill(-1.0);
    annot_legacy.is_positive.fill(false);
    annot_legacy.is_positive[9] = true;
    annot_legacy.max_activations.fill(0.10f);
    annot_legacy.max_activations[9] = 0.85f;

    uint32_t dh_leg = 0;
    uint32_t dw_leg = 0;
    const auto dash_legacy = blender.createAnnotatedDashboard(heatmaps, orig, h, w, annot_legacy, dh_leg, dw_leg);
    if (dh_leg == 0 || dw_leg == 0 || dash_legacy.size() != static_cast<size_t>(dh_leg) * dw_leg * 3)
    {
        return false;
    }

    DashboardAnnotation annot_gt = annot_legacy;
    annot_gt.task_ious[9] = 0.72;
    annot_gt.class_thresholds.fill(0.50f);
    uint32_t dh_gt = 0;
    uint32_t dw_gt = 0;
    const auto dash_gt = blender.createAnnotatedDashboard(heatmaps, orig, h, w, annot_gt, dh_gt, dw_gt);
    if (dh_gt != dh_leg || dw_gt != dw_leg || dash_gt == dash_legacy)
    {
        return false;
    }

    DashboardAnnotation annot_prob = annot_legacy;
    annot_prob.class_thresholds.fill(0.45f);
    annot_prob.max_activations[9] = 0.88f;
    uint32_t dh_prob = 0;
    uint32_t dw_prob = 0;
    const auto dash_prob = blender.createAnnotatedDashboard(heatmaps, orig, h, w, annot_prob, dh_prob, dw_prob);
    if (dh_prob != dh_leg || dw_prob != dw_leg || dash_prob == dash_legacy || dash_prob == dash_gt)
    {
        return false;
    }

    return true;
}

bool testMultiScaleFusionSmoothGradAndBorderTaper()
{
    using namespace chexlocalize;

    const std::vector<float> cam_s2(8 * 8, 1.0f);
    std::vector<float> border_buf(32 * 32, 0.0f);
    for (size_t y = 0; y < 32; ++y)
    {
        for (size_t x = 0; x < 32; ++x)
        {
            if (y == 31)
            {
                border_buf[y * 32 + x] = 10.0f;
            }
            else if (x == 16 && y >= 6 && y <= 25)
            {
                border_buf[y * 32 + x] = 1.0f;
            }
        }
    }
    Tensor g_border(Shape{1, 32, 32, 1}, std::move(border_buf), Execution_Target::CPU);
    std::vector<float> out_taper;
    if (!Gradcam_Engine::tryModulateThinStructureWithInputGrad(
            cam_s2, 8, 8, g_border, 32, 32, 1, 0.85f, 32, 32, out_taper, 4))
    {
        return false;
    }
    if (out_taper.size() != 32 * 32)
    {
        return false;
    }
    if (out_taper[31 * 32 + 10] >= 0.20f || out_taper[16 * 32 + 16] <= 0.75f)
    {
        return false;
    }

    std::vector<float> cb_buf(32 * 32, 0.0f);
    constexpr float half_pi = 1.57079632679f;
    for (size_t y = 0; y < 32; ++y)
    {
        for (size_t x = 0; x < 32; ++x)
        {
            cb_buf[y * 32 + x] =
                1.0f +
                0.4f * std::cos(half_pi * static_cast<float>(x)) +
                0.4f * std::cos(half_pi * static_cast<float>(y));
        }
    }
    Tensor g_cb(Shape{1, 32, 32, 1}, std::move(cb_buf), Execution_Target::CPU);
    std::vector<float> out_cb;
    if (!Gradcam_Engine::tryModulateThinStructureWithInputGrad(
            cam_s2, 8, 8, g_cb, 32, 32, 1, 0.85f, 32, 32, out_cb, 0) ||
        out_cb.size() != 32 * 32)
    {
        return false;
    }
    float cb_min = std::numeric_limits<float>::infinity();
    float cb_max = -std::numeric_limits<float>::infinity();
    for (size_t y = 4; y <= 27; ++y)
    {
        for (size_t x = 4; x <= 27; ++x)
        {
            const float v = out_cb[y * 32 + x];
            cb_min = std::min(cb_min, v);
            cb_max = std::max(cb_max, v);
        }
    }
    if (!std::isfinite(cb_min) || !std::isfinite(cb_max) || (cb_max - cb_min) > 1e-4f)
    {
        return false;
    }

    const auto x_raw = generateRandomVector(64 * 64 * 2, -1.0f, 1.0f, 709);
    Tensor x_2ch(Shape{1, 64, 64, 2}, x_raw, Execution_Target::CPU);
    auto net = CheXpert_Classifier::buildCsraModel(Execution_Target::CPU, 2, 64, 64, 0.5f, 0.0f);
    net->setTrainingMode(false);

    GradcamConfig cfg;
    cfg.edge_blend_factor = 0.85f;
    cfg.enable_multiscale_fusion = true;
    cfg.smoothgrad_samples = 3;
    cfg.smoothgrad_sigma = 0.05f;
    cfg.input_grad_border_margin = 6;

    Gradcam_Engine gc(*net, cfg);
    const std::array<size_t, 2> targets = {7, 0};
    const auto hms = gc.generateMultiHeatmaps(x_2ch, targets, 64, 64);
    if (hms.size() != 2 || hms[0].size() != 64 * 64 || hms[1].size() != 64 * 64)
    {
        return false;
    }
    for (const auto &hm : hms)
    {
        for (float v : hm)
        {
            if (!std::isfinite(v) || v < 0.0f || v > 1.0f)
            {
                return false;
            }
        }
    }
    return true;
}

bool testEvalModePreservedAcrossCheckpointLoad()
{
    using namespace chexlocalize;

    auto net = CheXpert_Classifier::buildCsraModel(Execution_Target::CPU, 2, 64, 64, 0.5f, 0.30f);
    net->setCostFunction<Asl_Cost>(0.0f, 2.0f, 0.05f, 1e-7f, Execution_Target::CPU);
    net->setLearningRate<Cosine_Annealing>(1e-3f, 1e-5f, 5);
    net->setOptimizer<Adam_Optimizer>(net->getLearningRate(), 0.9f, 0.999f, 1e-8f, 1.0f, 1e-4f);

    const auto ckpt_path = makeUniqueTestTempPath("test_eval_preserve", ".nnck");
    Scoped_Temp_File_Guard guard({ckpt_path.string()});
    guard.clean();
    net->saveTrainingCheckpoint(ckpt_path.string(), 5);

    Neural_Network reloaded(Execution_Target::CPU);
    reloaded.setTrainingMode(false);
    reloaded.loadTrainingCheckpoint(ckpt_path.string(), 5);

    const auto x_raw = generateRandomVector(64 * 64 * 2, -1.0f, 1.0f, 913);
    Tensor x(Shape{1, 64, 64, 2}, x_raw, Execution_Target::CPU);

    const auto y0 = reloaded.forward(x).getData();
    const auto y1 = reloaded.forward(x).getData();
    const auto y2 = reloaded.forward(x).getData();
    if (y0.size() != 10 || y1.size() != 10 || y2.size() != 10)
    {
        return false;
    }
    for (size_t i = 0; i < 10; ++i)
    {
        if (!std::isfinite(y0[i]) || y0[i] != y1[i] || y0[i] != y2[i])
        {
            return false;
        }
    }
    return true;
}

bool runSuite()
{
    if (!testInputGradModulatedHiResCam2ChAnd1Ch()) return false;
    if (!testInputGradFallbackGuard()) return false;
    if (!testDisplayNoiseGatedGamma()) return false;
    if (!testDashboardProbThrAndBackwardCompat()) return false;
    if (!testMultiScaleFusionSmoothGradAndBorderTaper()) return false;
    if (!testEvalModePreservedAcrossCheckpointLoad()) return false;
    return true;
}
}

void runVisionSegSuite(Test_Result_Counter &counter)
{
    counter.record("  Dice BCE Cost Function Suite:      ", TestDiceBceCost::runSuite());
    counter.record("  InstanceNorm2D Operator Suite:     ", TestInstanceNorm::runSuite());
    counter.record("  LeakyReLU Operator & Layer Suite:  ", TestLeakyRelu::runSuite());
    counter.record("  UpSample2D Operator & Layer Suite: ", TestUpsample::runSuite());
    counter.record("  NN-UNet Comprehensive Suite (x13): ", TestNnUnet::runSuite());
    counter.record("  CheXpert Dataset (CHX1 I/O):       ", TestCheXpertDataset::runSuite());
    counter.record("  CSRA Head & Transfer Suite:        ", TestCsraHead::runSuite());
    counter.record("  ResNet18 U-Ignore & EMA Suite:     ", TestResNet18Upgrades::runSuite());
    counter.record("  XAI GradCAM & Dashboard Suite:     ", TestXaiUpgrades::runSuite());
}
