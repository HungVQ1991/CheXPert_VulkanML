#include "layer/multi_scale_resnet34d_layer.h"

#include <algorithm>
#include <cmath>
#include <format>
#include <stdexcept>
#include <string>
#include <utility>

#include "engine/execution_engine.h"
#include "helper/logger.h"
#include "helper/safetensors_codec.h"
#include "layer/avg_pool2d_layer.h"
#include "math/shape.h"

namespace
{

template <typename Fn>
void forEachParameterLayer(
    Conv2d_Layer *stem_c1,
    Batch_Norm_2d_Layer *stem_b1,
    Conv2d_Layer *stem_c2,
    Batch_Norm_2d_Layer *stem_b2,
    Conv2d_Layer *stem_c3,
    Batch_Norm_2d_Layer *stem_b3,
    std::array<std::vector<std::unique_ptr<Res_Net_Block_2d_Layer>>, 4> &stages,
    Fn &&fn)
{
    fn(stem_c1);
    fn(stem_b1);
    fn(stem_c2);
    fn(stem_b2);
    fn(stem_c3);
    fn(stem_b3);
    for (auto &stage : stages)
    {
        for (auto &block : stage)
        {
            fn(block.get());
        }
    }
}

void loadConv2dFromOihw(
    const std::filesystem::path &path,
    const safetensors_codec::Safetensors_Parsed_File &parsed,
    const std::string &key,
    Conv2d_Layer *conv,
    Execution_Target target,
    bool adapt_rgb_stem,
    size_t &loaded_count)
{
    if (!conv)
    {
        throw std::runtime_error("Multi_Scale_ResNet34D_Layer::loadTimmSafeTensors: Null Conv2d_Layer");
    }
    auto it = parsed.entries.find(key);
    if (it == parsed.entries.end())
    {
        throw std::runtime_error(std::format("Multi_Scale_ResNet34D_Layer::loadTimmSafeTensors: Missing weight key '{}'", key));
    }
    const auto &entry = it->second;
    if (entry.shape.size() != 4)
    {
        throw std::runtime_error(std::format("Multi_Scale_ResNet34D_Layer::loadTimmSafeTensors: Key '{}' expected 4D OIHW shape", key));
    }

    const size_t pt_oc = entry.shape[0];
    const size_t pt_ic = entry.shape[1];
    const size_t pt_kh = entry.shape[2];
    const size_t pt_kw = entry.shape[3];

    const size_t vk_oc = conv->getOutputChannels();
    const size_t vk_ic = conv->getInputChannels();
    const size_t vk_k = conv->getKernelSize();

    if (pt_oc != vk_oc || pt_kh != vk_k || pt_kw != vk_k)
    {
        throw std::runtime_error(std::format(
            "Multi_Scale_ResNet34D_Layer::loadTimmSafeTensors: Shape mismatch for '{}': got [{}x{}x{}x{}], expected OC={}, K={}",
            key, pt_oc, pt_ic, pt_kh, pt_kw, vk_oc, vk_k));
    }

    const bool can_adapt_rgb = adapt_rgb_stem && (pt_ic == 3) && (vk_ic == 1 || vk_ic == 2);
    if (pt_ic != vk_ic && !can_adapt_rgb)
    {
        throw std::runtime_error(std::format(
            "Multi_Scale_ResNet34D_Layer::loadTimmSafeTensors: Input channel mismatch for '{}': got {}, expected {}",
            key, pt_ic, vk_ic));
    }

    const std::vector<float> pt_w = safetensors_codec::readSafetensorsAsF32(path, parsed, key);
    std::vector<float> vk_w(vk_k * vk_k * vk_ic * vk_oc, 0.0f);

    if (can_adapt_rgb)
    {
        for (size_t ky = 0; ky < vk_k; ++ky)
        {
            for (size_t kx = 0; kx < vk_k; ++kx)
            {
                for (size_t oc = 0; oc < vk_oc; ++oc)
                {
                    const size_t base = ky * pt_kw + kx;
                    const float w0 = pt_w[((oc * 3 + 0) * pt_kh * pt_kw) + base];
                    const float w1 = pt_w[((oc * 3 + 1) * pt_kh * pt_kw) + base];
                    const float w2 = pt_w[((oc * 3 + 2) * pt_kh * pt_kw) + base];
                    vk_w[((ky * vk_k + kx) * vk_ic + 0) * vk_oc + oc] = (w0 + w1 + w2);
                }
            }
        }
    }
    else
    {
        for (size_t ky = 0; ky < vk_k; ++ky)
        {
            for (size_t kx = 0; kx < vk_k; ++kx)
            {
                for (size_t ic = 0; ic < vk_ic; ++ic)
                {
                    for (size_t oc = 0; oc < vk_oc; ++oc)
                    {
                        const size_t pt_idx = ((oc * pt_ic + ic) * pt_kh + ky) * pt_kw + kx;
                        const size_t vk_idx = ((ky * vk_k + kx) * vk_ic + ic) * vk_oc + oc;
                        vk_w[vk_idx] = pt_w[pt_idx];
                    }
                }
            }
        }
    }

    conv->setWeights(Tensor(1, vk_w.size(), std::move(vk_w), target));
    conv->setBiases(Tensor(1, vk_oc, std::vector<float>(vk_oc, 0.0f), target));
    ++loaded_count;
}

void loadBatchNorm2dFromSafeTensors(
    const std::filesystem::path &path,
    const safetensors_codec::Safetensors_Parsed_File &parsed,
    const std::string &prefix,
    Batch_Norm_2d_Layer *bn,
    Execution_Target target,
    size_t &loaded_count)
{
    if (!bn)
    {
        throw std::runtime_error("Multi_Scale_ResNet34D_Layer::loadTimmSafeTensors: Null Batch_Norm_2d_Layer");
    }
    const size_t channels = bn->getChannels();
    auto read1D = [&](const char *suffix) -> std::vector<float> {
        const std::string key = prefix + "." + suffix;
        auto it = parsed.entries.find(key);
        if (it == parsed.entries.end())
        {
            throw std::runtime_error(std::format("Multi_Scale_ResNet34D_Layer::loadTimmSafeTensors: Missing BN key '{}'", key));
        }
        std::vector<float> vals = safetensors_codec::readSafetensorsAsF32(path, parsed, key);
        if (vals.size() != channels)
        {
            throw std::runtime_error(std::format(
                "Multi_Scale_ResNet34D_Layer::loadTimmSafeTensors: BN key '{}' expected {} elements, got {}",
                key, channels, vals.size()));
        }
        ++loaded_count;
        return vals;
    };

    bn->setGamma(Tensor(1, channels, read1D("weight"), target));
    bn->setBeta(Tensor(1, channels, read1D("bias"), target));
    bn->setRunningMean(Tensor(1, channels, read1D("running_mean"), target));
    bn->setRunningVariance(Tensor(1, channels, read1D("running_var"), target));
    bn->sanitizeRunningStats();
}

}

Multi_Scale_ResNet34D_Layer::Multi_Scale_ResNet34D_Layer(
    uint32_t _height,
    uint32_t _width,
    uint32_t _in_channels,
    Execution_Target _execution_target,
    bool _use_resnet_d,
    bool _output_spatial_maps)
    : input_height(_height),
      input_width(_width),
      in_channels(_in_channels),
      execution_target(_execution_target),
      use_resnet_d(_use_resnet_d),
      output_spatial_maps(_output_spatial_maps),
      is_training(true),
      input_tensor(0, 0, _execution_target),
      stage1_output(0, 0, _execution_target),
      stage2_output(0, 0, _execution_target),
      stage3_output(0, 0, _execution_target),
      stage4_output(0, 0, _execution_target),
      final_output(0, 0, _execution_target),
      v23_concat(0, 0, _execution_target),
      g23_split(0, 0, _execution_target),
      g4_split(0, 0, _execution_target),
      g2_split(0, 0, _execution_target),
      g3_split(0, 0, _execution_target),
      stage4_gradient(0, 0, _execution_target),
      stage3_gradient(0, 0, _execution_target),
      stage2_gradient(0, 0, _execution_target),
      stage1_gradient(0, 0, _execution_target),
      input_gradient_tensor(0, 0, _execution_target),
      is_forward_completed(false)
{
    if (input_height == 0 || input_width == 0 || in_channels == 0)
    {
        throw std::invalid_argument("Multi_Scale_ResNet34D_Layer: input_height, input_width, and in_channels must be > 0");
    }
    buildNetwork();
}

std::unique_ptr<Res_Net_Block_2d_Layer> Multi_Scale_ResNet34D_Layer::makeBasicBlock(
    uint32_t h_in,
    uint32_t w_in,
    uint32_t in_c,
    uint32_t out_c,
    uint32_t stride,
    Execution_Target target,
    bool resnet_d)
{
    auto block = std::make_unique<Res_Net_Block_2d_Layer>(target);
    const uint32_t out_h = (h_in + stride - 1) / stride;
    const uint32_t out_w = (w_in + stride - 1) / stride;

    block->addMainLayer<Conv2d_Layer>(h_in, w_in, in_c, out_c, 3, stride, 1, target);
    block->addMainLayer<Batch_Norm_2d_Layer>(out_h, out_w, out_c, 1e-5f, 0.1f, target);
    block->addMainLayer<Relu_Layer>(target);
    block->addMainLayer<Conv2d_Layer>(out_h, out_w, out_c, out_c, 3, 1, 1, target);
    block->addMainLayer<Batch_Norm_2d_Layer>(out_h, out_w, out_c, 1e-5f, 0.1f, target);

    if (stride != 1 || in_c != out_c)
    {
        const bool can_use_d = resnet_d && (stride > 1) && (h_in >= 2) && (w_in >= 2) &&
                               ((h_in - 2) / stride + 1 == out_h) &&
                               ((w_in - 2) / stride + 1 == out_w);
        if (can_use_d)
        {
            block->addShortcutLayer<Avg_Pool_2d_Layer>(h_in, w_in, in_c, 2, stride, 0, target);
            block->addShortcutLayer<Conv2d_Layer>(out_h, out_w, in_c, out_c, 1, 1, 0, target);
            block->addShortcutLayer<Batch_Norm_2d_Layer>(out_h, out_w, out_c, 1e-5f, 0.1f, target);
        }
        else
        {
            block->addShortcutLayer<Conv2d_Layer>(h_in, w_in, in_c, out_c, 1, stride, 0, target);
            block->addShortcutLayer<Batch_Norm_2d_Layer>(out_h, out_w, out_c, 1e-5f, 0.1f, target);
        }
    }

    block->setPostActivation<Relu_Layer>(target);
    return block;
}

void Multi_Scale_ResNet34D_Layer::buildNetwork()
{
    const uint32_t h_half = (input_height + 1) / 2;
    const uint32_t w_half = (input_width + 1) / 2;

    stem_conv1 = std::make_unique<Conv2d_Layer>(input_height, input_width, in_channels, STEM_MID_CHANNELS, 3, 2, 1, execution_target);
    stem_bn1 = std::make_unique<Batch_Norm_2d_Layer>(h_half, w_half, STEM_MID_CHANNELS, 1e-5f, 0.1f, execution_target);
    stem_act1 = std::make_unique<Relu_Layer>(execution_target);

    stem_conv2 = std::make_unique<Conv2d_Layer>(h_half, w_half, STEM_MID_CHANNELS, STEM_MID_CHANNELS, 3, 1, 1, execution_target);
    stem_bn2 = std::make_unique<Batch_Norm_2d_Layer>(h_half, w_half, STEM_MID_CHANNELS, 1e-5f, 0.1f, execution_target);
    stem_act2 = std::make_unique<Relu_Layer>(execution_target);

    stem_conv3 = std::make_unique<Conv2d_Layer>(h_half, w_half, STEM_MID_CHANNELS, STAGE1_CHANNELS, 3, 1, 1, execution_target);
    stem_bn3 = std::make_unique<Batch_Norm_2d_Layer>(h_half, w_half, STAGE1_CHANNELS, 1e-5f, 0.1f, execution_target);
    stem_act3 = std::make_unique<Relu_Layer>(execution_target);

    stem_pool = std::make_unique<Max_Pool_2d_Layer>(h_half, w_half, STAGE1_CHANNELS, 3, 2, 1, execution_target);

    h_stage1_dim = stem_pool->getOutputHeight();
    w_stage1_dim = stem_pool->getOutputWidth();
    h_stage2_dim = (h_stage1_dim + 1) / 2;
    w_stage2_dim = (w_stage1_dim + 1) / 2;
    h_stage3_dim = (h_stage2_dim + 1) / 2;
    w_stage3_dim = (w_stage2_dim + 1) / 2;
    h_stage4_dim = (h_stage3_dim + 1) / 2;
    w_stage4_dim = (w_stage3_dim + 1) / 2;

    const std::array<uint32_t, 4> stage_h = { h_stage1_dim, h_stage2_dim, h_stage3_dim, h_stage4_dim };
    const std::array<uint32_t, 4> stage_w = { w_stage1_dim, w_stage2_dim, w_stage3_dim, w_stage4_dim };

    uint32_t prev_h = h_stage1_dim;
    uint32_t prev_w = w_stage1_dim;
    uint32_t prev_c = STAGE1_CHANNELS;

    for (size_t s = 0; s < 4; ++s)
    {
        stages[s].clear();
        stages[s].reserve(STAGE_DEPTHS[s]);
        const uint32_t out_c = STAGE_WIDTHS[s];
        const uint32_t first_stride = (s == 0) ? 1u : 2u;

        stages[s].push_back(makeBasicBlock(prev_h, prev_w, prev_c, out_c, first_stride, execution_target, use_resnet_d));
        for (uint32_t b = 1; b < STAGE_DEPTHS[s]; ++b)
        {
            stages[s].push_back(makeBasicBlock(stage_h[s], stage_w[s], out_c, out_c, 1u, execution_target, use_resnet_d));
        }

        prev_h = stage_h[s];
        prev_w = stage_w[s];
        prev_c = out_c;
    }

    gap4 = std::make_unique<Global_Avg_Pool_2d_Layer>(h_stage4_dim, w_stage4_dim, STAGE4_CHANNELS, execution_target);
}

Tensor Multi_Scale_ResNet34D_Layer::forward(const Tensor &_input_tensor)
{
    input_tensor = _input_tensor;

    Tensor x = stem_conv1->forward(input_tensor);
    x = stem_bn1->forward(x);
    x = stem_act1->forward(x);
    x = stem_conv2->forward(x);
    x = stem_bn2->forward(x);
    x = stem_act2->forward(x);
    x = stem_conv3->forward(x);
    x = stem_bn3->forward(x);
    x = stem_act3->forward(x);
    x = stem_pool->forward(x);

    auto runStage = [&](size_t s, Tensor cur) -> Tensor {
        for (auto &block : stages[s])
        {
            cur = block->forward(cur);
        }
        return cur;
    };

    stage1_output = runStage(0, x);
    stage2_output = runStage(1, stage1_output);
    stage3_output = runStage(2, stage2_output);
    stage4_output = runStage(3, stage3_output);

    if (output_spatial_maps)
    {
        const size_t b = input_tensor.getShape()[0];
        const size_t s2_cols = static_cast<size_t>(h_stage2_dim) * w_stage2_dim * STAGE2_CHANNELS;
        const size_t s3_cols = static_cast<size_t>(h_stage3_dim) * w_stage3_dim * STAGE3_CHANNELS;
        const size_t s4_cols = static_cast<size_t>(h_stage4_dim) * w_stage4_dim * STAGE4_CHANNELS;

        Tensor s2_flat = (stage2_output.getShape().getRank() == 2 && stage2_output.getShape()[1] == s2_cols)
            ? stage2_output
            : stage2_output.view(Shape{ b, s2_cols });
        Tensor s3_flat = (stage3_output.getShape().getRank() == 2 && stage3_output.getShape()[1] == s3_cols)
            ? stage3_output
            : stage3_output.view(Shape{ b, s3_cols });
        Tensor s4_flat = (stage4_output.getShape().getRank() == 2 && stage4_output.getShape()[1] == s4_cols)
            ? stage4_output
            : stage4_output.view(Shape{ b, s4_cols });

        s2_flat.concatenateColumns(s3_flat, v23_concat);
        v23_concat.concatenateColumns(s4_flat, final_output);
    }
    else
    {
        final_output = gap4->forward(stage4_output);
    }

    is_forward_completed = true;
    return final_output;
}

Tensor Multi_Scale_ResNet34D_Layer::backward(const Tensor &_output_gradient)
{
    if (!is_forward_completed)
    {
        Logger::logMessage("Multi_Scale_ResNet34D_Layer::backward: Forward must be called before backward",
                           Log_Level::LOG_ERROR, true, 0, Log_Feature::BACKWARD_PROPAGATION);
        throw std::runtime_error("Multi_Scale_ResNet34D_Layer::backward: Forward must be called before backward");
    }
    if (_output_gradient.getColumns() != getOutputDimension())
    {
        throw std::invalid_argument("Multi_Scale_ResNet34D_Layer::backward: Output gradient column count mismatch");
    }

    if (!is_trainable)
    {
        input_gradient_tensor = Tensor(0, 0, execution_target);
        return input_gradient_tensor;
    }

    auto backwardStage = [&](size_t s, Tensor grad) -> Tensor {
        for (size_t idx = stages[s].size(); idx > 0; --idx)
        {
            grad = stages[s][idx - 1]->backward(grad);
        }
        return grad;
    };

    Tensor d_stem;
    if (output_spatial_maps)
    {
        const size_t s2_cols = static_cast<size_t>(h_stage2_dim) * w_stage2_dim * STAGE2_CHANNELS;
        const size_t s3_cols = static_cast<size_t>(h_stage3_dim) * w_stage3_dim * STAGE3_CHANNELS;

        _output_gradient.splitColumns(s2_cols + s3_cols, g23_split, g4_split);
        g23_split.splitColumns(s2_cols, g2_split, g3_split);

        Tensor g4_shaped = (g4_split.getShape() == stage4_output.getShape()) ? g4_split : g4_split.view(stage4_output.getShape());
        Tensor g3_shaped = (g3_split.getShape() == stage3_output.getShape()) ? g3_split : g3_split.view(stage3_output.getShape());
        Tensor g2_shaped = (g2_split.getShape() == stage2_output.getShape()) ? g2_split : g2_split.view(stage2_output.getShape());

        stage4_gradient = g4_shaped;
        Tensor d3_from_4 = backwardStage(3, stage4_gradient);

        d3_from_4.add(g3_shaped, stage3_gradient);
        Tensor d2_from_3 = backwardStage(2, stage3_gradient);

        d2_from_3.add(g2_shaped, stage2_gradient);
        stage1_gradient = backwardStage(1, stage2_gradient);
        d_stem = backwardStage(0, stage1_gradient);
    }
    else
    {
        stage4_gradient = gap4->backward(_output_gradient);
        stage3_gradient = backwardStage(3, stage4_gradient);
        stage2_gradient = backwardStage(2, stage3_gradient);
        stage1_gradient = backwardStage(1, stage2_gradient);
        d_stem = backwardStage(0, stage1_gradient);
    }

    Tensor g = stem_pool->backward(d_stem);
    g = stem_act3->backward(g);
    g = stem_bn3->backward(g);
    g = stem_conv3->backward(g);
    g = stem_act2->backward(g);
    g = stem_bn2->backward(g);
    g = stem_conv2->backward(g);
    g = stem_act1->backward(g);
    g = stem_bn1->backward(g);
    input_gradient_tensor = stem_conv1->backward(g);

    return input_gradient_tensor;
}

std::unique_ptr<ILayer> Multi_Scale_ResNet34D_Layer::clone() const
{
    auto cloned = std::make_unique<Multi_Scale_ResNet34D_Layer>(
        input_height, input_width, in_channels, execution_target, use_resnet_d, output_spatial_maps);
    auto clone_as = [](const auto &src_ptr, auto &dst_ptr) {
        using LayerT = typename std::remove_reference_t<decltype(dst_ptr)>::element_type;
        if (src_ptr)
        {
            auto base_clone = src_ptr->clone();
            dst_ptr.reset(static_cast<LayerT *>(base_clone.release()));
        }
    };
    clone_as(stem_conv1, cloned->stem_conv1);
    clone_as(stem_bn1, cloned->stem_bn1);
    clone_as(stem_act1, cloned->stem_act1);
    clone_as(stem_conv2, cloned->stem_conv2);
    clone_as(stem_bn2, cloned->stem_bn2);
    clone_as(stem_act2, cloned->stem_act2);
    clone_as(stem_conv3, cloned->stem_conv3);
    clone_as(stem_bn3, cloned->stem_bn3);
    clone_as(stem_act3, cloned->stem_act3);
    clone_as(stem_pool, cloned->stem_pool);
    clone_as(gap4, cloned->gap4);
    for (size_t s = 0; s < 4; ++s)
    {
        for (size_t b = 0; b < stages[s].size(); ++b)
        {
            clone_as(stages[s][b], cloned->stages[s][b]);
        }
    }
    cloned->setTrainingMode(is_training);
    copyBaseStateTo(*cloned);
    return cloned;
}

bool Multi_Scale_ResNet34D_Layer::supportsStaticGraph() const noexcept
{
    auto ok = [](const auto &ptr) noexcept { return !ptr || ptr->supportsStaticGraph(); };
    if (!ok(stem_conv1) || !ok(stem_bn1) || !ok(stem_act1) ||
        !ok(stem_conv2) || !ok(stem_bn2) || !ok(stem_act2) ||
        !ok(stem_conv3) || !ok(stem_bn3) || !ok(stem_act3) ||
        !ok(stem_pool) || !ok(gap4))
    {
        return false;
    }
    for (const auto &stage : stages)
    {
        for (const auto &block : stage)
        {
            if (!ok(block))
            {
                return false;
            }
        }
    }
    return true;
}

void Multi_Scale_ResNet34D_Layer::prepareInference()
{
    forEachParameterLayer(stem_conv1.get(), stem_bn1.get(), stem_conv2.get(), stem_bn2.get(),
                          stem_conv3.get(), stem_bn3.get(), stages,
                          [](ILayer *l) { if (l) l->prepareInference(); });
}

void Multi_Scale_ResNet34D_Layer::snapshotNonTrainableState(std::vector<std::vector<float>> &_out) const
{
    auto snap = [&](const ILayer *l) { if (l) l->snapshotNonTrainableState(_out); };
    snap(stem_bn1.get());
    snap(stem_bn2.get());
    snap(stem_bn3.get());
    for (const auto &stage : stages)
    {
        for (const auto &block : stage)
        {
            snap(block.get());
        }
    }
}

void Multi_Scale_ResNet34D_Layer::restoreNonTrainableState(const std::vector<std::vector<float>> &_in, size_t &_cursor)
{
    auto rest = [&](ILayer *l) { if (l) l->restoreNonTrainableState(_in, _cursor); };
    rest(stem_bn1.get());
    rest(stem_bn2.get());
    rest(stem_bn3.get());
    for (auto &stage : stages)
    {
        for (auto &block : stage)
        {
            rest(block.get());
        }
    }
}

void Multi_Scale_ResNet34D_Layer::resetGradient()
{
    is_forward_completed = false;
    input_tensor = Tensor(0, 0, execution_target);
    stage1_output = Tensor(0, 0, execution_target);
    stage2_output = Tensor(0, 0, execution_target);
    stage3_output = Tensor(0, 0, execution_target);
    stage4_output = Tensor(0, 0, execution_target);
    final_output = Tensor(0, 0, execution_target);
    v23_concat = Tensor(0, 0, execution_target);
    g23_split = Tensor(0, 0, execution_target);
    g4_split = Tensor(0, 0, execution_target);
    g2_split = Tensor(0, 0, execution_target);
    g3_split = Tensor(0, 0, execution_target);
    stage4_gradient = Tensor(0, 0, execution_target);
    stage3_gradient = Tensor(0, 0, execution_target);
    stage2_gradient = Tensor(0, 0, execution_target);
    stage1_gradient = Tensor(0, 0, execution_target);
    input_gradient_tensor = Tensor(0, 0, execution_target);

    forEachParameterLayer(stem_conv1.get(), stem_bn1.get(), stem_conv2.get(), stem_bn2.get(),
                          stem_conv3.get(), stem_bn3.get(), stages,
                          [](ILayer *l) { if (l) l->resetGradient(); });
    if (stem_act1) stem_act1->resetGradient();
    if (stem_act2) stem_act2->resetGradient();
    if (stem_act3) stem_act3->resetGradient();
    if (stem_pool) stem_pool->resetGradient();
    if (gap4) gap4->resetGradient();
}

void Multi_Scale_ResNet34D_Layer::resetGradients()
{
    is_forward_completed = false;
    forEachParameterLayer(stem_conv1.get(), stem_bn1.get(), stem_conv2.get(), stem_bn2.get(),
                          stem_conv3.get(), stem_bn3.get(), stages,
                          [](ILayer *l) { if (l) l->resetGradients(); });
    if (stem_act1) stem_act1->resetGradients();
    if (stem_act2) stem_act2->resetGradients();
    if (stem_act3) stem_act3->resetGradients();
    if (stem_pool) stem_pool->resetGradients();
    if (gap4) gap4->resetGradients();
}

std::vector<std::pair<Tensor *, Tensor *>> Multi_Scale_ResNet34D_Layer::getParametersAndGradients()
{
    if (!is_trainable)
    {
        return {};
    }
    std::vector<std::pair<Tensor *, Tensor *>> total_params;
    forEachParameterLayer(stem_conv1.get(), stem_bn1.get(), stem_conv2.get(), stem_bn2.get(),
                          stem_conv3.get(), stem_bn3.get(), stages,
                          [&total_params](ILayer *l) {
                              if (l)
                              {
                                  auto params = l->getParametersAndGradients();
                                  total_params.insert(total_params.end(), params.begin(), params.end());
                              }
                          });
    return total_params;
}

std::vector<std::pair<const Tensor *, uint32_t>> Multi_Scale_ResNet34D_Layer::getParameterStageGroups()
{
    std::vector<std::pair<const Tensor *, uint32_t>> groups;
    auto appendGroup = [&groups](ILayer *l, uint32_t group_id) {
        if (!l)
        {
            return;
        }
        auto params = l->getParametersAndGradients();
        for (const auto &[p, g] : params)
        {
            (void)g;
            if (p)
            {
                groups.emplace_back(p, group_id);
            }
        }
    };
    appendGroup(stem_conv1.get(), 0u);
    appendGroup(stem_bn1.get(), 0u);
    appendGroup(stem_conv2.get(), 0u);
    appendGroup(stem_bn2.get(), 0u);
    appendGroup(stem_conv3.get(), 0u);
    appendGroup(stem_bn3.get(), 0u);
    for (uint32_t s = 0; s < 4u; ++s)
    {
        for (const auto &block : stages[s])
        {
            appendGroup(block.get(), s);
        }
    }
    return groups;
}

std::vector<Tensor *> Multi_Scale_ResNet34D_Layer::getStateTensors()
{
    std::vector<Tensor *> state;
    forEachParameterLayer(stem_conv1.get(), stem_bn1.get(), stem_conv2.get(), stem_bn2.get(),
                          stem_conv3.get(), stem_bn3.get(), stages,
                          [&state](ILayer *l) {
                              if (l)
                              {
                                  auto ls = l->getStateTensors();
                                  state.insert(state.end(), ls.begin(), ls.end());
                              }
                          });
    return state;
}

std::vector<const Tensor *> Multi_Scale_ResNet34D_Layer::getNoDecayParameters() const
{
    std::vector<const Tensor *> no_decay;
    auto appendNoDecay = [&no_decay](const ILayer *l) {
        if (l)
        {
            auto params = l->getNoDecayParameters();
            no_decay.insert(no_decay.end(), params.begin(), params.end());
        }
    };
    appendNoDecay(stem_conv1.get());
    appendNoDecay(stem_bn1.get());
    appendNoDecay(stem_conv2.get());
    appendNoDecay(stem_bn2.get());
    appendNoDecay(stem_conv3.get());
    appendNoDecay(stem_bn3.get());
    for (const auto &stage : stages)
    {
        for (const auto &block : stage)
        {
            appendNoDecay(block.get());
        }
    }
    return no_decay;
}

size_t Multi_Scale_ResNet34D_Layer::loadTimmSafeTensors(const std::filesystem::path &_safetensors_path)
{
    const safetensors_codec::Safetensors_Parsed_File parsed = safetensors_codec::parseSafetensorsHeader(_safetensors_path);
    size_t loaded = 0;

    loadConv2dFromOihw(_safetensors_path, parsed, "conv1.0.weight", stem_conv1.get(), execution_target, true, loaded);
    loadBatchNorm2dFromSafeTensors(_safetensors_path, parsed, "conv1.1", stem_bn1.get(), execution_target, loaded);
    loadConv2dFromOihw(_safetensors_path, parsed, "conv1.3.weight", stem_conv2.get(), execution_target, false, loaded);
    loadBatchNorm2dFromSafeTensors(_safetensors_path, parsed, "conv1.4", stem_bn2.get(), execution_target, loaded);
    loadConv2dFromOihw(_safetensors_path, parsed, "conv1.6.weight", stem_conv3.get(), execution_target, false, loaded);
    loadBatchNorm2dFromSafeTensors(_safetensors_path, parsed, "bn1", stem_bn3.get(), execution_target, loaded);

    for (size_t s = 0; s < 4; ++s)
    {
        for (size_t b = 0; b < stages[s].size(); ++b)
        {
            Res_Net_Block_2d_Layer *block = stages[s][b].get();
            if (!block)
            {
                throw std::runtime_error("Multi_Scale_ResNet34D_Layer::loadTimmSafeTensors: Null Res_Net_Block_2d_Layer");
            }
            const auto &main_branch = block->getMainBranch();
            if (main_branch.size() < 5)
            {
                throw std::runtime_error("Multi_Scale_ResNet34D_Layer::loadTimmSafeTensors: Unexpected main branch layout");
            }

            const std::string pfx = std::format("layer{}.{}", s + 1, b);
            auto *c1 = dynamic_cast<Conv2d_Layer *>(main_branch[0].get());
            auto *bn1 = dynamic_cast<Batch_Norm_2d_Layer *>(main_branch[1].get());
            auto *c2 = dynamic_cast<Conv2d_Layer *>(main_branch[3].get());
            auto *bn2 = dynamic_cast<Batch_Norm_2d_Layer *>(main_branch[4].get());

            loadConv2dFromOihw(_safetensors_path, parsed, pfx + ".conv1.weight", c1, execution_target, false, loaded);
            loadBatchNorm2dFromSafeTensors(_safetensors_path, parsed, pfx + ".bn1", bn1, execution_target, loaded);
            loadConv2dFromOihw(_safetensors_path, parsed, pfx + ".conv2.weight", c2, execution_target, false, loaded);
            loadBatchNorm2dFromSafeTensors(_safetensors_path, parsed, pfx + ".bn2", bn2, execution_target, loaded);

            const auto &sc = block->getShortcutBranch();
            if (!sc.empty())
            {
                Conv2d_Layer *sc_conv = nullptr;
                Batch_Norm_2d_Layer *sc_bn = nullptr;
                if (sc.size() == 3)
                {
                    sc_conv = dynamic_cast<Conv2d_Layer *>(sc[1].get());
                    sc_bn = dynamic_cast<Batch_Norm_2d_Layer *>(sc[2].get());
                }
                else if (sc.size() == 2)
                {
                    sc_conv = dynamic_cast<Conv2d_Layer *>(sc[0].get());
                    sc_bn = dynamic_cast<Batch_Norm_2d_Layer *>(sc[1].get());
                }

                const std::string ds_conv_d = pfx + ".downsample.1.weight";
                const std::string ds_conv_std = pfx + ".downsample.0.weight";
                if (parsed.entries.contains(ds_conv_d))
                {
                    loadConv2dFromOihw(_safetensors_path, parsed, ds_conv_d, sc_conv, execution_target, false, loaded);
                    loadBatchNorm2dFromSafeTensors(_safetensors_path, parsed, pfx + ".downsample.2", sc_bn, execution_target, loaded);
                }
                else
                {
                    loadConv2dFromOihw(_safetensors_path, parsed, ds_conv_std, sc_conv, execution_target, false, loaded);
                    loadBatchNorm2dFromSafeTensors(_safetensors_path, parsed, pfx + ".downsample.1", sc_bn, execution_target, loaded);
                }
            }
        }
    }

    invalidateWeightCache();
    if (execution_target == Execution_Target::VULKAN_GPU)
    {
        Execution_Engine::getInstance().getContext().executePendingTransfers();
    }
    return loaded;
}

void Multi_Scale_ResNet34D_Layer::saveConfiguration(std::ofstream &_output_file_stream) const
{
    _output_file_stream.write(reinterpret_cast<const char *>(&input_height), sizeof(input_height));
    _output_file_stream.write(reinterpret_cast<const char *>(&input_width), sizeof(input_width));
    _output_file_stream.write(reinterpret_cast<const char *>(&in_channels), sizeof(in_channels));
    const uint8_t flags = (use_resnet_d ? 0x01u : 0u) | (output_spatial_maps ? 0x40u : 0u);
    _output_file_stream.write(reinterpret_cast<const char *>(&flags), sizeof(flags));
}

void Multi_Scale_ResNet34D_Layer::saveInference(std::ofstream &_output_file_stream) const
{
    forEachParameterLayer(stem_conv1.get(), stem_bn1.get(), stem_conv2.get(), stem_bn2.get(),
                          stem_conv3.get(), stem_bn3.get(),
                          const_cast<std::array<std::vector<std::unique_ptr<Res_Net_Block_2d_Layer>>, 4> &>(stages),
                          [&](ILayer *l) { if (l) l->saveInference(_output_file_stream); });
}

void Multi_Scale_ResNet34D_Layer::loadInference(std::ifstream &_input_file_stream)
{
    forEachParameterLayer(stem_conv1.get(), stem_bn1.get(), stem_conv2.get(), stem_bn2.get(),
                          stem_conv3.get(), stem_bn3.get(), stages,
                          [&](ILayer *l) { if (l) l->loadInference(_input_file_stream); });
}

void Multi_Scale_ResNet34D_Layer::saveCheckpoint(std::ofstream &_output_file_stream) const
{
    forEachParameterLayer(stem_conv1.get(), stem_bn1.get(), stem_conv2.get(), stem_bn2.get(),
                          stem_conv3.get(), stem_bn3.get(),
                          const_cast<std::array<std::vector<std::unique_ptr<Res_Net_Block_2d_Layer>>, 4> &>(stages),
                          [&](ILayer *l) { if (l) l->saveCheckpoint(_output_file_stream); });
}

void Multi_Scale_ResNet34D_Layer::loadCheckpoint(std::ifstream &_input_file_stream)
{
    forEachParameterLayer(stem_conv1.get(), stem_bn1.get(), stem_conv2.get(), stem_bn2.get(),
                          stem_conv3.get(), stem_bn3.get(), stages,
                          [&](ILayer *l) { if (l) l->loadCheckpoint(_input_file_stream); });
}

void Multi_Scale_ResNet34D_Layer::setExecutionTarget(Execution_Target _new_execution_target)
{
    if (execution_target == _new_execution_target)
    {
        return;
    }
    logChangeExecutionTarget(_new_execution_target);
    execution_target = _new_execution_target;
    input_tensor.setExecutionTarget(_new_execution_target);
    stage1_output.setExecutionTarget(_new_execution_target);
    stage2_output.setExecutionTarget(_new_execution_target);
    stage3_output.setExecutionTarget(_new_execution_target);
    stage4_output.setExecutionTarget(_new_execution_target);
    final_output.setExecutionTarget(_new_execution_target);
    v23_concat = Tensor(0, 0, _new_execution_target);
    g23_split = Tensor(0, 0, _new_execution_target);
    g4_split = Tensor(0, 0, _new_execution_target);
    g2_split = Tensor(0, 0, _new_execution_target);
    g3_split = Tensor(0, 0, _new_execution_target);
    stage4_gradient.setExecutionTarget(_new_execution_target);
    stage3_gradient.setExecutionTarget(_new_execution_target);
    stage2_gradient.setExecutionTarget(_new_execution_target);
    stage1_gradient.setExecutionTarget(_new_execution_target);
    input_gradient_tensor.setExecutionTarget(_new_execution_target);

    forEachParameterLayer(stem_conv1.get(), stem_bn1.get(), stem_conv2.get(), stem_bn2.get(),
                          stem_conv3.get(), stem_bn3.get(), stages,
                          [&](ILayer *l) { if (l) l->setExecutionTarget(_new_execution_target); });
    if (stem_act1) stem_act1->setExecutionTarget(_new_execution_target);
    if (stem_act2) stem_act2->setExecutionTarget(_new_execution_target);
    if (stem_act3) stem_act3->setExecutionTarget(_new_execution_target);
    if (stem_pool) stem_pool->setExecutionTarget(_new_execution_target);
    if (gap4) gap4->setExecutionTarget(_new_execution_target);
}

void Multi_Scale_ResNet34D_Layer::setMixedPrecision(bool _enable) noexcept
{
    ILayer::setMixedPrecision(_enable);
    forEachParameterLayer(stem_conv1.get(), stem_bn1.get(), stem_conv2.get(), stem_bn2.get(),
                          stem_conv3.get(), stem_bn3.get(), stages,
                          [&](ILayer *l) { if (l) l->setMixedPrecision(_enable); });
    if (stem_act1) stem_act1->setMixedPrecision(_enable);
    if (stem_act2) stem_act2->setMixedPrecision(_enable);
    if (stem_act3) stem_act3->setMixedPrecision(_enable);
    if (stem_pool) stem_pool->setMixedPrecision(_enable);
    if (gap4) gap4->setMixedPrecision(_enable);
}

void Multi_Scale_ResNet34D_Layer::setTrainingMode(bool _is_training)
{
    is_training = _is_training;
    ILayer::setTrainingMode(_is_training);
    forEachParameterLayer(stem_conv1.get(), stem_bn1.get(), stem_conv2.get(), stem_bn2.get(),
                          stem_conv3.get(), stem_bn3.get(), stages,
                          [&](ILayer *l) { if (l) l->setTrainingMode(_is_training); });
    if (stem_act1) stem_act1->setTrainingMode(_is_training);
    if (stem_act2) stem_act2->setTrainingMode(_is_training);
    if (stem_act3) stem_act3->setTrainingMode(_is_training);
    if (stem_pool) stem_pool->setTrainingMode(_is_training);
    if (gap4) gap4->setTrainingMode(_is_training);
}

void Multi_Scale_ResNet34D_Layer::setAccumulated(bool _is_accumulated) noexcept
{
    ILayer::setAccumulated(_is_accumulated);
    forEachParameterLayer(stem_conv1.get(), stem_bn1.get(), stem_conv2.get(), stem_bn2.get(),
                          stem_conv3.get(), stem_bn3.get(), stages,
                          [&](ILayer *l) { if (l) l->setAccumulated(_is_accumulated); });
    if (stem_act1) stem_act1->setAccumulated(_is_accumulated);
    if (stem_act2) stem_act2->setAccumulated(_is_accumulated);
    if (stem_act3) stem_act3->setAccumulated(_is_accumulated);
    if (stem_pool) stem_pool->setAccumulated(_is_accumulated);
    if (gap4) gap4->setAccumulated(_is_accumulated);
}

void Multi_Scale_ResNet34D_Layer::setTrainable(bool _is_trainable) noexcept
{
    ILayer::setTrainable(_is_trainable);
    forEachParameterLayer(stem_conv1.get(), stem_bn1.get(), stem_conv2.get(), stem_bn2.get(),
                          stem_conv3.get(), stem_bn3.get(), stages,
                          [&](ILayer *l) { if (l) l->setTrainable(_is_trainable); });
}

void Multi_Scale_ResNet34D_Layer::invalidateWeightCache() noexcept
{
    forEachParameterLayer(stem_conv1.get(), stem_bn1.get(), stem_conv2.get(), stem_bn2.get(),
                          stem_conv3.get(), stem_bn3.get(), stages,
                          [](ILayer *l) { if (l) l->invalidateWeightCache(); });
}
