#include "chexlocalize/gradcam_engine.h"

#include <algorithm>
#include <cmath>
#include <format>
#include <random>
#include <stdexcept>

#include "layer/avg_pool2d_layer.h"
#include "layer/conv2d_layer.h"
#include "layer/batch_norm2d_layer.h"
#include "layer/globalavgpool2d_layer.h"
#include "layer/instance_norm2d_layer.h"
#include "layer/maxpool2d_layer.h"
#include "layer/multi_scale_resnet18_balanced_layer.h"
#include "layer/multi_scale_resnet34d_layer.h"
#include "layer/nn_unet_layer.h"
#include "layer/res_net_block_2d_layer.h"
#include "layer/u_net_layer.h"
#include "layer/upsample2d_layer.h"

namespace chexlocalize {

namespace {

struct Multi_Scale_Backbone_View
{
    const Multi_Scale_ResNet18_Balanced_Layer* r18 = nullptr;
    const Multi_Scale_ResNet34D_Layer* r34 = nullptr;

    explicit Multi_Scale_Backbone_View(const ILayer* layer) noexcept
        : r18(dynamic_cast<const Multi_Scale_ResNet18_Balanced_Layer*>(layer)),
          r34(dynamic_cast<const Multi_Scale_ResNet34D_Layer*>(layer))
    {
    }

    explicit operator bool() const noexcept { return r18 != nullptr || r34 != nullptr; }

    uint32_t inputHeight() const noexcept { return r18 ? r18->getInputHeight() : r34->getInputHeight(); }
    uint32_t inputWidth() const noexcept { return r18 ? r18->getInputWidth() : r34->getInputWidth(); }
    uint32_t inputChannels() const noexcept { return r18 ? r18->getInputChannels() : r34->getInputChannels(); }

    uint32_t s1Height() const noexcept { return r18 ? r18->getStage1Height() : r34->getStage1Height(); }
    uint32_t s1Width() const noexcept { return r18 ? r18->getStage1Width() : r34->getStage1Width(); }
    size_t s1Channels() const noexcept
    {
        return r18 ? Multi_Scale_ResNet18_Balanced_Layer::STAGE1_CHANNELS
                   : Multi_Scale_ResNet34D_Layer::STAGE1_CHANNELS;
    }

    uint32_t s2Height() const noexcept { return r18 ? r18->getStage2Height() : r34->getStage2Height(); }
    uint32_t s2Width() const noexcept { return r18 ? r18->getStage2Width() : r34->getStage2Width(); }
    size_t s2Channels() const noexcept
    {
        return r18 ? Multi_Scale_ResNet18_Balanced_Layer::STAGE2_CHANNELS
                   : Multi_Scale_ResNet34D_Layer::STAGE2_CHANNELS;
    }

    uint32_t s3Height() const noexcept { return r18 ? r18->getStage3Height() : r34->getStage3Height(); }
    uint32_t s3Width() const noexcept { return r18 ? r18->getStage3Width() : r34->getStage3Width(); }
    size_t s3Channels() const noexcept
    {
        return r18 ? Multi_Scale_ResNet18_Balanced_Layer::STAGE3_CHANNELS
                   : Multi_Scale_ResNet34D_Layer::STAGE3_CHANNELS;
    }

    uint32_t s4Height() const noexcept { return r18 ? r18->getStage4Height() : r34->getStage4Height(); }
    uint32_t s4Width() const noexcept { return r18 ? r18->getStage4Width() : r34->getStage4Width(); }
    size_t s4Channels() const noexcept
    {
        return r18 ? Multi_Scale_ResNet18_Balanced_Layer::STAGE4_CHANNELS
                   : Multi_Scale_ResNet34D_Layer::STAGE4_CHANNELS;
    }

    const Tensor& stage1Output() const noexcept { return r18 ? r18->getStage1Output() : r34->getStage1Output(); }
    const Tensor& stage2Output() const noexcept { return r18 ? r18->getStage2Output() : r34->getStage2Output(); }
    const Tensor& stage3Output() const noexcept { return r18 ? r18->getStage3Output() : r34->getStage3Output(); }
    const Tensor& stage4Output() const noexcept { return r18 ? r18->getStage4Output() : r34->getStage4Output(); }

    const Tensor& stage2Gradient() const noexcept { return r18 ? r18->getStage2Gradient() : r34->getStage2Gradient(); }
    const Tensor& stage3Gradient() const noexcept { return r18 ? r18->getStage3Gradient() : r34->getStage3Gradient(); }
    const Tensor& stage4Gradient() const noexcept { return r18 ? r18->getStage4Gradient() : r34->getStage4Gradient(); }
};

}

Gradcam_Engine::Gradcam_Engine(Neural_Network& net, GradcamConfig cfg)
    : network(net), config(cfg)
{
}

size_t Gradcam_Engine::resolveTargetLayerIndex() const
{
    if (config.target_layer_index != std::numeric_limits<size_t>::max())
    {
        if (config.target_layer_index >= network.getLayerCount())
        {
            throw std::out_of_range(std::format(
                "Gradcam_Engine: target_layer_index ({}) is out of range (layer_count = {})",
                config.target_layer_index, network.getLayerCount()));
        }
        return config.target_layer_index;
    }

    const auto& layers = network.getLayers();
    if (layers.empty())
    {
        throw std::runtime_error("Gradcam_Engine: Network has no layers");
    }

    for (size_t i = 0; i < layers.size(); ++i)
    {
        const Layer_Type lt = layers[i]->getLayerType();
        if (lt == Layer_Type::MULTI_SCALE_RESNET_18 || lt == Layer_Type::MULTI_SCALE_RESNET_34D)
        {
            return i;
        }
    }

    for (size_t i = 0; i < layers.size(); ++i)
    {
        if (layers[i]->getLayerType() == Layer_Type::GLOBAL_AVG_POOL_2D)
        {
            if (i > 0)
            {
                return i - 1;
            }
        }
    }

    for (size_t i = layers.size(); i > 0; --i)
    {
        Layer_Type type = layers[i - 1]->getLayerType();
        if (type == Layer_Type::CONV2D || type == Layer_Type::RES_NET_BLOCK_2D)
        {
            return i - 1;
        }
    }

    return 0;
}

void Gradcam_Engine::extractChw(const Shape& shape, size_t& out_c, size_t& out_h, size_t& out_w)
{
    if (shape.getRank() >= 4)
    {
        out_h = shape[1];
        out_w = shape[2];
        out_c = shape[3];
    }
    else if (shape.getRank() == 3)
    {
        out_h = shape[0];
        out_w = shape[1];
        out_c = shape[2];
    }
    else if (shape.getRank() == 2)
    {
        throw std::runtime_error("Gradcam_Engine::extractChw: Rank-2 flattened NHWC tensor requires layer spatial metadata");
    }
    else
    {
        throw std::runtime_error(std::format(
            "Gradcam_Engine: Unsupported activation shape rank {}", shape.getRank()));
    }
}

void Gradcam_Engine::resolveFeatureMapDims(size_t target_layer_idx, const Shape& shape, size_t& out_c, size_t& out_h, size_t& out_w) const
{
    if (shape.getRank() >= 3)
    {
        extractChw(shape, out_c, out_h, out_w);
        return;
    }

    if (shape.getRank() != 2)
    {
        throw std::runtime_error(std::format(
            "Gradcam_Engine: Unsupported activation shape rank {}", shape.getRank()));
    }

    const size_t cols = shape[1];
    const auto& layers = network.getLayers();

    auto tryLayerOutputDims = [](const ILayer* layer, size_t& h, size_t& w, size_t& c, auto& self_ref) -> bool
    {
        if (!layer)
        {
            return false;
        }
        if (const auto* conv = dynamic_cast<const Conv2d_Layer*>(layer))
        {
            h = conv->getOutputHeight();
            w = conv->getOutputWidth();
            c = conv->getOutputChannels();
            return true;
        }
        if (const auto* bn = dynamic_cast<const Batch_Norm_2d_Layer*>(layer))
        {
            h = bn->getInputHeight();
            w = bn->getInputWidth();
            c = bn->getChannels();
            return true;
        }
        if (const auto* in = dynamic_cast<const Instance_Norm_2d_Layer*>(layer))
        {
            h = in->getInputHeight();
            w = in->getInputWidth();
            c = in->getChannels();
            return true;
        }
        if (const auto* mp = dynamic_cast<const Max_Pool_2d_Layer*>(layer))
        {
            h = mp->getOutputHeight();
            w = mp->getOutputWidth();
            c = mp->getChannels();
            return true;
        }
        if (const auto* ap = dynamic_cast<const Avg_Pool_2d_Layer*>(layer))
        {
            h = ap->getOutputHeight();
            w = ap->getOutputWidth();
            c = ap->getChannels();
            return true;
        }
        if (const auto* up = dynamic_cast<const Up_Sample_2d_Layer*>(layer))
        {
            h = up->getOutputHeight();
            w = up->getOutputWidth();
            c = up->getChannels();
            return true;
        }
        if (const auto* unet = dynamic_cast<const U_Net_Layer*>(layer))
        {
            h = unet->getHeight();
            w = unet->getWidth();
            c = unet->getOutChannels();
            return true;
        }
        if (const auto* nn_unet = dynamic_cast<const NN_UNet_Layer*>(layer))
        {
            h = nn_unet->getHeight();
            w = nn_unet->getWidth();
            c = nn_unet->getOutChannels();
            return true;
        }
        if (const auto* res = dynamic_cast<const Res_Net_Block_2d_Layer*>(layer))
        {
            const auto& main_branch = res->getMainBranch();
            for (size_t i = main_branch.size(); i > 0; --i)
            {
                if (self_ref(main_branch[i - 1].get(), h, w, c, self_ref))
                {
                    return true;
                }
            }
        }
        return false;
    };

    auto dimsMatchCols = [&](size_t h, size_t w, size_t c) -> bool
    {
        return h > 0 && w > 0 && c > 0 && h * w * c == cols;
    };

    size_t h = 0, w = 0, c = 0;
    if (target_layer_idx < layers.size() &&
        tryLayerOutputDims(layers[target_layer_idx].get(), h, w, c, tryLayerOutputDims) &&
        dimsMatchCols(h, w, c))
    {
        out_h = h;
        out_w = w;
        out_c = c;
        return;
    }

    if (target_layer_idx + 1 < layers.size())
    {
        if (const auto* gap = dynamic_cast<const Global_Avg_Pool_2d_Layer*>(layers[target_layer_idx + 1].get()))
        {
            h = gap->getInputHeight();
            w = gap->getInputWidth();
            c = gap->getChannels();
            if (dimsMatchCols(h, w, c))
            {
                out_h = h;
                out_w = w;
                out_c = c;
                return;
            }
        }
    }

    auto isSpatialPreserving = [](Layer_Type type) -> bool
    {
        return type == Layer_Type::RELU ||
               type == Layer_Type::LEAKY_RELU ||
               type == Layer_Type::GELU ||
               type == Layer_Type::SIGMOID ||
               type == Layer_Type::DROPOUT ||
               type == Layer_Type::SOFTMAX;
    };

    if (target_layer_idx < layers.size() && isSpatialPreserving(layers[target_layer_idx]->getLayerType()))
    {
        for (size_t idx = target_layer_idx; idx > 0; --idx)
        {
            const ILayer* prev = layers[idx - 1].get();
            if (!prev)
            {
                break;
            }
            if (tryLayerOutputDims(prev, h, w, c, tryLayerOutputDims) && dimsMatchCols(h, w, c))
            {
                out_h = h;
                out_w = w;
                out_c = c;
                return;
            }
            if (!isSpatialPreserving(prev->getLayerType()))
            {
                break;
            }
        }
    }

    throw std::runtime_error(std::format(
        "Gradcam_Engine: Cannot resolve NHWC spatial dimensions (H, W, C) for rank-2 activation shape [{}x{}] at layer {}",
        shape[0], shape[1], target_layer_idx));
}

std::vector<float> Gradcam_Engine::bilinearUpsample(
    std::span<const float> src,
    uint32_t src_h,
    uint32_t src_w,
    uint32_t dst_h,
    uint32_t dst_w)
{
    if (src_h == 0 || src_w == 0 || dst_h == 0 || dst_w == 0)
    {
        return {};
    }

    const uint64_t expected_src = static_cast<uint64_t>(src_h) * static_cast<uint64_t>(src_w);
    if (src.size() < expected_src)
    {
        throw std::invalid_argument(std::format(
            "Gradcam_Engine::bilinearUpsample: Source buffer too small (got {}, expected at least {})",
            src.size(), expected_src));
    }

    if (src_h == dst_h && src_w == dst_w)
    {
        return std::vector<float>(src.begin(), src.begin() + static_cast<ptrdiff_t>(expected_src));
    }

    if (src_h == 1 && src_w == 1)
    {
        return std::vector<float>(static_cast<size_t>(dst_h) * dst_w, src[0]);
    }

    std::vector<float> dst(static_cast<size_t>(dst_h) * dst_w);

    const float scale_y = static_cast<float>(src_h) / static_cast<float>(dst_h);
    const float scale_x = static_cast<float>(src_w) / static_cast<float>(dst_w);

    for (uint32_t r = 0; r < dst_h; ++r)
    {
        float src_y = (static_cast<float>(r) + 0.5f) * scale_y - 0.5f;
        src_y = std::clamp(src_y, 0.0f, static_cast<float>(src_h - 1));

        uint32_t y0 = static_cast<uint32_t>(std::floor(src_y));
        uint32_t y1 = std::min(y0 + 1, src_h - 1);
        float dy = src_y - static_cast<float>(y0);

        for (uint32_t c = 0; c < dst_w; ++c)
        {
            float src_x = (static_cast<float>(c) + 0.5f) * scale_x - 0.5f;
            src_x = std::clamp(src_x, 0.0f, static_cast<float>(src_w - 1));

            uint32_t x0 = static_cast<uint32_t>(std::floor(src_x));
            uint32_t x1 = std::min(x0 + 1, src_w - 1);
            float dx = src_x - static_cast<float>(x0);

            float v00 = src[static_cast<size_t>(y0) * src_w + x0];
            float v01 = src[static_cast<size_t>(y0) * src_w + x1];
            float v10 = src[static_cast<size_t>(y1) * src_w + x0];
            float v11 = src[static_cast<size_t>(y1) * src_w + x1];

            float top = v00 + dx * (v01 - v00);
            float bottom = v10 + dx * (v11 - v10);
            float val = top + dy * (bottom - top);

            dst[static_cast<size_t>(r) * dst_w + c] = val;
        }
    }

    return dst;
}

void Gradcam_Engine::minMaxNormalize(std::span<float> data, float eps)
{
    if (data.empty())
    {
        return;
    }

    for (float& val : data)
    {
        if (!std::isfinite(val))
        {
            val = 0.0f;
        }
    }

    const float safe_eps = (std::isfinite(eps) && eps > 0.0f) ? eps : 1e-7f;
    float min_val = *std::min_element(data.begin(), data.end());
    float max_val = *std::max_element(data.begin(), data.end());
    float range = max_val - min_val;

    if (range > safe_eps)
    {
        for (float& val : data)
        {
            val = (val - min_val) / range;
        }
    }
    else
    {
        std::fill(data.begin(), data.end(), 0.0f);
    }
}

bool Gradcam_Engine::tryModulateThinStructureWithInputGrad(
    std::span<const float> cam_s2,
    uint32_t s2_h,
    uint32_t s2_w,
    const Tensor& input_grad,
    uint32_t in_h,
    uint32_t in_w,
    size_t in_channels,
    float beta,
    uint32_t final_h,
    uint32_t final_w,
    std::vector<float>& out_heatmap,
    uint32_t border_margin)
{
    if (in_h == 0 || in_w == 0 || in_channels == 0 ||
        s2_h == 0 || s2_w == 0 || final_h == 0 || final_w == 0)
    {
        return false;
    }

    const size_t s2_spatial = static_cast<size_t>(s2_h) * s2_w;
    if (cam_s2.size() < s2_spatial || input_grad.isEmpty())
    {
        return false;
    }

    const size_t in_spatial = static_cast<size_t>(in_h) * in_w;
    const size_t expected_elems = in_spatial * in_channels;
    const Shape g_shape = input_grad.getShape();
    const bool match_nhwc =
        (g_shape.getRank() == 4 && g_shape[0] == 1 &&
         g_shape[1] == in_h && g_shape[2] == in_w && g_shape[3] == in_channels);
    const bool match_flat =
        (g_shape.getRank() == 2 && g_shape[0] == 1 && g_shape[1] == expected_elems);
    if (!match_nhwc && !match_flat)
    {
        return false;
    }

    const std::vector<float> in_grad_data = input_grad.getData();
    if (in_grad_data.size() != expected_elems)
    {
        return false;
    }

    std::vector<float> raw_g(in_spatial, 0.0f);
    for (size_t p = 0; p < in_spatial; ++p)
    {
        const float v = in_grad_data[p * in_channels];
        raw_g[p] = std::isfinite(v) ? std::abs(v) : 0.0f;
    }

    auto apply_border_taper = [&](std::vector<float>& buf) {
        if (border_margin == 0)
        {
            return;
        }
        const uint32_t eff_margin = std::min(border_margin, std::min(in_h, in_w) / 8u);
        if (eff_margin == 0)
        {
            return;
        }
        const float inv_margin = 1.0f / static_cast<float>(eff_margin);
        for (uint32_t y = 0; y < in_h; ++y)
        {
            const uint32_t dist_y = std::min(y, in_h - 1u - y);
            for (uint32_t x = 0; x < in_w; ++x)
            {
                const uint32_t dist_x = std::min(x, in_w - 1u - x);
                const uint32_t dist = std::min(dist_y, dist_x);
                if (dist < eff_margin)
                {
                    buf[static_cast<size_t>(y) * in_w + x] *= static_cast<float>(dist) * inv_margin;
                }
            }
        }
    };

    apply_border_taper(raw_g);

    std::vector<float> tmp_g(in_spatial, 0.0f);
    std::vector<float> smooth_g(in_spatial, 0.0f);
    const int ih = static_cast<int>(in_h);
    const int iw = static_cast<int>(in_w);

    for (int y = 0; y < ih; ++y)
    {
        const size_t row_off = static_cast<size_t>(y) * in_w;
        for (int x = 0; x < iw; ++x)
        {
            const int xm2 = std::max(x - 2, 0);
            const int xm1 = std::max(x - 1, 0);
            const int xp1 = std::min(x + 1, iw - 1);
            const int xp2 = std::min(x + 2, iw - 1);
            tmp_g[row_off + static_cast<size_t>(x)] =
                0.125f * raw_g[row_off + static_cast<size_t>(xm2)] +
                0.250f * raw_g[row_off + static_cast<size_t>(xm1)] +
                0.250f * raw_g[row_off + static_cast<size_t>(x)] +
                0.250f * raw_g[row_off + static_cast<size_t>(xp1)] +
                0.125f * raw_g[row_off + static_cast<size_t>(xp2)];
        }
    }

    for (int y = 0; y < ih; ++y)
    {
        const int ym2 = std::max(y - 2, 0);
        const int ym1 = std::max(y - 1, 0);
        const int yp1 = std::min(y + 1, ih - 1);
        const int yp2 = std::min(y + 2, ih - 1);
        const size_t row_ym2 = static_cast<size_t>(ym2) * in_w;
        const size_t row_ym1 = static_cast<size_t>(ym1) * in_w;
        const size_t row_y = static_cast<size_t>(y) * in_w;
        const size_t row_yp1 = static_cast<size_t>(yp1) * in_w;
        const size_t row_yp2 = static_cast<size_t>(yp2) * in_w;
        for (int x = 0; x < iw; ++x)
        {
            const size_t ux = static_cast<size_t>(x);
            smooth_g[row_y + ux] =
                0.125f * tmp_g[row_ym2 + ux] +
                0.250f * tmp_g[row_ym1 + ux] +
                0.250f * tmp_g[row_y + ux] +
                0.250f * tmp_g[row_yp1 + ux] +
                0.125f * tmp_g[row_yp2 + ux];
        }
    }

    apply_border_taper(smooth_g);

    std::vector<float> cam_in = bilinearUpsample(cam_s2, s2_h, s2_w, in_h, in_w);
    if (cam_in.size() != in_spatial)
    {
        return false;
    }

    float h_max = 0.0f;
    for (float v : cam_in)
    {
        if (std::isfinite(v) && v > h_max)
        {
            h_max = v;
        }
    }

    std::vector<float> support_vals;
    support_vals.reserve(in_spatial / 4 + 16);
    if (h_max > 1e-7f)
    {
        const float thresh = 0.05f * h_max;
        for (size_t p = 0; p < in_spatial; ++p)
        {
            if (std::isfinite(cam_in[p]) && cam_in[p] > thresh)
            {
                support_vals.push_back(smooth_g[p]);
            }
        }
    }

    if (support_vals.size() < 16)
    {
        support_vals.clear();
        for (size_t p = 0; p < in_spatial; ++p)
        {
            if (std::isfinite(smooth_g[p]) && smooth_g[p] > 0.0f)
            {
                support_vals.push_back(smooth_g[p]);
            }
        }
    }

    if (support_vals.empty())
    {
        return false;
    }

    const size_t p99_idx = std::min(
        support_vals.size() - 1,
        static_cast<size_t>(std::floor(0.99 * static_cast<double>(support_vals.size() - 1))));
    std::nth_element(
        support_vals.begin(),
        support_vals.begin() + static_cast<ptrdiff_t>(p99_idx),
        support_vals.end());
    float denom = support_vals[p99_idx];
    if (!std::isfinite(denom) || denom <= 1e-12f)
    {
        denom = *std::max_element(support_vals.begin(), support_vals.end());
        if (!std::isfinite(denom) || denom <= 1e-12f)
        {
            return false;
        }
    }

    const float safe_beta = std::clamp(std::isfinite(beta) ? beta : 0.70f, 0.0f, 1.0f);
    for (size_t p = 0; p < in_spatial; ++p)
    {
        const float g_norm = std::clamp(smooth_g[p] / denom, 0.0f, 1.0f);
        const float base_v = std::isfinite(cam_in[p]) ? cam_in[p] : 0.0f;
        cam_in[p] = base_v * ((1.0f - safe_beta) + safe_beta * g_norm);
    }

    out_heatmap = (final_h == in_h && final_w == in_w)
        ? std::move(cam_in)
        : bilinearUpsample(cam_in, in_h, in_w, final_h, final_w);
    return true;
}

std::vector<float> Gradcam_Engine::generateHeatmap(
    const Tensor& input_image,
    size_t target_class,
    uint32_t out_h,
    uint32_t out_w)
{
    std::array<size_t, 1> targets = { target_class };
    auto heatmaps = generateMultiHeatmaps(input_image, targets, out_h, out_w);
    if (heatmaps.empty())
    {
        return {};
    }
    return std::move(heatmaps[0]);
}

std::vector<std::vector<float>> Gradcam_Engine::generateMultiHeatmaps(
    const Tensor& input_image,
    std::span<const size_t> target_classes,
    uint32_t out_h,
    uint32_t out_w)
{
    if (target_classes.empty())
    {
        return {};
    }

    if (input_image.isEmpty())
    {
        throw std::invalid_argument("Gradcam_Engine::generateMultiHeatmaps: Input image tensor cannot be empty");
    }

    const Shape& in_shape = input_image.getShape();
    if (in_shape.getRank() < 2 || in_shape[0] != 1)
    {
        throw std::invalid_argument(std::format(
            "Gradcam_Engine::generateMultiHeatmaps: Expected batch_size == 1 (got rank={}, dim0={})",
            in_shape.getRank(), in_shape.getRank() > 0 ? in_shape[0] : 0));
    }

    Tensor aligned_input;
    const Tensor* effective_input_ptr = &input_image;
    if (input_image.getExecutionTarget() != network.getExecutionTarget())
    {
        aligned_input = input_image.clone();
        aligned_input.setExecutionTarget(network.getExecutionTarget());
        effective_input_ptr = &aligned_input;
    }
    const Tensor& effective_input = *effective_input_ptr;

    const bool prev_training = network.isTrainingMode();
    const bool prev_grad_accum = network.isGradientAccumulationEnabled();
    const bool prev_scaler_enabled = network.getLossScaler().isEnabled();
    const float prev_scale_factor = network.getLossScaler().getScaleFactor();

    struct NetworkStateGuard {
        Neural_Network& net;
        bool prev_train;
        bool prev_accum;
        bool prev_scaler_en;
        float prev_scale;
        ~NetworkStateGuard() noexcept
        {
            try
            {
                net.resetGradients();
                net.reset();
                net.getLossScaler().setScaleFactor(prev_scale);
                net.getLossScaler().setEnabled(prev_scaler_en);
                net.enableGradientAccumulation(prev_accum);
                net.setTrainingMode(prev_train);
            }
            catch (...)
            {
            }
        }
    } guard{network, prev_training, prev_grad_accum, prev_scaler_enabled, prev_scale_factor};

    network.setTrainingMode(false);
    network.enableGradientAccumulation(false);
    network.getLossScaler().setEnabled(false);
    network.getLossScaler().setScaleFactor(1.0f);
    network.resetGradients();
    network.reset();

    size_t target_layer_idx = resolveTargetLayerIndex();
    uint32_t final_h = (out_h > 0) ? out_h : config.target_height;
    uint32_t final_w = (out_w > 0) ? out_w : config.target_width;

    const auto& layers = network.getLayers();
    const Multi_Scale_Backbone_View ms_layer(
        (target_layer_idx < layers.size()) ? layers[target_layer_idx].get() : nullptr);

    Tensor output;
    std::vector<float> stage1_data, stage2_data, stage3_data, stage4_data;
    Tensor captured_activation;

    if (ms_layer)
    {
        output = network.forward(effective_input);
        network.synchronize();

        stage1_data = ms_layer.stage1Output().getData();
        stage2_data = ms_layer.stage2Output().getData();
        stage3_data = ms_layer.stage3Output().getData();
        stage4_data = ms_layer.stage4Output().getData();
    }
    else
    {
        auto fwd_hook = network.registerForwardHook(target_layer_idx, [&](const Tensor& act) {
            captured_activation = act;
        });

        output = network.forward(effective_input);
        network.synchronize();
        stage4_data = captured_activation.getData();
    }

    if (final_h == 0) final_h = 320;
    if (final_w == 0) final_w = 320;

    size_t num_classes = output.getTotalElements();
    std::vector<std::vector<float>> result_heatmaps;
    result_heatmaps.reserve(target_classes.size());

    const uint32_t s1_h = ms_layer ? ms_layer.s1Height() : 0;
    const uint32_t s1_w = ms_layer ? ms_layer.s1Width() : 0;
    const size_t s1_spatial = static_cast<size_t>(s1_h) * s1_w;
    const size_t s1_channels = ms_layer ? ms_layer.s1Channels() : 48;
    std::vector<float> stage1_edge_mag(s1_spatial, 0.0f);
    if (ms_layer && s1_h > 0 && s1_w > 0 && stage1_data.size() >= s1_spatial * s1_channels)
    {
        std::vector<float> edge_norm(s1_spatial, 0.0f);
        for (size_t p = 0; p < s1_spatial; ++p)
        {
            float sum_sq = 0.0f;
            size_t offset = p * s1_channels;
            for (size_t k = 0; k < s1_channels; ++k)
            {
                float v = stage1_data[offset + k];
                if (std::isfinite(v))
                {
                    sum_sq += v * v;
                }
            }
            edge_norm[p] = std::sqrt(sum_sq);
        }

        float max_mag = 0.0f;
        for (uint32_t y = 0; y < s1_h; ++y)
        {
            uint32_t y_prev = (y > 0) ? (y - 1) : 0;
            uint32_t y_next = (y + 1 < s1_h) ? (y + 1) : (s1_h - 1);
            for (uint32_t x = 0; x < s1_w; ++x)
            {
                uint32_t x_prev = (x > 0) ? (x - 1) : 0;
                uint32_t x_next = (x + 1 < s1_w) ? (x + 1) : (s1_w - 1);

                float gy = edge_norm[static_cast<size_t>(y_next) * s1_w + x] - edge_norm[static_cast<size_t>(y_prev) * s1_w + x];
                float gx = edge_norm[static_cast<size_t>(y) * s1_w + x_next] - edge_norm[static_cast<size_t>(y) * s1_w + x_prev];
                float mag = std::sqrt(gx * gx + gy * gy);
                stage1_edge_mag[static_cast<size_t>(y) * s1_w + x] = mag;
                if (mag > max_mag) max_mag = mag;
            }
        }
        if (max_mag > 1e-7f)
        {
            for (float& val : stage1_edge_mag)
            {
                val /= max_mag;
            }
        }
    }

    auto compute_hirescam = [](const std::vector<float>& act,
                               const std::vector<float>& grad,
                               size_t spatial,
                               size_t channels) -> std::vector<float> {
        std::vector<float> cam(spatial, 0.0f);
        for (size_t p = 0; p < spatial; ++p)
        {
            const size_t p_offset = p * channels;
            float sum_p = 0.0f;
            for (size_t k = 0; k < channels; ++k)
            {
                const float g = grad[p_offset + k];
                const float a = act[p_offset + k];
                if (std::isfinite(g) && std::isfinite(a))
                {
                    sum_p += g * a;
                }
            }
            cam[p] = std::max(0.0f, sum_p);
        }
        return cam;
    };

    const float raw_beta = std::isfinite(config.edge_blend_factor) ? config.edge_blend_factor : 0.85f;
    const float beta = std::clamp(raw_beta, 0.0f, 1.0f);

    auto normalize_by_max = [](std::vector<float>& v) {
        float m = 0.0f;
        for (float val : v)
        {
            if (std::isfinite(val) && val > m)
            {
                m = val;
            }
        }
        if (m > 1e-7f)
        {
            const float inv = 1.0f / m;
            for (float& val : v)
            {
                val = std::isfinite(val) ? (val * inv) : 0.0f;
            }
        }
        else
        {
            std::fill(v.begin(), v.end(), 0.0f);
        }
    };

    bool clean_forward_dirty = false;

    for (size_t c : target_classes)
    {
        if (c >= num_classes)
        {
            throw std::out_of_range(std::format(
                "Gradcam_Engine: Target class {} is out of range (output total elements = {})",
                c, num_classes));
        }

        if (clean_forward_dirty)
        {
            network.resetGradients();
            network.reset();
            output = network.forward(effective_input);
            network.synchronize();
            clean_forward_dirty = false;
        }

        Tensor captured_grad;
        Tensor input_grad;
        std::vector<float> stage2_grad_data, stage3_grad_data, stage4_grad_data, generic_grad_data;

        std::vector<float> seed_data(num_classes, 0.0f);
        seed_data[c] = 1.0f;
        Tensor seed_grad(output.getShape(), std::move(seed_data), network.getExecutionTarget());

        if (ms_layer)
        {
            input_grad = network.backward(seed_grad, true);
            network.synchronize();

            stage2_grad_data = ms_layer.stage2Gradient().getData();
            stage3_grad_data = ms_layer.stage3Gradient().getData();
            stage4_grad_data = ms_layer.stage4Gradient().getData();
        }
        else
        {
            auto bwd_hook = network.registerBackwardHook(target_layer_idx, [&](const Tensor& grad) {
                captured_grad = grad;
            }, Hook_Type::PRE_BACKWARD);

            network.backward(seed_grad, true);
            network.synchronize();

            generic_grad_data = captured_grad.getData();
        }

        std::vector<float> upsampled;

        if (ms_layer)
        {
            bool is_thin_structure = std::find(
                config.thin_structure_classes.begin(),
                config.thin_structure_classes.end(),
                c) != config.thin_structure_classes.end();
            const uint32_t s2_h = ms_layer.s2Height();
            const uint32_t s2_w = ms_layer.s2Width();
            const size_t s2_spatial = static_cast<size_t>(s2_h) * s2_w;
            const size_t s2_channels = ms_layer.s2Channels();
            const uint32_t s3_h = ms_layer.s3Height();
            const uint32_t s3_w = ms_layer.s3Width();
            const size_t s3_spatial = static_cast<size_t>(s3_h) * s3_w;
            const size_t s3_channels = ms_layer.s3Channels();
            const uint32_t s4_h = ms_layer.s4Height();
            const uint32_t s4_w = ms_layer.s4Width();
            const size_t s4_spatial = static_cast<size_t>(s4_h) * s4_w;
            const size_t s4_channels = ms_layer.s4Channels();

            if (is_thin_structure && s2_spatial > 0 &&
                stage2_grad_data.size() >= s2_spatial * s2_channels &&
                stage2_data.size() >= s2_spatial * s2_channels)
            {
                std::vector<float> cam_s2 = compute_hirescam(stage2_data, stage2_grad_data, s2_spatial, s2_channels);

                if (config.enable_multiscale_fusion && s3_spatial > 0 &&
                    stage3_grad_data.size() >= s3_spatial * s3_channels &&
                    stage3_data.size() >= s3_spatial * s3_channels)
                {
                    std::vector<float> cam_s3 = compute_hirescam(stage3_data, stage3_grad_data, s3_spatial, s3_channels);
                    std::vector<float> cam_s3_on_s2 = bilinearUpsample(cam_s3, s3_h, s3_w, s2_h, s2_w);
                    normalize_by_max(cam_s2);
                    normalize_by_max(cam_s3_on_s2);
                    if (cam_s3_on_s2.size() == cam_s2.size())
                    {
                        for (size_t p = 0; p < cam_s2.size(); ++p)
                        {
                            cam_s2[p] = 0.65f * cam_s2[p] + 0.35f * cam_s3_on_s2[p];
                        }
                    }
                }

                bool modulated_with_input_grad = false;
                if (config.method == Cam_Method::EDGE_PRESERVING_HI_RES_CAM)
                {
                    const uint32_t in_h = ms_layer.inputHeight();
                    const uint32_t in_w = ms_layer.inputWidth();
                    const size_t stride = static_cast<size_t>(ms_layer.inputChannels());
                    const size_t in_spatial = static_cast<size_t>(in_h) * in_w;
                    const size_t expected_elems = in_spatial * stride;

                    Tensor modulation_grad = input_grad;
                    size_t modulation_stride = stride;

                    if (config.smoothgrad_samples > 1 && in_spatial > 0 && stride >= 1)
                    {
                        const std::vector<float> base_in = effective_input.getData();
                        if (base_in.size() == expected_elems)
                        {
                            const float safe_sigma = (std::isfinite(config.smoothgrad_sigma) && config.smoothgrad_sigma > 0.0f)
                                ? config.smoothgrad_sigma
                                : 0.05f;
                            std::mt19937 rng(42u + static_cast<uint32_t>(c));
                            std::normal_distribution<float> dist(0.0f, safe_sigma);
                            std::vector<float> avg_abs_g(in_spatial, 0.0f);
                            size_t valid_sg = 0;

                            for (uint32_t sg = 0; sg < config.smoothgrad_samples; ++sg)
                            {
                                std::vector<float> noisy_vals = base_in;
                                for (size_t p = 0; p < in_spatial; ++p)
                                {
                                    noisy_vals[p * stride] += dist(rng);
                                }
                                Tensor noisy_in(effective_input.getShape(), std::move(noisy_vals), network.getExecutionTarget());
                                network.resetGradients();
                                network.reset();
                                (void)network.forward(noisy_in);
                                Tensor sg_grad = network.backward(seed_grad, true);
                                network.synchronize();
                                clean_forward_dirty = true;

                                if (!sg_grad.isEmpty())
                                {
                                    const std::vector<float> sg_vals = sg_grad.getData();
                                    if (sg_vals.size() == expected_elems)
                                    {
                                        for (size_t p = 0; p < in_spatial; ++p)
                                        {
                                            const float v = sg_vals[p * stride];
                                            if (std::isfinite(v))
                                            {
                                                avg_abs_g[p] += std::abs(v);
                                            }
                                        }
                                        ++valid_sg;
                                    }
                                }
                            }

                            if (valid_sg > 0)
                            {
                                const float inv_sg = 1.0f / static_cast<float>(valid_sg);
                                for (float& v : avg_abs_g)
                                {
                                    v *= inv_sg;
                                }
                                modulation_grad = Tensor(
                                    Shape{ 1, in_h, in_w, 1 },
                                    std::move(avg_abs_g),
                                    Execution_Target::CPU);
                                modulation_stride = 1;
                            }
                        }
                    }

                    modulated_with_input_grad = tryModulateThinStructureWithInputGrad(
                        cam_s2,
                        s2_h,
                        s2_w,
                        modulation_grad,
                        in_h,
                        in_w,
                        modulation_stride,
                        beta,
                        final_h,
                        final_w,
                        upsampled,
                        config.input_grad_border_margin);
                }

                if (!modulated_with_input_grad)
                {
                    if (s1_h > 0 && s1_w > 0 && stage1_edge_mag.size() == s1_spatial)
                    {
                        std::vector<float> cam_s1 = bilinearUpsample(cam_s2, s2_h, s2_w, s1_h, s1_w);

                        if (config.method == Cam_Method::EDGE_PRESERVING_HI_RES_CAM)
                        {
                            for (size_t p = 0; p < s1_spatial; ++p)
                            {
                                cam_s1[p] *= ((1.0f - beta) + beta * stage1_edge_mag[p]);
                            }
                        }

                        upsampled = bilinearUpsample(cam_s1, s1_h, s1_w, final_h, final_w);
                    }
                    else
                    {
                        upsampled = bilinearUpsample(cam_s2, s2_h, s2_w, final_h, final_w);
                    }
                }
            }
            else if (s3_spatial > 0 &&
                     stage3_grad_data.size() >= s3_spatial * s3_channels &&
                     stage3_data.size() >= s3_spatial * s3_channels)
            {
                std::vector<float> cam_s3 = compute_hirescam(stage3_data, stage3_grad_data, s3_spatial, s3_channels);

                if (config.enable_multiscale_fusion && s4_spatial > 0 &&
                    stage4_grad_data.size() >= s4_spatial * s4_channels &&
                    stage4_data.size() >= s4_spatial * s4_channels)
                {
                    std::vector<float> cam_s4 = compute_hirescam(stage4_data, stage4_grad_data, s4_spatial, s4_channels);
                    std::vector<float> cam_s4_on_s3 = bilinearUpsample(cam_s4, s4_h, s4_w, s3_h, s3_w);
                    normalize_by_max(cam_s3);
                    normalize_by_max(cam_s4_on_s3);
                    if (cam_s4_on_s3.size() == cam_s3.size())
                    {
                        for (size_t p = 0; p < cam_s3.size(); ++p)
                        {
                            cam_s3[p] = 0.55f * cam_s3[p] + 0.45f * cam_s4_on_s3[p];
                        }
                    }
                }

                upsampled = bilinearUpsample(cam_s3, s3_h, s3_w, final_h, final_w);
            }
            else
            {
                throw std::runtime_error("Gradcam_Engine: Empty or mismatched stage activation/gradient in Multi_Scale backbone");
            }
        }
        else
        {
            size_t num_channels = 0, feat_h = 0, feat_w = 0;
            resolveFeatureMapDims(target_layer_idx, captured_activation.getShape(), num_channels, feat_h, feat_w);
            size_t feat_spatial = feat_h * feat_w;
            if (feat_spatial == 0 || num_channels == 0 ||
                stage4_data.size() < feat_spatial * num_channels ||
                generic_grad_data.size() < feat_spatial * num_channels)
            {
                throw std::runtime_error("Gradcam_Engine: Empty or mismatched activation/gradient data for generic HiResCAM");
            }

            std::vector<float> cam = compute_hirescam(stage4_data, generic_grad_data, feat_spatial, num_channels);

            upsampled = (final_h == feat_h && final_w == feat_w)
                ? std::move(cam)
                : bilinearUpsample(cam, static_cast<uint32_t>(feat_h), static_cast<uint32_t>(feat_w), final_h, final_w);
        }

        if (config.normalize)
        {
            minMaxNormalize(upsampled, config.eps);
        }

        result_heatmaps.push_back(std::move(upsampled));
    }

    return result_heatmaps;
}

}
