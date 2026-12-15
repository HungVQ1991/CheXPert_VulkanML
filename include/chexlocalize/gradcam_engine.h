#pragma once

#include <cstddef>
#include <cstdint>
#include <vector>
#include <span>
#include <memory>
#include <optional>
#include <stdexcept>
#include <limits>

#include "neural_network.h"
#include "math/tensor.h"
#include "layer/ilayer.h"

namespace chexlocalize {

enum class Cam_Method {
    HI_RES_CAM,
    EDGE_PRESERVING_HI_RES_CAM
};

struct GradcamConfig {
    size_t target_layer_index = std::numeric_limits<size_t>::max();
    uint32_t target_height = 0;
    uint32_t target_width = 0;
    bool normalize = true;
    float eps = 1e-7f;
    Cam_Method method = Cam_Method::EDGE_PRESERVING_HI_RES_CAM;
    float edge_blend_factor = 0.85f;
    std::vector<size_t> thin_structure_classes = { 7, 9 };
    bool enable_multiscale_fusion = true;
    uint32_t smoothgrad_samples = 0;
    float smoothgrad_sigma = 0.05f;
    uint32_t input_grad_border_margin = 10;
};

class Gradcam_Engine {
private:
    Neural_Network& network;
    GradcamConfig config;

    [[nodiscard]] size_t resolveTargetLayerIndex() const;

    static void extractChw(const Shape& shape, size_t& out_c, size_t& out_h, size_t& out_w);

    void resolveFeatureMapDims(size_t target_layer_idx, const Shape& shape, size_t& out_c, size_t& out_h, size_t& out_w) const;

public:
    explicit Gradcam_Engine(Neural_Network& net, GradcamConfig cfg = {});

    void setConfig(const GradcamConfig& cfg) noexcept { config = cfg; }
    [[nodiscard]] const GradcamConfig& getConfig() const noexcept { return config; }
    [[nodiscard]] size_t getTargetLayerIndex() const { return resolveTargetLayerIndex(); }

    [[nodiscard]] std::vector<float> generateHeatmap(
        const Tensor& input_image,
        size_t target_class,
        uint32_t out_h = 0,
        uint32_t out_w = 0
    );

    [[nodiscard]] std::vector<std::vector<float>> generateMultiHeatmaps(
        const Tensor& input_image,
        std::span<const size_t> target_classes,
        uint32_t out_h = 0,
        uint32_t out_w = 0
    );

    [[nodiscard]] static std::vector<float> bilinearUpsample(
        std::span<const float> src,
        uint32_t src_h,
        uint32_t src_w,
        uint32_t dst_h,
        uint32_t dst_w
    );

    static void minMaxNormalize(std::span<float> data, float eps = 1e-7f);

    [[nodiscard]] static bool tryModulateThinStructureWithInputGrad(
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
        uint32_t border_margin = 0
    );
};

}
