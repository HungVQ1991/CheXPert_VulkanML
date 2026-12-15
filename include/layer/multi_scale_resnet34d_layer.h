#pragma once

#include <array>
#include <cstddef>
#include <cstdint>
#include <filesystem>
#include <fstream>
#include <memory>
#include <string>
#include <utility>
#include <vector>

#include "layer/batch_norm2d_layer.h"
#include "layer/conv2d_layer.h"
#include "layer/globalavgpool2d_layer.h"
#include "layer/ilayer.h"
#include "layer/maxpool2d_layer.h"
#include "layer/relu.h"
#include "layer/res_net_block_2d_layer.h"
#include "math/tensor.h"

class Multi_Scale_ResNet34D_Layer : public ILayer
{
private:
    uint32_t input_height = 320;
    uint32_t input_width = 320;
    uint32_t in_channels = 2;
    Execution_Target execution_target = Tensor::getDefaultExecutionTarget();
    bool use_resnet_d = true;
    bool output_spatial_maps = true;
    bool is_training = true;

    std::unique_ptr<Conv2d_Layer> stem_conv1;
    std::unique_ptr<Batch_Norm_2d_Layer> stem_bn1;
    std::unique_ptr<Relu_Layer> stem_act1;
    std::unique_ptr<Conv2d_Layer> stem_conv2;
    std::unique_ptr<Batch_Norm_2d_Layer> stem_bn2;
    std::unique_ptr<Relu_Layer> stem_act2;
    std::unique_ptr<Conv2d_Layer> stem_conv3;
    std::unique_ptr<Batch_Norm_2d_Layer> stem_bn3;
    std::unique_ptr<Relu_Layer> stem_act3;
    std::unique_ptr<Max_Pool_2d_Layer> stem_pool;

    std::array<std::vector<std::unique_ptr<Res_Net_Block_2d_Layer>>, 4> stages;
    std::unique_ptr<Global_Avg_Pool_2d_Layer> gap4;

    uint32_t h_stage1_dim = 0;
    uint32_t w_stage1_dim = 0;
    uint32_t h_stage2_dim = 0;
    uint32_t w_stage2_dim = 0;
    uint32_t h_stage3_dim = 0;
    uint32_t w_stage3_dim = 0;
    uint32_t h_stage4_dim = 0;
    uint32_t w_stage4_dim = 0;

    Tensor input_tensor;
    Tensor stage1_output;
    Tensor stage2_output;
    Tensor stage3_output;
    Tensor stage4_output;
    Tensor final_output;
    Tensor v23_concat;
    Tensor g23_split;
    Tensor g4_split;
    Tensor g2_split;
    Tensor g3_split;

    Tensor stage4_gradient;
    Tensor stage3_gradient;
    Tensor stage2_gradient;
    Tensor stage1_gradient;
    Tensor input_gradient_tensor;

    bool is_forward_completed = false;

    void buildNetwork();
    static std::unique_ptr<Res_Net_Block_2d_Layer> makeBasicBlock(
        uint32_t h_in, uint32_t w_in,
        uint32_t in_c, uint32_t out_c,
        uint32_t stride,
        Execution_Target target,
        bool resnet_d);

public:
    static constexpr uint32_t STEM_MID_CHANNELS = 32;
    static constexpr uint32_t STAGE1_CHANNELS = 64;
    static constexpr uint32_t STAGE2_CHANNELS = 128;
    static constexpr uint32_t STAGE3_CHANNELS = 256;
    static constexpr uint32_t STAGE4_CHANNELS = 512;
    static constexpr uint32_t OUTPUT_DIM = STAGE4_CHANNELS;
    static constexpr std::array<uint32_t, 4> STAGE_DEPTHS = { 3, 4, 6, 3 };
    static constexpr std::array<uint32_t, 4> STAGE_WIDTHS = { 64, 128, 256, 512 };

    using ILayer::forward;

    Multi_Scale_ResNet34D_Layer(
        uint32_t _height = 320,
        uint32_t _width = 320,
        uint32_t _in_channels = 2,
        Execution_Target _execution_target = Tensor::getDefaultExecutionTarget(),
        bool _use_resnet_d = true,
        bool _output_spatial_maps = true);

    ~Multi_Scale_ResNet34D_Layer() noexcept override = default;

    Tensor forward(const Tensor &_input_tensor) override;
    Tensor backward(const Tensor &_output_gradient) override;
    std::unique_ptr<ILayer> clone() const override;
    void resetGradient() override;
    void resetGradients() override;
    bool supportsStaticGraph() const noexcept override;
    void prepareInference() override;
    void snapshotNonTrainableState(std::vector<std::vector<float>> &_out) const override;
    void restoreNonTrainableState(const std::vector<std::vector<float>> &_in, size_t &_cursor) override;

    void saveConfiguration(std::ofstream &_output_file_stream) const override;
    void saveInference(std::ofstream &_output_file_stream) const override;
    void loadInference(std::ifstream &_input_file_stream) override;
    void saveCheckpoint(std::ofstream &_output_file_stream) const override;
    void loadCheckpoint(std::ifstream &_input_file_stream) override;

    std::vector<std::pair<Tensor *, Tensor *>> getParametersAndGradients() override;
    std::vector<std::pair<const Tensor *, uint32_t>> getParameterStageGroups();
    std::vector<const Tensor *> getNoDecayParameters() const override;
    std::vector<Tensor *> getStateTensors() override;

    size_t loadTimmSafeTensors(const std::filesystem::path &_safetensors_path);

    const Tensor &getInput() const override { return input_tensor; }
    const Tensor &getOutput() const override { return final_output; }
    const Tensor &getInputGradient() const noexcept { return input_gradient_tensor; }

    const Tensor &getStage1Output() const noexcept { return stage1_output; }
    const Tensor &getStage2Output() const noexcept { return stage2_output; }
    const Tensor &getStage3Output() const noexcept { return stage3_output; }
    const Tensor &getStage4Output() const noexcept { return stage4_output; }
    const Tensor &getStage1Gradient() const noexcept { return stage1_gradient; }
    const Tensor &getStage2Gradient() const noexcept { return stage2_gradient; }
    const Tensor &getStage3Gradient() const noexcept { return stage3_gradient; }
    const Tensor &getStage4Gradient() const noexcept { return stage4_gradient; }

    uint32_t getInputChannels() const noexcept { return in_channels; }
    uint32_t getInputHeight() const noexcept { return input_height; }
    uint32_t getInputWidth() const noexcept { return input_width; }
    uint32_t getStage1Height() const noexcept { return h_stage1_dim; }
    uint32_t getStage1Width() const noexcept { return w_stage1_dim; }
    uint32_t getStage2Height() const noexcept { return h_stage2_dim; }
    uint32_t getStage2Width() const noexcept { return w_stage2_dim; }
    uint32_t getStage3Height() const noexcept { return h_stage3_dim; }
    uint32_t getStage3Width() const noexcept { return w_stage3_dim; }
    uint32_t getStage4Height() const noexcept { return h_stage4_dim; }
    uint32_t getStage4Width() const noexcept { return w_stage4_dim; }
    bool getUseResNetD() const noexcept { return use_resnet_d; }
    bool getOutputSpatialMaps() const noexcept { return output_spatial_maps; }
    void setOutputSpatialMaps(bool _val) noexcept { output_spatial_maps = _val; }
    uint32_t getSpatialOutputDimension() const noexcept
    {
        return h_stage2_dim * w_stage2_dim * STAGE2_CHANNELS +
               h_stage3_dim * w_stage3_dim * STAGE3_CHANNELS +
               h_stage4_dim * w_stage4_dim * STAGE4_CHANNELS;
    }
    uint32_t getOutputDimension() const noexcept
    {
        return output_spatial_maps ? getSpatialOutputDimension() : OUTPUT_DIM;
    }

    Execution_Target getExecutionTarget() const override { return execution_target; }
    Layer_Type getLayerType() const noexcept override { return Layer_Type::MULTI_SCALE_RESNET_34D; }
    bool hasParameters() const noexcept override { return true; }
    bool isForwardCompleted() const noexcept { return is_forward_completed; }

    void setExecutionTarget(Execution_Target _new_execution_target) override;
    void setMixedPrecision(bool _enable) noexcept override;
    void setTrainingMode(bool _is_training) override;
    void setAccumulated(bool _is_accumulated) noexcept override;
    void setTrainable(bool _is_trainable) noexcept override;
    void invalidateWeightCache() noexcept override;
};
