#pragma once

#include <cstddef>
#include <cstdint>
#include <fstream>
#include <memory>
#include <utility>
#include <vector>

#include "layer/dropout.h"
#include "layer/ilayer.h"
#include "layer/linear_layer.h"
#include "math/tensor.h"

class Csra_Head_Layer : public ILayer
{
private:
    struct Scale_Scratch
    {
        Tensor p_s;
        Tensor A1;
        Tensor S_t2;
        Tensor A2;
        Tensor A_sum;
        Tensor A_mean;
        Tensor a_out;
        Tensor a_scaled;
        Tensor gap_out;
        Tensor gap_k;
        Tensor gap_bc;
        Tensor u_s;

        Tensor d_gap_avg;
        Tensor d_gap;
        Tensor dP_gap;
        Tensor da_scaled;
        Tensor p_t;
        Tensor dA;
        Tensor a_t;
        Tensor dP_attn;
        Tensor dA_half;
        Tensor dS1;
        Tensor dS2_raw;
        Tensor dS2;
        Tensor dS_bk_n;
        Tensor dS_b_nk;
        Tensor dP_sum1;
        Tensor dP_total;

        explicit Scale_Scratch(Execution_Target target)
            : p_s(0, 0, target),
              A1(0, 0, target),
              S_t2(0, 0, target),
              A2(0, 0, target),
              A_sum(0, 0, target),
              A_mean(0, 0, target),
              a_out(0, 0, target),
              a_scaled(0, 0, target),
              gap_out(0, 0, target),
              gap_k(0, 0, target),
              gap_bc(0, 0, target),
              u_s(0, 0, target),
              d_gap_avg(0, 0, target),
              d_gap(0, 0, target),
              dP_gap(0, 0, target),
              da_scaled(0, 0, target),
              p_t(0, 0, target),
              dA(0, 0, target),
              a_t(0, 0, target),
              dP_attn(0, 0, target),
              dA_half(0, 0, target),
              dS1(0, 0, target),
              dS2_raw(0, 0, target),
              dS2(0, 0, target),
              dS_bk_n(0, 0, target),
              dS_b_nk(0, 0, target),
              dP_sum1(0, 0, target),
              dP_total(0, 0, target)
        {
        }

        void setTarget(Execution_Target new_target);
    };

    std::vector<uint32_t> scale_channels;
    uint32_t num_classes = 0;
    std::vector<uint32_t> scale_heights;
    std::vector<uint32_t> scale_widths;
    float lambda_csra = 0.5f;
    float dropout_rate = 0.30f;
    Execution_Target execution_target = Tensor::getDefaultExecutionTarget();
    Data_Type data_type = Data_Type::FLOAT32;

    size_t feature_dim = 0;
    size_t expected_input_cols = 0;
    float last_forward_lambda = 0.5f;
    bool is_forward_completed = false;
    bool is_training = true;

    std::vector<std::unique_ptr<Linear_Layer>> score_linears;
    std::unique_ptr<Dropout_Layer> dropout;

    Tensor class_weights;
    Tensor class_weights_grad;
    Tensor class_biases;
    Tensor class_biases_grad;

    Tensor ones_d;
    Tensor ones_d_row;
    Tensor ones_b;
    size_t cached_ones_b_size = 0;

    Tensor input_tensor;
    Tensor output_tensor;
    Tensor input_gradient_tensor;

    Tensor input_fp32_scratch;
    Tensor u_cat_scratch;
    Tensor u_drop_scratch;
    Tensor prod_scratch;
    Tensor logits_col_scratch;

    Tensor dz_fp32_scratch;
    Tensor step_db_scratch;
    Tensor dz_bk_d_scratch;
    Tensor dw_batch_scratch;
    Tensor step_dw_flat_scratch;
    Tensor du_drop_3d_scratch;
    Tensor dx_fp32_scratch;

    std::vector<Scale_Scratch> scale_caches;

    void validateAndInitDims();
    void buildSubLayers(bool init_params);
    void ensureOnesB(size_t batch_size);

public:
    static constexpr float TEMPERATURE_HIGH = 4.0f;

    using ILayer::forward;

    Csra_Head_Layer(
        std::vector<uint32_t> _scale_channels,
        uint32_t _num_classes,
        std::vector<uint32_t> _scale_heights,
        std::vector<uint32_t> _scale_widths,
        float _lambda_csra = 0.5f,
        float _dropout_rate = 0.30f,
        Execution_Target _execution_target = Tensor::getDefaultExecutionTarget(),
        Data_Type _data_type = Data_Type::FLOAT32);

    Csra_Head_Layer(
        uint32_t _in_channels,
        uint32_t _num_classes,
        std::vector<uint32_t> _scale_heights,
        std::vector<uint32_t> _scale_widths,
        float _lambda_csra = 0.5f,
        float _dropout_rate = 0.30f,
        Execution_Target _execution_target = Tensor::getDefaultExecutionTarget(),
        Data_Type _data_type = Data_Type::FLOAT32);

    ~Csra_Head_Layer() noexcept override = default;

    Tensor forward(const Tensor &_input_tensor) override;
    Tensor backward(const Tensor &_output_gradient) override;
    std::unique_ptr<ILayer> clone() const override;
    void resetGradient() override;
    void resetGradients() override;
    bool supportsStaticGraph() const noexcept override
    {
        return !dropout || dropout->supportsStaticGraph();
    }
    void prepareInference() override;
    void snapshotNonTrainableState(std::vector<std::vector<float>> &_out) const override;
    void restoreNonTrainableState(const std::vector<std::vector<float>> &_in, size_t &_cursor) override;

    void saveConfiguration(std::ofstream &_output_file_stream) const override;
    void saveInference(std::ofstream &_output_file_stream) const override;
    void loadInference(std::ifstream &_input_file_stream) override;
    void saveCheckpoint(std::ofstream &_output_file_stream) const override;
    void loadCheckpoint(std::ifstream &_input_file_stream) override;

    std::vector<std::pair<Tensor *, Tensor *>> getParametersAndGradients() override;
    std::vector<const Tensor *> getNoDecayParameters() const override;
    std::vector<Tensor *> getStateTensors() override;

    const Tensor &getInput() const override { return input_tensor; }
    const Tensor &getOutput() const override { return output_tensor; }
    const Tensor &getInputGradient() const noexcept { return input_gradient_tensor; }

    Tensor &getClassWeights() noexcept { return class_weights; }
    Tensor &getClassBiases() noexcept { return class_biases; }
    const Tensor &getClassWeights() const noexcept { return class_weights; }
    const Tensor &getClassBiases() const noexcept { return class_biases; }
    const Tensor &getClassWeightsGradient() const noexcept { return class_weights_grad; }
    const Tensor &getClassBiasesGradient() const noexcept { return class_biases_grad; }
    Linear_Layer &getScoreLinear(size_t idx) { return *score_linears.at(idx); }
    const Linear_Layer &getScoreLinear(size_t idx) const { return *score_linears.at(idx); }
    Dropout_Layer &getDropout() noexcept { return *dropout; }

    const std::vector<uint32_t> &getScaleChannels() const noexcept { return scale_channels; }
    uint32_t getNumClasses() const noexcept { return num_classes; }
    size_t getNumScales() const noexcept { return scale_heights.size(); }
    const std::vector<uint32_t> &getScaleHeights() const noexcept { return scale_heights; }
    const std::vector<uint32_t> &getScaleWidths() const noexcept { return scale_widths; }
    size_t getExpectedInputCols() const noexcept { return expected_input_cols; }
    size_t getFeatureDim() const noexcept { return feature_dim; }
    float getLambdaCsra() const noexcept { return lambda_csra; }
    void setLambdaCsra(float _val) noexcept { lambda_csra = _val; }
    float getDropoutRate() const noexcept { return dropout_rate; }

    Execution_Target getExecutionTarget() const override { return execution_target; }
    Layer_Type getLayerType() const noexcept override { return Layer_Type::CSRA_HEAD; }
    bool hasParameters() const noexcept override { return true; }
    bool isForwardCompleted() const noexcept { return is_forward_completed; }

    void setExecutionTarget(Execution_Target _new_execution_target) override;
    void setMixedPrecision(bool _enable) noexcept override;
    void setTrainingMode(bool _is_training) override;
    void setAccumulated(bool _is_accumulated) noexcept override;
    void setTrainable(bool _is_trainable) noexcept override;
    void invalidateWeightCache() noexcept override;
};
