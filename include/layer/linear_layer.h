#pragma once

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <format>
#include <fstream>
#include <memory>
#include <random>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

#include "helper/logger.h"
#include "helper/magic_enum.hpp"
#include "ilayer.h"
#include "math/tensor.h"

class Linear_Layer : public ILayer
{
private:
    Tensor weights;
    Tensor biases;
    Tensor input_tensor;
    Tensor output_tensor;
    Tensor input_gradient_tensor;

    Tensor weights_gradient_tensor;
    Tensor biases_gradient_tensor;

    Tensor input_tensor_fp16;
    Tensor output_gradient_fp16;
    Tensor input_gradient_tensor_fp16;

    Data_Type data_type = Data_Type::FLOAT32;

    size_t input_dimension = 0;
    size_t output_dimension = 0;
    float initialization_gain = 2.0f;
    bool is_forward_completed = false;
    Execution_Target execution_target = Tensor::getDefaultExecutionTarget();
    bool cache_is_nd = false;
    Shape cache_orig_shape;

public:
    using ILayer::forward;

    Linear_Layer();
    Linear_Layer(size_t _input_dimension,
                 size_t _output_dimension,
                 Execution_Target _execution_target = Tensor::getDefaultExecutionTarget(),
                 float _initialization_gain = 2.0f,
                 Data_Type _data_type = Data_Type::FLOAT32);

    ~Linear_Layer() noexcept override;

    Tensor forward(const Tensor &_input_tensor) override;
    Tensor backward(const Tensor &_output_gradient) override;

    std::unique_ptr<ILayer> clone() const override;
    void invalidateWeightCache() noexcept override;
    void setMixedPrecision(bool _enable) noexcept override;
    void setTrainingMode(bool _is_training) override;
    void resetGradient() override;
    void resetGradients() override;

    void prepareInference() override;

    void saveConfiguration(std::ofstream &_output_file_stream) const override;
    void saveInference(std::ofstream &_output_file_stream) const override;
    void loadInference(std::ifstream &_input_file_stream) override;
    void saveCheckpoint(std::ofstream &_output_file_stream) const override;
    void loadCheckpoint(std::ifstream &_input_file_stream) override;

    std::vector<std::pair<Tensor *, Tensor *>> getParametersAndGradients() override;
    std::vector<const Tensor *> getNoDecayParameters() const override { return { &biases }; }

    const Tensor &getWeightsGradient() const override { return weights_gradient_tensor; }
    const Tensor &getBiasesGradient() const noexcept { return biases_gradient_tensor; }
    const Tensor &getInputGradient() const noexcept { return input_gradient_tensor; }
    const Tensor &getWeights() const override;
    const Tensor &getBiases() const override { return biases; }
    const Tensor &getInput() const override { return input_tensor; }
    const Tensor &getOutput() const override { return output_tensor; }

    Data_Type getDataType() const noexcept { return data_type; }

    size_t getOutputDimension() const noexcept { return output_dimension; }
    size_t getInputDimension() const noexcept { return input_dimension; }
    Execution_Target getExecutionTarget() const override { return execution_target; }
    float getInitializationGain() const noexcept { return initialization_gain; }

    Layer_Type getLayerType() const noexcept override { return Layer_Type::LINEAR; }
    bool isForwardCompleted() const noexcept { return is_forward_completed; }
    bool hasParameters() const noexcept override { return true; }

    void setWeights(const Tensor &_new_weights);
    void setBiases(const Tensor &_new_biases);
    void setWeightsGradient(const Tensor &_tensor) { weights_gradient_tensor = _tensor; }
    void setBiasesGradient(const Tensor &_tensor) { biases_gradient_tensor = _tensor; }

    void setInputGradient(const Tensor &_tensor) { input_gradient_tensor = _tensor; }
    void setInput(const Tensor &_tensor) { input_tensor = _tensor; }
    void setOutput(const Tensor &_tensor) { output_tensor = _tensor; }
    void setExecutionTarget(Execution_Target _new_execution_target) override;
    void setInitializationGain(float _initialization_gain) noexcept { initialization_gain = _initialization_gain; }
    void setIsForwardCompleted(bool _is_completed) noexcept { is_forward_completed = _is_completed; }
    void configureDimensionsForLoad(size_t _input_dim, size_t _output_dim) noexcept
    {
        input_dimension = _input_dim;
        output_dimension = _output_dim;
    }
    void copyStateTo(Linear_Layer &dst) const;
};
