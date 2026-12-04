#pragma once

#include <cstdint>
#include <format>
#include <fstream>
#include <string>
#include <utility>
#include <vector>

#include "helper/logger.h"
#include "helper/magic_enum.hpp"
#include "layer/ilayer.h"
#include "math/tensor.h"

class Softmax_Layer : public ILayer
{
private:
    Tensor input_tensor;
    Tensor output_tensor;
    Tensor input_gradient_tensor;
    Tensor input_fp32;
    Tensor grad_fp32;
    Tensor input_grad_fp32;
    bool is_fused_with_loss = false;
    bool is_forward_completed = false;
    Execution_Target execution_target = Tensor::getDefaultExecutionTarget();

public:
    using ILayer::forward;
    explicit Softmax_Layer(bool _is_fused_with_loss = false, Execution_Target _execution_target = Tensor::getDefaultExecutionTarget());

    ~Softmax_Layer() noexcept override = default;
    Tensor forward(const Tensor &_input_tensor) override;
    std::unique_ptr<ILayer> clone() const override;
    Tensor backward(const Tensor& _output_gradient) override;
    void resetGradient() override;
    void saveConfiguration(std::ofstream &_output_file_stream) const override;
    void saveInference(std::ofstream &_output_file_stream) const override;
    void loadInference(std::ifstream &_input_file_stream) override;
    void saveCheckpoint(std::ofstream &_output_file_stream) const override;
    void loadCheckpoint(std::ifstream &_input_file_stream) override;

    const Tensor &getInputGradient() const noexcept { return input_gradient_tensor; }
    const Tensor &getInput() const override { return input_tensor; }
    const Tensor &getOutput() const override { return output_tensor; }
    Execution_Target getExecutionTarget() const override { return execution_target; }
    Layer_Type getLayerType() const noexcept override { return Layer_Type::SOFTMAX; }
    bool isForwardCompleted() const noexcept { return is_forward_completed; }
    bool isFusedWithLoss() const noexcept;

    bool hasParameters() const noexcept override { return false; }

    void setInputGradient(const Tensor &_tensor) { input_gradient_tensor = _tensor; }
    void setInput(const Tensor &_tensor) { input_tensor = _tensor; }
    void setOutput(const Tensor &_tensor) { output_tensor = _tensor; }
    void setExecutionTarget(Execution_Target _new_execution_target) override;
    void setIsForwardCompleted(bool _is_completed) noexcept;

};
