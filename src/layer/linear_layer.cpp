#include "layer/linear_layer.h"

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <format>
#include <fstream>
#include <limits>
#include <memory>
#include <random>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

#include "engine/execution_engine.h"
#include "engine/gpu_vector.h"
#include "engine/vulkan_context.h"
#include "helper/logger.h"
#include "helper/magic_enum.hpp"
#include "math/cpu_tensor_impl.h"
#include "math/gpu_tensor_impl.h"
#include "math/tensor.h"
#include "ops/linear/linear.h"

Linear_Layer::~Linear_Layer() noexcept = default;

namespace
{
static uint32_t checkedU32(size_t value, const char *context)
{
    if (value > std::numeric_limits<uint32_t>::max())
    {
        throw std::overflow_error(std::format("{}: Value {} exceeds UINT32_MAX", context, value));
    }
    return static_cast<uint32_t>(value);
}

static uint32_t ceilDivU32(uint32_t n, uint32_t d) noexcept
{
    return (n == 0u) ? 0u : (1u + (n - 1u) / d);
}

static void ensureTensorTarget(Tensor &t, Execution_Target target, const Shape &shape, Data_Type dtype)
{
    if (t.getExecutionTarget() != target || t.getDataType() != dtype || t.getShape() != shape)
    {
        t = Tensor(shape, dtype, target);
    }
    else
    {
        t.reshape(shape);
    }
}
}

Linear_Layer::Linear_Layer()
    : weights(0, 0),
      biases(0, 0),
      input_tensor(0, 0),
      output_tensor(0, 0),
      input_gradient_tensor(0, 0),
      weights_gradient_tensor(0, 0),
      biases_gradient_tensor(0, 0),
      input_tensor_fp16(0, 0),
      output_gradient_fp16(0, 0),
      input_gradient_tensor_fp16(0, 0),
      data_type(Data_Type::FLOAT32),
      is_forward_completed(false),
      execution_target(Tensor::getDefaultExecutionTarget())
{
}

Linear_Layer::Linear_Layer(size_t _input_dimension,
                           size_t _output_dimension,
                           Execution_Target _execution_target,
                           float _initialization_gain,
                           Data_Type _data_type)
    : weights(0, 0, _execution_target),
      biases(0, 0, _execution_target),
      input_tensor(0, 0, _execution_target),
      output_tensor(0, 0, _execution_target),
      input_gradient_tensor(0, 0, _execution_target),
      weights_gradient_tensor(_input_dimension, _output_dimension, _execution_target),
      biases_gradient_tensor(1, _output_dimension, _execution_target),
      input_tensor_fp16(0, 0, _execution_target),
      output_gradient_fp16(0, 0, _execution_target),
      input_gradient_tensor_fp16(0, 0, _execution_target),
      data_type(_data_type),
      input_dimension(_input_dimension),
      output_dimension(_output_dimension),
      initialization_gain(_initialization_gain),
      is_forward_completed(false),
      execution_target(_execution_target)
{
    if (_data_type == Data_Type::FLOAT16)
    {
        is_mixed_precision_enabled = true;
    }

    std::vector<float> weight_data(_input_dimension * _output_dimension);
    std::vector<float> bias_data(_output_dimension, 0.0f);

    float standard_deviation = (_input_dimension > 0) ? std::sqrt(_initialization_gain / static_cast<float>(_input_dimension)) : 1.0f;
    std::random_device random_device;
    std::mt19937 generator(random_device());
    std::normal_distribution<float> normal_distribution(0.0f, standard_deviation);

    float weight_sum = 0.0f;
    for (float &weight_value : weight_data)
    {
        weight_value = normal_distribution(generator);
        weight_sum += std::abs(weight_value);
    }

    float mean_absolute_weight = weight_data.empty() ? 0.0f : weight_sum / static_cast<float>(weight_data.size());
    Logger::logMessage(Input_Format{"Linear_Layer::Linear_Layer: Layer weights mean_abs = {:.8f}", mean_absolute_weight},
                       Log_Level::LOG_DEBUG,
                       true,
                       1,
                       Log_Feature::DENSE_COMPUTE);

    biases = Tensor(1, _output_dimension, std::move(bias_data), execution_target);
    weights = Tensor(_input_dimension, _output_dimension, std::move(weight_data), execution_target);

    weights_gradient_tensor.zero();
    biases_gradient_tensor.zero();
}

void Linear_Layer::prepareInference()
{
}

Tensor Linear_Layer::forward(const Tensor &_input_tensor)
{
    if (!_input_tensor.getImplementation())
    {
        throw std::invalid_argument("Linear_Layer::forward: Input tensor is uninitialized");
    }
    if (_input_tensor.getExecutionTarget() != execution_target)
    {
        throw std::invalid_argument("Linear_Layer::forward: Execution_Target mismatch");
    }

    size_t in_features = (_input_tensor.getShape().getRank() >= 2)
                         ? _input_tensor.getShape()[_input_tensor.getShape().getRank() - 1]
                         : _input_tensor.getColumns();
    if (in_features != input_dimension)
    {
        Logger::logMessage(Input_Format{"Linear_Layer::forward: Input dimension mismatch (expected {}, got {})",
                                        input_dimension, in_features},
                           Log_Level::LOG_ERROR,
                           true,
                           0,
                           Log_Feature::DENSE_COMPUTE | Log_Feature::FORWARD_EVALUATION);
        throw std::invalid_argument(std::format("Linear_Layer input dimension mismatch (expected {}, got {})", input_dimension, in_features));
    }

    cache_orig_shape = _input_tensor.getShape();
    cache_is_nd = (cache_orig_shape.getRank() >= 3);

    Tensor eff_input = _input_tensor;
    if (cache_is_nd)
    {
        size_t outer_rows = 1;
        for (size_t d = 0; d + 1 < cache_orig_shape.getRank(); ++d)
        {
            outer_rows *= cache_orig_shape[d];
        }
        eff_input = _input_tensor.view(Shape{ outer_rows, input_dimension });
    }

    input_tensor = eff_input;

    if (is_mixed_precision_enabled && execution_target == Execution_Target::VULKAN_GPU && Execution_Engine::getInstance().getContext().isFloat16Enabled())
    {
        if (input_tensor.getDataType() != Data_Type::FLOAT16)
        {
            input_tensor.to(Data_Type::FLOAT16, input_tensor_fp16);
        }
        else
        {
            input_tensor_fp16 = input_tensor;
        }
        ops::linear::linearForward(input_tensor_fp16, weights, biases, output_tensor);
    }
    else
    {
        ops::linear::linearForward(input_tensor, weights, biases, output_tensor);
    }

    if (cache_is_nd)
    {
        auto orig_dims = cache_orig_shape.getDimensions();
        std::vector<size_t> out_dims(orig_dims.begin(), orig_dims.end());
        out_dims.back() = output_dimension;
        output_tensor.reshape(Shape(std::span<const size_t>{ out_dims }));
    }

    is_forward_completed = true;
    return output_tensor;
}

Tensor Linear_Layer::backward(const Tensor &_output_gradient)
{
    if (!is_forward_completed)
    {
        Logger::logMessage(Input_Format{"Linear_Layer::backward: Backward called before forward"},
                           Log_Level::LOG_ERROR,
                           true,
                           0,
                           Log_Feature::DENSE_COMPUTE | Log_Feature::BACKWARD_PROPAGATION);
        throw std::logic_error("Backward called before forward");
    }

    if (!_output_gradient.getImplementation())
    {
        throw std::invalid_argument("Linear_Layer::backward: Output gradient tensor is uninitialized");
    }
    if (_output_gradient.getExecutionTarget() != execution_target)
    {
        throw std::invalid_argument("Linear_Layer::backward: Execution_Target mismatch");
    }

    size_t out_features = (_output_gradient.getShape().getRank() >= 2)
                          ? _output_gradient.getShape()[_output_gradient.getShape().getRank() - 1]
                          : _output_gradient.getColumns();
    if (out_features != output_dimension)
    {
        Logger::logMessage(Input_Format{"Linear_Layer::backward: Gradient output dimension mismatch"},
                           Log_Level::LOG_ERROR,
                           true,
                           0,
                           Log_Feature::DENSE_COMPUTE | Log_Feature::BACKWARD_PROPAGATION);
        throw std::invalid_argument(std::format("Linear_Layer gradient output dimension mismatch (expected {}, got {})", output_dimension, out_features));
    }

    Tensor eff_grad = _output_gradient;
    if (cache_is_nd)
    {
        auto orig_dims = cache_orig_shape.getDimensions();
        std::vector<size_t> expected_out_dims(orig_dims.begin(), orig_dims.end());
        expected_out_dims.back() = output_dimension;
        Shape expected_out_shape(std::span<const size_t>{ expected_out_dims });
        if (eff_grad.getShape() != expected_out_shape)
        {
            throw std::invalid_argument(std::format(
                "Linear_Layer::backward: N-D gradient shape {} mismatch (expected {})",
                eff_grad.getShape().toString(), expected_out_shape.toString()));
        }
        size_t expected_rows = 1;
        for (size_t d = 0; d + 1 < cache_orig_shape.getRank(); ++d)
        {
            expected_rows *= cache_orig_shape[d];
        }
        eff_grad = _output_gradient.view(Shape{ expected_rows, output_dimension });
    }

    if (is_mixed_precision_enabled && execution_target == Execution_Target::VULKAN_GPU && Execution_Engine::getInstance().getContext().isFloat16Enabled())
    {
        if (input_tensor.getDataType() != Data_Type::FLOAT16)
        {
            input_tensor.to(Data_Type::FLOAT16, input_tensor_fp16);
        }
        else
        {
            input_tensor_fp16 = input_tensor;
        }
        if (eff_grad.getDataType() != Data_Type::FLOAT16)
        {
            eff_grad.to(Data_Type::FLOAT16, output_gradient_fp16);
        }
        else
        {
            output_gradient_fp16 = eff_grad;
        }
        ops::linear::linearBackwardInput(output_gradient_fp16, weights, input_gradient_tensor_fp16);
        ops::linear::linearBackwardWeightBias(input_tensor_fp16, output_gradient_fp16, weights_gradient_tensor, biases_gradient_tensor, is_accumulated);
        if (input_tensor.getDataType() == Data_Type::FLOAT16)
        {
            input_gradient_tensor = input_gradient_tensor_fp16;
        }
        else
        {
            input_gradient_tensor_fp16.to(Data_Type::FLOAT32, input_gradient_tensor);
        }
    }
    else
    {
        ops::linear::linearBackwardInput(eff_grad, weights, input_gradient_tensor);
        ops::linear::linearBackwardWeightBias(input_tensor, eff_grad, weights_gradient_tensor, biases_gradient_tensor, is_accumulated);
    }

    if (cache_is_nd)
    {
        input_gradient_tensor.reshape(cache_orig_shape);
    }

    return input_gradient_tensor;
}

void Linear_Layer::copyStateTo(Linear_Layer &dst) const
{
    dst.setMixedPrecision(is_mixed_precision_enabled);
    dst.setAccumulated(is_accumulated);
    dst.biases = biases.clone();
    dst.weights = weights.clone();
    dst.invalidateWeightCache();
}

std::unique_ptr<ILayer> Linear_Layer::clone() const
{
    auto cloned = std::make_unique<Linear_Layer>(input_dimension, output_dimension, execution_target, initialization_gain, data_type);
    copyStateTo(*cloned);
    return cloned;
}

void Linear_Layer::invalidateWeightCache() noexcept
{
    weights.invalidateFp16Cache();
    biases.invalidateFp16Cache();
}

void Linear_Layer::setMixedPrecision(bool _enable) noexcept
{
    ILayer::setMixedPrecision(_enable);
    invalidateWeightCache();
}

void Linear_Layer::setTrainingMode(bool)
{
}

void Linear_Layer::resetGradient()
{
    is_forward_completed = false;
}

void Linear_Layer::resetGradients()
{
    resetGradient();
    weights_gradient_tensor.zero();
    biases_gradient_tensor.zero();
}

void Linear_Layer::saveConfiguration(std::ofstream &_output_file_stream) const
{
    if (!_output_file_stream.is_open() || !_output_file_stream.good())
    {
        throw std::runtime_error("Linear_Layer::saveConfiguration: Output stream is not open or writable");
    }
    const uint32_t input_dimension_value = checkedU32(input_dimension, "Linear_Layer::saveConfiguration(input_dimension)");
    const uint32_t output_dimension_value = checkedU32(output_dimension, "Linear_Layer::saveConfiguration(output_dimension)");
    _output_file_stream.write(reinterpret_cast<const char *>(&input_dimension_value), sizeof(input_dimension_value));
    _output_file_stream.write(reinterpret_cast<const char *>(&output_dimension_value), sizeof(output_dimension_value));
    if (!_output_file_stream.good())
    {
        throw std::runtime_error("Linear_Layer::saveConfiguration: Failed writing layer dimensions");
    }
}

void Linear_Layer::saveInference(std::ofstream &_output_file_stream) const
{
    if (!_output_file_stream.is_open() || !_output_file_stream.good())
    {
        throw std::runtime_error("Linear_Layer::saveInference: Output stream is not open or writable");
    }
    weights.saveTensor(_output_file_stream);
    biases.saveTensor(_output_file_stream);
    if (!_output_file_stream.good())
    {
        throw std::runtime_error("Linear_Layer::saveInference: Failed writing inference state");
    }
}

void Linear_Layer::loadInference(std::ifstream &_input_file_stream)
{
    if (!_input_file_stream.is_open())
    {
        throw std::runtime_error("Linear_Layer::loadInference: Input stream is not open");
    }
    Tensor loaded_w = Tensor::loadTensor(_input_file_stream, execution_target);
    Tensor loaded_b = Tensor::loadTensor(_input_file_stream, execution_target);
    if (loaded_w.getShape().getRank() != 2 || loaded_b.getTotalElements() != loaded_w.getColumns())
    {
        throw std::runtime_error("Linear_Layer::loadInference: Corrupted weight or bias tensor shape/dtype");
    }
    weights = std::move(loaded_w);
    biases = std::move(loaded_b);
    input_dimension = weights.getRows();
    output_dimension = weights.getColumns();
    data_type = (weights.getDataType() == Data_Type::FLOAT16) ? Data_Type::FLOAT16 : Data_Type::FLOAT32;
    if (data_type == Data_Type::FLOAT16)
    {
        is_mixed_precision_enabled = true;
    }
    is_forward_completed = false;
    invalidateWeightCache();
}

void Linear_Layer::saveCheckpoint(std::ofstream &_output_file_stream) const
{
    if (!_output_file_stream.is_open() || !_output_file_stream.good())
    {
        throw std::runtime_error("Linear_Layer::saveCheckpoint: Output stream is not open or writable");
    }
    weights.saveTensor(_output_file_stream);
    biases.saveTensor(_output_file_stream);
    weights_gradient_tensor.saveTensor(_output_file_stream);
    biases_gradient_tensor.saveTensor(_output_file_stream);
    if (!_output_file_stream.good())
    {
        throw std::runtime_error("Linear_Layer::saveCheckpoint: Failed writing checkpoint state");
    }
}

void Linear_Layer::loadCheckpoint(std::ifstream &_input_file_stream)
{
    if (!_input_file_stream.is_open())
    {
        throw std::runtime_error("Linear_Layer::loadCheckpoint: Input stream is not open");
    }
    Tensor loaded_w = Tensor::loadTensor(_input_file_stream, execution_target);
    Tensor loaded_b = Tensor::loadTensor(_input_file_stream, execution_target);
    Tensor loaded_wg = Tensor::loadTensor(_input_file_stream, execution_target);
    Tensor loaded_bg = Tensor::loadTensor(_input_file_stream, execution_target);
    if (loaded_w.getShape().getRank() != 2 ||
        loaded_b.getTotalElements() != loaded_w.getColumns() ||
        loaded_wg.getTotalElements() != loaded_w.getTotalElements() ||
        loaded_bg.getTotalElements() != loaded_w.getColumns())
    {
        throw std::runtime_error("Linear_Layer::loadCheckpoint: Corrupted checkpoint tensor shapes");
    }
    weights = std::move(loaded_w);
    biases = std::move(loaded_b);
    weights_gradient_tensor = std::move(loaded_wg);
    biases_gradient_tensor = std::move(loaded_bg);
    input_dimension = weights.getRows();
    output_dimension = weights.getColumns();
    data_type = (weights.getDataType() == Data_Type::FLOAT16) ? Data_Type::FLOAT16 : Data_Type::FLOAT32;
    if (data_type == Data_Type::FLOAT16)
    {
        is_mixed_precision_enabled = true;
    }
    is_forward_completed = false;
    invalidateWeightCache();
}

std::vector<std::pair<Tensor *, Tensor *>> Linear_Layer::getParametersAndGradients()
{
    return { { &weights, &weights_gradient_tensor }, { &biases, &biases_gradient_tensor } };
}

const Tensor &Linear_Layer::getWeights() const
{
    return weights;
}

void Linear_Layer::setWeights(const Tensor &_new_weights)
{
    if (!_new_weights.getImplementation())
    {
        throw std::invalid_argument("Linear_Layer::setWeights: Tensor is uninitialized");
    }
    if (_new_weights.getExecutionTarget() != execution_target)
    {
        throw std::invalid_argument("Linear_Layer::setWeights: Execution_Target mismatch");
    }
    if (_new_weights.getRows() != input_dimension || _new_weights.getColumns() != output_dimension)
    {
        Logger::logMessage(Input_Format{"Linear_Layer::setWeights: Dimension size of weight must match"},
                           Log_Level::LOG_ERROR,
                           true,
                           0,
                           Log_Feature::TENSOR_INSPECTION);
        throw std::invalid_argument("Dimension size of weight must match");
    }
    weights = _new_weights;
    invalidateWeightCache();
}

void Linear_Layer::setBiases(const Tensor &_new_biases)
{
    if (!_new_biases.getImplementation())
    {
        throw std::invalid_argument("Linear_Layer::setBiases: Tensor is uninitialized");
    }
    if (_new_biases.getExecutionTarget() != execution_target)
    {
        throw std::invalid_argument("Linear_Layer::setBiases: Execution_Target mismatch");
    }
    if (_new_biases.getRows() != 1 || _new_biases.getColumns() != output_dimension)
    {
        Logger::logMessage(Input_Format{"Linear_Layer::setBiases: Dimension size of bias must match"},
                           Log_Level::LOG_ERROR,
                           true,
                           0,
                           Log_Feature::TENSOR_INSPECTION);
        throw std::invalid_argument("Dimension size of bias must match");
    }
    biases = _new_biases;
    invalidateWeightCache();
}

void Linear_Layer::setExecutionTarget(Execution_Target _new_execution_target)
{
    if (execution_target == _new_execution_target)
    {
        return;
    }

    logChangeExecutionTarget(_new_execution_target);

    execution_target = _new_execution_target;
    weights.setExecutionTarget(_new_execution_target);
    biases.setExecutionTarget(_new_execution_target);
    weights_gradient_tensor.setExecutionTarget(_new_execution_target);
    biases_gradient_tensor.setExecutionTarget(_new_execution_target);
    input_tensor.setExecutionTarget(_new_execution_target);
    output_tensor.setExecutionTarget(_new_execution_target);
    input_gradient_tensor.setExecutionTarget(_new_execution_target);
    input_tensor_fp16 = Tensor(0, 0, _new_execution_target);
    output_gradient_fp16 = Tensor(0, 0, _new_execution_target);
    input_gradient_tensor_fp16 = Tensor(0, 0, _new_execution_target);

    invalidateWeightCache();
}
