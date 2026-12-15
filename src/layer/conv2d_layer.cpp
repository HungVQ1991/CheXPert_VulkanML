#include "layer/conv2d_layer.h"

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
#include "helper/logger.h"
#include "helper/magic_enum.hpp"
#include "math/cpu_tensor_impl.h"
#include "math/gpu_tensor_impl.h"
#include "math/tensor.h"
#include "ops/vision/conv2d.h"

Conv2d_Layer::~Conv2d_Layer() noexcept = default;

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
}

std::pair<uint32_t, uint32_t> Conv2d_Layer::validateAndComputeOutput(
    uint32_t _height, uint32_t _width,
    uint32_t _input_channels, uint32_t _output_channels,
    uint32_t _kernel_size, uint32_t _stride, uint32_t _padding)
{
    if (_height == 0 || _width == 0 || _input_channels == 0 || _output_channels == 0 ||
        _kernel_size == 0 || _stride == 0)
    {
        Logger::logMessage(Input_Format{"Conv2d_Layer: Invalid non-positive parameter (h={}, w={}, cin={}, cout={}, k={}, s={})",
                                        _height, _width, _input_channels, _output_channels, _kernel_size, _stride},
                           Log_Level::LOG_ERROR, true, 0, Log_Feature::CONV2D_COMPUTE);
        throw std::invalid_argument("Conv2d_Layer: dimensions, channels, kernel_size, and stride must be > 0");
    }
    const uint64_t padded_h = static_cast<uint64_t>(_height) + 2ULL * static_cast<uint64_t>(_padding);
    const uint64_t padded_w = static_cast<uint64_t>(_width) + 2ULL * static_cast<uint64_t>(_padding);
    if (padded_h < static_cast<uint64_t>(_kernel_size) || padded_w < static_cast<uint64_t>(_kernel_size))
    {
        throw std::invalid_argument("Conv2d_Layer: Padded input dimensions must be >= kernel_size");
    }
    const uint64_t out_h = (padded_h - static_cast<uint64_t>(_kernel_size)) / static_cast<uint64_t>(_stride) + 1ULL;
    const uint64_t out_w = (padded_w - static_cast<uint64_t>(_kernel_size)) / static_cast<uint64_t>(_stride) + 1ULL;
    if (out_h > std::numeric_limits<uint32_t>::max() || out_w > std::numeric_limits<uint32_t>::max())
    {
        throw std::overflow_error("Conv2d_Layer: Output dimensions exceed uint32_t range");
    }
    const uint64_t k_sq = static_cast<uint64_t>(_kernel_size) * _kernel_size;
    if (k_sq > std::numeric_limits<size_t>::max() / _input_channels)
    {
        throw std::overflow_error("Conv2d_Layer: Kernel patch size K overflows size_t");
    }
    const size_t k_dim = static_cast<size_t>(k_sq) * _input_channels;
    if (k_dim > std::numeric_limits<size_t>::max() / _output_channels)
    {
        throw std::overflow_error("Conv2d_Layer: Weight count overflows size_t");
    }
    const uint64_t in_spatial = static_cast<uint64_t>(_height) * _width;
    const uint64_t out_spatial = out_h * out_w;
    if (in_spatial > std::numeric_limits<size_t>::max() / _input_channels ||
        out_spatial > std::numeric_limits<size_t>::max() / _output_channels)
    {
        throw std::overflow_error("Conv2d_Layer: Feature map size per sample overflows size_t");
    }
    return {static_cast<uint32_t>(out_h), static_cast<uint32_t>(out_w)};
}

void Conv2d_Layer::initializeWeights()
{
    const size_t k_per_out = static_cast<size_t>(kernel_size) * kernel_size * input_channels;
    const size_t weight_count = k_per_out * output_channels;
    std::vector<float> host_weights(weight_count);
    std::vector<float> host_biases(output_channels, 0.0f);

    float fan_in = static_cast<float>(k_per_out);
    float standard_deviation = (fan_in > 0.0f) ? std::sqrt(2.0f / fan_in) : 0.02f;

    std::mt19937 generator(std::random_device{}());
    std::normal_distribution<float> normal_distribution(0.0f, standard_deviation);

    for (size_t i = 0; i < weight_count; ++i)
    {
        host_weights[i] = normal_distribution(generator);
    }

    weights = Tensor(1, weight_count, host_weights, execution_target);
    biases = Tensor(1, output_channels, host_biases, execution_target);
    weights_gradient_tensor = Tensor(1, weight_count, execution_target);
    biases_gradient_tensor = Tensor(1, output_channels, execution_target);
    weights_gradient_tensor.zero();
    biases_gradient_tensor.zero();
}

Conv2d_Layer::Conv2d_Layer(uint32_t _height,
                           uint32_t _width,
                           uint32_t _input_channels,
                           uint32_t _output_channels,
                           uint32_t _kernel_size,
                           uint32_t _stride,
                           uint32_t _padding,
                           Execution_Target _execution_target,
                           Data_Type _data_type)
    : input_height(_height),
      input_width(_width),
      input_channels(_input_channels),
      output_channels(_output_channels),
      kernel_size(_kernel_size),
      stride(_stride),
      padding(_padding),
      execution_target(_execution_target),
      data_type(_data_type),
      is_forward_completed(false),
      weights(0, 0, _execution_target),
      biases(0, 0, _execution_target),
      weights_gradient_tensor(0, 0, _execution_target),
      biases_gradient_tensor(0, 0, _execution_target),
      step_weights_grad_scratch(0, 0, _execution_target),
      step_biases_grad_scratch(0, 0, _execution_target),
      input_tensor(0, 0, _execution_target),
      output_tensor(0, 0, _execution_target),
      input_gradient_tensor(0, 0, _execution_target),
      input_tensor_fp16(0, 0, _execution_target),
      output_tensor_fp16(0, 0, _execution_target),
      input_gradient_tensor_fp16(0, 0, _execution_target),
      output_gradient_tensor_fp16(0, 0, _execution_target),
      im2col_scratch(0, 0, _execution_target),
      im2col_scratch_fp16(0, 0, _execution_target)
{
    if (_data_type == Data_Type::FLOAT16)
    {
        is_mixed_precision_enabled = true;
    }
    auto [out_h, out_w] = validateAndComputeOutput(
        input_height, input_width, input_channels, output_channels, kernel_size, stride, padding);
    output_height = out_h;
    output_width = out_w;
    initializeWeights();
}

void Conv2d_Layer::prepareInference()
{
    has_valid_forward_im2col_fp16 = false;
}

Tensor Conv2d_Layer::forward(const Tensor &_input_tensor)
{
    has_valid_forward_im2col_fp16 = false;
    if (!_input_tensor.getImplementation())
    {
        throw std::invalid_argument("Conv2d_Layer::forward: Input tensor is uninitialized");
    }
    if (_input_tensor.getExecutionTarget() != execution_target)
    {
        throw std::invalid_argument("Conv2d_Layer::forward: Execution_Target mismatch");
    }

    const Shape &in_shape = _input_tensor.getShape();
    const size_t expected_in_cols = static_cast<size_t>(input_height) * input_width * input_channels;
    const bool is_rank4_input = (in_shape.getRank() == 4);
    if (in_shape.getRank() == 2)
    {
        if (in_shape[1] != expected_in_cols)
        {
            throw std::invalid_argument("Conv2d_Layer::forward: Rank-2 input column count does not match H*W*Cin");
        }
    }
    else if (is_rank4_input)
    {
        if (in_shape[1] != input_height || in_shape[2] != input_width || in_shape[3] != input_channels)
        {
            throw std::invalid_argument("Conv2d_Layer::forward: Rank-4 NHWC input dimensions do not match [N, H, W, Cin]");
        }
    }
    else
    {
        throw std::invalid_argument("Conv2d_Layer::forward: Expected rank-2 [N, H*W*Cin] or rank-4 [N, H, W, Cin] input");
    }

    const size_t batch_size_sz = in_shape[0];
    if (batch_size_sz > std::numeric_limits<uint32_t>::max())
    {
        throw std::overflow_error("Conv2d_Layer::forward: Batch size exceeds uint32_t limit");
    }

    input_tensor = _input_tensor;
    const uint32_t batch_size = static_cast<uint32_t>(batch_size_sz);
    const uint32_t out_h = output_height;
    const uint32_t out_w = output_width;
    const size_t out_per_sample = static_cast<size_t>(out_h) * out_w * output_channels;
    const Shape out_shape = is_rank4_input
        ? Shape{ batch_size, out_h, out_w, output_channels }
        : Shape{ batch_size, out_per_sample };

    auto finalize_output = [&](const Tensor &src) -> Tensor {
        output_tensor = src;
        if (output_tensor.getShape() != out_shape)
        {
            output_tensor.reshape(out_shape);
        }
        is_forward_completed = true;
        return output_tensor;
    };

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

        ops::vision::conv2d(input_tensor_fp16, weights, biases, output_tensor_fp16, input_height, input_width, input_channels, output_channels, kernel_size, stride, padding, &im2col_scratch_fp16, &has_valid_forward_im2col_fp16);
        return finalize_output(output_tensor_fp16);
    }
    else
    {
        ops::vision::conv2d(input_tensor, weights, biases, output_tensor, input_height, input_width, input_channels, output_channels, kernel_size, stride, padding, &im2col_scratch);
        return finalize_output(output_tensor);
    }
}

Tensor Conv2d_Layer::backward(const Tensor &_output_gradient)
{
    return backward(_output_gradient, true);
}

Tensor Conv2d_Layer::backward(const Tensor &_output_gradient, bool _compute_input_gradient)
{
    if (!is_forward_completed)
    {
        Logger::logMessage(Input_Format{"Conv2d_Layer::backward: Backward called before forward"},
                           Log_Level::LOG_ERROR,
                           true,
                           0,
                           Log_Feature::CONV2D_COMPUTE | Log_Feature::BACKWARD_PROPAGATION);
        throw std::logic_error("Backward called before forward");
    }
    if (!_output_gradient.getImplementation() || !input_tensor.getImplementation())
    {
        throw std::invalid_argument("Conv2d_Layer::backward: Uninitialized tensor state");
    }
    if (_output_gradient.getExecutionTarget() != execution_target)
    {
        throw std::invalid_argument("Conv2d_Layer::backward: Execution_Target mismatch");
    }

    const size_t expected_batch = input_tensor.getShape()[0];
    const size_t expected_out_cols = static_cast<size_t>(output_height) * output_width * output_channels;
    const Shape &grad_shape = _output_gradient.getShape();
    if (grad_shape.getRank() == 2)
    {
        if (grad_shape[0] != expected_batch || grad_shape[1] != expected_out_cols)
        {
            throw std::invalid_argument("Conv2d_Layer::backward: Rank-2 gradient shape does not match output dimensions");
        }
    }
    else if (grad_shape.getRank() == 4)
    {
        if (grad_shape[0] != expected_batch || grad_shape[1] != output_height ||
            grad_shape[2] != output_width || grad_shape[3] != output_channels)
        {
            throw std::invalid_argument("Conv2d_Layer::backward: Rank-4 NHWC gradient shape does not match output dimensions");
        }
    }
    else
    {
        throw std::invalid_argument("Conv2d_Layer::backward: Expected rank-2 or rank-4 output gradient");
    }

    auto finalize_grad = [&]() -> Tensor {
        if (input_gradient_tensor.getShape() != input_tensor.getShape())
        {
            input_gradient_tensor.reshape(input_tensor.getShape());
        }
        return input_gradient_tensor;
    };

    auto accumulate_into = [&](Tensor &acc, const Tensor &step) {
        if (!acc.getImplementation() ||
            acc.getExecutionTarget() != execution_target ||
            acc.getDataType() != Data_Type::FLOAT32 ||
            acc.getShape() != step.getShape())
        {
            acc = Tensor(step.getShape(), Data_Type::FLOAT32, execution_target);
            acc.zero();
        }
        acc.add(step, acc);
    };

    if (is_mixed_precision_enabled && execution_target == Execution_Target::VULKAN_GPU && Execution_Engine::getInstance().getContext().isFloat16Enabled())
    {
        if (_output_gradient.getDataType() != Data_Type::FLOAT16)
        {
            _output_gradient.to(Data_Type::FLOAT16, output_gradient_tensor_fp16);
        }
        else
        {
            output_gradient_tensor_fp16 = _output_gradient;
        }

        if (!is_accumulated)
        {
            ops::vision::conv2dBackwardWeight(input_tensor_fp16, output_gradient_tensor_fp16, weights_gradient_tensor, biases_gradient_tensor, input_height, input_width, input_channels, output_height, output_width, output_channels, kernel_size, stride, padding, &im2col_scratch_fp16, has_valid_forward_im2col_fp16);
        }
        else
        {
            ops::vision::conv2dBackwardWeight(input_tensor_fp16, output_gradient_tensor_fp16, step_weights_grad_scratch, step_biases_grad_scratch, input_height, input_width, input_channels, output_height, output_width, output_channels, kernel_size, stride, padding, &im2col_scratch_fp16, has_valid_forward_im2col_fp16);
            accumulate_into(weights_gradient_tensor, step_weights_grad_scratch);
            accumulate_into(biases_gradient_tensor, step_biases_grad_scratch);
        }
        if (_compute_input_gradient)
        {
            ops::vision::conv2dBackwardInput(output_gradient_tensor_fp16, weights, input_gradient_tensor_fp16, input_height, input_width, input_channels, output_height, output_width, output_channels, kernel_size, stride, padding);

            if (input_tensor.getDataType() == Data_Type::FLOAT16)
            {
                input_gradient_tensor = input_gradient_tensor_fp16;
            }
            else
            {
                input_gradient_tensor_fp16.to(Data_Type::FLOAT32, input_gradient_tensor);
            }
            return finalize_grad();
        }
        return input_gradient_tensor;
    }
    else
    {
        if (!is_accumulated)
        {
            ops::vision::conv2dBackwardWeight(input_tensor, _output_gradient, weights_gradient_tensor, biases_gradient_tensor, input_height, input_width, input_channels, output_height, output_width, output_channels, kernel_size, stride, padding, &im2col_scratch);
        }
        else
        {
            ops::vision::conv2dBackwardWeight(input_tensor, _output_gradient, step_weights_grad_scratch, step_biases_grad_scratch, input_height, input_width, input_channels, output_height, output_width, output_channels, kernel_size, stride, padding, &im2col_scratch);
            accumulate_into(weights_gradient_tensor, step_weights_grad_scratch);
            accumulate_into(biases_gradient_tensor, step_biases_grad_scratch);
        }
        if (_compute_input_gradient)
        {
            ops::vision::conv2dBackwardInput(_output_gradient, weights, input_gradient_tensor, input_height, input_width, input_channels, output_height, output_width, output_channels, kernel_size, stride, padding);
            return finalize_grad();
        }
        return input_gradient_tensor;
    }
}

void Conv2d_Layer::resetGradient()
{
    is_forward_completed = false;
}

void Conv2d_Layer::resetGradients()
{
    resetGradient();
    weights_gradient_tensor.zero();
    biases_gradient_tensor.zero();
}

std::unique_ptr<ILayer> Conv2d_Layer::clone() const
{
    auto cloned = std::make_unique<Conv2d_Layer>(
        input_height, input_width, input_channels, output_channels, kernel_size, stride, padding, execution_target, data_type);
    cloned->setMixedPrecision(is_mixed_precision_enabled);
    cloned->setAccumulated(is_accumulated);
    cloned->biases = biases.clone();
    cloned->weights = weights.clone();
    cloned->invalidateWeightCache();
    return cloned;
}

void Conv2d_Layer::invalidateWeightCache() noexcept
{
    weights.invalidateFp16Cache();
    biases.invalidateFp16Cache();
}

void Conv2d_Layer::setMixedPrecision(bool _enable) noexcept
{
    ILayer::setMixedPrecision(_enable);
    has_valid_forward_im2col_fp16 = false;
    invalidateWeightCache();
}

void Conv2d_Layer::setTrainingMode(bool)
{
    has_valid_forward_im2col_fp16 = false;
}

void Conv2d_Layer::saveConfiguration(std::ofstream &_output_file_stream) const
{
    if (!_output_file_stream.is_open() || !_output_file_stream.good())
    {
        throw std::runtime_error("Conv2d_Layer::saveConfiguration: Output stream is not open or writable");
    }
    _output_file_stream.write(reinterpret_cast<const char *>(&input_height), sizeof(input_height));
    _output_file_stream.write(reinterpret_cast<const char *>(&input_width), sizeof(input_width));
    _output_file_stream.write(reinterpret_cast<const char *>(&input_channels), sizeof(input_channels));
    _output_file_stream.write(reinterpret_cast<const char *>(&output_channels), sizeof(output_channels));
    _output_file_stream.write(reinterpret_cast<const char *>(&kernel_size), sizeof(kernel_size));
    _output_file_stream.write(reinterpret_cast<const char *>(&stride), sizeof(stride));
    _output_file_stream.write(reinterpret_cast<const char *>(&padding), sizeof(padding));
    if (!_output_file_stream.good())
    {
        throw std::runtime_error("Conv2d_Layer::saveConfiguration: Failed writing configuration");
    }
}

void Conv2d_Layer::saveInference(std::ofstream &_output_file_stream) const
{
    if (!_output_file_stream.is_open() || !_output_file_stream.good())
    {
        throw std::runtime_error("Conv2d_Layer::saveInference: Output stream is not open or writable");
    }
    weights.saveTensor(_output_file_stream);
    biases.saveTensor(_output_file_stream);
    if (!_output_file_stream.good())
    {
        throw std::runtime_error("Conv2d_Layer::saveInference: Failed writing inference state");
    }
}

void Conv2d_Layer::loadInference(std::ifstream &_input_file_stream)
{
    if (!_input_file_stream.is_open())
    {
        throw std::runtime_error("Conv2d_Layer::loadInference: Input stream is not open");
    }
    Tensor loaded_w = Tensor::loadTensor(_input_file_stream, execution_target);
    Tensor loaded_b = Tensor::loadTensor(_input_file_stream, execution_target);
    const size_t expected_weight_count = static_cast<size_t>(kernel_size) * kernel_size * input_channels * output_channels;
    if (loaded_w.getTotalElements() != expected_weight_count ||
        loaded_b.getTotalElements() != output_channels)
    {
        throw std::runtime_error("Conv2d_Layer::loadInference: Loaded tensor dimensions or dtype mismatch");
    }
    weights = std::move(loaded_w);
    biases = std::move(loaded_b);
    data_type = (weights.getDataType() == Data_Type::FLOAT16) ? Data_Type::FLOAT16 : Data_Type::FLOAT32;
    if (data_type == Data_Type::FLOAT16)
    {
        is_mixed_precision_enabled = true;
    }
    is_forward_completed = false;
    invalidateWeightCache();
}

void Conv2d_Layer::saveCheckpoint(std::ofstream &_output_file_stream) const
{
    if (!_output_file_stream.is_open() || !_output_file_stream.good())
    {
        throw std::runtime_error("Conv2d_Layer::saveCheckpoint: Output stream is not open or writable");
    }
    weights.saveTensor(_output_file_stream);
    biases.saveTensor(_output_file_stream);
    weights_gradient_tensor.saveTensor(_output_file_stream);
    biases_gradient_tensor.saveTensor(_output_file_stream);
    if (!_output_file_stream.good())
    {
        throw std::runtime_error("Conv2d_Layer::saveCheckpoint: Failed writing checkpoint state");
    }
}

void Conv2d_Layer::loadCheckpoint(std::ifstream &_input_file_stream)
{
    if (!_input_file_stream.is_open())
    {
        throw std::runtime_error("Conv2d_Layer::loadCheckpoint: Input stream is not open");
    }
    const size_t expected_weight_count = static_cast<size_t>(kernel_size) * kernel_size * input_channels * output_channels;
    Tensor loaded_w = Tensor::loadTensor(_input_file_stream, execution_target);
    Tensor loaded_b = Tensor::loadTensor(_input_file_stream, execution_target);
    Tensor loaded_wg = Tensor::loadTensor(_input_file_stream, execution_target);
    Tensor loaded_bg = Tensor::loadTensor(_input_file_stream, execution_target);
    if (loaded_w.getTotalElements() != expected_weight_count ||
        loaded_b.getTotalElements() != output_channels ||
        loaded_wg.getTotalElements() != expected_weight_count ||
        loaded_bg.getTotalElements() != output_channels)
    {
        throw std::runtime_error("Conv2d_Layer::loadCheckpoint: Corrupted checkpoint tensor dimensions");
    }
    weights = std::move(loaded_w);
    biases = std::move(loaded_b);
    weights_gradient_tensor = std::move(loaded_wg);
    biases_gradient_tensor = std::move(loaded_bg);
    data_type = (weights.getDataType() == Data_Type::FLOAT16) ? Data_Type::FLOAT16 : Data_Type::FLOAT32;
    if (data_type == Data_Type::FLOAT16)
    {
        is_mixed_precision_enabled = true;
    }
    is_forward_completed = false;
    invalidateWeightCache();
}

std::vector<std::pair<Tensor *, Tensor *>> Conv2d_Layer::getParametersAndGradients()
{
    return { { &weights, &weights_gradient_tensor }, { &biases, &biases_gradient_tensor } };
}

void Conv2d_Layer::setWeightsGradient(const Tensor &_tensor)
{
    weights_gradient_tensor = _tensor;
}

void Conv2d_Layer::setBiasesGradient(const Tensor &_tensor)
{
    biases_gradient_tensor = _tensor;
}

void Conv2d_Layer::setWeights(const Tensor &_new_weights)
{
    if (!_new_weights.getImplementation())
    {
        throw std::invalid_argument("Conv2d_Layer::setWeights: Tensor is uninitialized");
    }
    if (_new_weights.getExecutionTarget() != execution_target)
    {
        throw std::invalid_argument("Conv2d_Layer::setWeights: Execution_Target mismatch");
    }
    const size_t expected_weight_count = static_cast<size_t>(kernel_size) * kernel_size * input_channels * output_channels;
    if (_new_weights.getTotalElements() != expected_weight_count)
    {
        throw std::invalid_argument("Conv2d_Layer::setWeights: Weight element count mismatch");
    }
    weights = _new_weights;
    invalidateWeightCache();
}

void Conv2d_Layer::setBiases(const Tensor &_new_biases)
{
    if (!_new_biases.getImplementation())
    {
        throw std::invalid_argument("Conv2d_Layer::setBiases: Tensor is uninitialized");
    }
    if (_new_biases.getExecutionTarget() != execution_target)
    {
        throw std::invalid_argument("Conv2d_Layer::setBiases: Execution_Target mismatch");
    }
    if (_new_biases.getTotalElements() != output_channels)
    {
        throw std::invalid_argument("Conv2d_Layer::setBiases: Bias element count mismatch");
    }
    biases = _new_biases;
    invalidateWeightCache();
}

void Conv2d_Layer::setExecutionTarget(Execution_Target _new_execution_target)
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
    output_tensor_fp16 = Tensor(0, 0, _new_execution_target);
    input_gradient_tensor_fp16 = Tensor(0, 0, _new_execution_target);
    output_gradient_tensor_fp16 = Tensor(0, 0, _new_execution_target);
    im2col_scratch = Tensor(0, 0, _new_execution_target);
    im2col_scratch_fp16 = Tensor(0, 0, _new_execution_target);
    step_weights_grad_scratch = Tensor(0, 0, _new_execution_target);
    step_biases_grad_scratch = Tensor(0, 0, _new_execution_target);

    invalidateWeightCache();
}

void Conv2d_Layer::setInputHeight(uint32_t _height)
{
    auto [out_h, out_w] = validateAndComputeOutput(_height, input_width, input_channels, output_channels, kernel_size, stride, padding);
    input_height = _height;
    output_height = out_h;
    output_width = out_w;
    is_forward_completed = false;
}

void Conv2d_Layer::setInputWidth(uint32_t _width)
{
    auto [out_h, out_w] = validateAndComputeOutput(input_height, _width, input_channels, output_channels, kernel_size, stride, padding);
    input_width = _width;
    output_height = out_h;
    output_width = out_w;
    is_forward_completed = false;
}

void Conv2d_Layer::setPadding(uint32_t _padding)
{
    auto [out_h, out_w] = validateAndComputeOutput(input_height, input_width, input_channels, output_channels, kernel_size, stride, _padding);
    padding = _padding;
    output_height = out_h;
    output_width = out_w;
    is_forward_completed = false;
}

void Conv2d_Layer::setStride(uint32_t _stride)
{
    auto [out_h, out_w] = validateAndComputeOutput(input_height, input_width, input_channels, output_channels, kernel_size, _stride, padding);
    stride = _stride;
    output_height = out_h;
    output_width = out_w;
    is_forward_completed = false;
}

void Conv2d_Layer::setIsForwardCompleted(bool _is_completed) noexcept
{ is_forward_completed = _is_completed; }
