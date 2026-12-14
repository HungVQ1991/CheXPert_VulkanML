#pragma once

#include <atomic>
#include <cstddef>
#include <cstdint>
#include <fstream>
#include <initializer_list>
#include <memory>
#include <ostream>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

#include "engine/data_type.h"
#include "helper/logger.h"
#include "math/shape.h"

class Tensor_Impl;

enum class Execution_Target
{
    CPU,
    VULKAN_GPU
};

class Tensor
{
private:
    std::shared_ptr<Tensor_Impl> implementation;
    Execution_Target execution_target;
    std::shared_ptr<bool> object_lifetime_token = std::make_shared<bool>(true);

    static constexpr uint32_t TENSOR_MAGIC_HEADER = 0x7FFFFFFF;
    static constexpr uint32_t TENSOR_MAGIC_HEADER_V2 = 0x7FFFFFFE;

    void requireImplementation(const char *op_name) const;

    static std::atomic<Execution_Target> default_target;

public:
    static void setDefaultExecutionTarget(Execution_Target target);
    static Execution_Target getDefaultExecutionTarget() noexcept;

    explicit Tensor(Execution_Target target = getDefaultExecutionTarget());
    Tensor(size_t rows, size_t columns, Execution_Target target = getDefaultExecutionTarget());
    Tensor(size_t rows, size_t columns, const std::vector<float> &host_data, Execution_Target target = getDefaultExecutionTarget());
    Tensor(size_t rows, size_t columns, std::vector<float> &&host_data, Execution_Target target = getDefaultExecutionTarget());
    explicit Tensor(Shape shape, Execution_Target target = getDefaultExecutionTarget());
    Tensor(Shape shape, const std::vector<float> &host_data, Execution_Target target = getDefaultExecutionTarget());
    Tensor(Shape shape, std::vector<float> &&host_data, Execution_Target target = getDefaultExecutionTarget());
    Tensor(Shape shape, Data_Type type, Execution_Target target = getDefaultExecutionTarget());
    Tensor(Shape shape, const std::vector<float> &host_data, Data_Type type, Execution_Target target = getDefaultExecutionTarget());
    void to(Data_Type target_type, Tensor &output) const;
    Tensor to(Data_Type target_type) const;
    Tensor toFp16() const;
    Tensor toFp32() const;
    Tensor(std::initializer_list<size_t> shape_list, Execution_Target target = getDefaultExecutionTarget());
    explicit Tensor(std::shared_ptr<Tensor_Impl> impl, Execution_Target target = Execution_Target::CPU);

    ~Tensor() = default;
    Tensor(const Tensor &other)
        : implementation(other.implementation),
          execution_target(other.execution_target),
          object_lifetime_token(std::make_shared<bool>(true))
    {
    }
    Tensor &operator=(const Tensor &other)
    {
        if (this != &other)
        {
            implementation = other.implementation;
            execution_target = other.execution_target;
        }
        return *this;
    }
    Tensor(Tensor &&other) noexcept
        : implementation(std::move(other.implementation)),
          execution_target(other.execution_target),
          object_lifetime_token(std::make_shared<bool>(true))
    {
    }
    Tensor &operator=(Tensor &&other) noexcept
    {
        if (this != &other)
        {
            implementation = std::move(other.implementation);
            execution_target = other.execution_target;
        }
        return *this;
    }
    void initializeShape(size_t rows, size_t columns);
    void reshape(Shape new_shape);
    void reshape(size_t rows, size_t columns);
    Tensor view(Shape new_shape) const;
    Tensor permute(const std::vector<size_t> &axes_permutation) const;
    Tensor slice(size_t axis, size_t start, size_t length) const;
    void updateSlice(size_t axis, size_t start, const Tensor &source);
    Tensor contiguous() const;
    void ensureOutputTarget(Tensor &output) const;
    void contiguous(Tensor &output) const;
    void matmul(const Tensor &other, Tensor &output) const;
    void matdiv(const Tensor &other, Tensor &output) const;
    void add(const Tensor &other, Tensor &output) const;
    void sub(const Tensor &other, Tensor &output) const;
    void mulScalar(float scalar, Tensor &output) const;
    void divScalar(float scalar, Tensor &output) const;
    void hadamardMul(const Tensor &other, Tensor &output) const;
    void hadamardDiv(const Tensor &other, Tensor &output) const;
    void transpose(Tensor &output) const;
    void inverse(Tensor &output) const;
    void normalize(Tensor &output) const;
    void relu(Tensor &output) const;
    void reluBackward(const Tensor &output_gradient, Tensor &input_gradient) const;
    void gelu(Tensor &output) const;
    void geluBackward(const Tensor &output_gradient, Tensor &input_gradient) const;
    void sigmoid(Tensor &output) const;
    void sigmoidBackward(const Tensor &output_gradient, Tensor &input_gradient) const;
    void softmax(Tensor &output) const;
    void softmaxBackward(const Tensor &output_gradient, Tensor &input_gradient) const;
    void matmulAdd(const Tensor &other, const Tensor &biases, Tensor &output) const;
    void adamUpdate(const Tensor &gradient,
                    Tensor &first_moment,
                    Tensor &second_moment,
                    float learning_rate,
                    float beta1,
                    float beta2,
                    float epsilon,
                    size_t timestep,
                    float max_gradient = 1.0F,
                    float inv_scale = 1.0F,
                    float weight_decay = 0.0F);
    void conv2d(const Tensor &weights, const Tensor &biases, Tensor &output,
                uint32_t input_height, uint32_t input_width, uint32_t input_channels,
                uint32_t output_channels, uint32_t kernel_size,
                uint32_t stride, uint32_t padding,
                Tensor *scratch = nullptr) const;
    void conv2dBackwardInput(const Tensor &weights, Tensor &input_gradient,
                             uint32_t input_height, uint32_t input_width, uint32_t input_channels,
                             uint32_t output_height, uint32_t output_width, uint32_t output_channels,
                             uint32_t kernel_size, uint32_t stride, uint32_t padding) const;
    void conv2dBackwardWeight(const Tensor &output_gradient, Tensor &weight_gradient, Tensor &bias_gradient,
                              uint32_t input_height, uint32_t input_width, uint32_t input_channels,
                              uint32_t output_height, uint32_t output_width, uint32_t output_channels,
                              uint32_t kernel_size, uint32_t stride, uint32_t padding,
                              Tensor *im2col_scratch = nullptr) const;
    void maxpool2d(Tensor &output, Tensor &output_mask,
                   uint32_t input_height, uint32_t input_width, uint32_t channels,
                   uint32_t kernel_size, uint32_t stride, uint32_t padding) const;
    void maxpool2dBackward(const Tensor &mask, Tensor &input_gradient,
                           uint32_t input_height, uint32_t input_width, uint32_t channels,
                           uint32_t output_height, uint32_t output_width,
                           uint32_t kernel_size, uint32_t stride, uint32_t padding) const;
    void globalAvgPool2d(Tensor &output, uint32_t input_height, uint32_t input_width, uint32_t channels) const;
    void globalAvgPool2dBackward(Tensor &input_gradient, uint32_t input_height, uint32_t input_width, uint32_t channels) const;
    void batchNormForward(const Tensor &gamma, const Tensor &beta,
                          Tensor &running_mean, Tensor &running_variance,
                          Tensor &batch_mean, Tensor &batch_variance,
                          Tensor &normalized_input, Tensor &output,
                          float epsilon, float momentum, bool is_training) const;
    void batchNormBackward(const Tensor &output_gradient, const Tensor &gamma, const Tensor &batch_variance, const Tensor &normalized_input,
                           Tensor &gamma_gradient, Tensor &beta_gradient, Tensor &input_gradient, float epsilon) const;
    float fusedCrossEntropyLoss(const Tensor &targets, Tensor &d_logits, uint32_t valid_tokens = 0) const;
    float fusedCrossEntropyLoss(const std::vector<int32_t> &targets, Tensor &d_logits, uint32_t valid_tokens = 0) const;
    void linearForward(const Tensor &weights, const Tensor &biases, Tensor &output) const;
    void linearBackwardInput(const Tensor &weights, Tensor &input_gradient) const;
    void linearBackwardWeightBias(const Tensor &output_gradient, Tensor &weight_gradient, Tensor &bias_gradient, bool accumulate = false) const;
    void linearBackwardWeightAdam(const Tensor &output_gradient, Tensor &weights, Tensor &first_moment, Tensor &second_moment, Tensor &bias_gradient,
                                  float learning_rate, float beta1, float beta2, float epsilon, size_t timestep, float max_gradient = 1.0F, float inv_scale = 1.0F, float weight_decay = 0.0F) const;
    void batchNorm2dForward(const Tensor &gamma, const Tensor &beta,
                            Tensor &running_mean, Tensor &running_variance,
                            Tensor &batch_mean, Tensor &batch_variance,
                            Tensor &normalized_input, Tensor &output,
                            uint32_t input_height, uint32_t input_width, uint32_t input_channels,
                            float epsilon, float momentum, bool is_training) const;
    void batchNorm2dBackward(const Tensor &gamma, const Tensor &batch_variance, const Tensor &normalized_input,
                             Tensor &gamma_gradient, Tensor &beta_gradient, Tensor &input_gradient,
                             uint32_t input_height, uint32_t input_width, uint32_t input_channels, float epsilon) const;
    void cceLoss(const Tensor &target, Tensor &output, float epsilon = 1e-7F) const;
    void bceLoss(const Tensor &target, Tensor &output, float epsilon = 1e-7F) const;
    void huberLoss(const Tensor &target, Tensor &output, float delta = 1.0F) const;
    Tensor operator*(const Tensor &other) const;
    Tensor operator/(const Tensor &other) const;
    Tensor operator+(const Tensor &other) const;
    Tensor operator-(const Tensor &other) const;
    Tensor operator*(float scalar) const;
    Tensor operator/(float scalar) const;
    Tensor hadamardMul(const Tensor &other) const;
    Tensor hadamardDiv(const Tensor &other) const;
    Tensor transpose() const;
    Tensor inverse() const;
    Tensor normalize() const;
    Tensor relu() const;
    Tensor reluBackward(const Tensor &output_gradient) const;
    Tensor gelu() const;
    Tensor geluBackward(const Tensor &output_gradient) const;
    Tensor sigmoid() const;
    Tensor sigmoidBackward(const Tensor &output_gradient) const;
    Tensor softmax() const;
    Tensor softmaxBackward(const Tensor &output_gradient) const;
    Tensor matmulAdd(const Tensor &other, const Tensor &biases) const;
    void concatenateColumns(const Tensor &other, Tensor &output) const;
    Tensor concatenateColumns(const Tensor &other) const;
    void concatenateRows(const Tensor &other, Tensor &output) const;
    Tensor concatenateRows(const Tensor &other) const;
    void splitColumns(size_t split_index, Tensor &result_left, Tensor &result_right) const;
    std::pair<Tensor, Tensor> splitColumns(size_t split_index) const;
    void splitRows(size_t split_index, Tensor &result_up, Tensor &result_down) const;
    std::pair<Tensor, Tensor> splitRows(size_t split_index) const;
    float getScalar() const;
    double sumOfSquares() const;
    std::string toString(size_t max_display_rows = 10, size_t max_display_columns = 10) const;
    void print(std::ostream &os, size_t max_display_rows = 10, size_t max_display_columns = 10) const;
    void print(size_t max_display_rows = 10, size_t max_display_columns = 10) const;
    void saveTensor(std::ofstream &output_file_stream) const;
    static Tensor loadTensor(std::ifstream &input_file_stream, Execution_Target target = getDefaultExecutionTarget());
    Tensor clone() const;
    void fill(float value);
    void zero();
    void invalidateFp16Cache() noexcept;
    void prewarmFp16Cache();

    const Shape &getShape() const noexcept;
    const Stride &getStrides() const noexcept;
    std::vector<float> getData() const;

    std::shared_ptr<Tensor_Impl> getImplementation() const noexcept { return implementation; }
    size_t getTotalElements() const noexcept;
    size_t getColumns() const;
    size_t getRank() const noexcept;
    size_t getRows() const noexcept;
    Execution_Target getExecutionTarget() const noexcept { return execution_target; }
    Data_Type getDataType() const noexcept;
    bool isEmpty() const noexcept;
    void uploadData(const std::vector<float> &host_data);

    void setImplementation(std::shared_ptr<Tensor_Impl> _impl);
    void setDataType(Data_Type _type);
    void logFp16Stats(std::string_view tensor_name, Log_Level level = Log_Level::LOG_DEBUG) const;

    std::weak_ptr<bool> getLifetimeToken() const noexcept { return object_lifetime_token; }

    void setExecutionTarget(Execution_Target new_target);
};
