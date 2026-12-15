#include "layer/csra_head_layer.h"

#include <cmath>
#include <cstddef>
#include <cstdint>
#include <format>
#include <limits>
#include <memory>
#include <random>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

#include "helper/logger.h"
#include "layer_internal_utils.h"
#include "math/shape.h"
#include "ops/activation/activation.h"
#include "ops/vision/pooling.h"

void Csra_Head_Layer::Scale_Scratch::setTarget(Execution_Target new_target)
{
    layer_internal::moveTensorsToTarget(
        new_target,
        p_s, A1, S_t2, A2, A_sum, A_mean, a_out, a_scaled,
        gap_out, gap_k, gap_bc, u_s,
        d_gap_avg, d_gap, dP_gap, da_scaled, p_t, dA, a_t, dP_attn,
        dA_half, dS1, dS2_raw, dS2, dS_bk_n, dS_b_nk, dP_sum1, dP_total);
}

void Csra_Head_Layer::validateAndInitDims()
{
    if (num_classes == 0 ||
        scale_channels.empty() ||
        scale_channels.size() != scale_heights.size() ||
        scale_heights.size() != scale_widths.size())
    {
        throw std::invalid_argument(
            "Csra_Head_Layer: num_classes must be > 0 and scale_channels/scale_heights/scale_widths must be non-empty of equal size");
    }
    if (!std::isfinite(lambda_csra) || lambda_csra < 0.0f)
    {
        throw std::invalid_argument("Csra_Head_Layer: lambda_csra must be finite and >= 0");
    }
    if (!std::isfinite(dropout_rate) || dropout_rate < 0.0f || dropout_rate >= 1.0f)
    {
        throw std::invalid_argument("Csra_Head_Layer: dropout_rate must be finite and in [0, 1)");
    }

    expected_input_cols = 0;
    feature_dim = 0;
    for (size_t s = 0; s < scale_heights.size(); ++s)
    {
        if (scale_channels[s] == 0 || scale_heights[s] == 0 || scale_widths[s] == 0)
        {
            throw std::invalid_argument("Csra_Head_Layer: scale channels, heights, and widths must be > 0");
        }
        const uint64_t spatial = static_cast<uint64_t>(scale_heights[s]) * scale_widths[s];
        if (spatial > std::numeric_limits<size_t>::max() / scale_channels[s])
        {
            throw std::overflow_error("Csra_Head_Layer: Scale feature size overflows size_t");
        }
        const size_t scale_cols = static_cast<size_t>(spatial) * scale_channels[s];
        if (expected_input_cols > std::numeric_limits<size_t>::max() - scale_cols)
        {
            throw std::overflow_error("Csra_Head_Layer: Expected input columns overflow size_t");
        }
        expected_input_cols += scale_cols;
        feature_dim += static_cast<size_t>(scale_channels[s]);
    }
}

Csra_Head_Layer::Csra_Head_Layer(
    std::vector<uint32_t> _scale_channels,
    uint32_t _num_classes,
    std::vector<uint32_t> _scale_heights,
    std::vector<uint32_t> _scale_widths,
    float _lambda_csra,
    float _dropout_rate,
    Execution_Target _execution_target,
    Data_Type _data_type)
    : scale_channels(std::move(_scale_channels)),
      num_classes(_num_classes),
      scale_heights(std::move(_scale_heights)),
      scale_widths(std::move(_scale_widths)),
      lambda_csra(_lambda_csra),
      dropout_rate(_dropout_rate),
      execution_target(_execution_target),
      data_type(_data_type),
      last_forward_lambda(_lambda_csra),
      class_weights(0, 0, _execution_target),
      class_weights_grad(0, 0, _execution_target),
      class_biases(0, 0, _execution_target),
      class_biases_grad(0, 0, _execution_target),
      ones_d(0, 0, _execution_target),
      ones_d_row(0, 0, _execution_target),
      ones_b(0, 0, _execution_target),
      input_tensor(0, 0, _execution_target),
      output_tensor(0, 0, _execution_target),
      input_gradient_tensor(0, 0, _execution_target),
      input_fp32_scratch(0, 0, _execution_target),
      u_cat_scratch(0, 0, _execution_target),
      u_drop_scratch(0, 0, _execution_target),
      prod_scratch(0, 0, _execution_target),
      logits_col_scratch(0, 0, _execution_target),
      dz_fp32_scratch(0, 0, _execution_target),
      step_db_scratch(0, 0, _execution_target),
      dz_bk_d_scratch(0, 0, _execution_target),
      dw_batch_scratch(0, 0, _execution_target),
      step_dw_flat_scratch(0, 0, _execution_target),
      du_drop_3d_scratch(0, 0, _execution_target),
      dx_fp32_scratch(0, 0, _execution_target)
{
    validateAndInitDims();
    buildSubLayers(true);
}

Csra_Head_Layer::Csra_Head_Layer(
    uint32_t _in_channels,
    uint32_t _num_classes,
    std::vector<uint32_t> _scale_heights,
    std::vector<uint32_t> _scale_widths,
    float _lambda_csra,
    float _dropout_rate,
    Execution_Target _execution_target,
    Data_Type _data_type)
    : Csra_Head_Layer(
          std::vector<uint32_t>(_scale_heights.size(), _in_channels),
          _num_classes,
          std::move(_scale_heights),
          std::move(_scale_widths),
          _lambda_csra,
          _dropout_rate,
          _execution_target,
          _data_type)
{
}

void Csra_Head_Layer::buildSubLayers(bool init_params)
{
    const size_t num_scales = scale_heights.size();
    score_linears.clear();
    score_linears.reserve(num_scales);
    scale_caches.clear();
    scale_caches.reserve(num_scales);

    for (size_t s = 0; s < num_scales; ++s)
    {
        score_linears.push_back(std::make_unique<Linear_Layer>(
            scale_channels[s], num_classes, execution_target, 1.0f, Data_Type::FLOAT32));
        scale_caches.emplace_back(execution_target);
    }

    dropout = std::make_unique<Dropout_Layer>(dropout_rate, execution_target);

    ones_d = Tensor(Shape{feature_dim, 1}, std::vector<float>(feature_dim, 1.0f), execution_target);
    ones_d_row = Tensor(Shape{1, feature_dim}, std::vector<float>(feature_dim, 1.0f), execution_target);

    class_weights_grad = Tensor(Shape{num_classes, feature_dim}, Data_Type::FLOAT32, execution_target);
    class_weights_grad.zero();
    class_biases_grad = Tensor(Shape{1, num_classes}, Data_Type::FLOAT32, execution_target);
    class_biases_grad.zero();

    if (init_params)
    {
        std::random_device rd;
        std::mt19937 gen(rd());
        const float stddev = std::sqrt(1.0f / static_cast<float>(feature_dim));
        std::normal_distribution<float> dist(0.0f, stddev);
        std::vector<float> cw_init(static_cast<size_t>(num_classes) * feature_dim);
        for (float &v : cw_init)
        {
            v = dist(gen);
        }
        class_weights = Tensor(Shape{num_classes, feature_dim}, std::move(cw_init), execution_target);
        class_biases = Tensor(Shape{1, num_classes}, Data_Type::FLOAT32, execution_target);
        class_biases.zero();
    }
}

void Csra_Head_Layer::ensureOnesB(size_t batch_size)
{
    if (cached_ones_b_size == batch_size && !ones_b.isEmpty() && ones_b.getExecutionTarget() == execution_target)
    {
        return;
    }
    ones_b = Tensor(Shape{1, batch_size}, std::vector<float>(batch_size, 1.0f), execution_target);
    cached_ones_b_size = batch_size;
}

Tensor Csra_Head_Layer::forward(const Tensor &_input_tensor)
{
    layer_internal::validateForwardInput(_input_tensor, execution_target, "Csra_Head_Layer::forward");
    const Shape &sh = _input_tensor.getShape();
    if (sh.getRank() != 2 || sh[0] == 0 || sh[1] != expected_input_cols)
    {
        throw std::invalid_argument(std::format(
            "Csra_Head_Layer::forward: Expected shape [B>0, {}], got {}",
            expected_input_cols, sh.toString()));
    }

    const size_t b = sh[0];
    const size_t k = num_classes;
    const size_t num_scales = scale_heights.size();

    input_tensor = _input_tensor;
    last_forward_lambda = lambda_csra;

    if (_input_tensor.getDataType() != Data_Type::FLOAT32)
    {
        _input_tensor.to(Data_Type::FLOAT32, input_fp32_scratch);
    }
    else
    {
        input_fp32_scratch = _input_tensor;
    }

    Tensor rem = input_fp32_scratch;
    for (size_t s = 0; s < num_scales; ++s)
    {
        const uint32_t hs = scale_heights[s];
        const uint32_t ws = scale_widths[s];
        const size_t c = scale_channels[s];
        const size_t ns = static_cast<size_t>(hs) * ws;
        const size_t s_cols = ns * c;

        if (s + 1 == num_scales)
        {
            scale_caches[s].p_s = rem;
        }
        else
        {
            Tensor next_rem(execution_target);
            rem.splitColumns(s_cols, scale_caches[s].p_s, next_rem);
            rem = std::move(next_rem);
        }

        Scale_Scratch &sc = scale_caches[s];
        ops::vision::globalAvgPool2d(sc.p_s, sc.gap_out, hs, ws, static_cast<uint32_t>(c));
        sc.gap_out.mulScalar(static_cast<float>(k), sc.gap_k);
        ops::vision::globalAvgPool2dBackward(sc.gap_k, sc.gap_bc, 1u, static_cast<uint32_t>(k), static_cast<uint32_t>(c));

        if (last_forward_lambda > 0.0f)
        {
            Tensor p_2d = sc.p_s.view(Shape{b * ns, c});
            Tensor s_flat = score_linears[s]->forward(p_2d);
            Tensor s_bk_n = s_flat.view(Shape{b, ns, k}).permute({0, 2, 1}).contiguous().view(Shape{b * k, ns});

            ops::activation::softmax(s_bk_n, sc.A1);
            s_bk_n.mulScalar(TEMPERATURE_HIGH, sc.S_t2);
            ops::activation::softmax(sc.S_t2, sc.A2);
            sc.A1.add(sc.A2, sc.A_sum);
            sc.A_sum.mulScalar(0.5f, sc.A_mean);

            sc.A_mean.view(Shape{b, k, ns}).matmul(sc.p_s.view(Shape{b, ns, c}), sc.a_out);
            sc.a_out.view(Shape{b, k * c}).mulScalar(last_forward_lambda, sc.a_scaled);
            sc.gap_bc.add(sc.a_scaled, sc.u_s);
        }
        else
        {
            sc.u_s = sc.gap_bc;
        }
    }

    if (num_scales == 1)
    {
        u_cat_scratch = scale_caches[0].u_s.view(Shape{b * k, scale_channels[0]});
    }
    else
    {
        u_cat_scratch = scale_caches[0].u_s.view(Shape{b * k, scale_channels[0]});
        for (size_t s = 1; s < num_scales; ++s)
        {
            Tensor next_cat(execution_target);
            u_cat_scratch.concatenateColumns(scale_caches[s].u_s.view(Shape{b * k, scale_channels[s]}), next_cat);
            u_cat_scratch = std::move(next_cat);
        }
    }

    u_drop_scratch = dropout->forward(u_cat_scratch.view(Shape{b, k * feature_dim}));

    u_drop_scratch.view(Shape{b, k, feature_dim}).hadamardMul(class_weights.view(Shape{1, k, feature_dim}), prod_scratch);
    prod_scratch.view(Shape{b * k, feature_dim}).matmul(ones_d, logits_col_scratch);
    logits_col_scratch.view(Shape{b, k}).add(class_biases, output_tensor);

    is_forward_completed = true;
    return output_tensor;
}

Tensor Csra_Head_Layer::backward(const Tensor &_output_gradient)
{
    layer_internal::validateBackwardInput(
        is_forward_completed, output_tensor, _output_gradient, execution_target,
        "Csra_Head_Layer::backward", "Backward called before forward",
        "Csra_Head_Layer::backward: Output gradient shape mismatch",
        Log_Feature::BACKWARD_PROPAGATION);

    const size_t b = input_tensor.getShape()[0];
    const size_t k = num_classes;
    const size_t num_scales = scale_heights.size();

    if (_output_gradient.getDataType() != Data_Type::FLOAT32)
    {
        _output_gradient.to(Data_Type::FLOAT32, dz_fp32_scratch);
    }
    else
    {
        dz_fp32_scratch = _output_gradient;
    }

    ensureOnesB(b);

    dz_fp32_scratch.view(Shape{b * k, 1}).matmul(ones_d_row, dz_bk_d_scratch);
    Tensor dz_3d = dz_bk_d_scratch.view(Shape{b, k, feature_dim});

    if (is_trainable)
    {
        ones_b.matmul(dz_fp32_scratch, step_db_scratch);
        if (is_accumulated)
        {
            class_biases_grad.add(step_db_scratch, class_biases_grad);
        }
        else
        {
            step_db_scratch.mulScalar(1.0f, class_biases_grad);
        }

        dz_3d.hadamardMul(u_drop_scratch.view(Shape{b, k, feature_dim}), dw_batch_scratch);
        ones_b.matmul(dw_batch_scratch.view(Shape{b, k * feature_dim}), step_dw_flat_scratch);
        Tensor step_dw = step_dw_flat_scratch.view(Shape{k, feature_dim});
        if (is_accumulated)
        {
            class_weights_grad.add(step_dw, class_weights_grad);
        }
        else
        {
            step_dw.mulScalar(1.0f, class_weights_grad);
        }
    }

    dz_3d.hadamardMul(class_weights.view(Shape{1, k, feature_dim}), du_drop_3d_scratch);
    Tensor du_cat_b_kd = dropout->backward(du_drop_3d_scratch.view(Shape{b, k * feature_dim}));
    Tensor rem_du = du_cat_b_kd.view(Shape{b * k, feature_dim});

    for (size_t s = 0; s < num_scales; ++s)
    {
        Scale_Scratch &sc = scale_caches[s];
        const uint32_t hs = scale_heights[s];
        const uint32_t ws = scale_widths[s];
        const size_t c = scale_channels[s];
        const size_t ns = static_cast<size_t>(hs) * ws;

        Tensor du_s(execution_target);
        if (s + 1 == num_scales)
        {
            du_s = rem_du;
        }
        else
        {
            Tensor next_rem_du(execution_target);
            rem_du.splitColumns(c, du_s, next_rem_du);
            rem_du = std::move(next_rem_du);
        }

        ops::vision::globalAvgPool2d(du_s.view(Shape{b, k * c}), sc.d_gap_avg, 1u, static_cast<uint32_t>(k), static_cast<uint32_t>(c));
        sc.d_gap_avg.mulScalar(static_cast<float>(k), sc.d_gap);
        ops::vision::globalAvgPool2dBackward(sc.d_gap, sc.dP_gap, hs, ws, static_cast<uint32_t>(c));

        if (last_forward_lambda > 0.0f)
        {
            du_s.view(Shape{b, k, c}).mulScalar(last_forward_lambda, sc.da_scaled);

            sc.p_s.view(Shape{b, ns, c}).permute({0, 2, 1}).contiguous(sc.p_t);
            sc.da_scaled.matmul(sc.p_t, sc.dA);

            sc.A_mean.view(Shape{b, k, ns}).permute({0, 2, 1}).contiguous(sc.a_t);
            sc.a_t.matmul(sc.da_scaled, sc.dP_attn);

            sc.dA.view(Shape{b * k, ns}).mulScalar(0.5f, sc.dA_half);
            ops::activation::softmaxBackward(sc.A1, sc.dA_half, sc.dS1);
            ops::activation::softmaxBackward(sc.A2, sc.dA_half, sc.dS2_raw);
            sc.dS2_raw.mulScalar(TEMPERATURE_HIGH, sc.dS2);
            sc.dS1.add(sc.dS2, sc.dS_bk_n);

            sc.dS_bk_n.view(Shape{b, k, ns}).permute({0, 2, 1}).contiguous(sc.dS_b_nk);
            Tensor dP_score = score_linears[s]->backward(sc.dS_b_nk.view(Shape{b * ns, k}));

            sc.dP_gap.add(sc.dP_attn.view(Shape{b, ns * c}), sc.dP_sum1);
            sc.dP_sum1.add(dP_score.view(Shape{b, ns * c}), sc.dP_total);
        }
        else
        {
            sc.dP_total = sc.dP_gap;
        }
    }

    if (num_scales == 1)
    {
        dx_fp32_scratch = scale_caches[0].dP_total;
    }
    else
    {
        dx_fp32_scratch = scale_caches[0].dP_total;
        for (size_t s = 1; s < num_scales; ++s)
        {
            Tensor next_dx(execution_target);
            dx_fp32_scratch.concatenateColumns(scale_caches[s].dP_total, next_dx);
            dx_fp32_scratch = std::move(next_dx);
        }
    }

    if (input_tensor.getDataType() == Data_Type::FLOAT16)
    {
        dx_fp32_scratch.to(Data_Type::FLOAT16, input_gradient_tensor);
    }
    else
    {
        input_gradient_tensor = dx_fp32_scratch;
    }

    return input_gradient_tensor;
}

std::unique_ptr<ILayer> Csra_Head_Layer::clone() const
{
    auto cloned = std::make_unique<Csra_Head_Layer>(
        scale_channels, num_classes, scale_heights, scale_widths,
        lambda_csra, dropout_rate, execution_target, data_type);

    for (size_t s = 0; s < score_linears.size(); ++s)
    {
        auto base = score_linears[s]->clone();
        cloned->score_linears[s].reset(static_cast<Linear_Layer *>(base.release()));
    }
    if (dropout)
    {
        auto base = dropout->clone();
        cloned->dropout.reset(static_cast<Dropout_Layer *>(base.release()));
    }
    cloned->class_weights = class_weights.clone();
    cloned->class_weights_grad = class_weights_grad.clone();
    cloned->class_biases = class_biases.clone();
    cloned->class_biases_grad = class_biases_grad.clone();
    cloned->setLambdaCsra(lambda_csra);
    copyBaseStateTo(*cloned);
    cloned->setTrainingMode(is_training);
    return cloned;
}

void Csra_Head_Layer::resetGradient()
{
    is_forward_completed = false;
    Tensor *tensors[] = {
        &input_tensor, &output_tensor, &input_gradient_tensor,
        &input_fp32_scratch, &u_cat_scratch, &u_drop_scratch, &prod_scratch, &logits_col_scratch,
        &dz_fp32_scratch, &step_db_scratch, &dz_bk_d_scratch, &dw_batch_scratch,
        &step_dw_flat_scratch, &du_drop_3d_scratch, &dx_fp32_scratch
    };
    for (Tensor *t : tensors)
    {
        *t = Tensor(0, 0, execution_target);
    }
    for (auto &sc : scale_caches)
    {
        sc = Scale_Scratch(execution_target);
    }
    for (auto &sl : score_linears)
    {
        if (sl) sl->resetGradient();
    }
    if (dropout) dropout->resetGradient();
}

void Csra_Head_Layer::resetGradients()
{
    resetGradient();
    class_weights_grad.zero();
    class_biases_grad.zero();
    for (auto &sl : score_linears)
    {
        if (sl) sl->resetGradients();
    }
}

void Csra_Head_Layer::prepareInference()
{
    for (auto &sl : score_linears)
    {
        if (sl) sl->prepareInference();
    }
}

void Csra_Head_Layer::snapshotNonTrainableState(std::vector<std::vector<float>> &_out) const
{
    for (const auto &sl : score_linears)
    {
        if (sl) sl->snapshotNonTrainableState(_out);
    }
}

void Csra_Head_Layer::restoreNonTrainableState(const std::vector<std::vector<float>> &_in, size_t &_cursor)
{
    for (auto &sl : score_linears)
    {
        if (sl) sl->restoreNonTrainableState(_in, _cursor);
    }
}

void Csra_Head_Layer::saveConfiguration(std::ofstream &_output_file_stream) const
{
    const uint32_t num_scales_u32 = static_cast<uint32_t>(scale_heights.size());
    layer_internal::writePods(
        _output_file_stream,
        "Csra_Head_Layer::saveConfiguration",
        "Failed writing configuration header",
        num_classes,
        num_scales_u32,
        lambda_csra,
        dropout_rate,
        data_type);
    _output_file_stream.write(
        reinterpret_cast<const char *>(scale_channels.data()),
        static_cast<std::streamsize>(num_scales_u32 * sizeof(uint32_t)));
    _output_file_stream.write(
        reinterpret_cast<const char *>(scale_heights.data()),
        static_cast<std::streamsize>(num_scales_u32 * sizeof(uint32_t)));
    _output_file_stream.write(
        reinterpret_cast<const char *>(scale_widths.data()),
        static_cast<std::streamsize>(num_scales_u32 * sizeof(uint32_t)));
    if (!_output_file_stream.good())
    {
        throw std::runtime_error("Csra_Head_Layer::saveConfiguration: Failed writing scale dimensions");
    }
}

void Csra_Head_Layer::saveInference(std::ofstream &_output_file_stream) const
{
    layer_internal::requireOutStream(_output_file_stream, "Csra_Head_Layer::saveInference");
    class_weights.saveTensor(_output_file_stream);
    class_biases.saveTensor(_output_file_stream);
    for (const auto &sl : score_linears)
    {
        sl->saveInference(_output_file_stream);
    }
}

void Csra_Head_Layer::loadInference(std::ifstream &_input_file_stream)
{
    layer_internal::requireInStream(_input_file_stream, "Csra_Head_Layer::loadInference");
    Tensor loaded_w = Tensor::loadTensor(_input_file_stream, execution_target);
    Tensor loaded_b = Tensor::loadTensor(_input_file_stream, execution_target);
    if (loaded_w.getShape() != Shape{num_classes, feature_dim} ||
        loaded_b.getShape() != Shape{1, num_classes})
    {
        throw std::runtime_error("Csra_Head_Layer::loadInference: Corrupted class_weights or class_biases shape");
    }
    class_weights = (loaded_w.getDataType() == Data_Type::FLOAT32) ? std::move(loaded_w) : loaded_w.to(Data_Type::FLOAT32);
    class_biases = (loaded_b.getDataType() == Data_Type::FLOAT32) ? std::move(loaded_b) : loaded_b.to(Data_Type::FLOAT32);
    for (auto &sl : score_linears)
    {
        sl->loadInference(_input_file_stream);
    }
    is_forward_completed = false;
}

void Csra_Head_Layer::saveCheckpoint(std::ofstream &_output_file_stream) const
{
    layer_internal::requireOutStream(_output_file_stream, "Csra_Head_Layer::saveCheckpoint");
    class_weights.saveTensor(_output_file_stream);
    class_biases.saveTensor(_output_file_stream);
    for (const auto &sl : score_linears)
    {
        sl->saveCheckpoint(_output_file_stream);
    }
}

void Csra_Head_Layer::loadCheckpoint(std::ifstream &_input_file_stream)
{
    layer_internal::requireInStream(_input_file_stream, "Csra_Head_Layer::loadCheckpoint");
    Tensor loaded_w = Tensor::loadTensor(_input_file_stream, execution_target);
    Tensor loaded_b = Tensor::loadTensor(_input_file_stream, execution_target);
    if (loaded_w.getShape() != Shape{num_classes, feature_dim} ||
        loaded_b.getShape() != Shape{1, num_classes})
    {
        throw std::runtime_error("Csra_Head_Layer::loadCheckpoint: Corrupted class_weights or class_biases shape");
    }
    class_weights = (loaded_w.getDataType() == Data_Type::FLOAT32) ? std::move(loaded_w) : loaded_w.to(Data_Type::FLOAT32);
    class_biases = (loaded_b.getDataType() == Data_Type::FLOAT32) ? std::move(loaded_b) : loaded_b.to(Data_Type::FLOAT32);
    for (auto &sl : score_linears)
    {
        sl->loadCheckpoint(_input_file_stream);
    }
    class_weights_grad.zero();
    class_biases_grad.zero();
    is_forward_completed = false;
}

std::vector<std::pair<Tensor *, Tensor *>> Csra_Head_Layer::getParametersAndGradients()
{
    if (!is_trainable)
    {
        return {};
    }
    std::vector<std::pair<Tensor *, Tensor *>> params;
    params.emplace_back(&class_weights, &class_weights_grad);
    params.emplace_back(&class_biases, &class_biases_grad);
    for (auto &sl : score_linears)
    {
        auto sl_params = sl->getParametersAndGradients();
        params.insert(params.end(), sl_params.begin(), sl_params.end());
    }
    return params;
}

std::vector<Tensor *> Csra_Head_Layer::getStateTensors()
{
    std::vector<Tensor *> state;
    for (auto &sl : score_linears)
    {
        if (sl)
        {
            auto ls = sl->getStateTensors();
            state.insert(state.end(), ls.begin(), ls.end());
        }
    }
    return state;
}

std::vector<const Tensor *> Csra_Head_Layer::getNoDecayParameters() const
{
    std::vector<const Tensor *> no_decay;
    no_decay.push_back(&class_biases);
    for (const auto &sl : score_linears)
    {
        auto nd = sl->getNoDecayParameters();
        no_decay.insert(no_decay.end(), nd.begin(), nd.end());
    }
    return no_decay;
}

void Csra_Head_Layer::setExecutionTarget(Execution_Target _new_execution_target)
{
    if (execution_target == _new_execution_target)
    {
        return;
    }
    logChangeExecutionTarget(_new_execution_target);
    execution_target = _new_execution_target;

    layer_internal::moveTensorsToTarget(
        _new_execution_target,
        class_weights, class_weights_grad, class_biases, class_biases_grad,
        ones_d, ones_d_row, ones_b,
        input_tensor, output_tensor, input_gradient_tensor,
        input_fp32_scratch, u_cat_scratch, u_drop_scratch, prod_scratch, logits_col_scratch,
        dz_fp32_scratch, step_db_scratch, dz_bk_d_scratch, dw_batch_scratch,
        step_dw_flat_scratch, du_drop_3d_scratch, dx_fp32_scratch);

    for (auto &sc : scale_caches)
    {
        sc.setTarget(_new_execution_target);
    }
    for (auto &sl : score_linears)
    {
        if (sl) sl->setExecutionTarget(_new_execution_target);
    }
    if (dropout) dropout->setExecutionTarget(_new_execution_target);
}

void Csra_Head_Layer::setMixedPrecision(bool _enable) noexcept
{
    ILayer::setMixedPrecision(_enable);
}

void Csra_Head_Layer::setTrainingMode(bool _is_training)
{
    is_training = _is_training;
    ILayer::setTrainingMode(_is_training);
    for (auto &sl : score_linears)
    {
        if (sl) sl->setTrainingMode(_is_training);
    }
    if (dropout) dropout->setTrainingMode(_is_training);
}

void Csra_Head_Layer::setAccumulated(bool _is_accumulated) noexcept
{
    ILayer::setAccumulated(_is_accumulated);
    for (auto &sl : score_linears)
    {
        if (sl) sl->setAccumulated(_is_accumulated);
    }
    if (dropout) dropout->setAccumulated(_is_accumulated);
}

void Csra_Head_Layer::setTrainable(bool _is_trainable) noexcept
{
    ILayer::setTrainable(_is_trainable);
    for (auto &sl : score_linears)
    {
        if (sl) sl->setTrainable(_is_trainable);
    }
}

void Csra_Head_Layer::invalidateWeightCache() noexcept
{
    for (auto &sl : score_linears)
    {
        if (sl) sl->invalidateWeightCache();
    }
}
