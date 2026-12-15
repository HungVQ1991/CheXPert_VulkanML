#include "chexlocalize/chexpert_classifier.h"

#include <cmath>
#include <filesystem>
#include <fstream>
#include <stdexcept>

#include "layer/batch_norm_layer.h"
#include "layer/csra_head_layer.h"
#include "layer/dropout.h"
#include "layer/gelu.h"
#include "layer/linear_layer.h"
#include "layer/multi_scale_resnet18_balanced_layer.h"

namespace chexlocalize {

std::unique_ptr<Neural_Network> CheXpert_Classifier::buildModel(
    Execution_Target target,
    uint32_t input_channels,
    uint32_t input_height,
    uint32_t input_width,
    float lambda_gmp,
    float dropout_rate)
{
    if (input_channels == 0 || input_height == 0 || input_width == 0)
    {
        throw std::invalid_argument("CheXpert_Classifier::buildModel: input dimensions must be > 0");
    }
    if (!std::isfinite(dropout_rate) || dropout_rate < 0.0f || dropout_rate >= 1.0f)
    {
        throw std::invalid_argument("CheXpert_Classifier::buildModel: dropout_rate must be finite and in [0, 1)");
    }

    auto net = std::make_unique<Neural_Network>(target);
    auto backbone = std::make_unique<Multi_Scale_ResNet18_Balanced_Layer>(
        input_height, input_width, input_channels, target, true);
    if (std::isfinite(lambda_gmp) && lambda_gmp > 0.0f)
    {
        backbone->setLambdaGmp(lambda_gmp);
    }
    net->addLayer(std::move(backbone));
    net->addLayer<Linear_Layer>(560, 256, target);
    net->addLayer<Batch_Norm_Layer>(256, 1e-5f, 0.1f, target);
    net->addLayer<Gelu_Layer>(target);
    net->addLayer<Dropout_Layer>(dropout_rate, target);
    net->addLayer<Linear_Layer>(256, 10, target);
    return net;
}

std::unique_ptr<Neural_Network> CheXpert_Classifier::buildCsraModel(
    Execution_Target target,
    uint32_t input_channels,
    uint32_t input_height,
    uint32_t input_width,
    float lambda_csra,
    float dropout_rate)
{
    if (input_channels == 0 || input_height == 0 || input_width == 0)
    {
        throw std::invalid_argument("CheXpert_Classifier::buildCsraModel: input dimensions must be > 0");
    }
    if (!std::isfinite(lambda_csra) || lambda_csra < 0.0f)
    {
        throw std::invalid_argument("CheXpert_Classifier::buildCsraModel: lambda_csra must be finite and >= 0");
    }
    if (!std::isfinite(dropout_rate) || dropout_rate < 0.0f || dropout_rate >= 1.0f)
    {
        throw std::invalid_argument("CheXpert_Classifier::buildCsraModel: dropout_rate must be finite and in [0, 1)");
    }

    auto net = std::make_unique<Neural_Network>(target);
    auto backbone = std::make_unique<Multi_Scale_ResNet18_Balanced_Layer>(
        input_height, input_width, input_channels, target, true, true);
    const std::vector<uint32_t> scale_channels = {
        Multi_Scale_ResNet18_Balanced_Layer::STAGE2_CHANNELS,
        Multi_Scale_ResNet18_Balanced_Layer::STAGE3_CHANNELS,
        Multi_Scale_ResNet18_Balanced_Layer::STAGE4_CHANNELS};
    const std::vector<uint32_t> scale_heights = {
        backbone->getStage2Height(),
        backbone->getStage3Height(),
        backbone->getStage4Height()};
    const std::vector<uint32_t> scale_widths = {
        backbone->getStage2Width(),
        backbone->getStage3Width(),
        backbone->getStage4Width()};
    net->addLayer(std::move(backbone));
    net->addLayer<Csra_Head_Layer>(
        scale_channels, 10u, scale_heights, scale_widths, lambda_csra, dropout_rate, target, Data_Type::FLOAT32);
    return net;
}

bool CheXpert_Classifier::loadWeights(
    Neural_Network& network,
    const std::string& weights_path,
    Execution_Target target)
{
    std::error_code ec;
    if (weights_path.empty() || !std::filesystem::is_regular_file(weights_path, ec) || ec)
    {
        return false;
    }

    char magic[4] = {};
    {
        std::ifstream file_stream(weights_path, std::ios::binary);
        if (!file_stream.is_open())
        {
            return false;
        }
        file_stream.read(magic, sizeof(magic));
        if (!file_stream.good())
        {
            return false;
        }
    }

    try
    {
        if (magic[0] == 'N' && magic[1] == 'N' && magic[2] == 'C' && magic[3] == 'K')
        {
            network.setExecutionTarget(target);
            network.loadTrainingCheckpoint(weights_path, 0);
            network.setExecutionTarget(target);
            network.setTrainingMode(false);
            return true;
        }
        if (magic[0] == 'N' && magic[1] == 'N' && magic[2] == 'I' && magic[3] == '1')
        {
            network.loadInference(weights_path, target);
            network.setTrainingMode(false);
            return true;
        }
    }
    catch (...)
    {
        return false;
    }

    return false;
}

void CheXpert_Classifier::saveWeights(
    const Neural_Network& network,
    const std::string& weights_path)
{
    if (weights_path.empty())
    {
        throw std::invalid_argument("CheXpert_Classifier::saveWeights: weights_path must not be empty");
    }
    const auto parent = std::filesystem::path(weights_path).parent_path();
    if (!parent.empty())
    {
        std::filesystem::create_directories(parent);
    }
    network.saveInference(weights_path);
}

}
