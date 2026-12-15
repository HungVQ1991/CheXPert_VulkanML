#pragma once

#include <cstddef>
#include <cstdint>
#include <memory>
#include <string>

#include "neural_network.h"
#include "math/tensor.h"

namespace chexlocalize {

class CheXpert_Classifier {
public:
    static constexpr size_t DEFAULT_FEATURE_LAYER_INDEX = 0;

    static std::unique_ptr<Neural_Network> buildModel(
        Execution_Target target = Tensor::getDefaultExecutionTarget(),
        uint32_t input_channels = 2,
        uint32_t input_height = 320,
        uint32_t input_width = 320,
        float lambda_gmp = 0.2f,
        float dropout_rate = 0.30f
    );

    static std::unique_ptr<Neural_Network> buildCsraModel(
        Execution_Target target = Tensor::getDefaultExecutionTarget(),
        uint32_t input_channels = 2,
        uint32_t input_height = 320,
        uint32_t input_width = 320,
        float lambda_csra = 0.5f,
        float dropout_rate = 0.30f
    );

    static bool loadWeights(
        Neural_Network& network,
        const std::string& weights_path,
        Execution_Target target = Tensor::getDefaultExecutionTarget()
    );

    static void saveWeights(
        const Neural_Network& network,
        const std::string& weights_path
    );
};

}
