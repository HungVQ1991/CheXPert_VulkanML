#pragma once

#include <span>

#include "math/tensor.h"

namespace ops::reduction
{

double sumOfSquares(const Tensor &tensor);

double sumOfSquares(std::span<const Tensor *const> tensors);

}
