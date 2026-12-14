#pragma once

#include "math/tensor.h"

class Execution_Engine;

namespace ops::optimizer
{

void emaUpdateInPlace(Tensor &ema,
                      const Tensor &source,
                      float decay,
                      Execution_Engine *engine = nullptr);

}

namespace ops::optim
{
using ops::optimizer::emaUpdateInPlace;
}
