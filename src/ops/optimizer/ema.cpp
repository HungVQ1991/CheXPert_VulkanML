#include "ops/optimizer/ema.h"

#include <cmath>
#include <cstdint>
#include <limits>
#include <memory>
#include <stdexcept>
#include <vector>

#include "engine/execution_engine.h"
#include "engine/vulkan_network.h"
#include "math/cpu_tensor_impl.h"
#include "math/gpu_tensor_impl.h"

namespace ops::optimizer
{

void emaUpdateInPlace(Tensor &ema,
                      const Tensor &source,
                      float decay,
                      Execution_Engine *engine_ptr)
{
    auto ema_impl = ema.getImplementation();
    auto src_impl = source.getImplementation();
    if (!ema_impl || !src_impl)
    {
        throw std::invalid_argument("ops::optimizer::emaUpdateInPlace: Null tensor implementation");
    }

    if (ema.getExecutionTarget() != source.getExecutionTarget())
    {
        throw std::invalid_argument("ops::optimizer::emaUpdateInPlace: Execution_Target mismatch");
    }

    if (ema.getDataType() != Data_Type::FLOAT32 || source.getDataType() != Data_Type::FLOAT32)
    {
        throw std::invalid_argument("ops::optimizer::emaUpdateInPlace: Only FLOAT32 tensors are supported");
    }

    if (!std::isfinite(decay) || decay < 0.0f || decay > 1.0f)
    {
        throw std::invalid_argument("ops::optimizer::emaUpdateInPlace: decay must be finite and in [0, 1]");
    }

    ema_impl->validateSameDimensions(*src_impl);

    const size_t total_elements = ema.getTotalElements();
    if (total_elements == 0)
    {
        return;
    }

    if (ema.getExecutionTarget() == Execution_Target::CPU)
    {
        auto &ema_cpu = Cpu_Tensor_Impl::castToCpu(*ema_impl);
        if (!ema_cpu.isContiguous() || ema_cpu.getByteOffset() != 0)
        {
            throw std::invalid_argument("ops::optimizer::emaUpdateInPlace: Non-contiguous target tensor on CPU");
        }

        auto &ema_buf = ema_cpu.getStorageBuffer();
        if (!ema_buf)
        {
            ema_buf = std::make_shared<std::vector<float>>(total_elements, 0.0f);
        }
        else if (ema_buf.use_count() > 1)
        {
            ema_buf = std::make_shared<std::vector<float>>(*ema_buf);
        }
        if (ema_buf->size() < total_elements)
        {
            ema_buf->resize(total_elements, 0.0f);
        }

        const auto &src_vals = source.getData();
        const float one_minus_decay = 1.0f - decay;
        float *dst = ema_buf->data();
        for (size_t i = 0; i < total_elements; ++i)
        {
            dst[i] = decay * dst[i] + one_minus_decay * src_vals[i];
        }
        ema_cpu.getStorageBufferFp16().reset();
        return;
    }

    auto &ema_gpu = Gpu_Tensor_Impl::castToGpu(*ema_impl);
    const auto &src_gpu = Gpu_Tensor_Impl::castToGpu(*src_impl);
    if (!ema_gpu.isContiguous() || ema_gpu.getByteOffset() != 0)
    {
        throw std::invalid_argument("ops::optimizer::emaUpdateInPlace: Non-contiguous target tensor on GPU");
    }

    auto contig_src = src_gpu.ensureContiguousSelf();
    const auto *effective_src = contig_src ? contig_src.get() : &src_gpu;
    if (!ema_gpu.getStorageBuffer() || !effective_src->getStorageBuffer())
    {
        throw std::runtime_error("ops::optimizer::emaUpdateInPlace: Missing GPU storage buffer");
    }

    if (total_elements > std::numeric_limits<uint32_t>::max())
    {
        throw std::overflow_error("ops::optimizer::emaUpdateInPlace: Element count exceeds UINT32_MAX");
    }

    Execution_Engine &engine = engine_ptr ? *engine_ptr : Execution_Engine::getInstance();
    const uint32_t total_u32 = static_cast<uint32_t>(total_elements);
    auto [wg_x, wg_y] = engine.getContext().compute2DWorkgroupGrid((total_elements + 255ull) / 256ull);

    struct Ema_Constants
    {
        uint32_t total_elements;
        float decay;
    } pc{total_u32, decay};

    ema_gpu.pushToGraph(
        Compute_Pipeline::EMA_UPDATE,
        {effective_src->getStorageBuffer(), ema_gpu.getStorageBuffer()},
        pc,
        wg_x,
        wg_y,
        1,
        &engine);
    ema_gpu.clearHostCache();
    ema_gpu.invalidateFp16Cache();
}

}
