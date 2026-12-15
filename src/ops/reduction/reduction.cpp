#include "ops/reduction/reduction.h"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <limits>
#include <memory>
#include <vector>

#include "engine/execution_engine.h"
#include "engine/vulkan_network.h"
#include "math/gpu_tensor_impl.h"

namespace ops::reduction
{

double sumOfSquares(const Tensor &tensor)
{
    const Tensor *ptr = &tensor;
    return sumOfSquares(std::span<const Tensor *const>(&ptr, 1));
}

double sumOfSquares(std::span<const Tensor *const> tensors)
{
    bool has_non_empty = false;
    bool any_gpu = false;
    bool all_gpu = true;

    for (const Tensor *t : tensors)
    {
        if (!t || t->isEmpty() || t->getTotalElements() == 0)
        {
            continue;
        }
        has_non_empty = true;
        if (t->getExecutionTarget() == Execution_Target::VULKAN_GPU)
        {
            any_gpu = true;
        }
        else
        {
            all_gpu = false;
        }
    }

    if (!has_non_empty)
    {
        return 0.0;
    }

    auto computeCpuSumSquares = [&]() -> double {
        if (any_gpu && !Execution_Engine::getInstance().getCurrentGraph().getNodes().empty())
        {
            Execution_Engine::getInstance().executeGraph();
        }

        double total_sum_sq = 0.0;
        for (const Tensor *t : tensors)
        {
            if (!t || t->isEmpty() || t->getTotalElements() == 0)
            {
                continue;
            }
            const auto &data = t->getData();
            for (float val : data)
            {
                if (std::isnan(val) || std::isinf(val))
                {
                    return std::numeric_limits<double>::quiet_NaN();
                }
                total_sum_sq += static_cast<double>(val) * static_cast<double>(val);
            }
        }
        return total_sum_sq;
    };

    if (all_gpu)
    {
        struct Grad_Reduce_Entry
        {
            const Gpu_Tensor_Impl *anchor = nullptr;
            std::shared_ptr<gpu::vector> buf;
            uint32_t total_elements = 0;
            uint32_t wg_x = 0;
            uint32_t out_offset = 0;
            bool is_fp16 = false;
        };

        auto &engine = Execution_Engine::getInstance();
        const uint32_t max_wg_x = engine.getContext().getMaxComputeWorkGroupCount()[0];
        const bool fp16_enabled = engine.getContext().isFloat16Enabled();

        std::vector<std::shared_ptr<Gpu_Tensor_Impl>> contig_guards;
        std::vector<Grad_Reduce_Entry> entries;
        entries.reserve(tensors.size());

        bool can_use_gpu = (max_wg_x > 0u);
        uint64_t total_partials_u64 = 0;

        for (const Tensor *t : tensors)
        {
            if (!t || t->isEmpty() || t->getTotalElements() == 0)
            {
                continue;
            }
            const auto *gpu_impl = dynamic_cast<const Gpu_Tensor_Impl *>(t->getImplementation().get());
            if (!gpu_impl)
            {
                can_use_gpu = false;
                break;
            }

            std::shared_ptr<Gpu_Tensor_Impl> contig_self = gpu_impl->ensureContiguousSelf();
            const Gpu_Tensor_Impl *effective = contig_self ? contig_self.get() : gpu_impl;
            if (contig_self)
            {
                contig_guards.push_back(std::move(contig_self));
            }

            const auto &storage = effective->getStorageBuffer();
            const size_t total_elems = effective->getTotalElements();
            const Data_Type dtype = effective->getDataType();
            const bool dtype_supported = (dtype == Data_Type::FLOAT32) || (dtype == Data_Type::FLOAT16 && fp16_enabled);
            if (!storage || storage->isEmpty() || !dtype_supported ||
                storage->getDataType() != dtype ||
                total_elems > static_cast<size_t>(std::numeric_limits<uint32_t>::max()))
            {
                can_use_gpu = false;
                break;
            }

            const uint64_t raw_wg_x = (static_cast<uint64_t>(total_elems) + 255ULL) / 256ULL;
            const uint32_t wg_x = static_cast<uint32_t>(std::min<uint64_t>({raw_wg_x, 256ULL, static_cast<uint64_t>(max_wg_x)}));
            if (wg_x == 0u || total_partials_u64 > static_cast<uint64_t>(std::numeric_limits<uint32_t>::max()) - wg_x)
            {
                can_use_gpu = false;
                break;
            }

            Grad_Reduce_Entry entry;
            entry.anchor = effective;
            entry.buf = storage;
            entry.total_elements = static_cast<uint32_t>(total_elems);
            entry.wg_x = wg_x;
            entry.out_offset = static_cast<uint32_t>(total_partials_u64);
            entry.is_fp16 = (dtype == Data_Type::FLOAT16);
            entries.push_back(std::move(entry));
            total_partials_u64 += wg_x;
        }

        if (can_use_gpu && !entries.empty() && total_partials_u64 > 0ULL)
        {
            const uint32_t total_partials = static_cast<uint32_t>(total_partials_u64);
            auto partials_buf = engine.acquireReusableScratchBuffer(
                Execution_Engine::SCRATCH_GRAD_NORM_PARTIALS,
                static_cast<size_t>(total_partials) * sizeof(float),
                Data_Type::FLOAT32,
                total_partials);

            Tensor sum_sq_tensor(1, 1, Execution_Target::VULKAN_GPU);
            auto *sum_sq_gpu = dynamic_cast<Gpu_Tensor_Impl *>(sum_sq_tensor.getImplementation().get());
            if (partials_buf && sum_sq_gpu && sum_sq_gpu->getStorageBuffer())
            {
                struct Sum_Squares_Push_Constants
                {
                    uint32_t total_elements = 0;
                    uint32_t out_offset = 0;
                };
                struct Sum_Reduce_Constants
                {
                    uint32_t num_partials = 0;
                };

                for (const auto &entry : entries)
                {
                    const Compute_Pipeline pipe = entry.is_fp16
                        ? Compute_Pipeline::SUM_SQUARES_PARTIAL_FP16
                        : Compute_Pipeline::SUM_SQUARES_PARTIAL;
                    Sum_Squares_Push_Constants pc{entry.total_elements, entry.out_offset};
                    entry.anchor->pushToGraph(pipe, {entry.buf, partials_buf}, pc, entry.wg_x, 1, 1, &engine);
                }

                Sum_Reduce_Constants reduce_pc{total_partials};
                entries.front().anchor->pushToGraph(
                    Compute_Pipeline::SUM_REDUCE_FINAL,
                    {partials_buf, sum_sq_gpu->getStorageBuffer()},
                    reduce_pc,
                    1, 1, 1,
                    &engine);

                const float gpu_sum_sq = sum_sq_tensor.getScalar();
                if (std::isfinite(gpu_sum_sq) && gpu_sum_sq >= 0.0f)
                {
                    return static_cast<double>(gpu_sum_sq);
                }
            }
        }
    }

    return computeCpuSumSquares();
}

}
