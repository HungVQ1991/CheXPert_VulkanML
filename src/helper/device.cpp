#include "helper/device.h"

#include <atomic>
#include <vulkan/vulkan.h>

#include "engine/async_data_pipeline.h"
#include "engine/execution_engine.h"
#include "engine/vulkan_context.h"

namespace
{
std::atomic<uint32_t> g_scoped_profiler_depth{0};
}

namespace device
{

void configureInit(const Device_Init_Options &_options)
{
    Vulkan_Init_Options vk_opts;
    vk_opts.preferred_device_type = _options.preferred_device_type;
    vk_opts.preferred_device_index = _options.preferred_device_index;
    vk_opts.staging_pool_mb = _options.staging_pool_mb;
    vk_opts.enable_timeline_semaphore = _options.enable_timeline_semaphore;
    vk_opts.enable_push_descriptor = _options.enable_push_descriptor;
    vk_opts.enable_pipeline_cache = _options.enable_pipeline_cache;
    vk_opts.pipeline_cache_path = _options.pipeline_cache_path;
    Vulkan_Context::setInitOptions(vk_opts);
}

Device_Init_Options getInitOptions()
{
    const Vulkan_Init_Options vk_opts = Vulkan_Context::getInitOptions();
    Device_Init_Options out;
    out.preferred_device_type = vk_opts.preferred_device_type;
    out.preferred_device_index = vk_opts.preferred_device_index;
    out.staging_pool_mb = vk_opts.staging_pool_mb;
    out.enable_timeline_semaphore = vk_opts.enable_timeline_semaphore;
    out.enable_push_descriptor = vk_opts.enable_push_descriptor;
    out.enable_pipeline_cache = vk_opts.enable_pipeline_cache;
    out.pipeline_cache_path = vk_opts.pipeline_cache_path;
    return out;
}

bool isGpuAvailable() noexcept
{
    try
    {
        return !queryInfo().device_name.empty();
    }
    catch (...)
    {
        return false;
    }
}

bool isFloat16Supported()
{
    return Execution_Engine::getInstance().getContext().isFloat16Supported();
}

bool isCooperativeMatrixSupported()
{
    return Execution_Engine::getInstance().isCooperativeMatrixSupported();
}

bool isTimestampQuerySupported()
{
    return Execution_Engine::getInstance().isTimestampQuerySupported();
}

Device_Info queryInfo()
{
    Execution_Engine &engine = Execution_Engine::getInstance();
    Vulkan_Context &ctx = engine.getContext();

    Device_Info out;
    if (ctx.getPhysicalDevice() != VK_NULL_HANDLE)
    {
        VkPhysicalDeviceProperties props{};
        vkGetPhysicalDeviceProperties(ctx.getPhysicalDevice(), &props);
        out.device_name = props.deviceName;
    }
    out.fp16_supported = ctx.isFloat16Supported();
    out.cooperative_matrix_supported = engine.isCooperativeMatrixSupported();
    out.timestamp_query_supported = engine.isTimestampQuerySupported();
    const Allocator_Stats vram_stats = ctx.getAllocator().getStats();
    out.allocated_vram_bytes = vram_stats.total_allocated_bytes;
    out.used_vram_bytes = vram_stats.total_used_bytes;
    out.free_vram_bytes = vram_stats.total_free_bytes;
    out.vram_chunk_count = vram_stats.active_chunk_count;
    out.active_vram_chunk_count = vram_stats.active_chunk_count;
    out.empty_vram_chunk_count = vram_stats.empty_chunk_count;
    out.cached_graph_template_count = engine.getCachedGraphTemplates().size();
    return out;
}

void applyExecutionOptions(const Model_Execution_Options &_options, bool _allow_static_graph)
{
    Execution_Engine &engine = Execution_Engine::getInstance();
    Vulkan_Context &ctx = engine.getContext();

    const bool needs_fp16 = _options.fp16.value_or(false) || _options.cooperative_matrix.value_or(false);
    if (needs_fp16 && ctx.isFloat16Supported() && !ctx.isFloat16Enabled())
    {
        ctx.setFloat16Enabled(true);
    }

    if (_options.cooperative_matrix.has_value())
    {
        const bool desired = *_options.cooperative_matrix && engine.isCooperativeMatrixSupported();
        if (engine.isCooperativeMatrixEnabled() != desired)
        {
            engine.setCooperativeMatrixEnabled(desired);
        }
    }

    if (_allow_static_graph && _options.static_graph.has_value())
    {
        if (engine.isStaticGraphEnabled() != *_options.static_graph)
        {
            engine.enableStaticGraph(*_options.static_graph);
        }
    }

    if (_options.single_submit.has_value())
    {
        if (engine.isSingleSubmitEnabled() != *_options.single_submit)
        {
            engine.setSingleSubmitEnabled(*_options.single_submit);
        }
    }

    if (_options.fused_gemm_adam.has_value())
    {
        if (engine.isFusedGemmAdamEnabled() != *_options.fused_gemm_adam)
        {
            engine.enableFusedGemmAdam(*_options.fused_gemm_adam);
        }
    }

    if (_options.gpu_profiling.has_value() && g_scoped_profiler_depth.load(std::memory_order_acquire) == 0)
    {
        const bool desired = *_options.gpu_profiling && engine.isTimestampQuerySupported();
        if (engine.isGpuProfilingEnabled() != desired)
        {
            engine.setGpuProfilingEnabled(desired);
        }
    }
}

bool isCooperativeMatrixOptionEnabled(const Model_Execution_Options &_options, bool _is_gpu) noexcept
{
    if (!_is_gpu || !isCooperativeMatrixSupported())
    {
        return false;
    }
    if (_options.cooperative_matrix.has_value())
    {
        return *_options.cooperative_matrix;
    }
    return Execution_Engine::getInstance().isCooperativeMatrixEnabled();
}

bool isStaticGraphOptionEnabled(const Model_Execution_Options &_options, bool _is_gpu) noexcept
{
    if (!_is_gpu)
    {
        return false;
    }
    if (_options.static_graph.has_value())
    {
        return *_options.static_graph;
    }
    return Execution_Engine::getInstance().isStaticGraphEnabled();
}

bool isSingleSubmitOptionEnabled(const Model_Execution_Options &_options, bool _is_gpu) noexcept
{
    if (!_is_gpu)
    {
        return false;
    }
    if (_options.single_submit.has_value())
    {
        return *_options.single_submit;
    }
    return Execution_Engine::getInstance().isSingleSubmitEnabled();
}

bool isFusedGemmAdamOptionEnabled(const Model_Execution_Options &_options, bool _is_gpu) noexcept
{
    if (!_is_gpu)
    {
        return false;
    }
    if (_options.fused_gemm_adam.has_value())
    {
        return *_options.fused_gemm_adam;
    }
    return Execution_Engine::getInstance().isFusedGemmAdamEnabled();
}

bool isGpuProfilingOptionEnabled(const Model_Execution_Options &_options, bool _is_gpu) noexcept
{
    if (!_is_gpu || !isTimestampQuerySupported())
    {
        return false;
    }
    if (_options.gpu_profiling.has_value())
    {
        return *_options.gpu_profiling;
    }
    return Execution_Engine::getInstance().isGpuProfilingEnabled();
}

void executeGraph()
{
    Execution_Engine::getInstance().executeGraph();
}

void executeGraph(Sync_Handle _sync_handle)
{
    VkFence external_fence = reinterpret_cast<VkFence>(static_cast<uintptr_t>(_sync_handle.raw));
    Execution_Engine::getInstance().executeGraph(external_fence);
}

void executePendingTransfers()
{
    Execution_Engine::getInstance().getContext().executePendingTransfers();
}

void waitIdle()
{
    Execution_Engine::getInstance().waitIdle();
}

void synchronize()
{
    Execution_Engine &engine = Execution_Engine::getInstance();
    Vulkan_Context &ctx = engine.getContext();
    if (!engine.getCurrentGraph().getNodes().empty() || ctx.hasPendingTransfers())
    {
        engine.executeGraph();
    }
    engine.waitIdle();
}

void invalidateStaticGraph()
{
    Execution_Engine::getInstance().invalidateStaticGraph();
}

void invalidateGraphCache()
{
    Execution_Engine::getInstance().invalidateGraphCache();
}

void collectGarbage(bool reclaim_empty_vram)
{
    Execution_Engine &engine = Execution_Engine::getInstance();
    engine.waitIdle();
    Vulkan_Context &ctx = engine.getContext();
    for (uint32_t frame = 0; frame < MAX_FRAMES_IN_FLIGHT; ++frame)
    {
        ctx.cleanGarbage(frame);
    }
    if (reclaim_empty_vram)
    {
        ctx.getAllocator().reclaimEmptyChunks(false);
    }
}

uint64_t reclaimEmptyVram(bool keep_one_warm_chunk_per_type)
{
    Execution_Engine &engine = Execution_Engine::getInstance();
    engine.waitIdle();
    return engine.getContext().getAllocator().reclaimEmptyChunks(keep_one_warm_chunk_per_type);
}

void savePipelineCache()
{
    Execution_Engine::getInstance().getPipelineCacheManager().savePipelineCache();
}

void flushGpuProfileResults()
{
    Execution_Engine::getInstance().flushGpuProfileResults();
}

Gpu_Profile_Summary getGpuProfileSummary()
{
    return Execution_Engine::getInstance().getGpuProfileSummary();
}

void resetGpuProfileStats()
{
    Execution_Engine::getInstance().resetGpuProfileStats();
}

std::string formatGpuProfileTable(size_t top_k, size_t batch_divisor)
{
    return Execution_Engine::getInstance().formatGpuProfileTable(top_k, batch_divisor);
}

void logGpuProfileTable(size_t top_k, size_t batch_divisor, Log_Level level, bool print_to_console)
{
    Execution_Engine::getInstance().logGpuProfileTable(top_k, batch_divisor, level, print_to_console);
}

void printGpuProfileTable(size_t top_k, size_t batch_divisor)
{
    Execution_Engine::getInstance().printGpuProfileTable(top_k, batch_divisor);
}

void printGpuProfileTable(std::ostream &os, size_t top_k, size_t batch_divisor)
{
    Execution_Engine::getInstance().printGpuProfileTable(os, top_k, batch_divisor);
}

}

Scoped_Gpu_Profiler::Scoped_Gpu_Profiler(size_t _top_k, size_t _batch_divisor, bool _log_on_exit)
    : top_k(_top_k),
      batch_divisor((_batch_divisor > 0) ? _batch_divisor : 1),
      log_on_exit(_log_on_exit)
{
    if (device::isGpuAvailable() && device::isTimestampQuerySupported())
    {
        Execution_Engine &engine = Execution_Engine::getInstance();
        g_scoped_profiler_depth.fetch_add(1, std::memory_order_acq_rel);
        prev_profiling_enabled = engine.isGpuProfilingEnabled();
        engine.setGpuProfilingEnabled(true);
        engine.resetGpuProfileStats();
        active = true;
    }
}

Scoped_Gpu_Profiler::~Scoped_Gpu_Profiler()
{
    if (!active)
    {
        return;
    }
    try
    {
        Execution_Engine &engine = Execution_Engine::getInstance();
        engine.waitIdle();
        engine.flushGpuProfileResults();
        if (log_on_exit)
        {
            engine.logGpuProfileTable(top_k, batch_divisor);
        }
        engine.setGpuProfilingEnabled(prev_profiling_enabled);
    }
    catch (...)
    {
    }
    g_scoped_profiler_depth.fetch_sub(1, std::memory_order_acq_rel);
}
