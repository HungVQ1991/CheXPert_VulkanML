#pragma once

#include <cstddef>
#include <cstdint>
#include <iosfwd>
#include <optional>
#include <string>

#include "helper/logger.h"
#include "helper/training_profiler.h"

struct Device_Init_Options
{
    std::string preferred_device_type = "";
    uint32_t preferred_device_index = 0;
    uint32_t staging_pool_mb = 64;
    bool enable_timeline_semaphore = true;
    bool enable_push_descriptor = true;
    bool enable_pipeline_cache = true;
    std::string pipeline_cache_path = "";
};

struct Device_Info
{
    std::string device_name;
    bool fp16_supported = false;
    bool cooperative_matrix_supported = false;
    bool timestamp_query_supported = false;
    uint64_t allocated_vram_bytes = 0;
    uint64_t used_vram_bytes = 0;
    uint64_t free_vram_bytes = 0;
    size_t vram_chunk_count = 0;
    size_t active_vram_chunk_count = 0;
    size_t empty_vram_chunk_count = 0;
    size_t cached_graph_template_count = 0;
};

struct Model_Execution_Options
{
    std::optional<bool> fp16;
    std::optional<bool> cooperative_matrix;
    std::optional<bool> static_graph;
    std::optional<bool> single_submit;
    std::optional<bool> fused_gemm_adam;
    std::optional<bool> gpu_profiling;
};

struct Sync_Handle;

namespace device
{

void configureInit(const Device_Init_Options &_options);
Device_Init_Options getInitOptions();

bool isGpuAvailable() noexcept;
bool isFloat16Supported();
bool isCooperativeMatrixSupported();
bool isTimestampQuerySupported();
Device_Info queryInfo();

void applyExecutionOptions(const Model_Execution_Options &_options, bool _allow_static_graph = true);
bool isCooperativeMatrixOptionEnabled(const Model_Execution_Options &_options, bool _is_gpu) noexcept;
bool isStaticGraphOptionEnabled(const Model_Execution_Options &_options, bool _is_gpu) noexcept;
bool isSingleSubmitOptionEnabled(const Model_Execution_Options &_options, bool _is_gpu) noexcept;
bool isFusedGemmAdamOptionEnabled(const Model_Execution_Options &_options, bool _is_gpu) noexcept;
bool isGpuProfilingOptionEnabled(const Model_Execution_Options &_options, bool _is_gpu) noexcept;

void executeGraph();
void executeGraph(Sync_Handle _sync_handle);
void executePendingTransfers();
void waitIdle();
void synchronize();
void invalidateStaticGraph();
void invalidateGraphCache();
void collectGarbage(bool reclaim_empty_vram = true);
uint64_t reclaimEmptyVram(bool keep_one_warm_chunk_per_type = false);
void savePipelineCache();

void flushGpuProfileResults();
Gpu_Profile_Summary getGpuProfileSummary();
void resetGpuProfileStats();
std::string formatGpuProfileTable(size_t top_k = 20, size_t batch_divisor = 1);
void logGpuProfileTable(size_t top_k = 20, size_t batch_divisor = 1, Log_Level level = Log_Level::LOG_INFO, bool print_to_console = true);
void printGpuProfileTable(size_t top_k = 20, size_t batch_divisor = 1);
void printGpuProfileTable(std::ostream &os, size_t top_k = 20, size_t batch_divisor = 1);

}

class Scoped_Gpu_Profiler
{
private:
    size_t top_k = 20;
    size_t batch_divisor = 1;
    bool active = false;
    bool prev_profiling_enabled = false;
    bool log_on_exit = true;

public:
    explicit Scoped_Gpu_Profiler(size_t _top_k = 20, size_t _batch_divisor = 1, bool _log_on_exit = true);
    ~Scoped_Gpu_Profiler();

    Scoped_Gpu_Profiler(const Scoped_Gpu_Profiler &) = delete;
    Scoped_Gpu_Profiler &operator=(const Scoped_Gpu_Profiler &) = delete;
    Scoped_Gpu_Profiler(Scoped_Gpu_Profiler &&) = delete;
    Scoped_Gpu_Profiler &operator=(Scoped_Gpu_Profiler &&) = delete;

    void setBatchDivisor(size_t _divisor) noexcept { batch_divisor = (_divisor > 0) ? _divisor : 1; }
    bool isActive() const noexcept { return active; }
};
