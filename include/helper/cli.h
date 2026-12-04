#pragma once

#include <cstdint>
#include <optional>
#include <span>
#include <string>
#include <string_view>
#include <vector>

#include "helper/device.h"
#include "helper/logger.h"

namespace cli
{

struct Log_Cli_Options
{
    std::optional<Log_Level> min_level;
    std::optional<Log_Level> console_min_level;
    std::optional<Log_Level> file_min_level;
    std::optional<std::string> features_expr;
    std::optional<std::string> log_directory;
    std::optional<Log_Color_Mode> color_mode;
    std::optional<bool> filter_info_by_feature;
    std::optional<bool> file_enabled;
    std::optional<bool> quiet_mode;
    std::optional<bool> errors_to_stderr;
    std::optional<bool> include_timestamp_ms;
    std::optional<bool> include_thread_id;
    std::optional<bool> include_source_location;
    bool verbose = false;
};

struct Device_Cli_Options
{
    std::optional<std::string> preferred_device_type;
    std::optional<std::string> pipeline_cache_path;
    std::optional<uint32_t> preferred_device_index;
    std::optional<uint32_t> staging_pool_mb;
    std::optional<bool> enable_timeline_semaphore;
    std::optional<bool> enable_push_descriptor;
    std::optional<bool> enable_pipeline_cache;
};

struct Parsed_Cli
{
    Log_Cli_Options logging;
    Device_Cli_Options device;
    Model_Execution_Options execution;
    std::vector<std::string> remaining_args;
    std::vector<std::string> warnings;
};

int logFlagArity(std::string_view _arg) noexcept;
int deviceFlagArity(std::string_view _arg) noexcept;
int executionFlagArity(std::string_view _arg) noexcept;
int flagArity(std::string_view _arg) noexcept;

bool isLogFlag(std::string_view _arg) noexcept;
bool isDeviceFlag(std::string_view _arg) noexcept;
bool isExecutionFlag(std::string_view _arg) noexcept;
bool isCoreFlag(std::string_view _arg) noexcept;

Parsed_Cli parse(std::span<const std::string_view> _args);
Parsed_Cli parse(int argc, char *argv[]);

void applyLogging(const Log_Cli_Options &_opts);
void applyDeviceInit(const Device_Cli_Options &_opts);

Parsed_Cli parseAndApplyLogging(int argc, char *argv[]);
Parsed_Cli parseAndInit(int argc, char *argv[], bool _apply_env_logging = true);

std::string loggingHelpText();
std::string deviceHelpText();
std::string executionHelpText();
std::string helpText();

}
