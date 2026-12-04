#include "helper/cli.h"
#include "helper/resource_path.h"

#include <array>
#include <cctype>
#include <charconv>

namespace cli
{

namespace
{

std::string toLowerAscii(std::string_view _text)
{
    std::string out(_text);
    for (char &ch : out)
    {
        ch = static_cast<char>(std::tolower(static_cast<unsigned char>(ch)));
    }
    return out;
}

std::string_view trimAscii(std::string_view _text) noexcept
{
    while (!_text.empty() && std::isspace(static_cast<unsigned char>(_text.front())))
    {
        _text.remove_prefix(1);
    }
    while (!_text.empty() && std::isspace(static_cast<unsigned char>(_text.back())))
    {
        _text.remove_suffix(1);
    }
    return _text;
}

bool parseUInt32Strict(std::string_view _text, uint32_t &_out) noexcept
{
    const std::string_view trimmed = trimAscii(_text);
    if (trimmed.empty())
    {
        return false;
    }
    uint32_t value = 0;
    const char *begin = trimmed.data();
    const char *end = begin + trimmed.size();
    const auto res = std::from_chars(begin, end, value);
    if (res.ec != std::errc{} || res.ptr != end)
    {
        return false;
    }
    _out = value;
    return true;
}

bool normalizeDeviceType(std::string_view _text, std::string &_out_normalized)
{
    const std::string lower = toLowerAscii(trimAscii(_text));
    if (lower == "discrete" || lower == "discrete_gpu")
    {
        _out_normalized = "DISCRETE_GPU";
        return true;
    }
    if (lower == "integrated" || lower == "integrated_gpu")
    {
        _out_normalized = "INTEGRATED_GPU";
        return true;
    }
    if (lower == "virtual" || lower == "virtual_gpu")
    {
        _out_normalized = "VIRTUAL_GPU";
        return true;
    }
    if (lower == "cpu")
    {
        _out_normalized = "CPU";
        return true;
    }
    if (lower == "other")
    {
        _out_normalized = "OTHER";
        return true;
    }
    if (lower == "auto")
    {
        _out_normalized.clear();
        return true;
    }
    return false;
}

bool matchesValueFlag(std::string_view _arg, std::string_view _flag) noexcept
{
    if (_arg == _flag)
    {
        return true;
    }
    return _arg.starts_with(_flag) && _arg.size() > _flag.size() && _arg[_flag.size()] == '=';
}

bool extractValue(std::span<const std::string_view> _args,
                  size_t &_index,
                  std::string_view _flag,
                  std::string_view &_out_value,
                  std::vector<std::string> &_warnings)
{
    const std::string_view arg = _args[_index];
    if (arg.starts_with(_flag) && arg.size() > _flag.size() && arg[_flag.size()] == '=')
    {
        _out_value = arg.substr(_flag.size() + 1);
        return true;
    }
    if (arg == _flag)
    {
        if ((_index + 1) < _args.size())
        {
            _out_value = _args[++_index];
            return true;
        }
        _warnings.push_back(std::string("Missing value for ") + std::string(_flag));
        return false;
    }
    return false;
}

}

int logFlagArity(std::string_view _arg) noexcept
{
    constexpr std::array<std::string_view, 12> kUnaryLogFlags = {
        "--log-filter-info",
        "--no-log-filter-info",
        "--log-file",
        "--no-log-file",
        "--no-color",
        "--log-quiet",
        "--no-log-quiet",
        "--log-verbose",
        "--log-stderr",
        "--log-ms",
        "--log-thread-id",
        "--log-location"};

    for (std::string_view f : kUnaryLogFlags)
    {
        if (_arg == f)
        {
            return 1;
        }
    }

    constexpr std::array<std::string_view, 6> kValueLogFlags = {
        "--log-level",
        "--log-console-level",
        "--log-file-level",
        "--log-features",
        "--log-dir",
        "--log-color"};

    for (std::string_view f : kValueLogFlags)
    {
        if (_arg == f)
        {
            return 2;
        }
        if (_arg.starts_with(f) && _arg.size() > f.size() && _arg[f.size()] == '=')
        {
            return 1;
        }
    }

    return 0;
}

int deviceFlagArity(std::string_view _arg) noexcept
{
    constexpr std::array<std::string_view, 6> kUnaryDeviceFlags = {
        "--pipeline-cache",
        "--no-pipeline-cache",
        "--timeline-semaphore",
        "--no-timeline-semaphore",
        "--push-descriptor",
        "--no-push-descriptor"};

    for (std::string_view f : kUnaryDeviceFlags)
    {
        if (_arg == f)
        {
            return 1;
        }
    }

    constexpr std::array<std::string_view, 4> kValueDeviceFlags = {
        "--gpu-type",
        "--gpu-index",
        "--staging-mb",
        "--pipeline-cache-path"};

    for (std::string_view f : kValueDeviceFlags)
    {
        if (_arg == f)
        {
            return 2;
        }
        if (_arg.starts_with(f) && _arg.size() > f.size() && _arg[f.size()] == '=')
        {
            return 1;
        }
    }

    return 0;
}

int executionFlagArity(std::string_view _arg) noexcept
{
    constexpr std::array<std::string_view, 13> kUnaryExecFlags = {
        "--fp16",
        "--no-fp16",
        "--fp32",
        "--coop",
        "--no-coop",
        "--static-graph",
        "--no-static-graph",
        "--single-submit",
        "--no-single-submit",
        "--fused-gemm-adam",
        "--no-fused-gemm-adam",
        "--gpu-profile",
        "--no-gpu-profile"};

    for (std::string_view f : kUnaryExecFlags)
    {
        if (_arg == f)
        {
            return 1;
        }
    }

    return 0;
}

int flagArity(std::string_view _arg) noexcept
{
    if (const int log_arity = logFlagArity(_arg); log_arity > 0)
    {
        return log_arity;
    }
    if (const int dev_arity = deviceFlagArity(_arg); dev_arity > 0)
    {
        return dev_arity;
    }
    return executionFlagArity(_arg);
}

bool isLogFlag(std::string_view _arg) noexcept
{
    return logFlagArity(_arg) > 0;
}

bool isDeviceFlag(std::string_view _arg) noexcept
{
    return deviceFlagArity(_arg) > 0;
}

bool isExecutionFlag(std::string_view _arg) noexcept
{
    return executionFlagArity(_arg) > 0;
}

bool isCoreFlag(std::string_view _arg) noexcept
{
    return flagArity(_arg) > 0;
}

Parsed_Cli parse(std::span<const std::string_view> _args)
{
    Parsed_Cli out;
    bool passthrough_only = false;

    for (size_t i = 0; i < _args.size(); ++i)
    {
        const std::string_view arg = _args[i];
        if (passthrough_only)
        {
            out.remaining_args.emplace_back(arg);
            continue;
        }
        if (arg == "--")
        {
            passthrough_only = true;
            continue;
        }

        std::string_view val;
        if (matchesValueFlag(arg, "--log-level"))
        {
            if (extractValue(_args, i, "--log-level", val, out.warnings))
            {
                Log_Level lvl{};
                if (!val.empty() && Logger::parseLevel(val, lvl))
                {
                    out.logging.min_level = lvl;
                }
                else
                {
                    out.warnings.push_back("Invalid --log-level value: " + std::string(val));
                }
            }
        }
        else if (matchesValueFlag(arg, "--log-console-level"))
        {
            if (extractValue(_args, i, "--log-console-level", val, out.warnings))
            {
                Log_Level lvl{};
                if (!val.empty() && Logger::parseLevel(val, lvl))
                {
                    out.logging.console_min_level = lvl;
                }
                else
                {
                    out.warnings.push_back("Invalid --log-console-level value: " + std::string(val));
                }
            }
        }
        else if (matchesValueFlag(arg, "--log-file-level"))
        {
            if (extractValue(_args, i, "--log-file-level", val, out.warnings))
            {
                Log_Level lvl{};
                if (!val.empty() && Logger::parseLevel(val, lvl))
                {
                    out.logging.file_min_level = lvl;
                }
                else
                {
                    out.warnings.push_back("Invalid --log-file-level value: " + std::string(val));
                }
            }
        }
        else if (matchesValueFlag(arg, "--log-features"))
        {
            if (extractValue(_args, i, "--log-features", val, out.warnings))
            {
                const std::string_view trimmed = trimAscii(val);
                if (!trimmed.empty())
                {
                    out.logging.features_expr = std::string(trimmed);
                }
                else
                {
                    out.warnings.push_back("Empty --log-features value");
                }
            }
        }
        else if (matchesValueFlag(arg, "--log-dir"))
        {
            if (extractValue(_args, i, "--log-dir", val, out.warnings))
            {
                if (!val.empty())
                {
                    out.logging.log_directory = std::string(val);
                }
                else
                {
                    out.warnings.push_back("Empty --log-dir value");
                }
            }
        }
        else if (matchesValueFlag(arg, "--log-color"))
        {
            if (extractValue(_args, i, "--log-color", val, out.warnings))
            {
                Log_Color_Mode mode{};
                if (!val.empty() && Logger::parseColorMode(val, mode))
                {
                    out.logging.color_mode = mode;
                }
                else
                {
                    out.warnings.push_back("Invalid --log-color value: " + std::string(val));
                }
            }
        }
        else if (arg == "--no-color")
        {
            out.logging.color_mode = Log_Color_Mode::NEVER;
        }
        else if (arg == "--log-filter-info")
        {
            out.logging.filter_info_by_feature = true;
        }
        else if (arg == "--no-log-filter-info")
        {
            out.logging.filter_info_by_feature = false;
        }
        else if (arg == "--log-file")
        {
            out.logging.file_enabled = true;
        }
        else if (arg == "--no-log-file")
        {
            out.logging.file_enabled = false;
        }
        else if (arg == "--log-quiet")
        {
            out.logging.quiet_mode = true;
        }
        else if (arg == "--no-log-quiet")
        {
            out.logging.quiet_mode = false;
        }
        else if (arg == "--log-verbose")
        {
            out.logging.verbose = true;
        }
        else if (arg == "--log-stderr")
        {
            out.logging.errors_to_stderr = true;
        }
        else if (arg == "--log-ms")
        {
            out.logging.include_timestamp_ms = true;
        }
        else if (arg == "--log-thread-id")
        {
            out.logging.include_thread_id = true;
        }
        else if (arg == "--log-location")
        {
            out.logging.include_source_location = true;
        }
        else if (matchesValueFlag(arg, "--gpu-type"))
        {
            if (extractValue(_args, i, "--gpu-type", val, out.warnings))
            {
                std::string normalized;
                if (normalizeDeviceType(val, normalized))
                {
                    out.device.preferred_device_type = std::move(normalized);
                }
                else
                {
                    out.warnings.push_back("Invalid --gpu-type value: " + std::string(val));
                }
            }
        }
        else if (matchesValueFlag(arg, "--gpu-index"))
        {
            if (extractValue(_args, i, "--gpu-index", val, out.warnings))
            {
                uint32_t idx = 0;
                if (parseUInt32Strict(val, idx))
                {
                    out.device.preferred_device_index = idx;
                }
                else
                {
                    out.warnings.push_back("Invalid --gpu-index value: " + std::string(val));
                }
            }
        }
        else if (matchesValueFlag(arg, "--staging-mb"))
        {
            if (extractValue(_args, i, "--staging-mb", val, out.warnings))
            {
                uint32_t mb = 0;
                if (parseUInt32Strict(val, mb) && mb >= 1)
                {
                    out.device.staging_pool_mb = mb;
                }
                else
                {
                    out.warnings.push_back("Invalid --staging-mb value: " + std::string(val));
                }
            }
        }
        else if (matchesValueFlag(arg, "--pipeline-cache-path"))
        {
            if (extractValue(_args, i, "--pipeline-cache-path", val, out.warnings))
            {
                if (!val.empty())
                {
                    out.device.pipeline_cache_path = std::string(val);
                }
                else
                {
                    out.warnings.push_back("Empty --pipeline-cache-path value");
                }
            }
        }
        else if (arg == "--pipeline-cache")
        {
            out.device.enable_pipeline_cache = true;
        }
        else if (arg == "--no-pipeline-cache")
        {
            out.device.enable_pipeline_cache = false;
        }
        else if (arg == "--timeline-semaphore")
        {
            out.device.enable_timeline_semaphore = true;
        }
        else if (arg == "--no-timeline-semaphore")
        {
            out.device.enable_timeline_semaphore = false;
        }
        else if (arg == "--push-descriptor")
        {
            out.device.enable_push_descriptor = true;
        }
        else if (arg == "--no-push-descriptor")
        {
            out.device.enable_push_descriptor = false;
        }
        else if (arg == "--fp16")
        {
            out.execution.fp16 = true;
        }
        else if (arg == "--no-fp16" || arg == "--fp32")
        {
            out.execution.fp16 = false;
        }
        else if (arg == "--coop")
        {
            out.execution.cooperative_matrix = true;
        }
        else if (arg == "--no-coop")
        {
            out.execution.cooperative_matrix = false;
        }
        else if (arg == "--static-graph")
        {
            out.execution.static_graph = true;
        }
        else if (arg == "--no-static-graph")
        {
            out.execution.static_graph = false;
        }
        else if (arg == "--single-submit")
        {
            out.execution.single_submit = true;
        }
        else if (arg == "--no-single-submit")
        {
            out.execution.single_submit = false;
        }
        else if (arg == "--fused-gemm-adam")
        {
            out.execution.fused_gemm_adam = true;
        }
        else if (arg == "--no-fused-gemm-adam")
        {
            out.execution.fused_gemm_adam = false;
        }
        else if (arg == "--gpu-profile")
        {
            out.execution.gpu_profiling = true;
        }
        else if (arg == "--no-gpu-profile")
        {
            out.execution.gpu_profiling = false;
        }
        else
        {
            out.remaining_args.emplace_back(arg);
        }
    }

    return out;
}

Parsed_Cli parse(int argc, char *argv[])
{
    if (argc <= 1 || argv == nullptr)
    {
        return {};
    }
    std::vector<std::string_view> views;
    views.reserve(static_cast<size_t>(argc - 1));
    for (int i = 1; i < argc; ++i)
    {
        if (argv[i] != nullptr)
        {
            views.emplace_back(argv[i]);
        }
    }
    return parse(views);
}

void applyLogging(const Log_Cli_Options &_opts)
{
    if (_opts.verbose)
    {
        Logger::setQuietMode(false);
        Logger::setConsoleOutput(true);
        Logger::setMinLogLevel(Log_Level::LOG_DEBUG);
        Logger::setConsoleMinLevel(Log_Level::LOG_DEBUG);
        Logger::setForceAllConsoleOutput(true);
        if (Logger::getActiveFeatures() == Log_Feature::NONE)
        {
            Logger::setOnlyActiveFeatures(Log_Feature::ALL);
        }
    }
    if (_opts.log_directory.has_value())
    {
        Logger::initialize(*_opts.log_directory);
    }
    if (_opts.min_level.has_value())
    {
        Logger::setMinLogLevel(*_opts.min_level);
    }
    if (_opts.console_min_level.has_value())
    {
        Logger::setConsoleMinLevel(*_opts.console_min_level);
    }
    if (_opts.file_min_level.has_value())
    {
        Logger::setFileMinLevel(*_opts.file_min_level);
    }
    if (_opts.features_expr.has_value())
    {
        const std::string_view expr = *_opts.features_expr;
        const Log_Feature base = (!expr.empty() && (expr.front() == '+' || expr.front() == '-'))
                                     ? Logger::getActiveFeatures()
                                     : Log_Feature::NONE;
        Logger::setOnlyActiveFeatures(Logger::parseFeatureMask(expr, base));
    }
    if (_opts.color_mode.has_value())
    {
        Logger::setColorMode(*_opts.color_mode);
    }
    if (_opts.filter_info_by_feature.has_value())
    {
        Logger::setFilterInfoByFeature(*_opts.filter_info_by_feature);
    }
    if (_opts.file_enabled.has_value())
    {
        Logger::enableFileLogging(*_opts.file_enabled);
    }
    if (_opts.quiet_mode.has_value())
    {
        Logger::setQuietMode(*_opts.quiet_mode);
    }
    if (_opts.errors_to_stderr.has_value())
    {
        Logger::setErrorsToStderr(*_opts.errors_to_stderr);
    }
    if (_opts.include_timestamp_ms.has_value())
    {
        Logger::setIncludeTimestampMs(*_opts.include_timestamp_ms);
    }
    if (_opts.include_thread_id.has_value())
    {
        Logger::setIncludeThreadId(*_opts.include_thread_id);
    }
    if (_opts.include_source_location.has_value())
    {
        Logger::setIncludeSourceLocation(*_opts.include_source_location);
    }
}

void applyDeviceInit(const Device_Cli_Options &_opts)
{
    Device_Init_Options init_opts = device::getInitOptions();
    if (_opts.preferred_device_type.has_value())
    {
        init_opts.preferred_device_type = *_opts.preferred_device_type;
    }
    if (_opts.preferred_device_index.has_value())
    {
        init_opts.preferred_device_index = *_opts.preferred_device_index;
    }
    if (_opts.staging_pool_mb.has_value())
    {
        init_opts.staging_pool_mb = *_opts.staging_pool_mb;
    }
    if (_opts.enable_timeline_semaphore.has_value())
    {
        init_opts.enable_timeline_semaphore = *_opts.enable_timeline_semaphore;
    }
    if (_opts.enable_push_descriptor.has_value())
    {
        init_opts.enable_push_descriptor = *_opts.enable_push_descriptor;
    }
    if (_opts.pipeline_cache_path.has_value())
    {
        init_opts.pipeline_cache_path = *_opts.pipeline_cache_path;
    }
    if (_opts.enable_pipeline_cache.has_value())
    {
        init_opts.enable_pipeline_cache = *_opts.enable_pipeline_cache;
    }
    device::configureInit(init_opts);
}

Parsed_Cli parseAndApplyLogging(int argc, char *argv[])
{
    Parsed_Cli parsed = parse(argc, argv);
    applyLogging(parsed.logging);
    return parsed;
}

Parsed_Cli parseAndInit(int argc, char *argv[], bool _apply_env_logging)
{
    (void)Resource_Path::ensureProjectRootWorkingDirectory();
    Parsed_Cli parsed = parse(argc, argv);
    if (_apply_env_logging)
    {
        Logger::configureFromEnvironment();
    }
    applyLogging(parsed.logging);
    applyDeviceInit(parsed.device);
    return parsed;
}

std::string loggingHelpText()
{
    return "Logger Options:\n"
           "  --log-level <lvl>         Set minimum log level (debug|info|warn|error|off)\n"
           "  --log-console-level <lvl> Set console minimum level\n"
           "  --log-file-level <lvl>    Set log file minimum level\n"
           "  --log-features <csv>      Comma-separated feature flags (+FEAT,-FEAT,ALL,NONE)\n"
           "  --log-filter-info         Also apply feature filter to LOG_INFO messages\n"
           "  --no-log-filter-info      Disable feature filtering on LOG_INFO\n"
           "  --log-file / --no-log-file Enable/disable file logging\n"
           "  --log-dir <dir>           Set log output directory (default: logs)\n"
           "  --log-color <mode>        ANSI colors (auto|always|never)\n"
           "  --no-color                Disable ANSI colors\n"
           "  --log-quiet / --no-log-quiet Suppress/restore console log output\n"
           "  --log-verbose             Enable debug console output for all features\n"
           "  --log-stderr              Route LOG_ERROR output to stderr\n"
           "  --log-ms                  Include milliseconds in timestamps\n"
           "  --log-thread-id           Include thread ID in log entries\n"
           "  --log-location            Include file:line source location\n";
}

std::string deviceHelpText()
{
    return "Device Init Options:\n"
           "  --gpu-type <type>         Preferred GPU type (discrete|integrated|virtual|cpu|other|auto)\n"
           "  --gpu-index <N>           Preferred device index within matching type (default: 0)\n"
           "  --staging-mb <N>          Initial staging pool size in MB (default: 64)\n"
           "  --pipeline-cache / --no-pipeline-cache Enable/disable VkPipelineCache\n"
           "  --pipeline-cache-path <p> Custom VkPipelineCache file path\n"
           "  --timeline-semaphore / --no-timeline-semaphore Enable/disable timeline semaphores\n"
           "  --push-descriptor / --no-push-descriptor Enable/disable push descriptors\n";
}

std::string executionHelpText()
{
    return "Model Execution Options:\n"
           "  --fp16 / --no-fp16, --fp32 Enable/disable FP16 compute\n"
           "  --coop / --no-coop        Enable/disable Cooperative Matrix\n"
           "  --static-graph / --no-static-graph Enable/disable Static Command Buffer Graph\n"
           "  --single-submit / --no-single-submit Enable/disable Single-Submit execution\n"
           "  --fused-gemm-adam / --no-fused-gemm-adam Enable/disable Fused GEMM+AdamW kernel\n"
           "  --gpu-profile / --no-gpu-profile Enable/disable GPU timestamp profiling\n";
}

std::string helpText()
{
    return deviceHelpText() + "\n" + executionHelpText() + "\n" + loggingHelpText();
}

}
