#pragma once

#include <cstdint>
#include <cstddef>
#include <string>
#include <vector>
#include <array>
#include <span>
#include <fstream>
#include <stdexcept>
#include <algorithm>

#include <glm/glm.hpp>
#include <glm/gtc/quaternion.hpp>

#include "chexlocalize/rgb_color.h"

namespace chexlocalize {

struct BlenderConfig {
    float active_threshold = 0.15f;
    float max_alpha = 0.65f;
    bool use_slerp_top2 = true;
};

struct DashboardAnnotation {
    std::string sample_key;
    float threshold = 0.5f;
    std::array<double, 10> task_ious{};
    std::array<bool, 10> is_positive{};
    std::array<float, 10> max_activations{};
    std::array<float, 10> class_thresholds{ -1.0f, -1.0f, -1.0f, -1.0f, -1.0f, -1.0f, -1.0f, -1.0f, -1.0f, -1.0f };
};

class Quaternion_Blender {
private:
    BlenderConfig config;

    std::array<glm::vec3, 10> palette_rgb{};

    std::array<glm::quat, 10> palette_quaternions{};

    void initializePalette();
    static BlenderConfig sanitizeConfig(BlenderConfig _config) noexcept;

public:
    explicit Quaternion_Blender(BlenderConfig _config = {});

    [[nodiscard]] const BlenderConfig& getConfig() const noexcept { return config; }
    void setConfig(const BlenderConfig& _config) noexcept;

    [[nodiscard]] glm::vec3 getPathologyBaseColor(size_t class_index) const {
        if (class_index >= 10) return glm::vec3(1.0f);
        return palette_rgb[class_index];
    }

    [[nodiscard]] glm::quat getPathologyQuaternion(size_t class_index) const {
        if (class_index >= 10) return glm::quat(1.0f, 0.0f, 0.0f, 0.0f);
        return palette_quaternions[class_index];
    }

    [[nodiscard]] RgbColor blendPixel(
        std::span<const float, 10> activations_10,
        uint8_t orig_grayscale
    ) const;

    [[nodiscard]] std::vector<uint8_t> blendCompositeImage(
        const std::vector<std::vector<float>>& heatmaps_10,
        const std::vector<uint8_t>& orig_grayscale_image,
        uint32_t height,
        uint32_t width
    ) const;

    [[nodiscard]] std::vector<uint8_t> createAnnotatedDashboard(
        const std::vector<std::vector<float>>& heatmaps_10,
        const std::vector<uint8_t>& orig_grayscale_image,
        uint32_t height,
        uint32_t width,
        const DashboardAnnotation& annotation,
        uint32_t& out_dashboard_height,
        uint32_t& out_dashboard_width
    ) const;

    static bool saveToPpm(
        const std::string& output_path,
        const std::vector<uint8_t>& rgb_pixels,
        uint32_t height,
        uint32_t width
    );

    static bool saveToJpg(
        const std::string& output_path,
        const std::vector<uint8_t>& rgb_pixels,
        uint32_t height,
        uint32_t width,
        int quality = 90
    );

    static void applyDisplayNoiseGatedGamma(
        std::span<float> heatmap,
        float eps_bg = 0.08f,
        float gamma = 0.55f
    );
};

}
