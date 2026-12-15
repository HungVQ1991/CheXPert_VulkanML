#pragma once

#include <cstdint>
#include <cstddef>
#include <string>
#include <vector>
#include <span>

namespace chexlocalize {

struct TaskMetric {
    std::string task_name;
    double total_iou = 0.0;
    size_t num_cases = 0;

    void addCase(double iou) noexcept {
        total_iou += iou;
        num_cases++;
    }

    [[nodiscard]] double getMeanIoU() const noexcept {
        return num_cases > 0 ? (total_iou / static_cast<double>(num_cases)) : 0.0;
    }
};

struct EvaluationReport {
    std::vector<TaskMetric> task_metrics;
    double overall_mIoU = 0.0;
};

class Evaluator {
public:
    [[nodiscard]] static std::vector<uint8_t> thresholdHeatmap(
        std::span<const float> heatmap,
        float threshold = 0.5f
    );

    [[nodiscard]] static double computeIoU(
        std::span<const uint8_t> pred_mask,
        std::span<const uint8_t> gt_mask,
        double empty_union_iou = 0.0
    );

    [[nodiscard]] static double computeIoUFromHeatmap(
        std::span<const float> heatmap,
        std::span<const uint8_t> gt_mask,
        float threshold = 0.5f,
        double empty_union_iou = 0.0
    );

    [[nodiscard]] static double computeDice(
        std::span<const uint8_t> pred_mask,
        std::span<const uint8_t> gt_mask,
        double empty_union_dice = 0.0
    );

    [[nodiscard]] static double computeDiceFromHeatmap(
        std::span<const float> heatmap,
        std::span<const uint8_t> gt_mask,
        float threshold = 0.5f,
        double empty_union_dice = 0.0
    );

    [[nodiscard]] static double computeHitRate(
        std::span<const float> heatmap,
        std::span<const uint8_t> gt_mask
    );

    [[nodiscard]] static double computeAUROC(
        std::span<const float> scores,
        std::span<const float> labels
    );

    [[nodiscard]] static EvaluationReport buildReport(std::vector<TaskMetric> task_metrics);
};

}
