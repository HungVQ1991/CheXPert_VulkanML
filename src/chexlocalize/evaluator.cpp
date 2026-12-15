#include "chexlocalize/evaluator.h"

#include <algorithm>
#include <cmath>
#include <format>
#include <stdexcept>
#include <utility>
#include <vector>

namespace chexlocalize {

namespace {

void validateEmptyFallback(double val, const char* fn_name)
{
    if (!std::isfinite(val) || val < 0.0 || val > 1.0)
    {
        throw std::invalid_argument(std::format(
            "{}: empty-union fallback must be finite and in [0.0, 1.0]", fn_name));
    }
}

void validateHeatmap(std::span<const float> heatmap, float threshold, const char* fn_name)
{
    if (heatmap.empty())
    {
        throw std::invalid_argument(std::format("{}: heatmap must not be empty", fn_name));
    }
    if (!std::isfinite(threshold))
    {
        throw std::invalid_argument(std::format("{}: threshold must be finite", fn_name));
    }
    for (float v : heatmap)
    {
        if (!std::isfinite(v))
        {
            throw std::invalid_argument(std::format("{}: heatmap contains non-finite value", fn_name));
        }
    }
}

}

std::vector<uint8_t> Evaluator::thresholdHeatmap(
    std::span<const float> heatmap,
    float threshold)
{
    validateHeatmap(heatmap, threshold, "Evaluator::thresholdHeatmap");

    std::vector<uint8_t> mask(heatmap.size());
    for (size_t i = 0; i < heatmap.size(); ++i)
    {
        mask[i] = (heatmap[i] >= threshold) ? 1 : 0;
    }
    return mask;
}

double Evaluator::computeIoU(
    std::span<const uint8_t> pred_mask,
    std::span<const uint8_t> gt_mask,
    double empty_union_iou)
{
    if (pred_mask.empty())
    {
        throw std::invalid_argument("Evaluator::computeIoU: Masks must not be empty");
    }
    if (pred_mask.size() != gt_mask.size())
    {
        throw std::invalid_argument(std::format(
            "Evaluator::computeIoU: Size mismatch (pred_mask: {}, gt_mask: {})",
            pred_mask.size(), gt_mask.size()));
    }
    validateEmptyFallback(empty_union_iou, "Evaluator::computeIoU");

    size_t intersection_count = 0;
    size_t union_count = 0;

    for (size_t i = 0; i < pred_mask.size(); ++i)
    {
        bool p = (pred_mask[i] != 0);
        bool g = (gt_mask[i] != 0);

        if (p && g) intersection_count++;
        if (p || g) union_count++;
    }

    if (union_count == 0)
    {
        return empty_union_iou;
    }

    return static_cast<double>(intersection_count) / static_cast<double>(union_count);
}

double Evaluator::computeIoUFromHeatmap(
    std::span<const float> heatmap,
    std::span<const uint8_t> gt_mask,
    float threshold,
    double empty_union_iou)
{
    validateHeatmap(heatmap, threshold, "Evaluator::computeIoUFromHeatmap");
    if (heatmap.size() != gt_mask.size())
    {
        throw std::invalid_argument(std::format(
            "Evaluator::computeIoUFromHeatmap: Size mismatch (heatmap: {}, gt_mask: {})",
            heatmap.size(), gt_mask.size()));
    }
    validateEmptyFallback(empty_union_iou, "Evaluator::computeIoUFromHeatmap");

    size_t intersection_count = 0;
    size_t union_count = 0;

    for (size_t i = 0; i < heatmap.size(); ++i)
    {
        bool p = (heatmap[i] >= threshold);
        bool g = (gt_mask[i] != 0);

        if (p && g) intersection_count++;
        if (p || g) union_count++;
    }

    if (union_count == 0)
    {
        return empty_union_iou;
    }

    return static_cast<double>(intersection_count) / static_cast<double>(union_count);
}

double Evaluator::computeDice(
    std::span<const uint8_t> pred_mask,
    std::span<const uint8_t> gt_mask,
    double empty_union_dice)
{
    if (pred_mask.empty())
    {
        throw std::invalid_argument("Evaluator::computeDice: Masks must not be empty");
    }
    if (pred_mask.size() != gt_mask.size())
    {
        throw std::invalid_argument(std::format(
            "Evaluator::computeDice: Size mismatch (pred_mask: {}, gt_mask: {})",
            pred_mask.size(), gt_mask.size()));
    }
    validateEmptyFallback(empty_union_dice, "Evaluator::computeDice");

    size_t intersection_count = 0;
    size_t sum_counts = 0;
    for (size_t i = 0; i < pred_mask.size(); ++i)
    {
        bool p = (pred_mask[i] != 0);
        bool g = (gt_mask[i] != 0);
        if (p && g) intersection_count++;
        if (p) sum_counts++;
        if (g) sum_counts++;
    }

    if (sum_counts == 0)
    {
        return empty_union_dice;
    }
    return (2.0 * static_cast<double>(intersection_count)) / static_cast<double>(sum_counts);
}

double Evaluator::computeDiceFromHeatmap(
    std::span<const float> heatmap,
    std::span<const uint8_t> gt_mask,
    float threshold,
    double empty_union_dice)
{
    validateHeatmap(heatmap, threshold, "Evaluator::computeDiceFromHeatmap");
    if (heatmap.size() != gt_mask.size())
    {
        throw std::invalid_argument(std::format(
            "Evaluator::computeDiceFromHeatmap: Size mismatch (heatmap: {}, gt_mask: {})",
            heatmap.size(), gt_mask.size()));
    }
    validateEmptyFallback(empty_union_dice, "Evaluator::computeDiceFromHeatmap");

    size_t intersection_count = 0;
    size_t sum_counts = 0;
    for (size_t i = 0; i < heatmap.size(); ++i)
    {
        bool p = (heatmap[i] >= threshold);
        bool g = (gt_mask[i] != 0);
        if (p && g) intersection_count++;
        if (p) sum_counts++;
        if (g) sum_counts++;
    }

    if (sum_counts == 0)
    {
        return empty_union_dice;
    }
    return (2.0 * static_cast<double>(intersection_count)) / static_cast<double>(sum_counts);
}

double Evaluator::computeHitRate(
    std::span<const float> heatmap,
    std::span<const uint8_t> gt_mask)
{
    validateHeatmap(heatmap, 0.0f, "Evaluator::computeHitRate");
    if (heatmap.size() != gt_mask.size())
    {
        throw std::invalid_argument(std::format(
            "Evaluator::computeHitRate: Size mismatch (heatmap: {}, gt_mask: {})",
            heatmap.size(), gt_mask.size()));
    }

    float max_val = heatmap[0];
    bool hit = (gt_mask[0] != 0);
    for (size_t i = 1; i < heatmap.size(); ++i)
    {
        if (heatmap[i] > max_val)
        {
            max_val = heatmap[i];
            hit = (gt_mask[i] != 0);
        }
        else if (heatmap[i] == max_val)
        {
            hit = hit || (gt_mask[i] != 0);
        }
    }
    if (max_val <= 0.0f)
    {
        return 0.0;
    }
    return hit ? 1.0 : 0.0;
}

double Evaluator::computeAUROC(
    std::span<const float> scores,
    std::span<const float> labels)
{
    if (scores.empty())
    {
        throw std::invalid_argument("Evaluator::computeAUROC: Inputs must not be empty");
    }
    if (scores.size() != labels.size())
    {
        throw std::invalid_argument(std::format(
            "Evaluator::computeAUROC: Size mismatch (scores: {}, labels: {})",
            scores.size(), labels.size()));
    }

    const size_t n = scores.size();
    size_t n_pos = 0;
    size_t n_neg = 0;
    std::vector<std::pair<float, bool>> items;
    items.reserve(n);

    for (size_t i = 0; i < n; ++i)
    {
        if (!std::isfinite(scores[i]) || !std::isfinite(labels[i]))
        {
            throw std::invalid_argument("Evaluator::computeAUROC: Non-finite score or label encountered");
        }
        bool is_pos = (labels[i] >= 0.5f);
        if (is_pos) n_pos++;
        else n_neg++;
        items.emplace_back(scores[i], is_pos);
    }

    if (n_pos == 0 || n_neg == 0)
    {
        return 0.5;
    }

    std::sort(items.begin(), items.end(), [](const auto& a, const auto& b) {
        return a.first < b.first;
    });

    double rank_sum_pos = 0.0;
    size_t idx = 0;
    while (idx < n)
    {
        size_t j = idx + 1;
        while (j < n && items[j].first == items[idx].first)
        {
            j++;
        }
        double avg_rank = (static_cast<double>(idx + 1) + static_cast<double>(j)) * 0.5;
        for (size_t k = idx; k < j; ++k)
        {
            if (items[k].second)
            {
                rank_sum_pos += avg_rank;
            }
        }
        idx = j;
    }

    const double u_stat = rank_sum_pos - (static_cast<double>(n_pos) * static_cast<double>(n_pos + 1)) * 0.5;
    return u_stat / (static_cast<double>(n_pos) * static_cast<double>(n_neg));
}

EvaluationReport Evaluator::buildReport(std::vector<TaskMetric> task_metrics)
{
    EvaluationReport report;
    report.task_metrics = std::move(task_metrics);
    double sum_iou = 0.0;
    size_t active_tasks = 0;
    for (const auto& t : report.task_metrics)
    {
        if (t.num_cases > 0)
        {
            sum_iou += t.getMeanIoU();
            active_tasks++;
        }
    }
    report.overall_mIoU = (active_tasks > 0) ? (sum_iou / static_cast<double>(active_tasks)) : 0.0;
    return report;
}

}
