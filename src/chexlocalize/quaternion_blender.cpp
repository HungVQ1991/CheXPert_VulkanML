#include "chexlocalize/quaternion_blender.h"
#include "chexlocalize/bitmap_font.h"

#define STB_IMAGE_WRITE_STATIC
#define STB_IMAGE_WRITE_IMPLEMENTATION
#include "helper/stb_image_write.h"

#include <algorithm>
#include <cmath>
#include <format>
#include <fstream>
#include <iostream>
#include <limits>
#include <numeric>

namespace chexlocalize {

BlenderConfig Quaternion_Blender::sanitizeConfig(BlenderConfig _config) noexcept
{
    if (!std::isfinite(_config.active_threshold))
    {
        _config.active_threshold = 0.15f;
    }
    _config.active_threshold = std::clamp(_config.active_threshold, 0.0f, 1.0f - 1e-6f);

    if (!std::isfinite(_config.max_alpha))
    {
        _config.max_alpha = 0.65f;
    }
    _config.max_alpha = std::clamp(_config.max_alpha, 0.0f, 1.0f);

    return _config;
}

void Quaternion_Blender::initializePalette()
{
    palette_rgb[0] = glm::vec3(0.95f, 0.15f, 0.20f);
    palette_rgb[1] = glm::vec3(1.00f, 0.50f, 0.10f);
    palette_rgb[2] = glm::vec3(0.70f, 0.15f, 0.85f);
    palette_rgb[3] = glm::vec3(0.98f, 0.85f, 0.10f);
    palette_rgb[4] = glm::vec3(0.10f, 0.85f, 0.90f);
    palette_rgb[5] = glm::vec3(0.15f, 0.35f, 0.95f);
    palette_rgb[6] = glm::vec3(0.20f, 0.85f, 0.25f);
    palette_rgb[7] = glm::vec3(0.80f, 0.95f, 0.15f);
    palette_rgb[8] = glm::vec3(0.10f, 0.65f, 0.65f);
    palette_rgb[9] = glm::vec3(0.95f, 0.25f, 0.70f);

    for (size_t i = 0; i < 10; ++i)
    {
        glm::vec3 u = 2.0f * palette_rgb[i] - 1.0f;
        float len = glm::length(u);
        if (len > 1e-6f)
        {
            u /= len;
        }
        else
        {
            u = glm::vec3(1.0f, 0.0f, 0.0f);
        }
        palette_quaternions[i] = glm::quat(0.0f, u.x, u.y, u.z);
    }
}

Quaternion_Blender::Quaternion_Blender(BlenderConfig _config)
    : config(sanitizeConfig(_config))
{
    initializePalette();
}

void Quaternion_Blender::setConfig(const BlenderConfig& _config) noexcept
{
    config = sanitizeConfig(_config);
}

RgbColor Quaternion_Blender::blendPixel(
    std::span<const float, 10> activations_10,
    uint8_t orig_grayscale) const
{
    const float effective_thresh = std::clamp(
        std::isfinite(config.active_threshold) ? config.active_threshold : 0.15f,
        0.0f, 1.0f - 1e-6f);
    const float effective_max_alpha = std::clamp(
        std::isfinite(config.max_alpha) ? config.max_alpha : 0.65f,
        0.0f, 1.0f);

    std::array<float, 10> sanitized_acts{};

    float top1_val = 0.0f;
    size_t top1_idx = 0;
    float top2_val = 0.0f;
    size_t top2_idx = 0;

    for (size_t i = 0; i < 10; ++i)
    {
        float val = activations_10[i];
        if (!std::isfinite(val))
        {
            val = 0.0f;
        }
        val = std::clamp(val, 0.0f, 1.0f);
        sanitized_acts[i] = val;

        if (val > top1_val)
        {
            top2_val = top1_val;
            top2_idx = top1_idx;
            top1_val = val;
            top1_idx = i;
        }
        else if (val > top2_val)
        {
            top2_val = val;
            top2_idx = i;
        }
    }

    if (top1_val < effective_thresh)
    {
        return RgbColor{orig_grayscale, orig_grayscale, orig_grayscale};
    }

    glm::vec3 blended_rgb(0.0f);

    if (config.use_slerp_top2)
    {
        if (top2_val < effective_thresh)
        {
            blended_rgb = palette_rgb[top1_idx];
        }
        else
        {
            float sum_weights = top1_val + top2_val;
            float t = (sum_weights > 1e-6f) ? (top2_val / sum_weights) : 0.0f;

            const glm::quat& q1 = palette_quaternions[top1_idx];
            const glm::quat& q2 = palette_quaternions[top2_idx];
            glm::vec3 u1(q1.x, q1.y, q1.z);
            glm::vec3 u2(q2.x, q2.y, q2.z);
            float l1 = glm::length(u1);
            float l2 = glm::length(u2);
            if (l1 > 1e-6f) u1 /= l1;
            if (l2 > 1e-6f) u2 /= l2;

            float cos_theta = std::clamp(glm::dot(u1, u2), -1.0f, 1.0f);
            if (cos_theta > 0.9995f)
            {
                glm::vec3 blended_u = glm::mix(u1, u2, t);
                float len = glm::length(blended_u);
                if (len > 1e-6f) blended_u /= len;
                blended_rgb = glm::clamp(0.5f * (blended_u + 1.0f), 0.0f, 1.0f);
            }
            else if (cos_theta <= -0.99f)
            {
                blended_rgb = glm::clamp(glm::mix(palette_rgb[top1_idx], palette_rgb[top2_idx], t), 0.0f, 1.0f);
            }
            else
            {
                float theta = std::acos(cos_theta);
                float sin_theta = std::sin(theta);
                glm::vec3 blended_u = (std::sin((1.0f - t) * theta) * u1 + std::sin(t * theta) * u2) / sin_theta;
                float len = glm::length(blended_u);
                if (len > 1e-6f) blended_u /= len;
                blended_rgb = glm::clamp(0.5f * (blended_u + 1.0f), 0.0f, 1.0f);
            }
        }
    }
    else
    {
        glm::quat q_accum(0.0f, 0.0f, 0.0f, 0.0f);
        float total_weight = 0.0f;

        for (size_t i = 0; i < 10; ++i)
        {
            if (sanitized_acts[i] >= effective_thresh)
            {
                q_accum += sanitized_acts[i] * palette_quaternions[i];
                total_weight += sanitized_acts[i];
            }
        }

        if (total_weight > 1e-6f)
        {
            glm::vec3 u(q_accum.x, q_accum.y, q_accum.z);
            float len = glm::length(u);
            if (len > 1e-6f)
            {
                u /= len;
            }
            blended_rgb = glm::clamp(0.5f * (u + 1.0f), 0.0f, 1.0f);
        }
        else
        {
            blended_rgb = palette_rgb[top1_idx];
        }
    }

    float denom = std::max(1.0f - effective_thresh, 1e-6f);
    float intensity = std::clamp((top1_val - effective_thresh) / denom, 0.0f, 1.0f);
    float alpha = effective_max_alpha * intensity;

    float base_pixel = static_cast<float>(orig_grayscale);
    float r = (1.0f - alpha) * base_pixel + alpha * (blended_rgb.r * 255.0f);
    float g = (1.0f - alpha) * base_pixel + alpha * (blended_rgb.g * 255.0f);
    float b = (1.0f - alpha) * base_pixel + alpha * (blended_rgb.b * 255.0f);

    return RgbColor{
        static_cast<uint8_t>(std::clamp(r, 0.0f, 255.0f)),
        static_cast<uint8_t>(std::clamp(g, 0.0f, 255.0f)),
        static_cast<uint8_t>(std::clamp(b, 0.0f, 255.0f))
    };
}

std::vector<uint8_t> Quaternion_Blender::blendCompositeImage(
    const std::vector<std::vector<float>>& heatmaps_10,
    const std::vector<uint8_t>& orig_grayscale_image,
    uint32_t height,
    uint32_t width) const
{
    if (height == 0 || width == 0)
    {
        throw std::invalid_argument("Quaternion_Blender: height and width must be > 0");
    }

    const uint64_t total_px_u64 = static_cast<uint64_t>(height) * width;
    if (total_px_u64 > std::numeric_limits<size_t>::max() / 3ULL)
    {
        throw std::overflow_error("Quaternion_Blender: Image dimensions exceed size_t range");
    }
    size_t total_pixels = static_cast<size_t>(total_px_u64);

    if (heatmaps_10.size() < 10)
    {
        throw std::invalid_argument("Quaternion_Blender: heatmaps_10 must contain at least 10 pathology heatmaps");
    }

    if (orig_grayscale_image.size() != total_pixels)
    {
        throw std::invalid_argument("Quaternion_Blender: orig_grayscale_image size does not match height * width");
    }

    for (size_t c = 0; c < 10; ++c)
    {
        if (heatmaps_10[c].size() != total_pixels)
        {
            throw std::invalid_argument(std::format(
                "Quaternion_Blender: heatmaps_10[{}] size ({}) does not match height * width ({})",
                c, heatmaps_10[c].size(), total_pixels));
        }
    }

    std::vector<uint8_t> rgb_output(total_pixels * 3);
    std::array<float, 10> pixel_acts{};

    for (size_t p = 0; p < total_pixels; ++p)
    {
        for (size_t c = 0; c < 10; ++c)
        {
            pixel_acts[c] = heatmaps_10[c][p];
        }

        RgbColor color = blendPixel(pixel_acts, orig_grayscale_image[p]);

        rgb_output[p * 3 + 0] = color.r;
        rgb_output[p * 3 + 1] = color.g;
        rgb_output[p * 3 + 2] = color.b;
    }

    return rgb_output;
}

std::vector<uint8_t> Quaternion_Blender::createAnnotatedDashboard(
    const std::vector<std::vector<float>>& heatmaps_10,
    const std::vector<uint8_t>& orig_grayscale_image,
    uint32_t height,
    uint32_t width,
    const DashboardAnnotation& annotation,
    uint32_t& out_dashboard_height,
    uint32_t& out_dashboard_width) const
{
    if (height == 0 || width == 0)
    {
        throw std::invalid_argument("Quaternion_Blender::createAnnotatedDashboard: height and width must be > 0");
    }

    const uint64_t total_px_u64 = static_cast<uint64_t>(height) * width;
    if (total_px_u64 > std::numeric_limits<size_t>::max() / 3ULL)
    {
        throw std::overflow_error("Quaternion_Blender::createAnnotatedDashboard: Image dimensions exceed size_t range");
    }
    const size_t total_pixels = static_cast<size_t>(total_px_u64);

    if (heatmaps_10.size() < 10)
    {
        throw std::invalid_argument("Quaternion_Blender::createAnnotatedDashboard: heatmaps_10 must contain at least 10 pathology heatmaps");
    }
    if (orig_grayscale_image.size() != total_pixels)
    {
        throw std::invalid_argument("Quaternion_Blender::createAnnotatedDashboard: orig_grayscale_image size does not match height * width");
    }
    for (size_t c = 0; c < 10; ++c)
    {
        if (heatmaps_10[c].size() != total_pixels)
        {
            throw std::invalid_argument(std::format(
                "Quaternion_Blender::createAnnotatedDashboard: heatmaps_10[{}] size ({}) does not match height * width ({})",
                c, heatmaps_10[c].size(), total_pixels));
        }
    }

    static constexpr std::array<std::string_view, 10> PATHOLOGY_LABELS = {
        "Enlarged Cardiom.",
        "Cardiomegaly",
        "Lung Lesion",
        "Airspace Opacity",
        "Edema",
        "Consolidation",
        "Atelectasis",
        "Pneumothorax",
        "Pleural Effusion",
        "Support Devices"
    };

    const uint32_t pad = 16;
    const uint32_t top_header_h = 36;
    const uint32_t card_w = 384;
    const uint32_t content_h = std::max<uint32_t>(height, 296u);

    out_dashboard_width = pad + width + pad + width + pad + card_w + pad;
    out_dashboard_height = top_header_h + content_h + pad;

    RgbColor bg_color{0, 0, 0};
    std::vector<uint8_t> canvas(static_cast<size_t>(out_dashboard_width) * out_dashboard_height * 3);
    Bitmap_Font::fillRect(canvas, out_dashboard_width, out_dashboard_height, 0, 0, out_dashboard_width, out_dashboard_height, bg_color);

    RgbColor header_text_color{200, 200, 200};
    Bitmap_Font::drawString(canvas, out_dashboard_width, out_dashboard_height, pad, 12, "(a) Original Radiograph", header_text_color);
    Bitmap_Font::drawString(canvas, out_dashboard_width, out_dashboard_height, pad + width + pad, 12, "(b) HiResCAM SLERP Overlay", header_text_color);
    Bitmap_Font::drawString(canvas, out_dashboard_width, out_dashboard_height, pad + width + pad + width + pad, 12, "(c) Pathology Localization & IoU", header_text_color);

    int p1_x = static_cast<int>(pad);
    int p1_y = static_cast<int>(top_header_h);
    Bitmap_Font::copyGrayscaleAsRgb(canvas, out_dashboard_width, out_dashboard_height, p1_x, p1_y, orig_grayscale_image, width, height);
    Bitmap_Font::drawRect(canvas, out_dashboard_width, out_dashboard_height, p1_x, p1_y, width, height, RgbColor{35, 35, 35});

    int p2_x = static_cast<int>(pad + width + pad);
    int p2_y = static_cast<int>(top_header_h);

    std::vector<std::vector<float>> target_heatmaps = heatmaps_10;
    for (size_t c = 0; c < 10; ++c) {
        if (!annotation.is_positive[c]) {
            std::fill(target_heatmaps[c].begin(), target_heatmaps[c].end(), 0.0f);
        }
    }

    auto blended_rgb = blendCompositeImage(target_heatmaps, orig_grayscale_image, height, width);
    Bitmap_Font::copyImage(canvas, out_dashboard_width, out_dashboard_height, p2_x, p2_y, blended_rgb, width, height);
    Bitmap_Font::drawRect(canvas, out_dashboard_width, out_dashboard_height, p2_x, p2_y, width, height, RgbColor{35, 35, 35});

    int card_x = static_cast<int>(pad + width + pad + width + pad);
    int card_y = static_cast<int>(top_header_h);
    int c_w = static_cast<int>(card_w);
    int c_h = static_cast<int>(content_h);

    Bitmap_Font::drawRect(canvas, out_dashboard_width, out_dashboard_height, card_x, card_y, c_w, c_h, RgbColor{35, 35, 35});

    int table_x = card_x + 16;
    int table_w = c_w - 32;
    std::string case_str = std::format("Case: {:.32}", annotation.sample_key);
    Bitmap_Font::drawString(canvas, out_dashboard_width, out_dashboard_height, table_x, card_y + 12, case_str, RgbColor{170, 175, 180});

    Bitmap_Font::fillRect(canvas, out_dashboard_width, out_dashboard_height, table_x, card_y + 30, table_w, 2, RgbColor{90, 90, 90});

    int col_swatch_x = card_x + 18;
    int col_class_x  = card_x + 36;
    int col_status_x = card_x + 210;
    int col_iou_x    = card_x + 288;

    bool any_gt_mask = false;
    bool any_prob_thr = false;
    for (size_t i = 0; i < 10; ++i)
    {
        if (annotation.task_ious[i] >= 0.0)
        {
            any_gt_mask = true;
        }
        if (annotation.class_thresholds[i] >= 0.0f &&
            std::isfinite(annotation.class_thresholds[i]) &&
            std::isfinite(annotation.max_activations[i]))
        {
            any_prob_thr = true;
        }
    }
    const bool show_prob_thr_col = (!any_gt_mask && any_prob_thr);

    RgbColor table_header_color{160, 160, 160};
    Bitmap_Font::drawString(canvas, out_dashboard_width, out_dashboard_height, col_class_x, card_y + 38, "Pathology Class", table_header_color);
    Bitmap_Font::drawString(canvas, out_dashboard_width, out_dashboard_height, col_status_x, card_y + 38, "Status", table_header_color);
    Bitmap_Font::drawString(canvas, out_dashboard_width, out_dashboard_height, col_iou_x, card_y + 38, show_prob_thr_col ? "Prob (Thr)" : "mIoU", table_header_color);

    Bitmap_Font::fillRect(canvas, out_dashboard_width, out_dashboard_height, table_x, card_y + 54, table_w, 1, RgbColor{60, 60, 60});

    size_t positive_count = 0;
    size_t valid_iou_count = 0;
    double sum_positive_iou = 0.0;

    for (size_t i = 0; i < 10; ++i)
    {
        int row_y = card_y + 60 + static_cast<int>(i) * 17;

        glm::vec3 c_rgb = palette_rgb[i];
        RgbColor swatch_col{
            static_cast<uint8_t>(c_rgb.r * 255.0f),
            static_cast<uint8_t>(c_rgb.g * 255.0f),
            static_cast<uint8_t>(c_rgb.b * 255.0f)
        };
        Bitmap_Font::fillRect(canvas, out_dashboard_width, out_dashboard_height, col_swatch_x, row_y + 2, 8, 8, swatch_col);
        Bitmap_Font::drawRect(canvas, out_dashboard_width, out_dashboard_height, col_swatch_x, row_y + 2, 8, 8, RgbColor{100, 100, 100});

        const bool has_prob_thr = (annotation.class_thresholds[i] >= 0.0f &&
                                   std::isfinite(annotation.class_thresholds[i]) &&
                                   std::isfinite(annotation.max_activations[i]));

        if (annotation.is_positive[i])
        {
            positive_count++;
            bool has_gt_mask = (annotation.task_ious[i] >= 0.0);

            Bitmap_Font::drawString(canvas, out_dashboard_width, out_dashboard_height, col_class_x, row_y, PATHOLOGY_LABELS[i], RgbColor{225, 230, 235});

            Bitmap_Font::drawString(canvas, out_dashboard_width, out_dashboard_height, col_status_x, row_y, "[+] Pos", RgbColor{140, 210, 150});

            if (has_gt_mask)
            {
                double iou_val = annotation.task_ious[i];
                sum_positive_iou += iou_val;
                valid_iou_count++;
                std::string iou_str = std::format("{:5.1f}%", iou_val * 100.0);
                Bitmap_Font::drawString(canvas, out_dashboard_width, out_dashboard_height, col_iou_x, row_y, iou_str, RgbColor{140, 210, 150});
            }
            else if (show_prob_thr_col && has_prob_thr)
            {
                std::string pt_str = std::format("{:.2f} ({:.2f})", annotation.max_activations[i], annotation.class_thresholds[i]);
                Bitmap_Font::drawString(canvas, out_dashboard_width, out_dashboard_height, col_iou_x, row_y, pt_str, RgbColor{140, 210, 150});
            }
            else
            {
                Bitmap_Font::drawString(canvas, out_dashboard_width, out_dashboard_height, col_iou_x + 12, row_y, "--", RgbColor{100, 105, 110});
            }
        }
        else
        {
            Bitmap_Font::drawString(canvas, out_dashboard_width, out_dashboard_height, col_class_x, row_y, PATHOLOGY_LABELS[i], RgbColor{115, 120, 125});

            Bitmap_Font::drawString(canvas, out_dashboard_width, out_dashboard_height, col_status_x, row_y, "[-] Neg", RgbColor{75, 80, 85});

            if (show_prob_thr_col && has_prob_thr)
            {
                std::string pt_str = std::format("{:.2f} ({:.2f})", annotation.max_activations[i], annotation.class_thresholds[i]);
                Bitmap_Font::drawString(canvas, out_dashboard_width, out_dashboard_height, col_iou_x, row_y, pt_str, RgbColor{110, 115, 120});
            }
            else
            {
                Bitmap_Font::drawString(canvas, out_dashboard_width, out_dashboard_height, col_iou_x + 12, row_y, "--", RgbColor{70, 75, 80});
            }
        }
    }

    Bitmap_Font::fillRect(canvas, out_dashboard_width, out_dashboard_height, table_x, card_y + 234, table_w, 2, RgbColor{90, 90, 90});

    std::string thresh_str = (annotation.threshold > 0.0f)
        ? std::format("Threshold: tau = {:.2f}  |  HiResCAM + Edge Attention", annotation.threshold)
        : "Threshold: Dynamic Per-Class F0.5  |  HiResCAM + Edge Attention";
    Bitmap_Font::drawString(canvas, out_dashboard_width, out_dashboard_height, table_x, card_y + 246, thresh_str, RgbColor{140, 145, 150});

    if (valid_iou_count > 0)
    {
        double mean_pos_iou = (sum_positive_iou / static_cast<double>(valid_iou_count)) * 100.0;
        std::string summary_str = std::format("Positive Targets: {}  |  Mean mIoU: {:.1f}%", positive_count, mean_pos_iou);
        Bitmap_Font::drawString(canvas, out_dashboard_width, out_dashboard_height, table_x, card_y + 266, summary_str, RgbColor{180, 215, 175});
    }
    else if (positive_count > 0)
    {
        std::string summary_str = std::format("Positive Targets: {}  |  GT Masks: None (Classification Only)", positive_count);
        Bitmap_Font::drawString(canvas, out_dashboard_width, out_dashboard_height, table_x, card_y + 266, summary_str, RgbColor{140, 145, 150});
    }
    else
    {
        const char* neg_footer = show_prob_thr_col
            ? "Positive Targets: 0  |  All Negative"
            : "Positive Targets: 0  |  No GT Pathologies";
        Bitmap_Font::drawString(canvas, out_dashboard_width, out_dashboard_height, table_x, card_y + 266, neg_footer, RgbColor{130, 135, 140});
    }

    return canvas;
}

bool Quaternion_Blender::saveToPpm(
    const std::string& output_path,
    const std::vector<uint8_t>& rgb_pixels,
    uint32_t height,
    uint32_t width)
{
    if (height == 0 || width == 0)
    {
        return false;
    }

    const uint64_t total_px_u64 = static_cast<uint64_t>(width) * height;
    if (total_px_u64 > std::numeric_limits<uint64_t>::max() / 3ULL ||
        rgb_pixels.size() != total_px_u64 * 3ULL)
    {
        return false;
    }

    std::ofstream out_file(output_path, std::ios::binary);
    if (!out_file.is_open())
    {
        return false;
    }

    std::string header = std::format("P6\n{} {}\n255\n", width, height);
    out_file.write(header.data(), static_cast<std::streamsize>(header.size()));

    out_file.write(
        reinterpret_cast<const char*>(rgb_pixels.data()),
        static_cast<std::streamsize>(rgb_pixels.size()));

    out_file.flush();
    return out_file.good();
}

bool Quaternion_Blender::saveToJpg(
    const std::string& output_path,
    const std::vector<uint8_t>& rgb_pixels,
    uint32_t height,
    uint32_t width,
    int quality)
{
    if (height == 0 || width == 0)
    {
        return false;
    }

    const uint64_t row_bytes_u64 = static_cast<uint64_t>(width) * 3ULL;
    if (width > static_cast<uint32_t>(std::numeric_limits<int>::max()) ||
        height > static_cast<uint32_t>(std::numeric_limits<int>::max()) ||
        row_bytes_u64 > static_cast<uint64_t>(std::numeric_limits<int>::max()))
    {
        return false;
    }

    const uint64_t total_px_u64 = static_cast<uint64_t>(width) * height;
    if (total_px_u64 > std::numeric_limits<uint64_t>::max() / 3ULL ||
        rgb_pixels.size() != total_px_u64 * 3ULL)
    {
        return false;
    }

    return stbi_write_jpg(
        output_path.c_str(),
        static_cast<int>(width),
        static_cast<int>(height),
        3,
        rgb_pixels.data(),
        quality
    ) != 0;
}

void Quaternion_Blender::applyDisplayNoiseGatedGamma(
    std::span<float> heatmap,
    float eps_bg,
    float gamma)
{
    if (heatmap.empty())
    {
        return;
    }

    float max_val = 0.0f;
    for (float& val : heatmap)
    {
        if (!std::isfinite(val) || val < 0.0f)
        {
            val = 0.0f;
        }
        else if (val > max_val)
        {
            max_val = val;
        }
    }

    if (max_val <= 1e-7f)
    {
        std::fill(heatmap.begin(), heatmap.end(), 0.0f);
        return;
    }

    std::vector<float> active_vals;
    active_vals.reserve(heatmap.size() / 4 + 16);
    const float active_thresh = 0.05f * max_val;
    for (float val : heatmap)
    {
        if (val > active_thresh)
        {
            active_vals.push_back(val);
        }
    }

    float denom = max_val;
    if (active_vals.size() >= 16)
    {
        const size_t p99_idx = std::min(
            active_vals.size() - 1,
            static_cast<size_t>(std::floor(0.99 * static_cast<double>(active_vals.size() - 1))));
        std::nth_element(
            active_vals.begin(),
            active_vals.begin() + static_cast<ptrdiff_t>(p99_idx),
            active_vals.end());
        if (active_vals[p99_idx] > 1e-7f)
        {
            denom = active_vals[p99_idx];
        }
    }

    const float safe_eps = std::clamp(std::isfinite(eps_bg) ? eps_bg : 0.08f, 0.0f, 0.95f);
    const float safe_gamma = (std::isfinite(gamma) && gamma > 0.0f) ? gamma : 0.55f;
    const float inv_range = 1.0f / (1.0f - safe_eps);

    for (float& val : heatmap)
    {
        const float h = std::clamp(val / denom, 0.0f, 1.0f);
        if (h <= safe_eps)
        {
            val = 0.0f;
        }
        else
        {
            const float norm = std::clamp((h - safe_eps) * inv_range, 0.0f, 1.0f);
            val = std::pow(norm, safe_gamma);
        }
    }
}

}
