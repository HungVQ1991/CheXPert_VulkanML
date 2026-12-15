#include "chexpert_app.h"

#ifdef _WIN32
#ifndef NOMINMAX
#define NOMINMAX
#endif
#ifndef WIN32_LEAN_AND_MEAN
#define WIN32_LEAN_AND_MEAN
#endif
#include <windows.h>
#include <commdlg.h>
#include <shobjidl.h>
#endif

#include "helper/json.hpp"

namespace chexpert_app
{

#ifdef _WIN32
std::wstring utf8ToWide(const std::string& utf8)
{
    if (utf8.empty())
    {
        return {};
    }
    int len = MultiByteToWideChar(CP_UTF8, 0, utf8.data(), static_cast<int>(utf8.size()), nullptr, 0);
    if (len <= 0)
    {
        return {};
    }
    std::wstring wide(static_cast<size_t>(len), L'\0');
    MultiByteToWideChar(CP_UTF8, 0, utf8.data(), static_cast<int>(utf8.size()), wide.data(), len);
    return wide;
}

std::string wideToUtf8(const std::wstring& wide)
{
    if (wide.empty())
    {
        return {};
    }
    int len = WideCharToMultiByte(CP_UTF8, 0, wide.data(), static_cast<int>(wide.size()), nullptr, 0, nullptr, nullptr);
    if (len <= 0)
    {
        return {};
    }
    std::string utf8(static_cast<size_t>(len), '\0');
    WideCharToMultiByte(CP_UTF8, 0, wide.data(), static_cast<int>(wide.size()), utf8.data(), len, nullptr, nullptr);
    return utf8;
}

std::string openWindowsFileDialog(
    const std::vector<std::pair<std::wstring, std::wstring>>& filters,
    const std::string& title,
    const std::string& default_ext)
{
    HRESULT hr = CoInitializeEx(NULL, COINIT_APARTMENTTHREADED | COINIT_DISABLE_OLE1DDE);
    bool need_uninit = SUCCEEDED(hr);

    IFileOpenDialog* file_open_dialog = nullptr;
    hr = CoCreateInstance(CLSID_FileOpenDialog, NULL, CLSCTX_ALL, IID_IFileOpenDialog, reinterpret_cast<void**>(&file_open_dialog));
    if (SUCCEEDED(hr))
    {
        if (!title.empty())
        {
            std::wstring wide_title = utf8ToWide(title);
            file_open_dialog->SetTitle(wide_title.c_str());
        }

        std::vector<COMDLG_FILTERSPEC> filter_specs;
        filter_specs.reserve(filters.size());
        for (const auto& [name, spec] : filters)
        {
            filter_specs.push_back({ name.c_str(), spec.c_str() });
        }
        if (!filter_specs.empty())
        {
            file_open_dialog->SetFileTypes(static_cast<UINT>(filter_specs.size()), filter_specs.data());
        }
        if (!default_ext.empty())
        {
            std::wstring wide_ext = utf8ToWide(default_ext);
            file_open_dialog->SetDefaultExtension(wide_ext.c_str());
        }

        wchar_t current_path[MAX_PATH];
        if (GetCurrentDirectoryW(MAX_PATH, current_path))
        {
            IShellItem* current_folder = nullptr;
            if (SUCCEEDED(SHCreateItemFromParsingName(current_path, NULL, IID_PPV_ARGS(&current_folder))))
            {
                file_open_dialog->SetFolder(current_folder);
                current_folder->Release();
            }
        }

        FILEOPENDIALOGOPTIONS dialog_options;
        if (SUCCEEDED(file_open_dialog->GetOptions(&dialog_options)))
        {
            file_open_dialog->SetOptions(dialog_options | FOS_FORCEFILESYSTEM | FOS_FILEMUSTEXIST | FOS_NOCHANGEDIR);
        }

        HWND window_handle = GetConsoleWindow();
        if (!window_handle)
        {
            window_handle = GetForegroundWindow();
        }
        if (window_handle)
        {
            SetForegroundWindow(window_handle);
        }

        hr = file_open_dialog->Show(window_handle);

        std::string result;
        if (SUCCEEDED(hr))
        {
            IShellItem* selected_item = nullptr;
            hr = file_open_dialog->GetResult(&selected_item);
            if (SUCCEEDED(hr))
            {
                PWSTR file_path_ptr = nullptr;
                hr = selected_item->GetDisplayName(SIGDN_FILESYSPATH, &file_path_ptr);
                if (SUCCEEDED(hr))
                {
                    int size_needed = WideCharToMultiByte(CP_UTF8, 0, file_path_ptr, -1, NULL, 0, NULL, NULL);
                    if (size_needed > 1)
                    {
                        result.resize(size_needed - 1);
                        WideCharToMultiByte(CP_UTF8, 0, file_path_ptr, -1, &result[0], size_needed, NULL, NULL);
                    }
                    CoTaskMemFree(file_path_ptr);
                }
                selected_item->Release();
            }
        }
        file_open_dialog->Release();
        if (need_uninit)
        {
            CoUninitialize();
        }
        if (!result.empty())
        {
            return result;
        }
        if (hr == HRESULT_FROM_WIN32(ERROR_CANCELLED))
        {
            return "";
        }
    }
    else if (need_uninit)
    {
        CoUninitialize();
    }

    wchar_t filename[MAX_PATH] = L"";
    OPENFILENAMEW open_file_name;
    ZeroMemory(&open_file_name, sizeof(open_file_name));
    open_file_name.lStructSize = sizeof(open_file_name);
    open_file_name.hwndOwner = GetConsoleWindow() ? GetConsoleWindow() : GetForegroundWindow();

    std::wstring raw_filter;
    for (const auto& [wide_name, wide_spec] : filters)
    {
        raw_filter += wide_name;
        raw_filter.push_back(L'\0');
        raw_filter += wide_spec;
        raw_filter.push_back(L'\0');
    }
    raw_filter.push_back(L'\0');

    std::wstring wide_title_fallback = utf8ToWide(title);
    std::wstring wide_ext_fallback = utf8ToWide(default_ext);
    open_file_name.lpstrFilter = raw_filter.data();
    open_file_name.lpstrFile = filename;
    open_file_name.nMaxFile = MAX_PATH;
    open_file_name.Flags = OFN_EXPLORER | OFN_FILEMUSTEXIST | OFN_PATHMUSTEXIST | OFN_NOCHANGEDIR;
    open_file_name.lpstrTitle = wide_title_fallback.empty() ? nullptr : wide_title_fallback.c_str();
    open_file_name.lpstrDefExt = wide_ext_fallback.empty() ? nullptr : wide_ext_fallback.c_str();

    if (GetOpenFileNameW(&open_file_name))
    {
        return wideToUtf8(std::wstring(filename));
    }
    return "";
}
#else
std::string openWindowsFileDialog(
    const std::vector<std::pair<std::wstring, std::wstring>>&,
    const std::string&,
    const std::string&)
{
    return "";
}
#endif

void syncGpuExecution()
{
    if (Tensor::getDefaultExecutionTarget() == Execution_Target::VULKAN_GPU)
    {
        device::synchronize();
    }
}

void syncAndCleanGpu()
{
    if (Tensor::getDefaultExecutionTarget() == Execution_Target::VULKAN_GPU)
    {
        device::collectGarbage(false);
    }
}

void fillMediastinumAndHeart(std::vector<float>& mask_data, size_t batch_size, size_t height, size_t width, int max_gap)
{
    size_t pixels_per_img = height * width;
    const int mid_x = static_cast<int>(width / 2);
    const float threshold = 0.20f;

    const size_t x_left_taper   = static_cast<size_t>(width * 0.24f);
    const size_t x_right_taper  = static_cast<size_t>(width * 0.76f);

    for (size_t b = 0; b < batch_size; ++b)
    {
        float* m_ptr = mask_data.data() + b * pixels_per_img;

        const size_t y_diaphragm_base = static_cast<size_t>(height * 0.86f);
        for (size_t x = x_left_taper; x <= x_right_taper; ++x)
        {
            int top_lung_y = -1;
            for (size_t y = static_cast<size_t>(height * 0.15f); y < static_cast<size_t>(height * 0.60f); ++y)
            {
                if (m_ptr[y * width + x] >= threshold)
                {
                    top_lung_y = static_cast<int>(y);
                    break;
                }
            }
            if (top_lung_y != -1)
            {
                for (size_t y = static_cast<size_t>(top_lung_y); y < y_diaphragm_base; ++y)
                {
                    float taper = 1.0f;
                    if (y > static_cast<size_t>(height * 0.80f))
                    {
                        taper = static_cast<float>(y_diaphragm_base - y) / static_cast<float>(y_diaphragm_base - height * 0.80f);
                    }
                    float min_w = 0.85f * std::max(taper, 0.40f);
                    m_ptr[y * width + x] = std::max(m_ptr[y * width + x], min_w);
                }
            }
        }

        const size_t y_bridge_start = static_cast<size_t>(height * 0.16f);
        const size_t y_bridge_end = static_cast<size_t>(height * 0.88f);

        for (size_t y = y_bridge_start; y < y_bridge_end; ++y)
        {
            size_t row_offset = y * width;

            int right_lung_inner = -1;
            for (int x = mid_x - 1; x >= static_cast<int>(x_left_taper); --x)
            {
                if (m_ptr[row_offset + x] >= threshold)
                {
                    right_lung_inner = x;
                    break;
                }
            }

            int left_lung_inner = -1;
            for (int x = mid_x; x < static_cast<int>(x_right_taper); ++x)
            {
                if (m_ptr[row_offset + x] >= threshold)
                {
                    left_lung_inner = x;
                    break;
                }
            }

            if (right_lung_inner != -1 && left_lung_inner != -1 &&
                (left_lung_inner - right_lung_inner) <= max_gap &&
                left_lung_inner > right_lung_inner)
            {
                float left_val = m_ptr[row_offset + right_lung_inner];
                float right_val = m_ptr[row_offset + left_lung_inner];
                float bridge_val = std::max(0.85f, std::max(left_val, right_val));

                for (int x = right_lung_inner + 1; x < left_lung_inner; ++x)
                {
                    m_ptr[row_offset + x] = std::max(m_ptr[row_offset + x], bridge_val);
                }
            }
        }

        std::vector<float> temp_buf(pixels_per_img);
        constexpr float k_gauss[5] = { 0.06136f, 0.24477f, 0.38774f, 0.24477f, 0.06136f };

        for (size_t y = 0; y < height; ++y)
        {
            size_t row = y * width;
            for (size_t x = 0; x < width; ++x)
            {
                float sum = 0.0f;
                for (int dx = -2; dx <= 2; ++dx)
                {
                    int sx = std::clamp(static_cast<int>(x) + dx, 0, static_cast<int>(width) - 1);
                    sum += k_gauss[dx + 2] * m_ptr[row + sx];
                }
                temp_buf[row + x] = sum;
            }
        }

        for (size_t y = 0; y < height; ++y)
        {
            size_t row = y * width;
            for (size_t x = 0; x < width; ++x)
            {
                float sum = 0.0f;
                for (int dy = -2; dy <= 2; ++dy)
                {
                    int sy = std::clamp(static_cast<int>(y) + dy, 0, static_cast<int>(height) - 1);
                    sum += k_gauss[dy + 2] * temp_buf[sy * width + x];
                }
                m_ptr[row + x] = sum;
            }
        }
    }
}

std::vector<float> generateBodyMask(const std::vector<float>& lung_mask_vals, size_t height, size_t width)
{
    std::vector<float> body_mask(height * width, 0.0f);

    int min_y = static_cast<int>(height);
    int max_y = 0;
    int min_x = static_cast<int>(width);
    int max_x = 0;
    bool found_lung = false;

    for (size_t y = 0; y < height; ++y)
    {
        for (size_t x = 0; x < width; ++x)
        {
            if (lung_mask_vals[y * width + x] > 0.15f)
            {
                min_y = std::min(min_y, static_cast<int>(y));
                max_y = std::max(max_y, static_cast<int>(y));
                min_x = std::min(min_x, static_cast<int>(x));
                max_x = std::max(max_x, static_cast<int>(x));
                found_lung = true;
            }
        }
    }

    if (!found_lung)
    {
        min_y = static_cast<int>(height * 0.10f);
        max_y = static_cast<int>(height * 0.85f);
        min_x = static_cast<int>(width * 0.15f);
        max_x = static_cast<int>(width * 0.85f);
    }

    int neck_top = std::max(static_cast<int>(height * 0.06f), 18);
    int bottom_limit = std::min(static_cast<int>(height * 0.94f), static_cast<int>(height) - 1);
    int lung_w = max_x - min_x;
    int left_limit = std::max(static_cast<int>(width * 0.03f), min_x - static_cast<int>(lung_w * 0.22f));
    int right_limit = std::min(static_cast<int>(width * 0.97f), max_x + static_cast<int>(lung_w * 0.22f));

    int mid_x = (min_x + max_x) / 2;
    int neck_half_w = std::max(static_cast<int>(width * 0.16f), static_cast<int>(lung_w * 0.25f));
    int shoulder_half_w = (max_x - min_x) / 2 + static_cast<int>(lung_w * 0.22f);

    for (int y = neck_top; y <= bottom_limit; ++y)
    {
        int row_left = left_limit;
        int row_right = right_limit;

        if (y < min_y)
        {
            float t = static_cast<float>(y - neck_top) / std::max(1.0f, static_cast<float>(min_y - neck_top));
            float smooth_t = 0.5f * (1.0f - std::cos(t * 3.14159265f));
            int current_half_w = static_cast<int>(neck_half_w + smooth_t * (shoulder_half_w - neck_half_w));
            row_left = std::max(left_limit, mid_x - current_half_w);
            row_right = std::min(right_limit, mid_x + current_half_w);
        }

        for (int x = 0; x < static_cast<int>(width); ++x)
        {
            if (y < static_cast<int>(height * 0.14f) && (x < static_cast<int>(width * 0.24f) || x > static_cast<int>(width * 0.76f)))
            {
                continue;
            }

            if (x >= row_left && x <= row_right)
            {
                body_mask[y * width + x] = 1.0f;
            }
        }
    }

    std::vector<float> temp_buf(height * width, 0.0f);
    constexpr float k_gauss9[9] = { 0.0162f, 0.0539f, 0.1245f, 0.2072f, 0.2464f, 0.2072f, 0.1245f, 0.0539f, 0.0162f };

    for (int pass = 0; pass < 2; ++pass)
    {
        for (size_t y = 0; y < height; ++y)
        {
            size_t row = y * width;
            for (size_t x = 0; x < width; ++x)
            {
                float sum = 0.0f;
                for (int dx = -4; dx <= 4; ++dx)
                {
                    int sx = std::clamp(static_cast<int>(x) + dx, 0, static_cast<int>(width) - 1);
                    sum += k_gauss9[dx + 4] * body_mask[row + sx];
                }
                temp_buf[row + x] = sum;
            }
        }

        for (size_t y = 0; y < height; ++y)
        {
            size_t row = y * width;
            for (size_t x = 0; x < width; ++x)
            {
                float sum = 0.0f;
                for (int dy = -4; dy <= 4; ++dy)
                {
                    int sy = std::clamp(static_cast<int>(y) + dy, 0, static_cast<int>(height) - 1);
                    sum += k_gauss9[dy + 4] * temp_buf[sy * width + x];
                }
                body_mask[row + x] = sum;
            }
        }
    }

    return body_mask;
}

Tensor downsample320to160(const Tensor& in320, Execution_Target target)
{
    Shape sh = in320.getShape();
    size_t b = sh[0];
    std::vector<float> in_data = in320.getData();
    std::vector<float> out_data(b * 160 * 160);

    for (size_t i = 0; i < b; ++i)
    {
        size_t in_base = i * (320 * 320);
        size_t out_base = i * (160 * 160);
        for (uint32_t r = 0; r < 160; ++r)
        {
            uint32_t in_r = r * 2;
            for (uint32_t c = 0; c < 160; ++c)
            {
                uint32_t in_c = c * 2;
                float p00 = in_data[in_base + in_r * 320 + in_c];
                float p01 = in_data[in_base + in_r * 320 + in_c + 1];
                float p10 = in_data[in_base + (in_r + 1) * 320 + in_c];
                float p11 = in_data[in_base + (in_r + 1) * 320 + in_c + 1];
                out_data[out_base + r * 160 + c] = 0.25f * (p00 + p01 + p10 + p11);
            }
        }
    }
    return Tensor(Shape{ b, 1, 160, 160 }, std::move(out_data), target);
}

Tensor upsample160to320(const Tensor& in160, Execution_Target target)
{
    Shape sh = in160.getShape();
    size_t b = sh[0];
    std::vector<float> in_data = in160.getData();
    std::vector<float> out_data(b * 320 * 320);

    for (size_t i = 0; i < b; ++i)
    {
        resampleBilinearClamped(
            in_data.data() + i * (160 * 160),
            160u,
            160u,
            1.0f,
            out_data.data() + i * (320 * 320),
            320u,
            320u);
    }
    return Tensor(Shape{ b, 1, 320, 320 }, std::move(out_data), target);
}

Tensor generateUnetMask(Neural_Network* unet, const Tensor& images)
{
    if (!unet)
    {
        return Tensor();
    }

    const Execution_Target target = images.getExecutionTarget();
    size_t b_size = images.getShape()[0];
    size_t micro_b = (target == Execution_Target::VULKAN_GPU && b_size > 2) ? 2 : b_size;

    Tensor lung_masks;
    if (micro_b < b_size)
    {
        Shape mask_shape = images.getShape();
        std::vector<float> zeros(mask_shape.getTotalElements(), 0.0f);
        lung_masks = Tensor(mask_shape, std::move(zeros), target);

        for (size_t offset = 0; offset < b_size; offset += micro_b)
        {
            size_t cur_chunk = std::min(micro_b, b_size - offset);
            Tensor sub_img = images.slice(0, offset, cur_chunk).contiguous();
            Tensor sub_160 = downsample320to160(sub_img, target);
            Tensor sub_mask_160 = unet->forward(sub_160);
            syncGpuExecution();
            unet->reset();
            Tensor sub_mask_320 = upsample160to320(sub_mask_160, target);
            lung_masks.updateSlice(0, offset, sub_mask_320);
            sub_img = Tensor();
            sub_160 = Tensor();
            sub_mask_160 = Tensor();
            sub_mask_320 = Tensor();
            syncAndCleanGpu();
        }
    }
    else
    {
        Tensor in_160 = downsample320to160(images, target);
        Tensor mask_160 = unet->forward(in_160);
        syncGpuExecution();
        unet->reset();
        lung_masks = upsample160to320(mask_160, target);
    }
    return lung_masks;
}

void packTwoChannelBatchAugmentedInto(
    const Tensor& images,
    const Tensor& masks,
    std::span<const Sample_Augment_Transform> transforms,
    std::vector<float>& out_packed,
    std::vector<float>& warped_mask_scratch)
{
    Shape img_shape = images.getShape();
    size_t b = img_shape[0];
    size_t h = 320;
    size_t w = 320;
    if (img_shape.getRank() >= 4)
    {
        h = img_shape[2];
        w = img_shape[3];
    }
    size_t hw = h * w;

    const std::vector<float>& img_data = images.getData();
    std::vector<float> mask_data;
    if (!masks.isEmpty())
    {
        mask_data = masks.getData();
    }

    warped_mask_scratch.resize(hw);
    out_packed.resize(b * hw * 2);
    for (size_t s = 0; s < b; ++s)
    {
        size_t src_base = s * hw;
        size_t dst_base = s * (hw * 2);
        const float* mask_ptr = nullptr;
        if (!mask_data.empty())
        {
            if (s < transforms.size() && !transforms[s].isSpatialIdentity())
            {
                applySpatialAugmentFloat(
                    mask_data.data() + src_base,
                    warped_mask_scratch.data(),
                    static_cast<uint32_t>(h),
                    static_cast<uint32_t>(w),
                    transforms[s],
                    true);
                mask_ptr = warped_mask_scratch.data();
            }
            else
            {
                mask_ptr = mask_data.data() + src_base;
            }
        }

        for (size_t p = 0; p < hw; ++p)
        {
            out_packed[dst_base + p * 2 + 0] = img_data[src_base + p];
            out_packed[dst_base + p * 2 + 1] = mask_ptr ? std::clamp(mask_ptr[p], 0.0f, 1.0f) : 1.0f;
        }
    }
}

Tensor createTwoChannelBatchAugmented(
    const Tensor& images,
    const Tensor& masks,
    std::span<const Sample_Augment_Transform> transforms,
    Execution_Target target)
{
    Shape img_shape = images.getShape();
    size_t b = img_shape[0];
    size_t h = 320;
    size_t w = 320;
    if (img_shape.getRank() >= 4)
    {
        h = img_shape[2];
        w = img_shape[3];
    }
    std::vector<float> warped_mask;
    std::vector<float> packed_data;
    packTwoChannelBatchAugmentedInto(images, masks, transforms, packed_data, warped_mask);
    return Tensor(Shape{ b, h, w, 2 }, std::move(packed_data), target);
}

Tensor createTwoChannelBatch(const Tensor& images, const Tensor& masks)
{
    return createTwoChannelBatchAugmented(images, masks, {}, images.getExecutionTarget());
}

Tensor flipHorizontal(const Tensor& input_tensor)
{
    const Execution_Target target = input_tensor.getExecutionTarget();
    Shape s = input_tensor.getShape();
    if (s.getRank() < 4)
    {
        return input_tensor;
    }

    const std::vector<float>& src = input_tensor.getData();
    std::vector<float> dst(src.size());

    if (s.getRank() == 4 && s[1] == 320 && s[2] == 320)
    {
        size_t b = s[0];
        size_t h = s[1];
        size_t w = s[2];
        size_t c = s[3];
        for (size_t batch_idx = 0; batch_idx < b; ++batch_idx)
        {
            for (size_t y = 0; y < h; ++y)
            {
                for (size_t x = 0; x < w; ++x)
                {
                    size_t src_x = w - 1 - x;
                    for (size_t ch = 0; ch < c; ++ch)
                    {
                        size_t dst_idx = ((batch_idx * h + y) * w + x) * c + ch;
                        size_t src_idx = ((batch_idx * h + y) * w + src_x) * c + ch;
                        dst[dst_idx] = src[src_idx];
                    }
                }
            }
        }
    }
    else if (s.getRank() == 4 && s[2] == 320 && s[3] == 320)
    {
        size_t b = s[0];
        size_t c = s[1];
        size_t h = s[2];
        size_t w = s[3];
        for (size_t batch_idx = 0; batch_idx < b; ++batch_idx)
        {
            for (size_t ch = 0; ch < c; ++ch)
            {
                for (size_t y = 0; y < h; ++y)
                {
                    for (size_t x = 0; x < w; ++x)
                    {
                        size_t src_x = w - 1 - x;
                        size_t dst_idx = ((batch_idx * c + ch) * h + y) * w + x;
                        size_t src_idx = ((batch_idx * c + ch) * h + y) * w + src_x;
                        dst[dst_idx] = src[src_idx];
                    }
                }
            }
        }
    }
    else
    {
        return input_tensor;
    }

    return Tensor(s, std::move(dst), target);
}

Tensor centerCropResizeBatch(const Tensor& input_tensor, float crop_fraction)
{
    const Execution_Target target = input_tensor.getExecutionTarget();
    const Shape s = input_tensor.getShape();
    if (s.getRank() != 4)
    {
        return input_tensor;
    }
    const float safe_frac = std::clamp(crop_fraction, 0.50f, 1.0f);
    const bool is_nhwc = (s[1] == 320 && s[2] == 320);
    const bool is_nchw = (!is_nhwc && s[2] == 320 && s[3] == 320);
    if (!is_nhwc && !is_nchw)
    {
        return input_tensor;
    }

    const size_t b = s[0];
    const size_t h = 320;
    const size_t w = 320;
    const size_t c = is_nhwc ? s[3] : s[1];
    const std::vector<float>& src = input_tensor.getData();
    std::vector<float> dst(src.size(), 0.0f);

    const float max_x = static_cast<float>(w - 1);
    const float max_y = static_cast<float>(h - 1);
    const float crop_w = safe_frac * max_x;
    const float crop_h = safe_frac * max_y;
    const float x0 = 0.5f * (max_x - crop_w);
    const float y0 = 0.5f * (max_y - crop_h);

    for (size_t bi = 0; bi < b; ++bi)
    {
        for (size_t y = 0; y < h; ++y)
        {
            const float sy = std::clamp(y0 + (static_cast<float>(y) / max_y) * crop_h, 0.0f, max_y);
            const size_t iy0 = static_cast<size_t>(sy);
            const size_t iy1 = std::min(iy0 + 1, h - 1);
            const float fy = sy - static_cast<float>(iy0);

            for (size_t x = 0; x < w; ++x)
            {
                const float sx = std::clamp(x0 + (static_cast<float>(x) / max_x) * crop_w, 0.0f, max_x);
                const size_t ix0 = static_cast<size_t>(sx);
                const size_t ix1 = std::min(ix0 + 1, w - 1);
                const float fx = sx - static_cast<float>(ix0);

                for (size_t ch = 0; ch < c; ++ch)
                {
                    auto at = [&](size_t yy, size_t xx) -> float
                    {
                        const size_t idx = is_nhwc
                            ? (((bi * h + yy) * w + xx) * c + ch)
                            : (((bi * c + ch) * h + yy) * w + xx);
                        return src[idx];
                    };
                    const float top = at(iy0, ix0) + fx * (at(iy0, ix1) - at(iy0, ix0));
                    const float bot = at(iy1, ix0) + fx * (at(iy1, ix1) - at(iy1, ix0));
                    const float val = top + fy * (bot - top);
                    const size_t dst_idx = is_nhwc
                        ? (((bi * h + y) * w + x) * c + ch)
                        : (((bi * c + ch) * h + y) * w + x);
                    dst[dst_idx] = val;
                }
            }
        }
    }
    return Tensor(s, std::move(dst), target);
}

std::vector<float> forwardWithTtaLogits(Neural_Network& net, const Tensor& batch_images, size_t tta_views)
{
    Tensor logits = net.forward(batch_images);
    syncGpuExecution();
    std::vector<float> acc = logits.getData();
    if (acc.empty() || tta_views <= 1)
    {
        return acc;
    }

    const size_t eff_views = (tta_views >= 4) ? 4 : 2;
    auto accumulateView = [&](const Tensor& view_tensor)
    {
        net.reset();
        Tensor v_logits = net.forward(view_tensor);
        syncGpuExecution();
        const auto& vd = v_logits.getData();
        const size_t n = std::min(acc.size(), vd.size());
        for (size_t i = 0; i < n; ++i)
        {
            acc[i] += vd[i];
        }
    };

    Tensor flipped = flipHorizontal(batch_images);
    accumulateView(flipped);

    if (eff_views == 4)
    {
        Tensor cropped = centerCropResizeBatch(batch_images, 0.92f);
        accumulateView(cropped);
        Tensor cropped_flip = flipHorizontal(cropped);
        accumulateView(cropped_flip);
    }

    const float inv_n = 1.0f / static_cast<float>(eff_views);
    for (float& v : acc)
    {
        v *= inv_n;
    }
    net.reset();
    return acc;
}

void applyLabelHierarchyToArray(std::array<float, 10>& probs, float ecm_alpha, float opacity_alpha)
{
    if (ecm_alpha > 0.0f && std::isfinite(probs[1]))
    {
        probs[0] = std::clamp(std::max(probs[0], ecm_alpha * probs[1]), 0.0f, 1.0f);
    }
    if (opacity_alpha > 0.0f)
    {
        float max_child = 0.0f;
        for (const size_t c : { size_t(2), size_t(4), size_t(5), size_t(6) })
        {
            if (std::isfinite(probs[c]))
            {
                max_child = std::max(max_child, probs[c]);
            }
        }
        probs[3] = std::clamp(std::max(probs[3], opacity_alpha * max_child), 0.0f, 1.0f);
    }
}

void applyLabelHierarchyProbs(std::vector<std::vector<float>>& all_probs, float ecm_alpha, float opacity_alpha)
{
    if ((ecm_alpha <= 0.0f && opacity_alpha <= 0.0f) || all_probs.size() < 10)
    {
        return;
    }
    const size_t n = all_probs[0].size();
    for (size_t s = 0; s < n; ++s)
    {
        if (ecm_alpha > 0.0f && s < all_probs[1].size() && std::isfinite(all_probs[1][s]))
        {
            all_probs[0][s] = std::clamp(std::max(all_probs[0][s], ecm_alpha * all_probs[1][s]), 0.0f, 1.0f);
        }
        if (opacity_alpha > 0.0f && s < all_probs[3].size())
        {
            float max_child = 0.0f;
            for (const size_t c : { size_t(2), size_t(4), size_t(5), size_t(6) })
            {
                if (s < all_probs[c].size() && std::isfinite(all_probs[c][s]))
                {
                    max_child = std::max(max_child, all_probs[c][s]);
                }
            }
            all_probs[3][s] = std::clamp(std::max(all_probs[3][s], opacity_alpha * max_child), 0.0f, 1.0f);
        }
    }
}

float fitScalarTemperature(
    const std::vector<std::vector<float>>& logits_per_class,
    const std::vector<std::vector<float>>& labels_per_class)
{
    if (logits_per_class.size() < 10 || labels_per_class.size() < 10)
    {
        return 1.0f;
    }
    auto nllAtTemp = [&](double temp) -> double
    {
        double sum_nll = 0.0;
        size_t count = 0;
        const double inv_t = 1.0 / temp;
        for (size_t c = 0; c < 10; ++c)
        {
            const size_t n = std::min(logits_per_class[c].size(), labels_per_class[c].size());
            for (size_t i = 0; i < n; ++i)
            {
                const float y = labels_per_class[c][i];
                const float z = logits_per_class[c][i];
                if (!std::isfinite(y) || y < 0.0f || !std::isfinite(z))
                {
                    continue;
                }
                const double x = static_cast<double>(z) * inv_t;
                const double softplus = (x >= 0.0) ? (x + std::log1p(std::exp(-x))) : std::log1p(std::exp(x));
                sum_nll += softplus - static_cast<double>(y) * x;
                ++count;
            }
        }
        return (count > 0) ? (sum_nll / static_cast<double>(count)) : 0.0;
    };

    double best_t = 1.0;
    double best_nll = nllAtTemp(1.0);
    for (int i = 0; i <= 75; ++i)
    {
        const double cand = 0.25 + 0.05 * static_cast<double>(i);
        const double val = nllAtTemp(cand);
        if (val < best_nll)
        {
            best_nll = val;
            best_t = cand;
        }
    }

    double lo = std::max(0.25, best_t - 0.05);
    double hi = std::min(4.0, best_t + 0.05);
    constexpr double kInvPhi = 0.6180339887498948482;
    double c = hi - kInvPhi * (hi - lo);
    double d = lo + kInvPhi * (hi - lo);
    double fc = nllAtTemp(c);
    double fd = nllAtTemp(d);
    for (int iter = 0; iter < 32; ++iter)
    {
        if (fc < fd)
        {
            hi = d;
            d = c;
            fd = fc;
            c = hi - kInvPhi * (hi - lo);
            fc = nllAtTemp(c);
        }
        else
        {
            lo = c;
            c = d;
            fc = fd;
            d = lo + kInvPhi * (hi - lo);
            fd = nllAtTemp(d);
        }
    }
    const double mid = 0.5 * (lo + hi);
    const double fmid = nllAtTemp(mid);
    if (fmid < best_nll)
    {
        best_t = mid;
    }
    return static_cast<float>(std::clamp(best_t, 0.25, 4.0));
}

bool isTwoChannelClassifier(const Neural_Network& net)
{
    if (net.getLayerCount() == 0) return false;
    if (const auto* ms = dynamic_cast<const Multi_Scale_ResNet18_Balanced_Layer*>(net.getLayers()[0].get()))
    {
        return ms->getInputChannels() == 2;
    }
    if (const auto* ms34 = dynamic_cast<const Multi_Scale_ResNet34D_Layer*>(net.getLayers()[0].get()))
    {
        return ms34->getInputChannels() == 2;
    }
    const auto* conv = dynamic_cast<const Conv2d_Layer*>(net.getLayers()[0].get());
    return conv && conv->getInputChannels() == 2;
}

bool ensureTwoChannelStem(Neural_Network& net)
{
    const Execution_Target target = net.getExecutionTarget();
    if (net.getLayerCount() == 0) return false;
    if (auto* ms34 = dynamic_cast<Multi_Scale_ResNet34D_Layer*>(net.getLayers()[0].get()))
    {
        return ms34->getInputChannels() == 2;
    }
    if (auto* ms = dynamic_cast<Multi_Scale_ResNet18_Balanced_Layer*>(net.getLayers()[0].get()))
    {
        if (ms->getInputChannels() == 2) return true;
        if (ms->getInputChannels() == 1)
        {
            if (!ms->expandStemFrom1To2Channels())
            {
                std::cerr << "  [WARN] Failed to expand Multi_Scale_ResNet18 stem from 1 to 2 channels.\n";
                return false;
            }
            if (net.getTrainingContext().hasOptimizer())
            {
                net.getTrainingContext().getOptimizer().reset();
            }
            net.invalidateStaticGraph();
            std::cout << "  [OK] Expanded Multi_Scale_ResNet18 stem 1 -> 2 channels (zero-initialized mask channel).\n";
            return true;
        }
        return false;
    }
    auto* conv = dynamic_cast<Conv2d_Layer*>(net.getLayers()[0].get());
    if (!conv) return false;
    if (conv->getInputChannels() == 2)
    {
        return true;
    }

    std::cout << ">> Expanding Conv2d stem: 1 -> 2 channels [Image, Lung_Mask]...\n";
    Tensor old_w = conv->getWeights();
    Tensor old_b = conv->getBiases();
    auto old_w_data = old_w.getData();
    auto old_b_data = old_b.getData();

    if (conv->getInputChannels() != 1 ||
        conv->getOutputChannels() != 32 ||
        conv->getKernelSize() != 3 ||
        old_w_data.size() < 288 ||
        old_b_data.size() < 32)
    {
        std::cerr << "  [WARN] Incompatible Conv2d stem shape (expected in=1, out=32, k=3); skipping 2-channel expansion.\n";
        return false;
    }

    std::vector<float> new_w_data(576, 0.0f);
    for (size_t ky = 0; ky < 3; ++ky)
    {
        for (size_t kx = 0; kx < 3; ++kx)
        {
            for (size_t oc = 0; oc < 32; ++oc)
            {
                size_t old_idx = (ky * 3 + kx) * 32 + oc;
                size_t new_idx = (ky * 3 + kx) * (2 * 32) + oc;
                new_w_data[new_idx] = old_w_data[old_idx];
            }
        }
    }

    auto new_conv = std::make_unique<Conv2d_Layer>(320, 320, 2, 32, 3, 2, 1, target);
    new_conv->setMixedPrecision(net.isMixedPrecisionEnabled());
    new_conv->setAccumulated(net.isGradientAccumulationEnabled());
    new_conv->setWeights(Tensor(1, 576, std::move(new_w_data), target));
    new_conv->setBiases(Tensor(1, 32, old_b_data, target));

    net.getLayers()[0] = std::move(new_conv);
    if (net.getTrainingContext().hasOptimizer())
    {
        net.getTrainingContext().getOptimizer().reset();
    }
    if (target == Execution_Target::VULKAN_GPU)
    {
        device::executePendingTransfers();
    }
    net.invalidateStaticGraph();
    std::cout << "  [OK] Expanded Conv2d stem to 2 channels (+288 params, mask channel zero-initialized).\n";
    return true;
}

Tensor applyUnetMask(Neural_Network* unet, const Tensor& images,
                     Tensor* out_mask, float residual_alpha,
                     bool preserve_mediastinum,
                     Tensor* out_raw_pred)
{
    if (!unet)
    {
        return images;
    }

    Tensor lung_masks = generateUnetMask(unet, images);
    size_t b_size = images.getShape()[0];
    std::vector<float> mask_vec = lung_masks.getData();
    uint32_t img_h = 320;
    uint32_t img_w = 320;
    if (images.getShape().getRank() >= 4)
    {
        img_h = static_cast<uint32_t>(images.getShape()[2]);
        img_w = static_cast<uint32_t>(images.getShape()[3]);
    }

    if (out_raw_pred)
    {
        *out_raw_pred = Tensor(images.getShape(), mask_vec, Execution_Target::CPU);
    }

    if (preserve_mediastinum)
    {
        fillMediastinumAndHeart(mask_vec, b_size, img_h, img_w);
    }

    if (out_mask)
    {
        *out_mask = Tensor(images.getShape(), mask_vec, Execution_Target::CPU);
    }

    const float norm_mean = 0.485f;
    const float norm_std = 0.229f;
    const float mean_div_std = norm_mean / norm_std;

    std::vector<float> img_vec = images.getData();
    size_t total_elements = img_vec.size();

    for (size_t i = 0; i < total_elements; ++i)
    {
        float m = std::clamp(mask_vec[i], 0.0f, 1.0f);
        float w = residual_alpha + (1.0f - residual_alpha) * m;
        img_vec[i] = img_vec[i] * w - mean_div_std * (1.0f - w);
    }

    return Tensor(images.getShape(), std::move(img_vec), images.getExecutionTarget());
}

bool saveThresholdsToJson(
    const std::string& path,
    const std::array<float, 10>& thresholds,
    float temperature,
    float hierarchy_alpha,
    float hierarchy_opacity_alpha,
    const std::vector<float>& model_temperatures)
{
    std::string out_path = path.empty() ? "chexpert_thresholds.json" : path;
    if (!out_path.ends_with(".json") && !out_path.ends_with(".JSON"))
    {
        out_path += ".json";
    }
    out_path = resolveWritableFilePath(out_path);
    try
    {
        std::filesystem::path fs_path(out_path);
        if (fs_path.has_parent_path())
        {
            std::error_code ec;
            std::filesystem::create_directories(fs_path.parent_path(), ec);
        }
        std::ofstream out(out_path, std::ios::trunc);
        if (!out.is_open())
        {
            std::cerr << "[ERROR] Cannot open JSON file for writing: " << out_path << "\n";
            return false;
        }

        nlohmann::ordered_json json_data;
        json_data["format"] = "chexpert_thresholds";
        json_data["version"] = 1;
        json_data["num_classes"] = 10;

        nlohmann::ordered_json threshold_map;
        std::vector<double> threshold_list;
        for (size_t c = 0; c < 10; ++c)
        {
            double val = std::round(static_cast<double>(thresholds[c]) * 10000.0) / 10000.0;
            threshold_map[CHEXLOCALIZE_10_NAMES[c]] = val;
            threshold_list.push_back(val);
        }
        json_data["thresholds"] = threshold_map;
        json_data["threshold_list"] = threshold_list;
        if (std::isfinite(temperature) && std::abs(temperature - 1.0f) > 1e-4f)
        {
            json_data["temperature"] = std::round(static_cast<double>(temperature) * 10000.0) / 10000.0;
        }
        if (model_temperatures.size() >= 2)
        {
            std::vector<double> mt_list;
            mt_list.reserve(model_temperatures.size());
            for (float mt : model_temperatures)
            {
                mt_list.push_back(std::round(static_cast<double>(mt) * 10000.0) / 10000.0);
            }
            json_data["model_temperatures"] = mt_list;
        }
        if (std::isfinite(hierarchy_alpha) && hierarchy_alpha > 1e-4f)
        {
            json_data["hierarchy_alpha"] = std::round(static_cast<double>(hierarchy_alpha) * 10000.0) / 10000.0;
        }
        if (std::isfinite(hierarchy_opacity_alpha) && hierarchy_opacity_alpha > 1e-4f)
        {
            json_data["hierarchy_opacity_alpha"] = std::round(static_cast<double>(hierarchy_opacity_alpha) * 10000.0) / 10000.0;
        }

        out << json_data.dump(4) << "\n";
        out.flush();
        if (!out.good())
        {
            std::cerr << "[ERROR] Failed to write JSON file: " << out_path << "\n";
            return false;
        }
        current_thresholds_path = out_path;
        std::cout << "[INFO] Saved thresholds to: " << out_path << "\n";
        return true;
    }
    catch (const std::exception& e)
    {
        std::cerr << "[ERROR] Failed writing JSON file (" << out_path << "): " << e.what() << "\n";
        return false;
    }
}

bool loadThresholdsFromJson(
    const std::string& path,
    std::array<float, 10>& thresholds,
    float* out_temperature,
    float* out_hierarchy_alpha,
    float* out_hierarchy_opacity_alpha,
    std::vector<float>* out_model_temperatures)
{
    const std::string resolved_path = resolveInputFilePath(path);
    if (resolved_path.empty() || !std::filesystem::exists(resolved_path))
    {
        return false;
    }
    try
    {
        std::ifstream in(resolved_path);
        if (!in.is_open())
        {
            return false;
        }

        nlohmann::json json_data = nlohmann::json::parse(in);
        std::array<float, 10> loaded = thresholds;

        if (json_data.contains("thresholds") && json_data["thresholds"].is_object())
        {
            const auto& threshold_map = json_data["thresholds"];
            for (size_t c = 0; c < 10; ++c)
            {
                std::string key = CHEXLOCALIZE_10_NAMES[c];
                if (threshold_map.contains(key) && threshold_map[key].is_number())
                {
                    loaded[c] = threshold_map[key].get<float>();
                }
            }
        }
        else if (json_data.contains("threshold_list") && json_data["threshold_list"].is_array())
        {
            const auto& arr = json_data["threshold_list"];
            for (size_t c = 0; c < std::min(size_t(10), arr.size()); ++c)
            {
                if (arr[c].is_number())
                {
                    loaded[c] = arr[c].get<float>();
                }
            }
        }
        else if (json_data.is_array())
        {
            for (size_t c = 0; c < std::min(size_t(10), json_data.size()); ++c)
            {
                if (json_data[c].is_number())
                {
                    loaded[c] = json_data[c].get<float>();
                }
            }
        }
        else
        {
            return false;
        }

        for (size_t c = 0; c < 10; ++c)
        {
            thresholds[c] = std::clamp(loaded[c], 0.001f, 0.999f);
        }

        if (out_temperature)
        {
            float t_val = 1.0f;
            if (json_data.is_object() && json_data.contains("temperature") && json_data["temperature"].is_number())
            {
                const float raw_t = json_data["temperature"].get<float>();
                if (std::isfinite(raw_t) && raw_t > 0.0f) t_val = std::clamp(raw_t, 0.10f, 10.0f);
            }
            *out_temperature = t_val;
        }
        if (out_hierarchy_alpha)
        {
            float h_val = 0.0f;
            if (json_data.is_object() && json_data.contains("hierarchy_alpha") && json_data["hierarchy_alpha"].is_number())
            {
                const float raw_h = json_data["hierarchy_alpha"].get<float>();
                if (std::isfinite(raw_h)) h_val = std::clamp(raw_h, 0.0f, 1.0f);
            }
            *out_hierarchy_alpha = h_val;
        }
        if (out_hierarchy_opacity_alpha)
        {
            float ho_val = 0.0f;
            if (json_data.is_object() && json_data.contains("hierarchy_opacity_alpha") && json_data["hierarchy_opacity_alpha"].is_number())
            {
                const float raw_ho = json_data["hierarchy_opacity_alpha"].get<float>();
                if (std::isfinite(raw_ho)) ho_val = std::clamp(raw_ho, 0.0f, 1.0f);
            }
            *out_hierarchy_opacity_alpha = ho_val;
        }
        if (out_model_temperatures)
        {
            out_model_temperatures->clear();
            if (json_data.is_object() && json_data.contains("model_temperatures") && json_data["model_temperatures"].is_array())
            {
                for (const auto& el : json_data["model_temperatures"])
                {
                    if (el.is_number())
                    {
                        const float raw_mt = el.get<float>();
                        out_model_temperatures->push_back(
                            (std::isfinite(raw_mt) && raw_mt > 0.0f) ? std::clamp(raw_mt, 0.10f, 10.0f) : 1.0f);
                    }
                }
            }
        }

        current_thresholds_path = resolved_path;
        std::cout << "[INFO] Loaded thresholds from JSON: " << resolved_path << "\n";
        return true;
    }
    catch (const std::exception& e)
    {
        std::cerr << "[ERROR] Failed parsing JSON (" << resolved_path << "): " << e.what() << "\n";
        return false;
    }
}

bool tryAutoLoadThresholds(const std::string& specific_path)
{
    if (!specific_path.empty())
    {
        const std::string resolved_specific = resolveInputFilePath(specific_path);
        if (loadThresholdsFromJson(resolved_specific, optimal_thresholds))
        {
            current_thresholds_path = resolved_specific;
            return true;
        }
        return false;
    }
    const std::vector<std::string> candidate_paths = {
        "output/chexpert/chexpert_thresholds.json",
        "chexpert_thresholds.json",
        "data/chexpert_thresholds.json" };
    for (const auto& candidate : candidate_paths)
    {
        const std::string resolved = resolveInputFilePath(candidate);
        if (std::filesystem::exists(resolved))
        {
            if (loadThresholdsFromJson(resolved, optimal_thresholds))
            {
                current_thresholds_path = resolved;
                return true;
            }
        }
    }
    return false;
}

Dataset_Index loadOrBuildDatasetIndex(
    const std::string& bin_path,
    const CheXpert_Dataset& dataset,
    Uncertainty_Policy policy)
{
    Dataset_Index index;
    size_t total_samples = dataset.size();
    if (total_samples == 0)
    {
        return index;
    }

    std::error_code fs_ec;
    uint64_t current_bin_size = std::filesystem::file_size(bin_path, fs_ec);
    if (fs_ec)
    {
        current_bin_size = 0;
    }

    std::filesystem::path file_path(bin_path);
    std::string cache_path = file_path.replace_extension(".idx").string();

    if (std::filesystem::is_regular_file(cache_path, fs_ec))
    {
        try
        {
            std::ifstream cache_in(cache_path, std::ios::binary);
            if (cache_in.is_open())
            {
                Dataset_Index_Cache_Header header{};
                cache_in.read(reinterpret_cast<char*>(&header), sizeof(header));
                if (static_cast<bool>(cache_in) &&
                    header.magic[0] == 'C' && header.magic[1] == 'X' && header.magic[2] == 'P' && header.magic[3] == '2' &&
                    header.uncertainty_policy == static_cast<uint32_t>(policy) &&
                    (current_bin_size == 0 || header.bin_file_size == current_bin_size) &&
                    header.total_samples == static_cast<uint64_t>(total_samples) &&
                    header.num_classes == 10 &&
                    header.num_pos <= total_samples &&
                    header.num_neg <= total_samples)
                {
                    bool counts_valid = true;
                    for (size_t c = 0; c < 10; ++c)
                    {
                        if (header.class_pos_counts[c] > total_samples)
                        {
                            counts_valid = false;
                            break;
                        }
                    }

                    if (counts_valid)
                    {
                        Dataset_Index candidate;
                        std::vector<uint32_t> buffer;

                        auto readIndexVec = [&](std::vector<size_t>& dst, uint32_t count) -> bool
                        {
                            dst.clear();
                            if (count == 0)
                            {
                                return true;
                            }
                            buffer.resize(count);
                            cache_in.read(reinterpret_cast<char*>(buffer.data()), static_cast<std::streamsize>(static_cast<uint64_t>(count) * sizeof(uint32_t)));
                            if (!static_cast<bool>(cache_in))
                            {
                                return false;
                            }
                            dst.reserve(count);
                            for (uint32_t idx_val : buffer)
                            {
                                if (static_cast<size_t>(idx_val) >= total_samples)
                                {
                                    return false;
                                }
                                dst.push_back(static_cast<size_t>(idx_val));
                            }
                            return true;
                        };

                        bool ok = readIndexVec(candidate.pos_indices, header.num_pos) &&
                                  readIndexVec(candidate.neg_indices, header.num_neg);
                        for (size_t c = 0; c < 10 && ok; ++c)
                        {
                            ok = readIndexVec(candidate.class_pos_indices[c], header.class_pos_counts[c]);
                        }

                        if (ok)
                        {
                            std::cout << std::format("  [INDEX] Loaded dataset index cache: {}\n", cache_path);
                            return candidate;
                        }
                    }
                }
            }
        }
        catch (const std::exception& e)
        {
            std::cerr << "  [WARN] Failed to load index cache (.idx), rebuilding: " << e.what() << "\n";
        }
    }

    std::cout << std::format("  [INDEX] Scanning {} samples for balanced class indexing...\n", total_samples);
    auto scan_start = std::chrono::high_resolution_clock::now();

    std::ifstream bin_in(bin_path, std::ios::binary);
    if (!bin_in.is_open())
    {
        throw std::runtime_error(std::format("Cannot open dataset file for indexing: {}", bin_path));
    }

    BinaryHeader bin_header = dataset.getHeader();
    size_t record_size = bin_header.record_size;
    uint32_t num_raw_classes = bin_header.num_classes;
    if (num_raw_classes < 14)
    {
        throw std::runtime_error(std::format(
            "loadOrBuildDatasetIndex: Dataset '{}' requires at least 14 label classes (got {})",
            bin_path, num_raw_classes));
    }

    std::vector<float> raw_labels(num_raw_classes);
    for (size_t i = 0; i < total_samples; ++i)
    {
        bin_in.seekg(static_cast<std::streamoff>(sizeof(BinaryHeader) + i * record_size + 8), std::ios::beg);
        bin_in.read(reinterpret_cast<char*>(raw_labels.data()), static_cast<std::streamsize>(num_raw_classes * sizeof(float)));
        if (!bin_in)
        {
            throw std::runtime_error(std::format(
                "loadOrBuildDatasetIndex: Failed reading labels for sample {} from '{}'", i, bin_path));
        }

        bool has_pos = false;
        for (size_t c = 0; c < 10; ++c)
        {
            size_t src_c = CHEXLOCALIZE_10_INDICES[c];
            if (src_c >= num_raw_classes)
            {
                throw std::out_of_range("loadOrBuildDatasetIndex: Label class index out of bounds");
            }
            float val = raw_labels[src_c];
            bool is_pos = false;
            if (val > 0.5f)
            {
                is_pos = true;
            }
            else if (val == -1.0f)
            {
                if (policy == Uncertainty_Policy::U_ONES)
                {
                    is_pos = true;
                }
                else if (policy == Uncertainty_Policy::U_STANFORD)
                {
                    is_pos = (c == 4 || c == 6);
                }
                else if (policy == Uncertainty_Policy::U_SOFT_MULTI_LABEL)
                {
                    is_pos = (SOFT_LABEL_Q_10[c] >= 0.5f);
                }
                else if (policy == Uncertainty_Policy::U_IGNORE_SELECTIVE)
                {
                    is_pos = (c == 3 || c == 4 || c == 6 || c == 8);
                }
            }
            if (is_pos)
            {
                index.class_pos_indices[c].push_back(i);
                has_pos = true;
            }
        }
        if (has_pos)
        {
            index.pos_indices.push_back(i);
        }
        else
        {
            index.neg_indices.push_back(i);
        }
    }

    auto scan_end = std::chrono::high_resolution_clock::now();
    double scan_sec = std::chrono::duration<double>(scan_end - scan_start).count();
    std::cout << std::format("  [INDEX] Indexed in {:.2f}s (pos={}, neg={})\n",
        scan_sec, index.pos_indices.size(), index.neg_indices.size());

    std::string tmp_cache_path = cache_path + ".tmp";
    try
    {
        std::ofstream cache_out(tmp_cache_path, std::ios::binary | std::ios::trunc);
        if (cache_out.is_open())
        {
            Dataset_Index_Cache_Header header{};
            header.magic[0] = 'C';
            header.magic[1] = 'X';
            header.magic[2] = 'P';
            header.magic[3] = '2';
            header.uncertainty_policy = static_cast<uint32_t>(policy);
            header.bin_file_size = current_bin_size;
            header.total_samples = static_cast<uint64_t>(total_samples);
            header.num_classes = 10;
            header.num_pos = static_cast<uint32_t>(index.pos_indices.size());
            header.num_neg = static_cast<uint32_t>(index.neg_indices.size());
            for (size_t c = 0; c < 10; ++c)
            {
                header.class_pos_counts[c] = static_cast<uint32_t>(index.class_pos_indices[c].size());
            }
            cache_out.write(reinterpret_cast<const char*>(&header), sizeof(header));

            std::vector<uint32_t> buffer;
            auto writeIndexVec = [&](const std::vector<size_t>& src)
            {
                if (src.empty())
                {
                    return;
                }
                buffer.assign(src.begin(), src.end());
                cache_out.write(reinterpret_cast<const char*>(buffer.data()), static_cast<std::streamsize>(buffer.size() * sizeof(uint32_t)));
            };

            writeIndexVec(index.pos_indices);
            writeIndexVec(index.neg_indices);
            for (size_t c = 0; c < 10; ++c)
            {
                writeIndexVec(index.class_pos_indices[c]);
            }

            cache_out.flush();
            bool write_ok = cache_out.good();
            cache_out.close();

            if (write_ok)
            {
                std::error_code rm_ec, rn_ec;
                std::filesystem::remove(cache_path, rm_ec);
                std::filesystem::rename(tmp_cache_path, cache_path, rn_ec);
                if (!rn_ec)
                {
                    std::cout << std::format("  [INDEX] Saved index cache to: {}\n", cache_path);
                }
                else
                {
                    std::filesystem::remove(tmp_cache_path, rm_ec);
                }
            }
            else
            {
                std::error_code rm_ec;
                std::filesystem::remove(tmp_cache_path, rm_ec);
            }
        }
    }
    catch (const std::exception& e)
    {
        std::error_code rm_ec;
        std::filesystem::remove(tmp_cache_path, rm_ec);
        std::cerr << "  [WARN] Failed to write index cache (.idx): " << e.what() << "\n";
    }

    return index;
}

std::string resolveInputFilePath(const std::string& path)
{
    if (path.empty())
    {
        return "";
    }
    return Resource_Path::resolveFile(path);
}

std::string resolveOutputDirectoryPath(const std::string& dir)
{
    if (dir.empty())
    {
        return "";
    }
    return Resource_Path::resolveWritableDirectory(dir);
}

std::string resolveWritableFilePath(const std::string& path)
{
    if (path.empty())
    {
        return "";
    }
    std::filesystem::path fs_path(path);
    if (!fs_path.is_relative())
    {
        return fs_path.lexically_normal().generic_string();
    }
    if (fs_path.has_parent_path())
    {
        const std::string parent = Resource_Path::resolveWritableDirectory(fs_path.parent_path().string());
        return (std::filesystem::path(parent) / fs_path.filename()).lexically_normal().generic_string();
    }
    std::error_code ec;
    const std::string existing = Resource_Path::resolveFile(path);
    if (!existing.empty() && std::filesystem::is_regular_file(existing, ec) && !ec)
    {
        return existing;
    }
    ec.clear();
    const std::string shader_dir = Resource_Path::resolveDirectory("compute_shader");
    if (!shader_dir.empty() && std::filesystem::is_directory(shader_dir, ec) && !ec)
    {
        std::filesystem::path shader_fs(shader_dir);
        if (shader_fs.has_parent_path())
        {
            return (shader_fs.parent_path() / fs_path).lexically_normal().generic_string();
        }
    }
    return fs_path.lexically_normal().generic_string();
}

void resolveTrainArgsPaths(Train_Args& args)
{
    args.train_bin = resolveInputFilePath(args.train_bin);
    args.val_bin = resolveInputFilePath(args.val_bin);
    args.seg_bin = resolveInputFilePath(args.seg_bin);
    args.output_dir = resolveOutputDirectoryPath(args.output_dir);
    args.unet_weights = resolveInputFilePath(args.unet_weights);
    if (!args.resume_path.empty())
    {
        args.resume_path = resolveInputFilePath(args.resume_path);
    }
    for (auto& w : args.ensemble_weights)
    {
        if (!w.empty())
        {
            w = resolveInputFilePath(w);
        }
    }
    if (!args.unet_resume_path.empty())
    {
        args.unet_resume_path = resolveInputFilePath(args.unet_resume_path);
    }
    if (!args.infer_image.empty())
    {
        args.infer_image = resolveInputFilePath(args.infer_image);
    }
    if (!args.thresholds_file.empty())
    {
        args.thresholds_file = resolveInputFilePath(args.thresholds_file);
    }
    if (!args.save_thresholds_file.empty())
    {
        args.save_thresholds_file = resolveWritableFilePath(args.save_thresholds_file);
    }
    if (!args.mask_cache_bin.empty())
    {
        args.mask_cache_bin = (args.mode == "cache_masks")
            ? resolveWritableFilePath(args.mask_cache_bin)
            : resolveInputFilePath(args.mask_cache_bin);
    }
}

bool backupFileSafely(const std::string& path)
{
    std::error_code ec;
    if (path.empty() || !std::filesystem::exists(path, ec) || ec)
    {
        return false;
    }

    const std::string bak_path = path + ".bak";
    std::error_code rm_ec;
    std::filesystem::remove(bak_path, rm_ec);

    std::error_code copy_ec;
    if (!std::filesystem::copy_file(path, bak_path, std::filesystem::copy_options::overwrite_existing, copy_ec) || copy_ec)
    {
        Logger::warn(std::format("backupFileSafely: Failed copying '{}' to '{}' ({})",
            path, bak_path, copy_ec.message()), Log_Feature::CHECKPOINT_IO, true);
        return false;
    }
    return true;
}

std::string findMatchingMaskCachePath(const std::string& dataset_bin_path)
{
    if (dataset_bin_path.empty())
    {
        return "";
    }

    const std::string suffix = "_320x320.bin";
    if (dataset_bin_path.ends_with(suffix))
    {
        std::string candidate = dataset_bin_path.substr(0, dataset_bin_path.size() - suffix.size()) + "_masks_80x80.bin";
        std::error_code ec;
        if (std::filesystem::is_regular_file(candidate, ec) && !ec)
        {
            return candidate;
        }
        std::string resolved = resolveInputFilePath(candidate);
        ec.clear();
        if (!resolved.empty() && std::filesystem::is_regular_file(resolved, ec) && !ec)
        {
            return resolved;
        }
    }
    return "";
}

}
