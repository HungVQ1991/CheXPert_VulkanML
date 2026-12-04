# CheXpert (VulkanML) — Tài liệu Kiến trúc Hệ thống & Đặc tả Kỹ thuật Chi tiết

---

## 1. Tổng quan Hệ thống, Kiến trúc Build & Phân tầng (Architecture Layering)

**CheXpert (VulkanML)** là hệ thống phân tích X-quang ngực đa nhãn và định vị giải thích được (Explainable Medical Vision) xây dựng hoàn toàn bằng **C++23** trên nền lõi tính toán **Vulkan 1.3 Compute (SPIR-V)**, không phụ thuộc Python runtime, PyTorch, TensorFlow, CUDA hay ROCm trong pha huấn luyện và suy luận.

Tính đến phiên bản hiện tại, mã nguồn dự án [`CheXpert`](CMakeLists.txt) gồm **89 header files** trong `include/` (trong đó có **9 headers** thuộc [`include/chexlocalize/`](include/chexlocalize/)), **73 source files** (`.cpp`: 67 file trong `vulkanml_core` + 6 file trong `chexlocalize_ext`) cùng **4 internal utility headers** trong `src/`, **97 GLSL `.comp` sources** (`compute_shader/comp/*.comp`) biên dịch tăng dần qua target CMake `compile_shaders` thành **156 `.spv` compute kernels**, cụm ứng dụng mô-đun 6 file [`apps/chexpert/`](apps/chexpert/), và **9 suite kiểm thử CTest** trong `tests/`.

### 1.1. Kiến trúc Build & Đóng gói Mô-đun (`CMakeLists.txt`)

Cấu trúc [`CMakeLists.txt`](CMakeLists.txt) tổ chức hệ thống theo 3 tầng nhị phân rõ ràng:
- **`vulkanml_core` (`SHARED` `.dll` tại `build/bin/vulkanml_core.dll`)**: Biên dịch toàn bộ 67 nguồn lõi C++23 (loại trừ `src/chexlocalize/`), liên kết `Vulkan::Vulkan` và `shaderc` dưới dạng **`PRIVATE`**, không làm rò rỉ `<vulkan/vulkan.h>` qua public header [`include/helper/vulkan_ml.h`](include/helper/vulkan_ml.h). Các ký hiệu công khai được export qua `-Wl,--export-all-symbols` / `WINDOWS_EXPORT_ALL_SYMBOLS ON`.
- **`chexlocalize_ext` (`STATIC`)**: Thư viện mở rộng y tế biên dịch từ 6 nguồn `src/chexlocalize/*.cpp`, liên kết `PUBLIC` với `vulkanml_core` và `GLM_INCLUDE_DIR` (phục vụ toán học Quaternion trong `Quaternion_Blender`).
- **`train_chexpert` & `vulkanml_tests`**:
  - `train_chexpert` (`build/bin/train_chexpert.exe`): Liên kết `PRIVATE` với `vulkanml_core` và `chexlocalize_ext`, hoàn toàn không include `<vulkan/vulkan.h>` (được kiểm tra tĩnh bằng `#ifdef VULKAN_H_` trong [`apps/chexpert/chexpert_app.h`](apps/chexpert/chexpert_app.h)).
  - `vulkanml_tests` (`build/bin/test.exe`): Đăng ký 9 suite CTest độc lập.
  - **Xuất bản SDK (`vulkanml_sdk`)**: Hỗ trợ `cmake --install build --prefix ./vulkanml_sdk` đóng gói `bin/`, `lib/cmake/VulkanML/` (tệp `VulkanMLConfig.cmake`), public `include/` (loại trừ `chexlocalize`, `ops`, internal `engine/` và `*_tensor_impl.h`, chỉ giữ 3 header thuần C++ `data_type.h`, `loss_scaler.h`, `async_data_pipeline.h`) cùng toàn bộ `compute_shader/`.

### 1.2. Sơ đồ Phân tầng Kiến trúc (Layering Architecture Diagram)

```mermaid
graph TD
    subgraph APP["Application Layer — apps/chexpert/"]
        CLI_MAIN["chexpert_main.cpp\n(Interactive Menu 1-8 & CLI Dispatch)"]
        UNET_MOD["chexpert_unet.cpp\n(Stage 1 U-Net Train/Diag & Mask Cache)"]
        CLS_MOD["chexpert_train_infer.cpp\n(Stage 2 2-Ch Train, ASL & HiResCAM Infer)"]
        EVAL_MOD["chexpert_eval.cpp & chexpert_common.cpp\n(AUC-ROC, F0.5 Calibration, Ablation & I/O)"]
    end

    subgraph EXT["Layer 6 — Medical Vision Extension (chexlocalize_ext) & Model Orchestrator"]
        CHEX_CLS["CheXpert_Classifier\n(2-Ch Builder, NNCK/NNI1 Checkpoint I/O)"]
        CHEX_DS["CheXpert_Dataset & Chest_Seg_Dataset\n(CHX1, CXP2, LUNG Streaming & Clinical Augs)"]
        MASK_C["CheXpert_Mask_Cache\n(CXMK 80x80 uint8 -> Bilinear 320x320)"]
        GCAM["Gradcam_Engine & Quaternion_Blender\n(Edge-Preserving HiResCAM & S^2 SLERP)"]
        EVAL["Evaluator & Rle_Decoder\n(AUROC, IoU, Dice, Hit-Rate, RLE Masks)"]
        NN["Neural_Network & Training_Context\n(Sequential Forward/Backward, AMP, Checkpoints)"]
    end

    subgraph L4["Layer 4 & 4i — Vision/Core Layers, Losses, Optimizers & LR"]
        VIS["Medical Vision Architectures\n(NN_UNet_Layer, U_Net_Layer, Multi_Scale_ResNet18_Balanced_Layer)"]
        CNN["20 Neural Layers (ILayer)\n(Conv2d, Res_Net_Block_2d, Res_Net_20, InstanceNorm2D, BatchNorm, Pool, UpSample)"]
        COST["7 Cost Functions (ICost_Function)\n(Asl_Cost, Dice_BCE_Cost, Dice_Cost, Fused_CCE, Bce, Cce, Huber)"]
        OPT["Adam_Optimizer & ILearning_Rate\n(AdamW Weight Decay, Cosine_Annealing, Reduce_On_Plateau)"]
    end

    subgraph L3["Layer 3 & Decoupled Ops — Tensor System & ops Namespace"]
        TENS["Tensor, Shape & Data_Type\n(PIMPL API, Strides, Zero-Copy Views; FLOAT32 / FLOAT16)"]
        TIMPL["Cpu_Tensor_Impl & Gpu_Tensor_Impl\n(Dual Execution Backend & Lazy FP16 Cache)"]
        OPS["7 ops::* Domains\n(activation, dropout, linear, loss, normalization, optimizer, vision)"]
    end

    subgraph L2["Layer 2 — Graph Optimization, Static Execution & AMP"]
        EE["Execution_Engine\n(Singleton, Graph Cache, Static Replay, Single-Submit, Scratch Pool)"]
        GO["Graph_Optimizer & Fusion_IR\n(JIT Elementwise Fusion, DAG Level Scheduling, Hazard Analysis)"]
        GX["Graph_Executor & Loss_Scaler\n(Static/Dynamic Cmd Buffers, Push Descriptors, VkQueryPool, Dynamic AMP)"]
    end

    subgraph L1["Layer 1 — Private Vulkan Core Compute Backend"]
        VK["Vulkan_Context\n(CoopMat 16x16x16, FP16, Subgroup Control, Timeline Semaphores, 64 MB Staging)"]
        NET["Vulkan_Network & Pipeline_Cache_Manager\n(97 .comp -> 156 .spv Pipelines, Device-Keyed VkPipelineCache)"]
        ALLOC["Vulkan_Sub_Allocator & Shader_Generator\n(Chunk Reclamation, Dynamic GLSL Stitching & libshaderc)"]
    end

    subgraph L0["Layer 0 — Foundation Infrastructure"]
        RES["Resource_Path & CLI\n(build/bin/ -> Repo Root Anchoring & Core Flag Parsing)"]
        LOG["Logger & Step_Timings\n(Feature-Masked File/Console Logging & Phase Profilers)"]
    end

    APP --> EXT
    EXT --> L4
    L4 --> L3
    L3 --> L2
    L2 --> L1
    L1 --> L0
    APP --> L0
```

### 1.3. Nguyên lý Phân tầng & Trách nhiệm (Layer Responsibilities)

Hệ thống duy trì ranh giới phân tầng nghiêm ngặt (được kiểm tra tự động qua `verify_repo.py`):
1. **Layer 0 (Foundation Infrastructure)**: [`Resource_Path`](include/helper/resource_path.h) phát hiện khi ứng dụng khởi chạy từ cây build (`build/bin/`) để neo thư mục làm việc về gốc dự án (`ensureProjectRootWorkingDirectory`), đảm bảo `data/`, `output/` và `logs/` luôn nhất quán. [`cli`](include/helper/cli.h) tách cờ hệ thống (`--log-*`, `--fp16`, `--coop`, `--static-graph`, `--gpu-profile`) khỏi cờ bài toán CheXpert.
2. **Layer 1 (Vulkan Core Compute Backend)**: [`Vulkan_Context`](include/engine/vulkan_context.h) kích hoạt Cooperative Matrix 16x16x16, `VK_KHR_shader_float16_int8`, Subgroup Size Control, Push Descriptors và Timeline Semaphores; [`Vulkan_Sub_Allocator`](include/engine/vulkan_sub_allocator.h) quản lý VRAM kèm `reclaimEmptyChunks()` chống phân mảnh trong các phiên train kéo dài nhiều giờ; [`Vulkan_Network`](include/engine/vulkan_network.h) quản lý 156 pipeline SPIR-V biên dịch từ 97 shader `.comp`.
3. **Layer 2 (Graph Optimization & Execution)**: [`Execution_Engine`](include/engine/execution_engine.h), [`Graph_Optimizer`](include/engine/graph_optimizer.h), [`Fusion_IR`](include/engine/fusion_ir.h) và [`Graph_Executor`](include/engine/graph_executor.h) hợp nhất toán tử JIT, lập lịch DAG theo mức phụ thuộc, hỗ trợ Static Replay / Single-Submit, AMP `Loss_Scaler` và đo timestamp phần cứng `VkQueryPool`.
4. **Layer 3 & `ops::*` (Tensor PIMPL & Toán tử Độc lập)**: [`Tensor`](include/math/tensor.h) cô lập backend qua mẫu **PIMPL** với `FLOAT32` và `FLOAT16`, tách toàn bộ thuật toán sang 7 namespace `ops::*`.
5. **Layer 4 & 4i (20 Lớp Nơ-ron, 7 Cost Functions & AdamW)**: Gồm các kiến trúc y tế chủ lực [`NN_UNet_Layer`](include/layer/nn_unet_layer.h), [`Multi_Scale_ResNet18_Balanced_Layer`](include/layer/multi_scale_resnet18_balanced_layer.h), cùng các hàm mất mát chuyên biệt [`Asl_Cost`](include/cost_function/asl_cost.h), [`Dice_Cost`](include/cost_function/dice_cost.h) và [`Dice_BCE_Cost`](include/cost_function/dice_bce_cost.h).
6. **Layer 6 & Application (`chexlocalize_ext` + `apps/chexpert/`)**: Đóng gói dataset nhị phân (`CheXpert_Dataset`, `Chest_Seg_Dataset`), cache mặt nạ 80x80 (`CheXpert_Mask_Cache`), trình xây dựng mô hình (`CheXpert_Classifier`), định vị giải thích (`Gradcam_Engine`, `Quaternion_Blender`) và chuẩn đo lường (`Evaluator`, `Rle_Decoder`).

---

## 2. Hệ thống Dữ liệu Nhị phân, Streaming I/O & Xử lý Nhãn Không chắc chắn

### 2.1. Sơ đồ Lớp — Data & Cache Subsystem

```mermaid
classDiagram
    class Uncertainty_Policy {
        <<enumeration>>
        U_SOFT_MULTI_LABEL
        U_STANFORD
        U_ZEROS
        U_ONES
        U_SMOOTH
        RAW
    }

    class Batch_Sampling_Mode {
        <<enumeration>>
        BALANCED_CLASS
        DYNAMIC_RANDOM
        EPOCH_SHUFFLE
    }

    class BinaryHeader {
        +char[4] magic
        +uint32_t total_samples
        +uint32_t image_height
        +uint32_t image_width
        +uint32_t channels
        +uint32_t num_classes
        +uint32_t record_size
    }

    class CheXpert_Dataset {
        -string binary_file_path
        -BinaryHeader header
        -ifstream file_stream
        -mutex io_mutex
        -float norm_mean
        -float norm_std
        +open(path)
        +getRawImage(index) vector~uint8_t~
        +getSample(index, policy, extract_10, target) pair~Tensor,Tensor~
        +getBatch(start, batch_size, policy, extract_10, target) pair~Tensor,Tensor~
        +getBatchByIndices(indices, policy, extract_10, augment, target) pair~Tensor,Tensor~
    }

    class Dataset_Index {
        +vector~size_t~ pos_indices
        +vector~size_t~ neg_indices
        +array~vector~size_t~, 10~ class_pos_indices
    }

    class LungSegHeader {
        +char[4] magic
        +uint32_t total_samples
        +uint32_t image_height
        +uint32_t image_width
        +uint32_t channels
        +uint32_t record_size
    }

    class Chest_Seg_Dataset {
        -string binary_path
        -LungSegHeader header
        -ifstream file_stream
        -mutex io_mutex
        +open(path)
        +getBatch(indices, target, aug, rng, aug_cfg, h, w) LungSegBatch
        +getBatchDS(indices, target, aug, rng, aug_cfg, h, w) LungSegBatchDS
    }

    class Mask_Cache_Header {
        +char[4] magic
        +uint32_t version
        +uint32_t total_samples
        +uint32_t mask_h
        +uint32_t mask_w
    }

    class CheXpert_Mask_Cache {
        -string cache_path
        -uint32_t total_samples
        -uint32_t mask_h
        -uint32_t mask_w
        -mutex io_mutex
        -ifstream file_stream
        +open(path) bool
        +getBatch320(indices, target) Tensor
    }

    CheXpert_Dataset o-- BinaryHeader : header
    CheXpert_Dataset ..> Uncertainty_Policy : resolves -1.0 labels
    Dataset_Index ..> CheXpert_Dataset : CXP2 persistent index
    Chest_Seg_Dataset o-- LungSegHeader : header
    CheXpert_Mask_Cache o-- Mask_Cache_Header : header
```

### 2.2. Đặc tả 4 Định dạng Nhị phân (`CHX1`, `CXP2`, `LUNG`, `CXMK`)

Để loại bỏ chi phí giải mã JPEG/PNG và phân tích CSV lặp lại qua từng epoch trên tập dữ liệu 191,027 ảnh X-quang, hệ thống sử dụng 4 định dạng nhị phân kích thước bản ghi cố định (Fixed-Record Streaming I/O) đọc theo nhu cầu qua `std::ifstream` có khóa `std::mutex`:

| Định dạng | Magic (`4B`) | Kích thước Header | Cấu trúc Payload trên Mỗi Bản ghi | Vai trò trong Pipeline |
| :--- | :--- | :--- | :--- | :--- |
| **CheXpert Binary** ([`chexpert_dataset.h`](include/chexlocalize/chexpert_dataset.h)) | `"CHX1"` | 64 bytes | `orig_height (4B)` + `orig_width (4B)` + `labels float32[14] (56B)` + `uint8[H×W]` (mặc định `320×320`) | Truyền phát ảnh và 14 nhãn thô từ đĩa (`~19.57 GB` cho train), bộ nhớ host chỉ tỉ lệ theo micro-batch $B$. |
| **Persistent Class Index** ([`chexpert_app.h`](apps/chexpert/chexpert_app.h)) | `"CXP2"` | 68 bytes | `pos_indices` + `neg_indices` + `class_pos_indices[0..9]` | Tệp `.idx` lưu sẵn danh sách chỉ số dương tính/âm tính theo 10 lớp để khởi tạo tức thì `BALANCED_CLASS` mà không quét lại `.bin`. |
| **Lung Segmentation Binary** ([`chest_seg_dataset.h`](include/chexlocalize/chest_seg_dataset.h)) | `"LUNG"` | 64 bytes | `orig_height (4B)` + `orig_width (4B)` + `uint8_img[320×320]` + `uint8_mask[320×320]` | Gộp Darwin (6,106) + Shenzhen (566) + Montgomery (138) = 6,810 mẫu Chest-Seg cùng QaTa-COV19 cho Stage 1 U-Net. |
| **Precomputed Mask Cache** ([`chexpert_app.h`](apps/chexpert/chexpert_app.h#L107-L235)) | `"CXMK"` | 20 bytes | `uint8[80×80]` (xác suất phổi lượng tử hóa 0..255) | Lưu trước mặt nạ phổi từ Stage 1 (chỉ ~1.22 GB cho toàn tập train), nội suy song tuyến lên `320×320` khi cấp cho Stage 2. |

Chuẩn hóa cường độ ảnh thang xám $I(u, v) \in [0, 255]$ theo thống kê ImageNet trong `CheXpert_Dataset` và `Chest_Seg_Dataset`:
$$x(u, v) = \frac{I(u, v) / 255.0 - 0.485}{0.229}$$

### 2.3. 10 Lớp Bệnh lý CheXlocalize, Chính sách Nhãn Không chắc chắn & Lấy mẫu Cân bằng

Hệ thống ánh xạ từ 14 nhãn CheXpert (`CHEXPERT_14_NAMES`) sang **10 bệnh lý đích CheXlocalize** qua bảng `CHEXLOCALIZE_10_INDICES = {1, 2, 4, 3, 5, 6, 8, 9, 10, 13}`. Các nhãn không finite (`NaN`) được đưa về `0.0`, còn nhãn không chắc chắn (`raw_val == -1.0`) được xử lý theo chính sách `Uncertainty_Policy`:
- **`U_SOFT_MULTI_LABEL` (mặc định)**: Ánh xạ nhãn `-1.0` sang mục tiêu mềm `SOFT_LABEL_Q_10` đặc thù từng lớp thay vì gán cứng nhị phân.
- **`U_STANFORD`**: Ánh xạ `-1.0 -> 1.0` cho *Edema* và *Atelectasis*, và `0.0` cho các lớp còn lại.
- **`U_ZEROS` / `U_ONES` / `U_SMOOTH` / `RAW`**: Các chính sách phụ trợ cho đánh giá và thí nghiệm.

| Index | Tên Bệnh lý (`CHEXLOCALIZE_10_NAMES`) | CheXpert-14 Idx | `SOFT_LABEL_Q_10` | `DEFAULT_THRESHOLDS` | Nhóm Hình thái & HiResCAM Routing |
| :---: | :--- | :---: | :---: | :---: | :--- |
| **0** | Enlarged Cardiomediastinum | 1 | `0.60` | `0.09` | Extrapulmonary · Stage 3 (20×20) · `lung_mask` |
| **1** | Cardiomegaly | 2 | `0.60` | `0.40` | Extrapulmonary · Stage 3 (20×20) · `lung_mask` |
| **2** | Lung Lesion | 4 | `0.50` | `0.45` | Focal parenchymal · Stage 3 (20×20) · `lung_mask` |
| **3** | Airspace Opacity | 3 *(Lung Opacity)* | `0.70` | `0.57` | Diffuse parenchymal · Stage 3 (20×20) · `lung_mask` |
| **4** | Edema | 5 | `0.75` | `0.45` | Diffuse parenchymal · Stage 3 (20×20) · `lung_mask` |
| **5** | Consolidation | 6 | `0.60` | `0.35` | Diffuse parenchymal · Stage 3 (20×20) · `lung_mask` |
| **6** | Atelectasis | 8 | `0.75` | `0.29` | Parenchymal · Stage 3 (20×20) · `lung_mask` |
| **7** | Pneumothorax | 9 | `0.50` | `0.25` | **Thin structure** · Stage 2 (40×40) + Edge $E_1$ (80×80) |
| **8** | Pleural Effusion | 10 | `0.80` | `0.56` | Pleural parenchymal · Stage 3 (20×20) · `lung_mask` |
| **9** | Support Devices | 13 | `0.50` | `0.70` | **Thin structure** · Stage 2 (40×40) + Edge $E_1$ · `body_mask` |

Để tránh hiện tượng micro-batch toàn mẫu âm tính hoặc bỏ đói lớp hiếm, chế độ `Batch_Sampling_Mode::BALANCED_CLASS` lấy mẫu mỗi batch gồm **50% mẫu toàn âm tính** (`neg_indices`) và **50% mẫu dương tính** (chia đều giữa lấy mẫu ngẫu nhiên toàn cục `pos_indices` và lấy mẫu đều trên 10 danh sách `class_pos_indices[c]`).

---

## 3. Giai đoạn 1 — Phân vùng Phổi Residual Encoder U-Net (`NN_UNet_Layer`)

### 3.1. Sơ đồ Lớp & Cấu trúc Mạng (`NN_UNet_Layer`)

[`NN_UNet_Layer`](include/layer/nn_unet_layer.h) triển khai kiến trúc U-Net bộ mã hóa phần dư lấy cảm hứng từ **nnU-Net** hoạt động ở độ phân giải $160 \times 160$ với số kênh gốc $c_1 = 32$ và hệ số kênh `[32, 64, 128, 256, 512]`:

```mermaid
classDiagram
    class NN_UNet_Layer {
        -uint32_t input_height
        -uint32_t input_width
        -uint32_t in_channels
        -uint32_t out_channels
        -uint32_t base_channels
        -bool enable_deep_supervision
        -vector~unique_ptr~ILayer~~ enc1_to_4
        -vector~unique_ptr~ILayer~~ bottleneck_layers
        -vector~unique_ptr~ILayer~~ dec4_to_1
        -unique_ptr~Conv2d_Layer~ final_conv
        -unique_ptr~Conv2d_Layer~ ds3_conv
        -unique_ptr~Conv2d_Layer~ ds2_conv
        +forward(input_tensor) Tensor
        +backward(output_gradient) Tensor
        +setEnableDeepSupervision(enable)
        +getDeepSupervisionOutput2() Tensor
        +getDeepSupervisionOutput3() Tensor
        +resetHeadBias(bias)
    }
```

| Khối / Tầng | Kích thước Không gian | Số Kênh (Vào → Ra) | Toán tử & Kết nối Cốt lõi | Đầu ra / Nhánh Giám sát Sâu |
| :--- | :--- | :--- | :--- | :--- |
| **Enc 1–4** | `160² → 20²` | `1 → 32 → 64 → 128 → 256` | `2×(Conv3×3 + InstanceNorm2D(ε=1e-4) + LeakyReLU(α=0.01)) + ResSkip`; `MaxPool2D(2×2)` | Lưu 4 skip maps (`skip1..skip4`) |
| **Bottleneck** | `10×10` | `256 → 512` | `2×(Conv3×3 + InstanceNorm2D + LeakyReLU) + ResSkip` | Feature map `10×10×512` |
| **Dec 4** | `10² → 20²` | `512 + 256 → 256` | `UpSample2D(×2, bilinear) + Concat(skip4)` + Residual Dec Block | Feature map `20×20×256` |
| **Dec 3** | `20² → 40²` | `256 + 128 → 128` | `UpSample2D(×2) + Concat(skip3)` + Residual Dec Block | **`ds3`**: `Conv1×1 → Sigmoid` (`40×40`) |
| **Dec 2** | `40² → 80²` | `128 + 64 → 64` | `UpSample2D(×2) + Concat(skip2)` + Residual Dec Block | **`ds2`**: `Conv1×1 → Sigmoid` (`80×80`) |
| **Dec 1 + Head** | `80² → 160²` | `64 + 32 → 32 → 1` | `UpSample2D(×2) + Concat(skip1)` + Residual Dec Block | `Conv1×1 (bias = −1.5) → Sigmoid` |

Trong lúc huấn luyện trên `Chest_Seg_Dataset::getBatchDS()`, pipeline áp dụng 6 nhóm tăng cường dữ liệu lâm sàng (`LungSegAugConfig`): lật ngang (`hflip_prob=0.5`), biến đổi affine (`rot ±10°, scale ±10%, translate ±5%`), biến đổi cường độ/gamma, biến dạng ưỡn ngực (`lordotic squeeze/shear`), che mờ đỉnh phổi (`apical_occlusion`) và vẽ dây điện cực/ống thông Bezier tổng hợp (`synthetic_wires`), kèm kiểm tra tự động phục hồi mẫu gốc nếu diện tích phổi sau warp tụt dưới `8%`.

### 3.2. Hàm Mất mát `Dice_BCE_Cost` & Đánh đổi Out-of-Distribution

Để vừa giải quyết mất cân bằng tiền cảnh phổi (Soft Dice) vừa duy trì tính ổn định khi suy luận liên miền (Out-of-Distribution) từ bộ Chest-Seg/QaTa-COV19 sang X-quang bệnh viện CheXpert, Stage 1 sử dụng hàm mất mát tổng hợp [`Dice_BCE_Cost`](include/cost_function/dice_bce_cost.h) kết hợp đa tỷ lệ Deep Supervision:

$$\mathcal{L}_{\text{seg}}(\hat{M}, M) = w_{\text{dice}} \left(1 - \frac{2 \sum \hat{M} \odot M + \varepsilon}{\sum \hat{M} + \sum M + \varepsilon}\right) - \frac{w_{\text{bce}}}{N_{\text{pix}}} \sum \left[M \log \hat{M} + (1 - M)\log(1 - \hat{M})\right]$$

$$\mathcal{L}_{\text{total}} = \mathcal{L}_{\text{main}}^{(160\times 160)} + 0.50\,\mathcal{L}_{\text{ds2}}^{(80\times 80)} + 0.25\,\mathcal{L}_{\text{ds3}}^{(40\times 40)}$$

Trong suy luận mặt nạ hậu xử lý (`chexpert_common.cpp`), hệ thống giữ nguyên xác suất mềm thay vì cắt ngưỡng cứng cho đầu vào 2 kênh Stage 2, đồng thời cung cấp hàm hình thái `fillMediastinumAndHeart()` (nối khoảng trung thất giữa hai lá phổi với `max_gap = 150`) và `generateBodyMask()` (giãn nở toàn thân phục vụ lớp *Support Devices*).

---

## 4. Giai đoạn 2 — Bộ phân loại Đa nhãn 2 Kênh (`CheXpert_Classifier`)

### 4.1. Sơ đồ Lớp & Kiến trúc `Multi_Scale_ResNet18_Balanced_Layer`

[`CheXpert_Classifier`](include/chexlocalize/chexpert_classifier.h) lắp ghép [`Multi_Scale_ResNet18_Balanced_Layer`](include/layer/multi_scale_resnet18_balanced_layer.h) với đầu MLP chuẩn hóa, tiếp nhận tensor đầu vào 2 kênh $[Image, Mask] \in \mathbb{R}^{2 \times 320 \times 320}$:

```mermaid
classDiagram
    class CheXpert_Classifier {
        +buildModel(target, in_ch, h, w, lambda_gmp, dropout)$ unique_ptr~Neural_Network~
        +loadWeights(network, weights_path, target)$ bool
        +saveWeights(network, weights_path)$
    }

    class Multi_Scale_ResNet18_Balanced_Layer {
        -uint32_t input_height
        -uint32_t input_width
        -uint32_t in_channels
        -bool use_resnet_d
        -float lambda_gmp
        -unique_ptr~Conv2d_Layer~ stem_conv
        -unique_ptr~Res_Net_Block_2d_Layer~ stage1_to_4
        -unique_ptr~Global_Avg_Pool_2d_Layer~ gap2_to_4
        -unique_ptr~Batch_Norm_2d_Layer~ bn_v2_to_4
        +forward(input_tensor) Tensor
        +backward(output_gradient) Tensor
        +expandStemFrom1To2Channels() bool
        +zeroInitLastBatchNorm()
        +getStage1Output() Tensor
        +getStage2Output() Tensor
        +getStage3Output() Tensor
        +getStage4Output() Tensor
        +setLambdaGmp(val)
    }

    CheXpert_Classifier ..> Multi_Scale_ResNet18_Balanced_Layer : constructs 560-D backbone + MLP Head
```

| Tầng / Khối | Kích thước Không gian | Số Kênh | Đặc tả Kiến trúc & Toán tử | Vai trò trong Pipeline |
| :--- | :--- | :--- | :--- | :--- |
| **Dual Stem (ResNet-D)** | `320² → 80²` | `2 → 48` | `2× [Conv3×3(s=2, p=1) → BN2d → GELU]` (thay `Conv7×7 + MaxPool`) | Giữ cạnh sắc nét cho đường viền màng phổi/ống thông + trộn trực tiếp mặt nạ phổi |
| **Stage 1** | `80×80` | `48` | `2× Res_Net_Block_2d (s=1, ResNet-D, GELU, zero-init last BN)` | Bản đồ cạnh phân giải cao $E_1$ cho `Edge-Preserving HiResCAM` |
| **Stage 2** | `40×40` | `80` | `2× Res_Net_Block_2d (s=2, 1)`; `GAP + λ_gmp·GMP → BN` | CAM cấu trúc mảnh (`{7, 9}`) + vector $v_2 \in \mathbb{R}^{80}$ |
| **Stage 3** | `20×20` | `160` | `2× Res_Net_Block_2d (s=2, 1)`; `GAP + λ_gmp·GMP → BN` | CAM nhu mô phổi + vector $v_3 \in \mathbb{R}^{160}$ |
| **Stage 4** | `10×10` | `320` | `2× Res_Net_Block_2d (s=2, 1)`; `GAP + λ_gmp·GMP → BN` | Đặc trưng ngữ nghĩa toàn cục + vector $v_4 \in \mathbb{R}^{320}$ |
| **MLP Head** | `1×1` (560-D) | `560 → 10` | `Linear(560→256) → BatchNorm(256) → GELU → Dropout(0.30) → Linear(256→10)` | Xuất 10 logit bệnh lý độc lập $z$ |

Tại mỗi Stage $s \in \{2, 3, 4\}$, khối gộp đặc trưng lai kết hợp **Global Average Pooling (GAP)** (nắm bắt tổn thương lan tỏa) và **Global Max Pooling (GMP)** (bắt tín hiệu tổn thương cục bộ diện tích nhỏ) qua hệ số $\lambda_{\text{gmp}}$ (mặc định `0.20`):

$$v_s = \text{BatchNorm}\Big(\text{GAP}(F_s) + \lambda_{\text{gmp}}\,\text{GMP}(F_s)\Big), \qquad v_{\text{concat}} = [v_2, v_3, v_4] \in \mathbb{R}^{560}$$

### 4.2. Thiết kế Two-Channel Stem `[Image, Mask]` vs. Soft-Gating 1 Kênh

Thay vì nhân làm mờ cường độ nền ngoài phổi theo công thức $x' = x \cdot w - \frac{\mu}{\sigma}(1 - w)$ (vốn có thể triệt tiêu tín hiệu *Cardiomegaly*, *Enlarged Cardiomediastinum* hoặc *Support Devices* ở cổ/trung thất/dạ dày), mô hình tách bạch kênh dữ liệu:
- **Kênh 0**: Giữ nguyên ảnh X-quang chuẩn hóa `320×320` không bị suy giảm cường độ.
- **Kênh 1**: Truyền bản đồ xác suất phổi nội suy từ U-Net trong đoạn `[0, 1]`.

Cách này cho phép mạng tích chập tự học trọng số định vị giải phẫu mà vẫn giữ nguyên ngữ cảnh ngoài phổi. Hệ thống cũng hỗ trợ nâng cấp trọng số checkpoint 1 kênh cũ sang 2 kênh bằng `expandStemFrom1To2Channels()` và so sánh định lượng hai phương án qua chế độ `--ablation-gating`.

### 4.3. Asymmetric Loss (`Asl_Cost`), TTA & Hiệu chuẩn Ngưỡng $F_{0.5}$

Để xử lý mất cân bằng âm/dương cực đoan trên ma trận 10 nhãn, [`Asl_Cost`](include/cost_function/asl_cost.h) định nghĩa xác suất dự đoán $p = \sigma(z)$ và xác suất dịch biên âm $p_m = \max(p - m, 0)$ (mặc định CheXpert dùng $\gamma_+ = 0.0, \gamma_- = 2.0, m = 0.05$):

$$L_+(p, y) = y \cdot (1 - p)^{\gamma_+} \log\big(\max(p, \varepsilon)\big), \qquad L_-(p, y) = (1 - y) \cdot p_m^{\gamma_-} \log\big(\max(1 - p_m, \varepsilon)\big)$$

- **$\gamma_+ = 0.0$**: Giữ nguyên gradient dương tính trên các bệnh hiếm như *Pneumothorax* hay *Lung Lesion*.
- **Margin $m = 0.05$ & $\gamma_- = 2.0$**: Cắt bỏ hoàn toàn gradient của các mẫu âm tính dễ ($p \le 0.05$) và suy giảm bậc hai trên phần còn lại.
- **Tối ưu hóa**: `Adam_Optimizer` (AdamW `wd = 1e-4`), tích lũy gradient qua $K = 4$ micro-batch, cắt chuẩn gradient toàn cục ở `1.0`, lịch học `Cosine_Annealing`.
- **Suy luận TTA & Hiệu chuẩn Ngưỡng**: Trung bình xác suất giữa ảnh gốc và ảnh lật ngang (`flipHorizontal`), sau đó quét lưới $\tau \in [0.10, 0.90]$ (bước `0.01`) cực đại hóa $F_{0.5}$ (ưu tiên Precision, lấy Accuracy và Youden's $J$ làm tie-breaker) và xuất ra `chexpert_thresholds.json`:

$$\tau_c^* = \arg\max_{\tau \in [0.10, 0.90]} \frac{(1 + 0.5^2)\,\text{TP}_c(\tau)}{(1 + 0.5^2)\,\text{TP}_c(\tau) + 0.5^2\,\text{FN}_c(\tau) + \text{FP}_c(\tau)}$$

---

## 5. Phân hệ Định vị Giải thích được & Đánh giá (`Gradcam_Engine`, `Quaternion_Blender`, `Evaluator`)

### 5.1. Sơ đồ Lớp — Explainability & Metrics

```mermaid
classDiagram
    class Cam_Method {
        <<enumeration>>
        HI_RES_CAM
        EDGE_PRESERVING_HI_RES_CAM
    }

    class GradcamConfig {
        +size_t target_layer_index
        +uint32_t target_height
        +uint32_t target_width
        +bool normalize
        +float eps
        +Cam_Method method
        +float edge_blend_factor
        +vector~size_t~ thin_structure_classes
    }

    class Gradcam_Engine {
        -Neural_Network& network
        -GradcamConfig config
        +generateHeatmap(input_image, target_class, out_h, out_w) vector~float~
        +generateMultiHeatmaps(input_image, target_classes, out_h, out_w) vector~vector~float~~
        +bilinearUpsample(src, sh, sw, dh, dw)$ vector~float~
        +minMaxNormalize(data, eps)$
    }

    class BlenderConfig {
        +float active_threshold
        +float max_alpha
        +bool use_slerp_top2
    }

    class Quaternion_Blender {
        -BlenderConfig config
        -array~vec3, 10~ palette_rgb
        -array~quat, 10~ palette_quaternions
        +blendPixel(activations_10, orig_grayscale) RgbColor
        +blendCompositeImage(heatmaps_10, orig_gray, h, w) vector~uint8_t~
        +createAnnotatedDashboard(heatmaps_10, orig_gray, h, w, annot, out_h, out_w) vector~uint8_t~
        +saveToPpm(path, rgb, h, w)$ bool
        +saveToJpg(path, rgb, h, w, quality)$ bool
    }

    class Evaluator {
        +thresholdHeatmap(heatmap, threshold)$ vector~uint8_t~
        +computeIoU(pred_mask, gt_mask)$ double
        +computeDice(pred_mask, gt_mask)$ double
        +computeHitRate(heatmap, gt_mask)$ double
        +computeAUROC(scores, labels)$ double
    }

    class Rle_Decoder {
        +parseCounts(counts_str)$ vector~uint32_t~
        +decodeToRowMajor(counts_str, h, w)$ vector~uint8_t~
        +decodeToColumnMajor(counts_str, h, w)$ vector~uint8_t~
        +computeArea(counts_str)$ uint64_t
    }

    Gradcam_Engine o-- GradcamConfig : config
    Quaternion_Blender o-- BlenderConfig : config
    Evaluator ..> Gradcam_Engine : evaluates localization mIoU/Hit-Rate
    Evaluator ..> Rle_Decoder : decodes GT masks
```

### 5.2. Edge-Preserving HiResCAM

[`Gradcam_Engine`](include/chexlocalize/gradcam_engine.h) thay thế phép lấy trung bình gradient toàn cục của Grad-CAM bằng tích theo từng phần tử (**HiResCAM**) để đảm bảo trung thực không gian:

$$H_c(u, v) = \text{ReLU}\!\left(\sum_k \frac{\partial z_c}{\partial A_k(u, v)} \odot A_k(u, v)\right)$$

Với `Cam_Method::EDGE_PRESERVING_HI_RES_CAM`:
1. **Định tuyến đa tỷ lệ**: Các lớp cấu trúc mảnh `thin_structure_classes = {7, 9}` (*Pneumothorax*, *Support Devices*) trích $H_c$ từ `Stage 2` ($40 \times 40$) rồi điều biến theo độ lớn biên L2 kiểu Sobel $E_1(u, v)$ tính trên bản đồ kích hoạt phân giải cao `Stage 1` ($80 \times 80$) với hệ số $\beta = 0.70$:
   $$H_c^{\text{edge}}(u, v) = H_c(u, v) \cdot \big((1 - \beta) + \beta\, E_1(u, v)\big)$$
   Các bệnh lý nhu mô phổi và tim trung thất còn lại lấy $H_c$ từ `Stage 3` ($20 \times 20$).
2. **Ràng buộc giải phẫu hậu xử lý**: Bản đồ nhiệt sau chuẩn hóa min-max được nhân lọc qua `lung_mask` (cho 9 bệnh lý phổi/tim) hoặc `body_mask` giãn nở (cho lớp 9 *Support Devices*).

### 5.3. Hòa trộn Màu Pure Quaternion & Shoemake SLERP (`Quaternion_Blender`)

Để tránh hiện tượng xám bùn (desaturated muddiness) khi nhiều bệnh lý chồng lấp trên cùng vùng X-quang, [`Quaternion_Blender`](include/chexlocalize/quaternion_blender.h) ánh xạ mỗi màu bảng `palette_rgb[i]` $\in [0, 1]^3$ thành pure quaternion đơn vị $q_i = (0, u_i)$ trên mặt cầu đơn vị $S^2$ với $u_i = \text{normalize}(2 c_i - 1)$.

Tại mỗi pixel, khi hai bệnh lý mạnh nhất vượt `active_threshold` (`0.15f` mặc định trong `BlenderConfig`, và `0.30f` trong dashboard inference), màu sắc được nội suy dọc theo đường trắc địa ngắn nhất (**Shoemake SLERP**):

$$u(t) = \frac{\sin\big((1 - t)\theta\big)\,u_1 + \sin(t\theta)\,u_2}{\sin\theta}, \qquad t = \frac{a_{(2)}}{a_{(1)} + a_{(2)}}, \qquad \theta = \arccos(u_1 \cdot u_2)$$

$$\text{blended\_rgb} = \text{clamp}\!\big(0.5\,(u(t) + 1),\, 0,\, 1\big)$$

Sau đó ảnh nhiệt được ghép alpha (`max_alpha = 0.65`) lên nền X-quang gốc và xuất thành bảng chú thích tổng hợp (`createAnnotatedDashboard`, dùng `bitmap_font.h` + `stb_image_write.h`) dưới dạng PPM hoặc JPG.

---

## 6. Kiến trúc Ứng dụng Mô-đun (`apps/chexpert/`) & Neo Đường dẫn (`Resource_Path`)

### 6.1. Cấu trúc 6 File Ứng dụng (`apps/chexpert/`)

| File | Trách nhiệm Kỹ thuật |
| :--- | :--- |
| [`chexpert_app.h`](apps/chexpert/chexpert_app.h) | Khai báo `Train_Args`, `Mask_Cache_Header`, `CheXpert_Mask_Cache`, `Dataset_Index` (`CXP2`), `DEFAULT_THRESHOLDS`, kiểm tra chặn `<vulkan/vulkan.h>` (`#ifdef VULKAN_H_`). |
| [`chexpert_common.cpp`](apps/chexpert/chexpert_common.cpp) | Đồng bộ GPU (`syncGpuExecution`, `syncAndCleanGpu`), nội suy 320↔160, tạo mặt nạ `generateUnetMask` / `applyUnetMask` / `fillMediastinumAndHeart` / `generateBodyMask`, phân giải đường dẫn `resolveInputFilePath` / `resolveOutputDirectoryPath` và xây dựng chỉ số `CXP2`. |
| [`chexpert_unet.cpp`](apps/chexpert/chexpert_unet.cpp) | Huấn luyện Stage 1 U-Net (`executeUnetTraining` với phân tách Chest-Seg + QaTa-COV19), chẩn đoán 3 miền `executeUnetDiagnostic` (Darwin/Shenzhen/Montgomery/QaTa-COV19), suy luận U-Net đơn lẻ, và sinh cache 80×80 `executeGenerateMaskCache`. |
| [`chexpert_train_infer.cpp`](apps/chexpert/chexpert_train_infer.cpp) | Dựng mô hình 2 kênh (`buildClassifierModel`), vòng lặp huấn luyện Stage 2 (`executeTraining` với `BALANCED_CLASS` / `EPOCH_SHUFFLE`, tích lũy gradient `K=4`, lưu `.nnck`/`.bin`), và suy luận kết hợp TTA + `Gradcam_Engine` + `Quaternion_Blender` (`executeInference`). |
| [`chexpert_eval.cpp`](apps/chexpert/chexpert_eval.cpp) | Đánh giá validation (`evaluateValidation`), quét AUC-ROC và tối ưu ngưỡng $F_{0.5}$ (`optimizeThresholdsAndComputeAuc`), nghiên cứu đối chứng gating (`executeGatingAblationStudy`), sinh dashboard mẫu và parse toàn bộ CLI CheXpert (`parseCommandLine`). |
| [`chexpert_main.cpp`](apps/chexpert/chexpert_main.cpp) | Gọi `Resource_Path::ensureProjectRootWorkingDirectory()`, cấu hình `Logger`, gọi `cli::parseAndInit`, điều phối menu tương tác 8 chế độ (`[1]–[8]`) và thực thi CLI phi tương tác. |

### 6.2. Cơ chế Neo Thư mục Gốc (`Resource_Path::ensureProjectRootWorkingDirectory`)

Khi người dùng chạy `./build/bin/train_chexpert.exe` hoặc `./build/bin/test.exe` từ bên trong `build/bin/`, hàm [`Resource_Path::ensureProjectRootWorkingDirectory()`](include/helper/resource_path.h) kiểm tra xem thư mục hiện tại hoặc thư mục chứa `.exe` có nằm trong cây con `build/` hay không; nếu tìm thấy thư mục cha hợp lệ chứa `CMakeLists.txt` hoặc `compute_shader/`, hệ thống tự động đổi `current_path` về gốc CheXpert (`D:\Not Python Projects\CheXpert`). Nhờ đó toàn bộ `output/chexpert/`, `output/unet/`, `logs/`, `chexpert_thresholds.json` và `data/` không bao giờ rơi vào `build/bin/output/`.

---

## 7. Hệ thống Tensor, 20 Lớp Nơ-ron & 7 Phân hệ Toán tử Độc lập (`ops::*`)

### 7.1. Sơ đồ Lớp — Tensor System

```mermaid
classDiagram
    class Data_Type {
        <<enumeration>>
        FLOAT32
        FLOAT16
    }

    class Shape {
        -array~size_t, 6~ dimensions
        -uint8_t rank_size
        +getRank() size_t
        +getTotalElements() size_t
        +computeContiguousStrides() Shape
        +toString() string
    }

    class Tensor_Impl {
        <<abstract>>
        #Shape shape
        #Shape strides
        #size_t byte_offset
        #size_t total_elements
        #Data_Type data_type
        +invalidateFp16Cache()
        +prewarmFp16Cache()
        +matmul(other, output)*
        +add(other, output)*
        +reshape(shape)*
        +transpose(output)*
    }

    class Cpu_Tensor_Impl {
        -shared_ptr~vector~float~~ storage
        -shared_ptr~vector~uint16_t~~ fp16_storage
        +getData() vector~float~
        +uploadData(host_data)
    }

    class Gpu_Tensor_Impl {
        -shared_ptr~gpu::vector~ storage
        -shared_ptr~gpu::vector~ cached_fp16_storage
        -bool is_fp16_cache_dirty
        +getStorageBuffer() shared_ptr~gpu::vector~
        +getEffectiveFp16Storage() shared_ptr~gpu::vector~
        +uploadData(host_data)
        +downloadData() vector~float~
    }

    class Tensor {
        -shared_ptr~Tensor_Impl~ implementation
        -Execution_Target execution_target
        +Tensor(shape, type, target)
        +view(new_shape) Tensor
        +permute(axes) Tensor
        +slice(axis, start, length) Tensor
        +to(target_type) Tensor
        +toFp16() Tensor
        +toFp32() Tensor
        +saveTensor(output_stream)
        +loadTensor(input_stream, target)$ Tensor
    }

    Tensor_Impl <|-- Cpu_Tensor_Impl
    Tensor_Impl <|-- Gpu_Tensor_Impl
    Tensor o-- Tensor_Impl : PIMPL
    Tensor_Impl --> Shape : shape and strides
    Tensor_Impl --> Data_Type : FLOAT32 / FLOAT16
```

`Tensor` sử dụng `Shape` rank tối đa 6 trên stack và cơ chế `ensureUniqueTensorTarget()` tái sử dụng `VkBuffer` tại chỗ khi bộ đếm tham chiếu không có alias ngoài (`impl.use_count() <= 2`), giữ cố định địa chỉ bộ đệm để Static Command Buffer đạt cache hit cao.

### 7.2. Phân nhóm 20 Lớp Nơ-ron, 7 Cost Functions & Dynamic AMP (`Loss_Scaler`)

- **20 Lớp Nơ-ron ([`include/layer/`](include/layer/))**:
  - Tuyến tính & Nhị phân/Chuẩn hóa: `Linear_Layer`, `Batch_Norm_Layer`, `Batch_Norm_2d_Layer`, `Instance_Norm_2d_Layer`.
  - Kích hoạt & Điều chuẩn: `Relu_Layer`, `Leaky_Relu_Layer`, `Gelu_Layer`, `Sigmoid_Layer`, `Softmax_Layer`, `Dropout_Layer`.
  - Thị giác & Phân vùng: `Conv2d_Layer`, `Max_Pool_2d_Layer`, `Avg_Pool_2d_Layer`, `Global_Avg_Pool_2d_Layer`, `Up_Sample_2d_Layer`, `Res_Net_Block_2d_Layer`, `Res_Net_20_Layer`, `Multi_Scale_ResNet18_Balanced_Layer`, `U_Net_Layer`, `NN_UNet_Layer`.
- **7 Hàm Mất mát ([`include/cost_function/`](include/cost_function/))**: `Bce_Cost`, `Cce_Cost`, `Huber_Cost`, `Fused_Cross_Entropy`, `Asl_Cost`, `Dice_Cost`, `Dice_BCE_Cost`.
- **Bộ tối ưu & Lịch học**: `Adam_Optimizer` (tích hợp Weight Decay, cắt chuẩn gradient và `inv_scale` AMP) kết hợp `Cosine_Annealing` / `Reduce_On_Plateau` và `Loss_Scaler` (phóng đại gradient FP16 tránh underflow, tự động hạ `scale_factor *= 0.5` khi phát hiện `NaN`/`Inf`).

### 7.3. Bảng Đặc tả 7 Phân hệ Toán tử Độc lập (`ops::*`)

| Namespace | Header Chính | Nhóm Toán tử / Shader Nổi bật |
| :--- | :--- | :--- |
| `ops::activation` | [`activation.h`](include/ops/activation/activation.h) | `relu`, `leakyRelu`, `gelu`, `sigmoid`, `softmax` (cùng bản `_FP16` và backward) |
| `ops::dropout` | [`dropout.h`](include/ops/dropout/dropout.h) | `dropout`, `dropoutBackward` theo mặt nạ xác suất `1 - p` |
| `ops::linear` | [`linear.h`](include/ops/linear/linear.h) | `linearForward`, `linearBackwardInput`, `linearBackwardWeightBias` (CoopMat 16x16x16 FP16) |
| `ops::loss` | [`loss_ops.h`](include/ops/loss/loss_ops.h), [`dice_bce.h`](include/ops/loss/dice_bce.h) | `bce`, `cce`, `huber`, `asl`, `dice`, `diceBce`, `fusedCrossEntropy` với GPU reduction 2 pha |
| `ops::normalization` | [`batchnorm.h`](include/ops/normalization/batchnorm.h), [`instancenorm.h`](include/ops/normalization/instancenorm.h) | `batchNormForward/Backward`, `batchNorm2dForward/Backward`, `instanceNorm2dForward/Backward` |
| `ops::optimizer` | [`adam_step.h`](include/ops/optimizer/adam_step.h) | `adamStep` với `Adam_Dynamic_Params` Host-Visible và `LINEAR_BACKWARD_WEIGHT_ADAM_COOPMAT_FP16` |
| `ops::vision` | [`conv2d.h`](include/ops/vision/conv2d.h), [`pooling.h`](include/ops/vision/pooling.h) | `conv2d` (Im2Col / CoopMat GEMM tái sử dụng scratch), `maxpool2d`, `avgpool2d`, `globalAvgPool2d`, `globalMaxPool2d`, `upsample2d` |

---

## 8. Đồ thị Tính toán, Tối ưu hóa JIT, Static Graph & Lõi Vulkan Compute Backend

### 8.1. Sơ đồ Lớp — Engine & Vulkan Backend

```mermaid
classDiagram
    class Execution_Engine {
        <<singleton>>
        -unique_ptr~Vulkan_Context~ context
        -unique_ptr~Vulkan_Network~ network
        -unique_ptr~Pipeline_Cache_Manager~ pipeline_cache_manager
        -unique_ptr~Shader_Dictionary~ shader_dictionary
        -unique_ptr~Graph_Executor~ graph_executor
        -Compute_Graph current_graph
        +getInstance()$ Execution_Engine&
        +executeGraph(external_fence, stage)
        +acquireReusableScratchBuffer(slot_id, bytes, dtype, elems)
        +setGpuProfilingEnabled(enable)
        +getGpuProfileSummary() Gpu_Profile_Summary
    }

    class Graph_Optimizer {
        <<utility>>
        +optimize(graph, dict)$
        +buildCachedTemplate(graph, dict)$ Cached_Graph_Template
        +applyCachedTemplateInPlace(raw, template, target, dict)$
        -scheduleNodesByDependencyLevel(nodes, dict)$
        -assignPipelineBarriers(nodes, dict)$
    }

    class Graph_Executor {
        -array~VkCommandBuffer, 2~ command_buffers
        -array~VkCommandBuffer, 2~ static_command_buffers
        -array~VkQueryPool, 2~ timestamp_query_pools
        +compileAndExecute(graph, transfers, frame_idx, fence)
        +bakeStaticGraph(graph, frame_idx, signature)
        +executeStaticGraph(graph, transfers, frame_idx, fence)
        +resolveFrameTimestamps(frame_idx)
    }

    class Vulkan_Context {
        -VkPhysicalDevice physical_device
        -VkDevice device
        -VkQueue compute_queue
        -VkBuffer readback_staging_buffer
        +getAllocator() Vulkan_Sub_Allocator&
        +isCooperativeMatrixEnabled() bool
        +isPushDescriptorEnabled() bool
        +isTimestampQuerySupported() bool
    }

    class Vulkan_Network {
        +156 SPIR-V Compute Pipelines
    }

    class Vulkan_Sub_Allocator {
        +allocate(req, props) Memory_Allocation
        +free(alloc)
        +reclaimEmptyChunks(keep_one_per_type) uint64_t
    }

    class Pipeline_Cache_Manager {
        +loadOrCreate(device_key) VkPipelineCache
    }

    Execution_Engine o-- Vulkan_Context
    Execution_Engine o-- Vulkan_Network
    Execution_Engine o-- Graph_Executor
    Execution_Engine o-- Pipeline_Cache_Manager
    Graph_Optimizer ..> Execution_Engine : builds/applies Cached_Graph_Template
    Vulkan_Context o-- Vulkan_Sub_Allocator
```

### 8.2. Cơ chế Tăng tốc iGPU & Tối ưu Hóa Runtime

1. **97 GLSL `.comp` → 156 SPIR-V Kernels & Dynamic Operator Fusion**: [`Graph_Optimizer`](include/engine/graph_optimizer.h) kết hợp [`Fusion_IR`](include/engine/fusion_ir.h) gộp các toán tử elementwise, scale, cộng trừ và ép kiểu FP32/FP16 liên tiếp khi không có xung đột aliasing RAW/WAR, rồi [`Shader_Generator`](include/engine/shader_generator.h) + [`Shader_Compiler`](include/engine/shader_compiler.h) (`libshaderc`) sinh kernel hợp nhất lưu lâu dài trong [`Pipeline_Cache_Manager`](include/engine/pipeline_cache_manager.h).
2. **Cooperative Matrix & FP16 Bandwidth Reduction**: [`Vulkan_Context`](include/engine/vulkan_context.h) bật `VK_KHR_shader_float16_int8`, lưu trữ 16-bit (giảm 50% băng thông activation/gradient trên iGPU), `VK_KHR_cooperative_matrix` 16×16×16 cho tích chập Im2Col GEMM & `Linear_Layer`, Subgroup Size Control (32–64 threads), `VK_KHR_push_descriptor`, Timeline Semaphores và bộ đệm staging ánh xạ liên tục `64 MB` (`--staging-mb`).
3. **Chống Rò rỉ VRAM Đa Giờ (`reclaimEmptyChunks`)**: Sau mỗi chu kỳ evaluation/checkpoint định kỳ (hoặc trong `syncAndCleanGpu()`), [`Vulkan_Sub_Allocator`](include/engine/vulkan_sub_allocator.h) giải phóng các chunk trống về driver.

---

## 9. Luồng Tuần tự — Huấn luyện 2 Kênh & Suy luận Giải thích

### 9.1. Sơ đồ Tuần tự — Chu trình Huấn luyện 2 Kênh với Mask Cache

```mermaid
sequenceDiagram
    autonumber
    participant App as chexpert_train_infer.cpp
    participant DS as CheXpert_Dataset (CHX1)
    participant MC as CheXpert_Mask_Cache (CXMK)
    participant Net as Neural_Network (2-Ch ResNet18)
    participant Cost as Asl_Cost
    participant EE as Execution_Engine / Vulkan

    App->>DS: Sample BALANCED_CLASS indices (50% neg / 50% pos)
    App->>DS: getBatchByIndices(indices, U_SOFT_MULTI_LABEL)
    DS-->>App: images_ch0 (B,1,320,320) + targets (B,10)
    App->>MC: getBatch320(indices) [80x80 uint8 -> bilinear 320x320]
    MC-->>App: masks_ch1 (B,1,320,320)
    App->>App: createTwoChannelBatch(images_ch0, masks_ch1) -> (B,2,320,320)
    App->>Net: enableGradientAccumulation(b % K != 0)
    App->>Net: forward(input_2ch) -> logits -> sigmoid -> probs
    Net->>EE: executeGraph() [FP16 + CoopMat + Fusion]
    App->>Cost: computeLossAndGradient(probs, targets)
    App->>Net: backward(grad_logits)
    alt End of K=4 Accumulation Window
        App->>Net: clipGradNorm(1.0) & AdamW.step() & ZeroGradients()
    end
```

### 9.2. Sơ đồ Tuần tự — Suy luận Ảnh X-Quang với U-Net, TTA, HiResCAM & Dashboard

```mermaid
sequenceDiagram
    autonumber
    participant User
    participant App as chexpert_train_infer.cpp
    participant UNet as NN_UNet_Layer (160x160)
    participant Cls as Multi_Scale_ResNet18 (2-Ch)
    participant GC as Gradcam_Engine
    participant QB as Quaternion_Blender

    User->>App: --infer xray.jpg --resume chexpert_best.nnck --tta
    App->>App: Resize 320x320 & ImageNet normalize
    App->>UNet: forward(downsample320to160(img))
    UNet-->>App: Soft lung mask 160x160 -> upsample160to320
    App->>Cls: forward([img, mask]) & forward(hflip([img, mask])) [TTA]
    Cls-->>App: Average sigmoid probabilities & compare vs chexpert_thresholds.json
    App->>GC: generateMultiHeatmaps(input_2ch, 10 classes)
    Note over GC: Classes {7,9}: Stage 2 (40x40) * Edge E1 (80x80)\nOther classes: Stage 3 (20x20)\nMask by lung_mask or body_mask
    GC-->>App: 10 anatomical heatmaps (320x320)
    App->>QB: createAnnotatedDashboard(heatmaps, orig_u8, annot)
    Note over QB: Top-2 pure quaternions on S^2 -> Shoemake SLERP + alpha overlay
    QB-->>User: Save annotated dashboard (.jpg / .ppm) to output/chexpert/
```

---

## 10. Vòng đời Đồ thị & Hệ thống Kiểm thử Xác minh (`CTest` & `verify_repo.py`)

### 10.1. Sơ đồ Trạng thái Vòng đời Đồ thị Tính toán

```mermaid
stateDiagram-v2
    [*] --> Idle : Engine Initialized

    Idle --> Recording : Tensor / ops::* dispatches Compute_Node
    Recording --> Recording : Append Compute_Node to current_graph
    Recording --> CheckingCache : executeGraph() or warmCache()

    state CheckingCache <<choice>>
    CheckingCache --> ApplyingCache : Graph_Topology_Key Hit
    CheckingCache --> Optimizing : Graph_Topology_Key Miss

    state Optimizing {
        [*] --> PassFusion : JIT Elementwise / Cast / GEMM+Adam Fusion
        PassFusion --> LevelScheduling : scheduleNodesByDependencyLevel()
        LevelScheduling --> AssigningBarriers : assignPipelineBarriers() RAW/WAR/WAW
        AssigningBarriers --> [*]
    }

    Optimizing --> CompilingSpirv : Shader_Generator & Pipeline_Cache_Manager
    CompilingSpirv --> ApplyingCache : Store Cached_Graph_Template

    ApplyingCache --> Submitting : Bake / Replay Static or Dynamic CmdBuffer
    Submitting --> AwaitingGpu : vkQueueSubmit + Fence / Timeline Semaphore
    AwaitingGpu --> Idle : cleanGarbage + readPendingLoss + resolveFrameTimestamps
```

### 10.2. 9 Suite Kiểm thử CTest & Các Cổng Tự động (`verify_repo.py`)

Hệ thống [`tests/`](tests) biên dịch thành `build/bin/test.exe` và đăng ký **9 CTest suites** độc lập trong [`CMakeLists.txt`](CMakeLists.txt):

| CTest Suite | Tệp Nguồn | Phạm vi Kiểm thử |
| :--- | :--- | :--- |
| `cpu_core` | `tests/test_core_layers.cpp` | Toán tử Tensor CPU, Linear, Conv2D, BatchNorm, InstanceNorm, Pooling, Cost functions |
| `gpu_core` | `tests/test_core_layers.cpp` | Tương đương số học CPU vs GPU Vulkan (FP32/FP16/CoopMat), gradient backward |
| `engine_systems` | `tests/test_core_systems.cpp` | `Graph_Optimizer`, JIT Fusion, `Pipeline_Cache_Manager`, `Vulkan_Sub_Allocator`, `Loss_Scaler` |
| `vision_seg` | `tests/test_vision_seg.cpp` | `U_Net_Layer`, `NN_UNet_Layer`, `Multi_Scale_ResNet18_Balanced_Layer`, `Gradcam_Engine`, `Evaluator`, `Quaternion_Blender` |
| `heavy_unet` *(label `heavy`)* | `tests/test_heavy_unet.cpp` | Kiểm thử huấn luyện & tích hợp `NN_UNet_Layer` kích thước đầy đủ + Deep Supervision |
| `regressions_w2_w5` | `tests/test_regressions_w2_w5.cpp` | Regression các bản vá Wave 2–5 (memory safety, tensor strides, dataset bounds) |
| `regressions_w6_w7` | `tests/test_regressions_w6_w7.cpp` | Regression các bản vá Wave 6–7 (gradient accumulation, sanitizer, numerical edge cases) |
| `perf_phases` | `tests/test_perf_phases.cpp` | Đo kiểm hiệu năng từng pha và `VkQueryPool` GPU timestamps |
| `dx_infra` | `tests/test_dx_infra.cpp` | `Resource_Path::ensureProjectRootWorkingDirectory`, CLI, `Logger`, thực thi từ `build/bin/` |

Tất cả các ràng buộc kiến trúc còn được kiểm tra tự động qua [`scripts/verify_repo.py`](scripts/verify_repo.py):
- **Zero-Vulkan Public BFS Gate**: Đảm bảo đồ thị `#include` từ mọi public header và `apps/chexpert/` không chạm tới `include/engine/*`, `include/ops/*`, `*_tensor_impl.h` hay `<vulkan/vulkan.h>`.
- **CMake Isolation Gate**: Xác minh target public không rò rỉ include/link Vulkan SDK.
- **Zero-Comment & Shader Parity Gates**: Kiểm tra tuân thủ quy chuẩn mã nguồn và đối chiếu 97 `.comp` ↔ 156 `.spv` ↔ `shader_dictionary.json`.

---

## 11. Tổng kết Trụ cột Kiến trúc & Độ phức tạp Tính toán

Kiến trúc **CheXpert (VulkanML)** kết hợp pipeline thị giác y tế hai giai đoạn giải phẫu với công cụ tính toán GPU C++23 nguyên bản:
1. **Tách Stage 1 qua Cache 80×80 (`CXMK`)**: Thay vì chạy đồng thời cả U-Net và ResNet-18 trong vòng lặp huấn luyện ($O(N \cdot (C_{\text{clf}} + C_{\text{unet}}))$), việc dựng sẵn cache mặt nạ giảm độ phức tạp mỗi epoch xuống:
   $$T_{\text{epoch}} = O\!\left(N \cdot C_{\text{clf}} + \frac{N}{B \cdot K}\,P_\theta\right)$$
2. **Truyền phát Trực tiếp từ Đĩa (`CHX1` + `CXMK`)**: Ảnh X-quang và mặt nạ đọc từng micro-batch $B$ qua `std::ifstream` có khóa `mutex`, giữ mức tiêu thụ bộ nhớ hoạt động là $O(B \cdot H \cdot W + P_\theta + S_{\text{staging}})$, hoàn toàn độc lập với tổng số mẫu $N = 191{,}027$.
3. **Diễn giải Trung thực & Đa Nhãn**: `Multi_Scale_ResNet18_Balanced_Layer` 2 kênh giữ tín hiệu ngoài phổi, `Asl_Cost` + `BALANCED_CLASS` giải quyết lệch nhãn, và `Edge-Preserving HiResCAM` + `Quaternion_Blender` SLERP trực quan hóa đồng thời nhiều bệnh lý mà không làm nhòe ranh giới mảnh.
