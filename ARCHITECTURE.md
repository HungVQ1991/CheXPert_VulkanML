# CheXpert (VulkanML) — Tài liệu Kiến trúc Hệ thống & Đặc tả Kỹ thuật Chi tiết

---

## 1. Tổng quan Hệ thống, Kiến trúc Build & Phân tầng (Architecture Layering)

**CheXpert (VulkanML)** là hệ thống phân tích X-quang ngực đa nhãn và định vị giải thích được (Explainable Medical Vision) xây dựng hoàn toàn bằng **C++23** trên nền lõi tính toán **Vulkan 1.3 Compute (SPIR-V)**, chạy đồng nhất trên cả iGPU Windows lẫn GPU đám mây Linux (**Modal NVIDIA L40S**) với không phụ thuộc Python runtime, PyTorch, TensorFlow, CUDA hay ROCm trong pha huấn luyện và suy luận.

Tính đến phiên bản hiện tại, mã nguồn dự án [`CheXpert`](CMakeLists.txt) gồm **97 header files** trong `include/` (trong đó có **9 headers** thuộc [`include/chexlocalize/`](include/chexlocalize/)), **79 source files** (`.cpp`: 73 file trong `vulkanml_core` + 6 file trong `chexlocalize_ext`) cùng **4 internal utility headers** trong `src/`, **100 GLSL `.comp` sources** (`compute_shader/comp/*.comp`) biên dịch tăng dần qua target CMake `compile_shaders` thành **160 `.spv` compute kernels**, cụm ứng dụng mô-đun 6 file [`apps/chexpert/`](apps/chexpert/) kèm trainer pretrained [`apps/train_chexpert_resnet34d.cpp`](apps/train_chexpert_resnet34d.cpp) (và script điều phối đám mây [`scripts/modal_chexpert.py`](scripts/modal_chexpert.py)), cùng **9 suite kiểm thử CTest** trong `tests/`.

### 1.1. Kiến trúc Build & Đóng gói Mô-đun (`CMakeLists.txt`)

Cấu trúc [`CMakeLists.txt`](CMakeLists.txt) tổ chức hệ thống theo 3 tầng nhị phân rõ ràng:
- **`vulkanml_core` (`SHARED` `.dll` tại `build/bin/vulkanml_core.dll` hoặc `build_release/bin/vulkanml_core.dll`)**: Biên dịch toàn bộ 73 nguồn lõi C++23 (loại trừ `src/chexlocalize/`), liên kết `Vulkan::Vulkan` và `shaderc` dưới dạng **`PRIVATE`**, không làm rò rỉ `<vulkan/vulkan.h>` qua public header [`include/helper/vulkan_ml.h`](include/helper/vulkan_ml.h). Các ký hiệu công khai được export qua `-Wl,--export-all-symbols` / `WINDOWS_EXPORT_ALL_SYMBOLS ON`.
- **`chexlocalize_ext` (`STATIC`)**: Thư viện mở rộng y tế biên dịch từ 6 nguồn `src/chexlocalize/*.cpp`, liên kết `PUBLIC` với `vulkanml_core` và `GLM_INCLUDE_DIR` (phục vụ toán học Quaternion trong `Quaternion_Blender`).
- **`train_chexpert`, `train_chexpert_resnet34d` & `vulkanml_tests`**:
  - `train_chexpert` (`train_chexpert.exe`): Liên kết `PRIVATE` với `vulkanml_core` và `chexlocalize_ext`, hoàn toàn không include `<vulkan/vulkan.h>` (được kiểm tra tĩnh bằng `#ifdef VULKAN_H_` trong [`apps/chexpert/chexpert_app.h`](apps/chexpert/chexpert_app.h)).
  - `train_chexpert_resnet34d` (`EXCLUDE_FROM_ALL`): Ứng dụng huấn luyện backbone `Multi_Scale_ResNet34D_Layer` + `Csra_Head_Layer` hỗ trợ nạp trọng số pretrained `timm` `.safetensors`, **Discriminative Learning Rates**, `U-SelfTrained`, Label Hierarchy, calibrated ASL + Label Smoothing, SWA và Model Soup trên cả Windows và Linux Modal L40S.
  - `vulkanml_tests` (`test.exe`): Đăng ký 9 suite CTest độc lập.
  - **Xuất bản SDK (`vulkanml_sdk`)**: Hỗ trợ `cmake --install build --prefix ./vulkanml_sdk` đóng gói `bin/`, `lib/cmake/VulkanML/` (tệp `VulkanMLConfig.cmake`), public `include/` (loại trừ `chexlocalize`, `ops`, internal `engine/` và `*_tensor_impl.h`, chỉ giữ 3 header thuần C++ `data_type.h`, `loss_scaler.h`, `async_data_pipeline.h`) cùng toàn bộ `compute_shader/`.

### 1.2. Sơ đồ Phân tầng Kiến trúc (Layering Architecture Diagram)

```mermaid
graph TD
    subgraph APP["Application Layer — apps/chexpert/ & apps/train_chexpert_resnet34d.cpp"]
        CLI_MAIN["chexpert_main.cpp\n(Interactive Menu 1-8 & CLI Dispatch)"]
        UNET_MOD["chexpert_unet.cpp\n(Stage 1 U-Net Train/Diag & Mask Cache)"]
        CLS_MOD["chexpert_train_infer.cpp & train_chexpert_resnet34d.cpp\n(Async 2-Ch CSRA, EMA, Transfer & HiResCAM)"]
        EVAL_MOD["chexpert_eval.cpp & chexpert_common.cpp\n(AUC-ROC, F0.5 Calibration, Logit Ensemble & I/O)"]
    end

    subgraph EXT["Layer 6 — Medical Vision Extension (chexlocalize_ext) & Model Orchestrator"]
        CHEX_CLS["CheXpert_Classifier\n(2-Ch MLP/CSRA Builders, NNCK/NNI1 Checkpoints)"]
        CHEX_DS["CheXpert_Dataset & Chest_Seg_Dataset\n(CHX1/CXP2/LUNG Streaming, Synch [Img,Mask] Aug)"]
        MASK_C["CheXpert_Mask_Cache & CheXpert_Async_Pipeline\n(CXMK 80x80 Cache & Double-Buffered Prefetch)"]
        GCAM["Gradcam_Engine & Quaternion_Blender\n(Edge-Preserving HiResCAM & S^2 SLERP)"]
        EVAL["Evaluator & Rle_Decoder\n(AUROC, IoU, Dice, Hit-Rate, RLE Masks)"]
        NN["Neural_Network & Training_Context\n(Forward/Backward, GPU Grad Clip, AMP, Checkpoints)"]
    end

    subgraph L4["Layer 4 & 4i — Vision/Core Layers, Losses, Optimizers & LR"]
        VIS["Medical Vision Architectures\n(NN_UNet, Multi_Scale_ResNet18, ResNet34D, Csra_Head_Layer)"]
        CNN["22 Concrete Neural Layers (ILayer)\n(Conv2d, Res_Net_Block_2d, Res_Net_20, InstanceNorm2D, BatchNorm, Pool, UpSample)"]
        COST["7 Cost Functions (ICost_Function)\n(Asl_Cost w/ Ignore-Mask, Dice_BCE, Dice, Fused_CCE, Bce, Cce, Huber)"]
        OPT["Adam_Optimizer, Model_Ema & ILearning_Rate\n(AdamW, GPU EMA Warmup+BN, Cosine_Annealing, Reduce_On_Plateau)"]
    end

    subgraph L3["Layer 3 & Decoupled Ops — Tensor System & ops Namespace"]
        TENS["Tensor, Shape & Data_Type\n(PIMPL API, Strides, Zero-Copy Views; FLOAT32 / FLOAT16)"]
        TIMPL["Cpu_Tensor_Impl & Gpu_Tensor_Impl\n(Dual Execution Backend & Lazy FP16 Cache)"]
        OPS["8 ops::* Domains\n(activation, dropout, linear, loss, normalization, optimizer, reduction, vision)"]
    end

    subgraph L2["Layer 2 — Graph Optimization, Static Execution & AMP"]
        EE["Execution_Engine\n(Singleton, Graph Cache, Static Replay, Single-Submit, Scratch Pool)"]
        GO["Graph_Optimizer & Fusion_IR\n(JIT Elementwise Fusion, DAG Level Scheduling, Hazard Analysis)"]
        GX["Graph_Executor & Loss_Scaler\n(Static/Dynamic Cmd Buffers, Push Descriptors, VkQueryPool, Dynamic AMP)"]
    end

    subgraph L1["Layer 1 — Private Vulkan Core Compute Backend"]
        VK["Vulkan_Context\n(CoopMat 16x16x16, FP16, Subgroup Control, Timeline Semaphores, 64 MB Staging)"]
        NET["Vulkan_Network & Pipeline_Cache_Manager\n(100 .comp -> 160 .spv Pipelines, Device-Keyed VkPipelineCache)"]
        ALLOC["Vulkan_Sub_Allocator & Shader_Generator\n(Chunk Reclamation, Dynamic GLSL Stitching & libshaderc)"]
    end

    subgraph L0["Layer 0 — Foundation Infrastructure"]
        RES["Resource_Path, CLI & Safetensors_Codec\n(Repo Root Anchoring, Core Flags, SafeTensors I/O)"]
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
1. **Layer 0 (Foundation Infrastructure)**: [`Resource_Path`](include/helper/resource_path.h) phát hiện khi ứng dụng khởi chạy từ cây build (`build/bin/`, `build_release/bin/`) để neo thư mục làm việc về gốc dự án (`ensureProjectRootWorkingDirectory`), đảm bảo `data/`, `output/` và `logs/` luôn nhất quán. [`cli`](include/helper/cli.h) tách cờ hệ thống (`--log-*`, `--fp16`, `--coop`, `--static-graph`, `--gpu-profile`) khỏi cờ bài toán CheXpert, đồng thời [`safetensors_codec`](include/helper/safetensors_codec.h) hỗ trợ đọc/ghi trọng số `.safetensors`.
2. **Layer 1 (Vulkan Core Compute Backend)**: [`Vulkan_Context`](include/engine/vulkan_context.h) kích hoạt Cooperative Matrix 16x16x16, `VK_KHR_shader_float16_int8`, Subgroup Size Control, Push Descriptors và Timeline Semaphores; [`Vulkan_Sub_Allocator`](include/engine/vulkan_sub_allocator.h) quản lý VRAM kèm `reclaimEmptyChunks()` chống phân mảnh trong các phiên train kéo dài nhiều giờ; [`Vulkan_Network`](include/engine/vulkan_network.h) quản lý **160 pipeline SPIR-V** biên dịch từ **100 shader `.comp`**.
3. **Layer 2 (Graph Optimization & Execution)**: [`Execution_Engine`](include/engine/execution_engine.h), [`Graph_Optimizer`](include/engine/graph_optimizer.h), [`Fusion_IR`](include/engine/fusion_ir.h) và [`Graph_Executor`](include/engine/graph_executor.h) hợp nhất toán tử JIT, lập lịch DAG theo mức phụ thuộc, hỗ trợ Static Replay / Single-Submit, AMP `Loss_Scaler` và đo timestamp phần cứng `VkQueryPool`, đồng thời cung cấp [`Async_Data_Pipeline`](include/engine/async_data_pipeline.h) cho nạp batch bất đồng bộ hai bộ đệm.
4. **Layer 3 & `ops::*` (Tensor PIMPL & Toán tử Độc lập)**: [`Tensor`](include/math/tensor.h) cô lập backend qua mẫu **PIMPL** với `FLOAT32` và `FLOAT16`, tách toàn bộ thuật toán sang **8 namespace `ops::*`** (bổ sung `ops::reduction` và `ops::optimizer::emaUpdateInPlace`).
5. **Layer 4 & 4i (22 Lớp Nơ-ron, 7 Cost Functions, AdamW & EMA)**: Gồm các lớp kiến trúc chính [`NN_UNet_Layer`](include/layer/nn_unet_layer.h), [`Multi_Scale_ResNet18_Balanced_Layer`](include/layer/multi_scale_resnet18_balanced_layer.h), [`Multi_Scale_ResNet34D_Layer`](include/layer/multi_scale_resnet34d_layer.h), [`Csra_Head_Layer`](include/layer/csra_head_layer.h), [`Model_Ema`](include/optimizer/model_ema.h), cùng các hàm mất mát chuyên biệt [`Asl_Cost`](include/cost_function/asl_cost.h), [`Dice_Cost`](include/cost_function/dice_cost.h) và [`Dice_BCE_Cost`](include/cost_function/dice_bce_cost.h).
6. **Layer 6 & Application (`chexlocalize_ext` + `apps/`)**: Đóng gói dataset nhị phân + augmentation đồng bộ (`CheXpert_Dataset`, `Chest_Seg_Dataset`), cache mặt nạ 80x80 (`CheXpert_Mask_Cache`), prefetch bất đồng bộ (`CheXpert_Async_Pipeline`), trình xây dựng mô hình & Logit-Averaging Ensemble (`CheXpert_Classifier`, `chexpert_eval.cpp`), định vị giải thích (`Gradcam_Engine`, `Quaternion_Blender`) và chuẩn đo lường (`Evaluator`, `Rle_Decoder`).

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
        U_IGNORE_SELECTIVE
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

    class Async_Data_Pipeline {
        <<abstract>>
        -array~Buffer_Slot, 2~ buffer_slots
        -jthread worker_thread
        +start()
        +stop()
        +nextBatch(bs, in_dim, out_dim) Batch_Data
    }

    class CheXpert_Async_Pipeline {
        -CheXpert_Dataset& dataset
        -CheXpert_Mask_Cache& mask_cache
        -vector~size_t~ batch_valid_elements
        +configureEpoch(total, batches, indices)
        +getBatchValidElements(step) size_t
    }

    CheXpert_Dataset o-- BinaryHeader : header
    CheXpert_Dataset ..> Uncertainty_Policy : resolves -1.0 or emits -1.0 ignore sentinel
    Dataset_Index ..> CheXpert_Dataset : CXP2 persistent index
    Chest_Seg_Dataset o-- LungSegHeader : header
    CheXpert_Mask_Cache o-- Mask_Cache_Header : header
    Async_Data_Pipeline <|-- CheXpert_Async_Pipeline : double-buffered CPU->GPU prefetch
```

### 2.2. Đặc tả 4 Định dạng Nhị phân (`CHX1`, `CXP2`, `LUNG`, `CXMK`)

Để loại bỏ chi phí giải mã JPEG/PNG và phân tích CSV lặp lại qua từng epoch trên tập dữ liệu 191,027 ảnh X-quang, hệ thống sử dụng 4 định dạng nhị phân kích thước bản ghi cố định (Fixed-Record Streaming I/O) đọc theo nhu cầu qua `std::ifstream` có khóa `std::mutex`:

| Định dạng | Magic (`4B`) | Kích thước Header | Cấu trúc Payload trên Mỗi Bản ghi | Vai trò trong Pipeline |
| :--- | :--- | :--- | :--- | :--- |
| **CheXpert Binary** ([`chexpert_dataset.h`](include/chexlocalize/chexpert_dataset.h)) | `"CHX1"` | 64 bytes | `orig_height (4B)` + `orig_width (4B)` + `labels float32[14] (56B)` + `uint8[H×W]` (mặc định `320×320`) | Truyền phát ảnh và 14 nhãn thô từ đĩa (`~19.57 GB` cho train; hỗ trợ trích lát cắt `val_internal` `N = 4,000` tách biệt bệnh nhân qua [`build_internal_val_split.py`](scripts/build_internal_val_split.py)), bộ nhớ host chỉ tỉ lệ theo micro-batch $B$. |
| **Persistent Class Index** ([`chexpert_app.h`](apps/chexpert/chexpert_app.h)) | `"CXP2"` | 68 bytes | `pos_indices` + `neg_indices` + `class_pos_indices[0..9]` | Tệp `.idx` lưu sẵn danh sách chỉ số dương tính/âm tính theo 10 lớp để khởi tạo trực tiếp `BALANCED_CLASS` mà không cần quét lại `.bin`. |
| **Lung Segmentation Binary** ([`chest_seg_dataset.h`](include/chexlocalize/chest_seg_dataset.h)) | `"LUNG"` | 64 bytes | `orig_height (4B)` + `orig_width (4B)` + `uint8_img[320×320]` + `uint8_mask[320×320]` | Gộp Darwin (6,106) + Shenzhen (566) + Montgomery (138) = 6,810 mẫu Chest-Seg cùng QaTa-COV19 cho Stage 1 U-Net. |
| **Precomputed Mask Cache** ([`chexpert_app.h`](apps/chexpert/chexpert_app.h#L107-L235)) | `"CXMK"` | 20 bytes | `uint8[80×80]` (xác suất phổi lượng tử hóa 0..255) | Lưu trước mặt nạ phổi từ Stage 1 (chỉ ~1.22 GB cho toàn tập train), nội suy song tuyến lên `320×320` khi cấp cho Stage 2. |

Chuẩn hóa cường độ ảnh thang xám $I(u, v) \in [0, 255]$ theo thống kê ImageNet trong `CheXpert_Dataset` và `Chest_Seg_Dataset`:
$$x(u, v) = \frac{I(u, v) / 255.0 - 0.485}{0.229}$$

### 2.3. 10 Lớp Bệnh lý CheXlocalize, Chính sách Nhãn Không chắc chắn, Augmentation Đồng bộ & Prefetch Bất đồng bộ

Hệ thống ánh xạ từ 14 nhãn CheXpert (`CHEXPERT_14_NAMES`) sang **10 bệnh lý đích CheXlocalize** qua bảng `CHEXLOCALIZE_10_INDICES = {1, 2, 4, 3, 5, 6, 8, 9, 10, 13}`. Các nhãn không finite (`NaN`) được đưa về `0.0`, còn nhãn không chắc chắn (`raw_val == -1.0`) được xử lý theo chính sách `Uncertainty_Policy`:
- **`U_IGNORE_SELECTIVE` (mặc định trong `Train_Args`, `--uncertainty u-selective`)**: Ánh xạ `-1.0 -> 1.0` (`U-Ones`) cho 4 bệnh lý phổi có tỷ lệ dương tính thật cao (**Airspace Opacity**, **Edema**, **Atelectasis**, **Pleural Effusion**), và giữ nguyên sentinel **`-1.0`** (`U-Ignore`) cho 6 lớp còn lại để shader `Asl_Cost` triệt tiêu hoàn toàn loss/gradient và chuẩn hóa theo số phần tử hợp lệ `valid_elements`, tránh lệch điểm dừng $U\text{-Soft} \times \text{ASL}$ trên *Enlarged Cardiomediastinum*.
- **`U_SOFT_MULTI_LABEL` (`--soft`)**: Ánh xạ nhãn `-1.0` sang mục tiêu mềm `SOFT_LABEL_Q_10` đặc thù từng lớp thay vì gán cứng nhị phân.
- **`U_STANFORD` / `U_ZEROS` / `U_ONES` / `U_SMOOTH` / `RAW`**: Các chính sách đối chứng và thí nghiệm (`U_STANFORD` ánh xạ `-1.0 -> 1.0` cho *Edema* và *Atelectasis*, `0.0` cho các lớp còn lại).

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

Để hạn chế hiện tượng micro-batch toàn mẫu âm tính hoặc thiếu mẫu cập nhật cho lớp hiếm, chế độ `Batch_Sampling_Mode::BALANCED_CLASS` lấy mẫu mỗi batch gồm **50% mẫu toàn âm tính** (`neg_indices`) và **50% mẫu dương tính** (chia đều giữa lấy mẫu ngẫu nhiên toàn cục `pos_indices` và lấy mẫu đều trên 10 danh sách `class_pos_indices[c]`), trong khi `EPOCH_SHUFFLE` duyệt toàn bộ phân bố tự nhiên (phục vụ fine-tune giai đoạn sau).

**Augmentation đồng bộ 2 kênh & Nạp dữ liệu Bất đồng bộ (`CheXpert_Async_Pipeline`)**:
- Khi bật `--augment` (mặc định ON), `CheXpert_Dataset::sampleAugmentTransform` sinh một `Sample_Augment_Transform` cho từng mẫu: lật ngang (`hflip_prob = 0.50`), biến đổi hình học (`geom_prob = 0.70`: xoay `±8°`, scale `[0.92, 1.08]`, dịch chuyển `±4%`) và quang trắc LUT (`photo_prob = 0.85`: gamma `[0.85, 1.15]`, contrast `[0.85, 1.15]`, brightness `±15`). Phép biến đổi hình học giống hệt được áp dụng đồng bộ lên cả ảnh X-quang (kênh 0) lẫn mặt nạ phổi `CheXpert_Mask_Cache` (kênh 1) qua `applySpatialAugmentFloat()` để giữ thẳng hàng giải phẫu.
- Lớp `CheXpert_Async_Pipeline` (kế thừa [`Async_Data_Pipeline`](include/engine/async_data_pipeline.h)) chạy luồng worker nền chuẩn bị trước batch $b + 1$ vào bộ đệm kép (double buffering) song song với lúc GPU thực thi batch $b$, đồng thời đếm sẵn `batch_valid_elements` cho `Asl_Cost`.

**Phân tách tập Validation nội bộ (`val_internal`)**: Để tránh overfitting ngưỡng và selection bias trên tập `N = 202` chính thức (với *Lung Lesion* chỉ có 1 ca dương tính), quy trình chọn checkpoint tốt nhất sử dụng `data/chexpert_val_internal_320x320.bin` (`N = 4,000`, tách rời theo `patient_id`) kèm bộ lọc `MIN_RELIABLE_VAL_POSITIVES = 5`, giữ tập `N = 202` hoàn toàn đóng băng cho báo cáo cuối cùng.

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

## 4. Giai đoạn 2 — Bộ phân loại Đa nhãn 2 Kênh (`CheXpert_Classifier`, CSRA & ResNet-34D)

### 4.1. Sơ đồ Lớp, Kiến trúc Backbone & Multi-Scale CSRA (`Csra_Head_Layer`)

[`CheXpert_Classifier`](include/chexlocalize/chexpert_classifier.h) cung cấp hai cấu hình đầu ra trên nền [`Multi_Scale_ResNet18_Balanced_Layer`](include/layer/multi_scale_resnet18_balanced_layer.h) (hoặc mở rộng sang [`Multi_Scale_ResNet34D_Layer`](include/layer/multi_scale_resnet34d_layer.h) trong ứng dụng thực nghiệm độc lập [`train_chexpert_resnet34d.cpp`](apps/train_chexpert_resnet34d.cpp)), tiếp nhận tensor đầu vào 2 kênh $[Image, Mask] \in \mathbb{R}^{2 \times 320 \times 320}$:
- **`buildCsraModel()` (mặc định)**: Lắp ghép `Multi_Scale_ResNet18_Balanced_Layer` ở chế độ xuất bản đồ không gian đa tỷ lệ (`output_spatial_maps = true`, nối `[Stage 2 (40×40×80), Stage 3 (20×20×160), Stage 4 (10×10×320)]`) trực tiếp vào [`Csra_Head_Layer`](include/layer/csra_head_layer.h).
- **`buildModel()` (baseline MLP)**: Gộp đặc trưng toàn cục `GAP + λ_gmp·GMP` thành vector `560-D` qua đầu MLP (`560 → 256 → 10`).

```mermaid
classDiagram
    class CheXpert_Classifier {
        +buildModel(target, in_ch, h, w, lambda_gmp, dropout)$ unique_ptr~Neural_Network~
        +buildCsraModel(target, in_ch, h, w, lambda_csra, dropout)$ unique_ptr~Neural_Network~
        +loadWeights(network, weights_path, target)$ bool
        +saveWeights(network, weights_path)$
    }

    class Multi_Scale_ResNet18_Balanced_Layer {
        -uint32_t input_height
        -uint32_t input_width
        -uint32_t in_channels
        -bool use_resnet_d
        -bool output_spatial_maps
        -float lambda_gmp
        -unique_ptr~Conv2d_Layer~ stem_conv
        -unique_ptr~Res_Net_Block_2d_Layer~ stage1_to_4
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

    class Csra_Head_Layer {
        -vector~uint32_t~ scale_channels
        -uint32_t num_classes
        -float lambda_csra
        -float dropout_rate
        -vector~unique_ptr~Linear_Layer~~ score_linears
        -Tensor class_weights
        +forward(input_tensor) Tensor
        +backward(output_gradient) Tensor
    }

    class Multi_Scale_ResNet34D_Layer {
        -array~vector~unique_ptr~Res_Net_Block_2d_Layer~~, 4~ stages
        +loadTimmSafeTensors(path) size_t
        +getStage1Output() Tensor
        +getStage2Output() Tensor
        +getStage3Output() Tensor
        +getStage4Output() Tensor
    }

    CheXpert_Classifier ..> Multi_Scale_ResNet18_Balanced_Layer : constructs 2-ch backbone
    CheXpert_Classifier ..> Csra_Head_Layer : attaches multi-scale spatial CSRA (default)
    Multi_Scale_ResNet34D_Layer ..> Csra_Head_Layer : optional pretrained backbone
```

| Tầng / Khối | Kích thước Không gian | Số Kênh | Đặc tả Kiến trúc & Toán tử | Vai trò trong Pipeline |
| :--- | :--- | :--- | :--- | :--- |
| **Dual Stem (ResNet-D)** | `320² → 80²` | `2 → 48` | `2× [Conv3×3(s=2, p=1) → BN2d → GELU]` (thay `Conv7×7 + MaxPool`) | Giữ cạnh sắc nét cho đường viền màng phổi/ống thông + trộn trực tiếp mặt nạ phổi |
| **Stage 1** | `80×80` | `48` | `2× Res_Net_Block_2d (s=1, ResNet-D, GELU, zero-init last BN)` | Bản đồ cạnh phân giải cao $E_1$ cho `Edge-Preserving HiResCAM` |
| **Stage 2** | `40×40` | `80` | `2× Res_Net_Block_2d (s=2, 1)` | CAM cấu trúc mảnh (`{7, 9}`) + bản đồ không gian tỷ lệ 1 cho CSRA |
| **Stage 3** | `20×20` | `160` | `2× Res_Net_Block_2d (s=2, 1)` | CAM nhu mô phổi + bản đồ không gian tỷ lệ 2 cho CSRA |
| **Stage 4** | `10×10` | `320` | `2× Res_Net_Block_2d (s=2, 1)` | Đặc trưng ngữ nghĩa toàn cục + bản đồ không gian tỷ lệ 3 cho CSRA |
| **Multi-Scale CSRA Head** | Đa tỷ lệ (`40², 20², 10²`) | `80 / 160 / 320 → 10` | Với mỗi scale $s$: `Score(C_s → 10) + Softmax(T=1, 4) + GAP` (`λ_csra = 0.50`) → `Drop(0.30) → 10` | Chú ý không gian đặc thù từng bệnh lý, giữ tín hiệu mảnh không bị làm phẳng |

Trên nhánh CSRA mặc định, tại mỗi scale $s \in \{2, 3, 4\}$, khối **Class-Specific Residual Attention (CSRA)** tính điểm chú ý theo từng lớp bệnh lý $c$ với hai mức nhiệt độ $T_1 = 1.0$ và $T_2 = 4.0$, tổng hợp với trung bình toàn cục GAP qua $\lambda_{\text{csra}} = 0.50$ trước khi nối qua các tầng để đưa qua `Dropout(0.30)` và bộ phân loại tuyến tính 10 lớp:

$$a_c^{(s)} = \text{GAP}(F_s) + \frac{\lambda_{\text{csra}}}{2} \sum_{T \in \{1, 4\}} \sum_{i} \text{softmax}_i\!\left(T \cdot W_s^{\top} F_s[:, i]\right)_c F_s[:, i], \qquad z_c = w_c^{\top} \text{Drop}\!\left([a_c^{(2)}, a_c^{(3)}, a_c^{(4)}]\right) + b_c$$

Ngoài ra, hệ thống hỗ trợ **chuyển giao trọng số backbone tự động (`Stem + Stage 1–4` cùng BatchNorm stats)** từ checkpoint MLP 6-layer cũ (`560 -> 256 -> 10`) sang mô hình 2-layer CSRA mới kèm lịch huấn luyện 2 pha **`Freeze → Unfreeze` (`--freeze-backbone <N>`)**: khóa backbone (`setTrainable(false)`, `setTrainingMode(false)`) ở các epoch đầu để làm ấm đầu CSRA, sau đó mở khóa toàn mạng với AdamW và `Cosine_Annealing` mới.

Để nâng cấp dung lượng mạng cho bài toán lâm sàng, [`Multi_Scale_ResNet34D_Layer`](include/layer/multi_scale_resnet34d_layer.h) triển khai cấu trúc deep stem 3×3-3×3-3×3 + `MaxPool2D` + 4 stage BasicBlock `[3, 4, 6, 3]` (số kênh `[64, 128, 256, 512]`, shortcut `AvgPool2d → Conv1x1`, ~21.3M tham số) tương thích trực tiếp với trọng số ImageNet của `timm/resnet34d` nạp qua `loadTimmSafeTensors()`: kênh 0 nhận **tổng 3 kênh RGB (`w0 + w1 + w2`)** để bảo toàn đúng biên độ kích hoạt trước `stem_bn1` trên ảnh xám lặp 3 kênh (`x_R = x_G = x_B`), còn kênh mặt nạ 1 khởi tạo bằng `0.0` và thích nghi dần trong pha Freeze→Unfreeze. Lớp cũng cung cấp `getParameterStageGroups()` phân nhóm tham số 5 tầng (`stem/S1, S2, S3, S4, Head`) phục vụ Discriminative Learning Rates.

### 4.2. Thiết kế Two-Channel Stem `[Image, Mask]` vs. Soft-Gating 1 Kênh

Thay vì nhân làm mờ cường độ nền ngoài phổi theo công thức $x' = x \cdot w - \frac{\mu}{\sigma}(1 - w)$ (vốn có thể triệt tiêu tín hiệu *Cardiomegaly*, *Enlarged Cardiomediastinum* hoặc *Support Devices* ở cổ/trung thất/dạ dày), mô hình tách bạch kênh dữ liệu:
- **Kênh 0**: Giữ nguyên ảnh X-quang chuẩn hóa `320×320` không bị suy giảm cường độ.
- **Kênh 1**: Truyền bản đồ xác suất phổi nội suy từ U-Net trong đoạn `[0, 1]`.

Cách này cho phép mạng tích chập tự học trọng số định vị giải phẫu mà vẫn giữ nguyên ngữ cảnh ngoài phổi. Hệ thống cũng hỗ trợ nâng cấp trọng số checkpoint 1 kênh cũ sang 2 kênh bằng `expandStemFrom1To2Channels()` và so sánh định lượng hai phương án qua chế độ `--ablation-gating`.

### 4.3. Asymmetric Loss (`Asl_Cost`), Weight EMA, TTA, Ensemble & Hiệu chuẩn Ngưỡng $F_{0.5}$

Để xử lý mất cân bằng âm/dương cực đoan trên ma trận 10 nhãn, [`Asl_Cost`](include/cost_function/asl_cost.h) định nghĩa xác suất dự đoán $p = \sigma(z)$ và xác suất dịch biên âm $p_m = \max(p - m, 0)$ (mặc định CheXpert dùng $\gamma_+ = 0.0, \gamma_- = 2.0, m = 0.05$):

$$L_+(p, y) = y \cdot (1 - p)^{\gamma_+} \log\big(\max(p, \varepsilon)\big), \qquad L_-(p, y) = (1 - y) \cdot p_m^{\gamma_-} \log\big(\max(1 - p_m, \varepsilon)\big)$$

- **$\gamma_+ = 0.0$ & Margin $m = 0.05, \gamma_- = 2.0$**: Giữ nguyên gradient dương tính trên các bệnh hiếm như *Pneumothorax* hay *Lung Lesion*, đồng thời cắt bỏ hoàn toàn gradient âm tính dễ ($p \le 0.05$).
- **Sentinel Ignore Masking & Đọc Loss Trì hoãn (`enqueueLossAndGradient`)**: Các shader `asl_loss.comp` và `asl_gradient.comp` kiểm tra điều kiện `y >= 0.0f` để tự động triệt tiêu loss và gradient của các phần tử mang sentinel `-1.0` trong chế độ `U_IGNORE_SELECTIVE`, chia chuẩn hóa theo `valid_elements` thực tế, và trì hoãn việc đọc scalar loss về cuối cửa sổ tích lũy $K = 4$ để tránh sync stall mỗi micro-batch.
- **Tối ưu hóa Discriminative LR, Dynamic AMP & GPU Weight EMA ([`Adam_Optimizer`](include/optimizer/adam_optimizer.h), [`Model_Ema`](include/optimizer/model_ema.h))**: `Adam_Optimizer` (AdamW `wd = 1e-4`) hỗ trợ `lr_scales` theo từng tham số bằng cách cấp phát các bộ đệm `DynamicParams` riêng theo từng giá trị `eff_lr` trên GPU (ngắt batch `multi4_fp16` khi đổi scale và latch cờ `overflow` trên toàn bộ bộ đệm scale, không cần sửa shader hay phá vỡ định dạng `.nnck`), kết hợp `Loss_Scaler` động (`1024 → 4096` với 0 skip trên L40S), tích lũy gradient $K = 4$ (hoặc $2$), cắt chuẩn gradient toàn cục trên GPU (`Neural_Network::clipGradients(1.0)`), và lịch học `Cosine_Annealing`. Trên phiên bản `ResNet-34D v2`, quá trình fine-tune áp dụng Discriminative LR (`[0.1, 0.25, 0.5, 1.0, 3.0]`), ASL hiệu chuẩn ($\gamma_+ = 0.0, \gamma_- = 1.0, m = 0.02$) kèm Label Smoothing ($\varepsilon = 0.05$), pseudo-labeling `U-SelfTrained`, nhất quán phân cấp nhãn (`--train-label-hierarchy`) và trung bình trọng số SWA (Ep 15–18). Khi bật EMA (`--ema-decay 0.992`), `Model_Ema` duy trì bản sao shadow trên VRAM cho cả tham số lẫn BatchNorm `running_mean`/`running_var` qua `ema_update.comp` và hoán đổi tự động bằng `Scoped_Ema_Swap`.
- **Suy luận 4-View TTA, Temperature Scaling, Label Hierarchy & Đánh giá OOS**: Hỗ trợ 4-view TTA (`orig/hflip × 2 scales` qua `--tta-views 4`), hiệu chuẩn nhiệt độ (`--calibrate-temp`, lưu `temperature = 0.6278` trong `chexpert_thresholds.json`), điều chỉnh phân cấp nhãn (`--hierarchy-alpha 0.90`), cùng tùy chọn đa checkpoint (`--ensemble-weights`, `--ensemble-ratios`) với tự động nhận diện kiến trúc `.nnck` trong `loadModelWeights`, trước khi quét lưới $\tau_c^* \in [0.10, 0.90]$ trên `val_internal` ($N = 4{,}000$) cực đại hóa $F_{0.5}$:

$$\tau_c^* = \arg\max_{\tau \in [0.10, 0.90]} \frac{(1 + 0.5^2)\,\text{TP}_c(\tau)}{(1 + 0.5^2)\,\text{TP}_c(\tau) + 0.5^2\,\text{FN}_c(\tau) + \text{FP}_c(\tau)}$$

**Mốc hiệu năng kiểm chứng trên `val_internal` ($N = 4{,}000$) & `N = 202` cố định (strictly OOS):**
- `ResNet-18 CSRA Ens (Ep 14+21)`: `0.7769` Reliable 9/10 | `0.8125` CheXpert-5 | `0.7507` Macro 10/10 | `76.04%` OOS Acc.
- `ResNet-34D v1 (+Calib)`: `0.8042` val_internal | `0.8640` Reliable 9/10 | `0.8792` CheXpert-5 | `80.64%` OOS Acc (`0.5683` F0.5).
- **`Single ResNet-34D v2 (+Calib, Ep 18, T=0.6278, α=0.90)` (Mô hình sản xuất cuối)**: **`0.8293`** val_internal (`0.8313` raw) | **`0.8641`** Reliable 9/10 | **`0.8729`** CheXpert-5 | **`0.8025`** Macro 10/10 | **`81.19%`** OOS Acc (`0.5842` F0.5, `0.4745` F1; *Support Devices* `0.9439`, *Edema* `0.9326`, *Pleural Effusion* `0.9270`, *Pneumothorax* `0.8161`).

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
        +bool enable_multiscale_fusion
        +uint32_t smoothgrad_samples
        +float smoothgrad_sigma
        +uint32_t input_grad_border_margin
    }

    class Gradcam_Engine {
        -Neural_Network& network
        -GradcamConfig config
        +generateHeatmap(input_image, target_class, out_h, out_w) vector~float~
        +generateMultiHeatmaps(input_image, target_classes, out_h, out_w) vector~vector~float~~
        +bilinearUpsample(src, sh, sw, dh, dw)$ vector~float~
        +minMaxNormalize(data, eps)$
        +tryModulateThinStructureWithInputGrad(cam_s2, s2_h, s2_w, input_grad, in_h, in_w, in_channels, beta, final_h, final_w, out_heatmap, border_margin)$ bool
    }

    class DashboardAnnotation {
        +string sample_key
        +float threshold
        +array~double, 10~ task_ious
        +array~bool, 10~ is_positive
        +array~float, 10~ max_activations
        +array~float, 10~ class_thresholds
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
        +applyDisplayNoiseGatedGamma(heatmap, eps_bg, gamma)$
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
    Quaternion_Blender ..> DashboardAnnotation : renders Prob(Thr) & footer
    Evaluator ..> Gradcam_Engine : evaluates localization mIoU/Hit-Rate
    Evaluator ..> Rle_Decoder : decodes GT masks
```

### 5.2. Edge-Preserving HiResCAM & 320×320 Input-Gradient Refinement

[`Gradcam_Engine`](include/chexlocalize/gradcam_engine.h) thay thế phép lấy trung bình gradient toàn cục của Grad-CAM bằng tích theo từng phần tử (**HiResCAM**) để đảm bảo trung thực không gian:

$$H_c(u, v) = \text{ReLU}\!\left(\sum_k \frac{\partial z_c}{\partial A_k(u, v)} \odot A_k(u, v)\right)$$

Với `Cam_Method::EDGE_PRESERVING_HI_RES_CAM` (cấu hình inference mặc định: `edge_blend_factor = 0.85f`, `enable_multiscale_fusion = true`, `smoothgrad_samples = 4`, `smoothgrad_sigma = 0.05f`, `input_grad_border_margin = 10`):
1. **Hợp nhất đa tỷ lệ (Multi-Scale HiResCAM Fusion)**: Các lớp cấu trúc mảnh `thin_structure_classes = {7, 9}` (*Pneumothorax*, *Support Devices*) trộn $0.65\,H_{c,S2} + 0.35\,H_{c,S3}$ (`40×40` + `20×20`), trong khi các lớp nhu mô/tim trung thất còn lại (`{0..6, 8}`) trộn $0.55\,H_{c,S3} + 0.45\,H_{c,S4}$ (`20×20` + `10×10`).
2. **Điều biến Input-Gradient 320×320 & SmoothGrad cho `{7, 9}`**: Thay vì chỉ dựa vào biên thô `Stage 1` (`80×80`), `tryModulateThinStructureWithInputGrad` lấy gradient kênh ảnh gốc (`Channel 0`, truy vấn stride động `in_channels` theo NHWC) ở độ phân giải đầy đủ $320 \times 320$ qua `Neural_Network::backward(..., true)` kết hợp trung bình SmoothGrad tất định (`N = 4`, `σ = 0.05` chỉ nhiễu trên kênh 0), khử lưới ô cờ 4-px của Dual Stem bằng bộ lọc tách trục 5 điểm `[1, 2, 2, 2, 1] / 8`, làm mượt viền 10 px và chuẩn hóa phân vị $p_{99}$ trên vùng hỗ trợ tích cực trước khi điều biến dư:
   $$H_c^{\text{ref}}(u, v) = H_c^{\uparrow 320}(u, v) \cdot \big((1 - \beta) + \beta\, \hat{G}_c^{(320)}(u, v)\big), \qquad \beta = 0.85$$
   Nếu input gradient không khả dụng (hoặc kích thước không khớp), hệ thống tự động fallback về biên $E_1$ của `Stage 1` (`80×80`).
3. **Ràng buộc giải phẫu hậu xử lý theo lớp**: Bản đồ nhiệt sau chuẩn hóa min-max được định tuyến mặt nạ chuyên biệt: `mediastinum_mask` (đã điền khuyết trung thất qua `fillMediastinumAndHeart`) cho `{0, 1}` (*Enlarged Cardiomediastinum*, *Cardiomegaly*), `lung_mask` gốc cho `{2..8}`, và `body_mask` giãn nở cho `{9}` (*Support Devices*, hàm `generateBodyMask` nới biên ngang `[3%, 97%]` / `±0.22 × lung_w` để giữ điện cực ECG vai ngoài đồng thời loại trừ nhãn chữ hai góc trên `y < 14%`).

### 5.3. Hòa trộn Màu Pure Quaternion & Shoemake SLERP (`Quaternion_Blender`)

Để tránh hiện tượng giảm bão hòa màu (desaturated muddiness) khi nhiều bệnh lý chồng lấp trên cùng vùng X-quang, [`Quaternion_Blender`](include/chexlocalize/quaternion_blender.h) ánh xạ mỗi màu bảng `palette_rgb[i]` $\in [0, 1]^3$ thành pure quaternion đơn vị $q_i = (0, u_i)$ trên mặt cầu đơn vị $S^2$ với $u_i = \text{normalize}(2 c_i - 1)$.

Tại mỗi pixel, khi hai bệnh lý mạnh nhất vượt `active_threshold` (`0.15f` mặc định trong `BlenderConfig`, và `0.30f` trong dashboard inference), màu sắc được nội suy dọc theo đường trắc địa ngắn nhất (**Shoemake SLERP**):

$$u(t) = \frac{\sin\big((1 - t)\theta\big)\,u_1 + \sin(t\theta)\,u_2}{\sin\theta}, \qquad t = \frac{a_{(2)}}{a_{(1)} + a_{(2)}}, \qquad \theta = \arccos(u_1 \cdot u_2)$$

$$\text{blended\_rgb} = \text{clamp}\!\big(0.5\,(u(t) + 1),\, 0,\, 1\big)$$

Trước bước vẽ bảng tổng hợp (`createAnnotatedDashboard`, dùng `bitmap_font.h` + `stb_image_write.h`), `applyDisplayNoiseGatedGamma(heatmap, eps_bg=0.12f, gamma=0.75f)` chỉ áp dụng riêng cho ảnh hiển thị của `{7, 9}` để làm gọn vầng loang nền mà vẫn giữ nguyên heatmap tuyến tính cho `Evaluator`. Panel (b) hiển thị tiêu đề `"(b) HiResCAM SLERP Overlay"`, Panel (c) hiển thị cột `"Prob (Thr)"` (`class_thresholds`), và trường hợp không có bệnh dương tính sẽ in `"Positive Targets: 0  |  All Negative"` thay vì gán dương tính cưỡng bức.

---

## 6. Kiến trúc Ứng dụng (`apps/chexpert/` & `apps/train_chexpert_resnet34d.cpp`) & Neo Đường dẫn (`Resource_Path`)

### 6.1. Cấu trúc Các Tệp Ứng dụng

| File | Trách nhiệm Kỹ thuật |
| :--- | :--- |
| [`chexpert_app.h`](apps/chexpert/chexpert_app.h) | Khai báo `Train_Args` (mặc định `use_csra_head = true`, `U_IGNORE_SELECTIVE`, `enable_ema = true`), `Mask_Cache_Header`, `CheXpert_Mask_Cache`, `Dataset_Index` (`CXP2`), `DEFAULT_THRESHOLDS`, kiểm tra chặn `<vulkan/vulkan.h>` (`#ifdef VULKAN_H_`). |
| [`chexpert_common.cpp`](apps/chexpert/chexpert_common.cpp) | Đồng bộ GPU (`syncGpuExecution`, `syncAndCleanGpu`), nội suy 320↔160, tạo mặt nạ `generateUnetMask` / `applyUnetMask` / `fillMediastinumAndHeart` / `generateBodyMask`, phân giải đường dẫn, chuyển giao trọng số MLP→CSRA và xây dựng chỉ số `CXP2`. |
| [`chexpert_unet.cpp`](apps/chexpert/chexpert_unet.cpp) | Huấn luyện Stage 1 U-Net (`executeUnetTraining` với phân tách Chest-Seg + QaTa-COV19), chẩn đoán 3 miền `executeUnetDiagnostic`, suy luận U-Net đơn lẻ, và sinh cache 80×80 `executeGenerateMaskCache`. |
| [`chexpert_train_infer.cpp`](apps/chexpert/chexpert_train_infer.cpp) | Dựng mô hình 2 kênh CSRA/MLP, vòng lặp huấn luyện `executeTraining` với `CheXpert_Async_Pipeline`, `Model_Ema` + `Scoped_Ema_Swap`, Freeze→Unfreeze (`--freeze-backbone`), deferred `Asl_Cost`, lưu `chexpert_csra_best/latest`, `executeInference`, và `executeEnsembleInference` (Logit-Averaging + HiResCAM-Averaging cho `--infer --ensemble-weights`); đồng thời `Neural_Network::loadTrainingCheckpoint()` khôi phục đúng `is_training_mode` để giữ chế độ eval khi inference. |
| [`chexpert_eval.cpp`](apps/chexpert/chexpert_eval.cpp) | Đánh giá validation (`evaluateValidation` với `MIN_RELIABLE_VAL_POSITIVES = 5`), quét AUC-ROC và tối ưu ngưỡng $F_{0.5}$ (`optimizeThresholdsAndComputeAuc`), Temperature Scaling & TTA (`--calibrate-temp`, `--temperature`, `--tta-views`, `--hierarchy-alpha`), tùy chọn đa checkpoint (`optimizeThresholdsAndEvaluateEnsemble`), xuất `val_sample_*.jpg`, và parse CLI. |
| [`chexpert_main.cpp`](apps/chexpert/chexpert_main.cpp) | Gọi `Resource_Path::ensureProjectRootWorkingDirectory()`, cấu hình `Logger`, gọi `cli::parseAndInit`, điều phối menu tương tác 8 chế độ (`[1]–[8]`, hỗ trợ chọn đa checkpoint Ensemble ở cả `[2]` Infer Image và `[3]` Optimize Thresholds) và thực thi CLI phi tương tác. |
| [`train_chexpert_resnet34d.cpp`](apps/train_chexpert_resnet34d.cpp) | Trainer cho [`Multi_Scale_ResNet34D_Layer`](include/layer/multi_scale_resnet34d_layer.h) + `Csra_Head_Layer` hỗ trợ nạp pretrained `timm` `.safetensors` ([`safetensors_codec`](include/helper/safetensors_codec.h)), Discriminative LR (`--lr-scales`), `--unfreeze-lr`, Cutout (`--cutout-prob`), calibrated ASL + Label Smoothing, `U-SelfTrained`, Label Hierarchy, SWA và Model Soup trên cả iGPU và Modal NVIDIA L40S. |

### 6.2. Cơ chế Neo Thư mục Gốc (`Resource_Path::ensureProjectRootWorkingDirectory`)

Khi người dùng chạy `./build/bin/train_chexpert.exe` hoặc `./build/bin/test.exe` từ bên trong `build/bin/`, hàm [`Resource_Path::ensureProjectRootWorkingDirectory()`](include/helper/resource_path.h) kiểm tra xem thư mục hiện tại hoặc thư mục chứa `.exe` có nằm trong cây con `build/` hay không; nếu tìm thấy thư mục cha hợp lệ chứa `CMakeLists.txt` hoặc `compute_shader/`, hệ thống tự động đổi `current_path` về gốc CheXpert (`D:\Not Python Projects\CheXpert`). Nhờ đó toàn bộ `output/chexpert/`, `output/unet/`, `logs/`, `chexpert_thresholds.json` và `data/` không bao giờ rơi vào `build/bin/output/`.

---

## 7. Hệ thống Tensor, 22 Lớp Nơ-ron & 8 Phân hệ Toán tử Độc lập (`ops::*`)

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

### 7.2. Phân nhóm 22 Lớp Nơ-ron, 7 Cost Functions, Dynamic AMP & `Model_Ema`

- **22 Lớp Nơ-ron ([`include/layer/`](include/layer/))**:
  - Tuyến tính, Chuẩn hóa & Attention Head: `Linear_Layer`, `Batch_Norm_Layer`, `Batch_Norm_2d_Layer`, `Instance_Norm_2d_Layer`, **`Csra_Head_Layer`**.
  - Kích hoạt & Điều chuẩn: `Relu_Layer`, `Leaky_Relu_Layer`, `Gelu_Layer`, `Sigmoid_Layer`, `Softmax_Layer`, `Dropout_Layer`.
  - Thị giác & Phân vùng: `Conv2d_Layer`, `Max_Pool_2d_Layer`, `Avg_Pool_2d_Layer`, `Global_Avg_Pool_2d_Layer`, `Up_Sample_2d_Layer`, `Res_Net_Block_2d_Layer`, `Res_Net_20_Layer`, `Multi_Scale_ResNet18_Balanced_Layer`, **`Multi_Scale_ResNet34D_Layer`**, `U_Net_Layer`, `NN_UNet_Layer`.
- **7 Hàm Mất mát ([`include/cost_function/`](include/cost_function/))**: `Bce_Cost`, `Cce_Cost`, `Huber_Cost`, `Fused_Cross_Entropy`, `Asl_Cost` (hỗ trợ mask sentinel `y < 0` và `enqueueLossAndGradient`), `Dice_Cost`, `Dice_BCE_Cost`.
- **Bộ tối ưu, Lịch học & EMA**: `Adam_Optimizer` (tích hợp Weight Decay, **Discriminative LR** qua `lr_scales` + các bộ đệm `DynamicParams` theo scale, cắt chuẩn gradient toàn cục trên GPU qua `Neural_Network::clipGradients()` và `inv_scale` AMP), **`Model_Ema` + `Scoped_Ema_Swap`** ([`model_ema.h`](include/optimizer/model_ema.h)), `Cosine_Annealing` / `Reduce_On_Plateau` và `Loss_Scaler`.

### 7.3. Bảng Đặc tả 8 Phân hệ Toán tử Độc lập (`ops::*`)

| Namespace | Header Chính | Nhóm Toán tử / Shader Nổi bật |
| :--- | :--- | :--- |
| `ops::activation` | [`activation.h`](include/ops/activation/activation.h) | `relu`, `leakyRelu`, `gelu`, `sigmoid`, `softmax` (cùng bản `_FP16` và backward) |
| `ops::dropout` | [`dropout.h`](include/ops/dropout/dropout.h) | `dropout`, `dropoutBackward` theo mặt nạ xác suất `1 - p` |
| `ops::linear` | [`linear.h`](include/ops/linear/linear.h) | `linearForward`, `linearBackwardInput`, `linearBackwardWeightBias` (CoopMat 16x16x16 FP16) |
| `ops::loss` | [`loss_ops.h`](include/ops/loss/loss_ops.h), [`dice_bce.h`](include/ops/loss/dice_bce.h) | `bce`, `cce`, `huber`, `asl` (ignore sentinel `y < 0`), `dice`, `diceBce`, `fusedCrossEntropy` với GPU reduction 2 pha |
| `ops::normalization` | [`batchnorm.h`](include/ops/normalization/batchnorm.h), [`instancenorm.h`](include/ops/normalization/instancenorm.h) | `batchNormForward/Backward`, `batchNorm2dForward/Backward`, `instanceNorm2dForward/Backward` |
| `ops::optimizer` | [`adam_step.h`](include/ops/optimizer/adam_step.h), [`ema.h`](include/ops/optimizer/ema.h) | `adamStep` (`LINEAR_BACKWARD_WEIGHT_ADAM_COOPMAT_FP16`) và `emaUpdateInPlace` (`ema_update.comp`) |
| `ops::reduction` | [`reduction.h`](include/ops/reduction/reduction.h) | `sumOfSquares` tính bình phương chuẩn $L_2$ toàn cục trên GPU (`sum_squares_partial.comp`) |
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
        +160 SPIR-V Compute Pipelines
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

1. **100 GLSL `.comp` → 160 SPIR-V Kernels & Dynamic Operator Fusion**: [`Graph_Optimizer`](include/engine/graph_optimizer.h) kết hợp [`Fusion_IR`](include/engine/fusion_ir.h) gộp các toán tử elementwise, scale, cộng trừ và ép kiểu FP32/FP16 liên tiếp khi không có xung đột aliasing RAW/WAR, rồi [`Shader_Generator`](include/engine/shader_generator.h) + [`Shader_Compiler`](include/engine/shader_compiler.h) (`libshaderc`) sinh kernel hợp nhất lưu lâu dài trong [`Pipeline_Cache_Manager`](include/engine/pipeline_cache_manager.h).
2. **Cooperative Matrix & FP16 Bandwidth Reduction**: [`Vulkan_Context`](include/engine/vulkan_context.h) bật `VK_KHR_shader_float16_int8`, lưu trữ 16-bit (giảm 50% băng thông activation/gradient trên iGPU), `VK_KHR_cooperative_matrix` 16×16×16 cho tích chập Im2Col GEMM & `Linear_Layer`, Subgroup Size Control (32–64 threads), `VK_KHR_push_descriptor`, Timeline Semaphores và bộ đệm staging ánh xạ liên tục `64 MB` (`--staging-mb`).
3. **Chống Rò rỉ VRAM Đa Giờ (`reclaimEmptyChunks`)**: Sau mỗi chu kỳ evaluation/checkpoint định kỳ (hoặc trong `syncAndCleanGpu()`), [`Vulkan_Sub_Allocator`](include/engine/vulkan_sub_allocator.h) giải phóng các chunk trống về driver.

---

## 9. Luồng Tuần tự — Huấn luyện 2 Kênh & Suy luận Giải thích

### 9.1. Sơ đồ Tuần tự — Chu trình Huấn luyện 2 Kênh với Mask Cache

```mermaid
sequenceDiagram
    autonumber
    participant App as chexpert_train_infer.cpp
    participant Pipe as CheXpert_Async_Pipeline
    participant DS as CheXpert_Dataset + MaskCache
    participant Net as Neural_Network (2-Ch + CSRA)
    participant Cost as Asl_Cost (Deferred + Mask)
    participant EMA as Model_Ema (VRAM)
    participant EE as Execution_Engine / Vulkan

    Pipe->>DS: Background prefetch batch b+1 (U_IGNORE_SELECTIVE + Synch Aug)
    DS-->>Pipe: Double-buffered [Image, Mask] + valid_elements -> GPU upload
    App->>Pipe: nextBatch() + Sync_Handle (batch b)
    App->>Net: forward(input_2ch) -> logits -> probs (sigmoid)
    Net->>EE: executeGraph() [FP16 + CoopMat + Fusion]
    App->>Cost: enqueueLossAndGradient(probs, targets, valid_elements)
    App->>Net: backward(grad_logits)
    alt End of K=4 Accumulation Window
        App->>Net: clipGradients(1.0) [ops::reduction::sumOfSquares] & AdamW.step()
        App->>Cost: Deferred loss scalar readback across window slots
        App->>EMA: ema.update(net) [ema_update.comp warmup + BN stats]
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

    User->>App: --infer xray.jpg (--resume or --ensemble-weights) --tta
    App->>App: Resize 320x320 & ImageNet normalize
    App->>UNet: forward(downsample320to160(img))
    UNet-->>App: Soft lung mask 160x160 -> upsample160to320
    App->>Cls: forward([img, mask]) & forward(hflip([img, mask])) [TTA]
    Note over Cls: loadTrainingCheckpoint() preserves eval mode; optional Logit-Averaging Ensemble (--ensemble-weights)
    Cls-->>App: Average sigmoid probabilities & compare vs chexpert_thresholds.json
    App->>GC: generateMultiHeatmaps(input_2ch, active_classes)
    Note over GC: Thin {7,9}: 0.65*S2+0.35*S3 + SmoothGrad(N=4) Ch-0 Input-Grad 320x320 + [1,2,2,2,1]/8\nBroad {0..6,8}: 0.55*S3+0.45*S4\nMask: {0,1} mediastinum, {2..8} lung, {9} body
    GC-->>App: Active anatomical heatmaps (320x320)
    App->>QB: createAnnotatedDashboard(display_heatmaps, orig_u8, annot)
    Note over QB: Noise-gated gamma ({7,9} display) -> S^2 Shoemake SLERP + Prob (Thr) / All Negative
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
| `vision_seg` | `tests/test_vision_seg.cpp` | `U_Net_Layer`, `NN_UNet_Layer`, `Multi_Scale_ResNet18_Balanced_Layer`, `Multi_Scale_ResNet34D_Layer` (`testResNet34dStageGroupCoverage`), `Gradcam_Engine`, `Evaluator`, `Quaternion_Blender` |
| `heavy_unet` *(label `heavy`)* | `tests/test_heavy_unet.cpp` | Kiểm thử huấn luyện & tích hợp `NN_UNet_Layer` kích thước đầy đủ + Deep Supervision |
| `regressions_w2_w5` | `tests/test_regressions_w2_w5.cpp` | Regression các bản vá Wave 2–5 (memory safety, tensor strides, dataset bounds) |
| `regressions_w6_w7` | `tests/test_regressions_w6_w7.cpp` | Regression các bản vá Wave 6–7 (gradient accumulation, sanitizer, numerical edge cases) |
| `perf_phases` | `tests/test_perf_phases.cpp` | Đo kiểm hiệu năng từng pha, `VkQueryPool` GPU timestamps & Discriminative LR Adam (`testDiscriminativeLrAdam`) |
| `dx_infra` | `tests/test_dx_infra.cpp` | `Resource_Path::ensureProjectRootWorkingDirectory`, CLI, `Logger`, thực thi từ `build/bin/` |

Tất cả các ràng buộc kiến trúc còn được kiểm tra tự động qua [`scripts/verify_repo.py`](scripts/verify_repo.py):
- **Zero-Vulkan Public BFS Gate**: Đảm bảo đồ thị `#include` từ mọi public header và `apps/chexpert/` không chạm tới `include/engine/*`, `include/ops/*`, `*_tensor_impl.h` hay `<vulkan/vulkan.h>`.
- **CMake Isolation Gate**: Xác minh target public không rò rỉ include/link Vulkan SDK.
- **Zero-Comment & Shader Parity Gates**: Kiểm tra tuân thủ quy chuẩn mã nguồn và đối chiếu 100 `.comp` ↔ 160 `.spv` ↔ `shader_dictionary.json`.

---

## 11. Tổng kết Trụ cột Kiến trúc & Độ phức tạp Tính toán

Kiến trúc **CheXpert (VulkanML)** kết hợp pipeline thị giác y tế hai giai đoạn giải phẫu với công cụ tính toán GPU C++23 nguyên bản:
1. **Tách Stage 1 qua Cache 80×80 (`CXMK`) & Prefetch Bất đồng bộ (`CheXpert_Async_Pipeline`)**: Thay vì chạy đồng thời cả U-Net và classifier trong vòng lặp huấn luyện ($O(N \cdot (C_{\text{clf}} + C_{\text{unet}}))$), việc dựng sẵn cache mặt nạ kết hợp luồng prefetch double-buffered và đọc loss trì hoãn đưa chi phí mỗi epoch về:
   $$T_{\text{epoch}} = O\!\left(N \cdot C_{\text{clf}} + \frac{N}{B \cdot K}\,P_\theta\right)$$
2. **Truyền phát Trực tiếp từ Đĩa (`CHX1` + `CXMK`)**: Ảnh X-quang và mặt nạ đọc từng micro-batch $B$ qua `std::ifstream` có khóa `mutex`, giữ mức tiêu thụ bộ nhớ hoạt động là $O(B \cdot H \cdot W + P_\theta + S_{\text{staging}})$, hoàn toàn độc lập với tổng số mẫu $N = 191{,}027$.
3. **Hợp nhất Chuỗi Suy luận & Đo kiểm Phần cứng (`Single ResNet-34D v2`)**: Kết hợp phân vùng phổi Stage 1 với **`Multi_Scale_ResNet34D_Layer`** + **`Csra_Head_Layer`** (pretrained ImageNet, RGB→2ch sum stem, Discriminative LR, `U-SelfTrained`, calibrated ASL + Label Smoothing, SWA) cùng 4-view TTA, scalar Temperature Scaling ($T = 0.6278$), Label Hierarchy ($\alpha = 0.90$) và `Edge-Preserving HiResCAM` + `Quaternion_Blender` SLERP ($\varepsilon_{\text{bg}} = 0.12, \gamma = 0.75$), đạt **`0.8641`** Reliable 9/10 AUROC, **`0.8729`** CheXpert-5 Mean AUROC, **`0.8025`** Macro 10/10 AUROC và **`81.19%`** độ chính xác OOS (`0.5842` F0.5) trên `N = 202`. Trên cùng tệp nhị phân Vulkan FP16 (`0` overflow skips), NVIDIA L40S (`bs=32×4`) đạt `~340–400 samples/s` (`~8.0–9.2 phút/epoch`), trong khi iGPU AMD Radeon 860M (`bs=16×8`, đo trong 5 phút) đạt `17.55–17.80 samples/s` (`~0.40 TFLOPS` ước tính, `~2.98 giờ/epoch`, `5.98 GB` GPU memory; suy luận XAI tại chỗ `~1.2 s/ảnh`).
