# CheXpert — VulkanML Medical Vision & Explainable Localization

> An anatomy-aware, native C++23 chest radiograph interpretation and explainable localization framework powered by **Vulkan Compute** — combining Stage 1 Residual Encoder U-Net lung segmentation and Stage 2 Two-Channel `[Image, Mask]` Multi-Scale ResNet-18 / ImageNet-pretrained ResNet-34D classifiers with Multi-Scale CSRA attention, Discriminative LR, GPU Weight EMA, Weighted Cross-Architecture Ensembling (`0.70 ResNet-34D v2 + 0.30 ResNet-18`), Edge-Preserving HiResCAM, and Quaternion SLERP heatmap blending.

![Language](https://img.shields.io/badge/C%2B%2B-23-blue.svg)
![API](https://img.shields.io/badge/Vulkan-1.3-red.svg)
![Platform](https://img.shields.io/badge/Platform-Windows%20%7C%20Linux%20(Modal%20L40S)-success.svg)
![Architecture](https://img.shields.io/badge/Architecture-Modular%20Shared%20Library-orange.svg)
![License](https://img.shields.io/badge/License-MIT-green.svg)

---

## Overview

**CheXpert (VulkanML)** is a self-contained, native C++23 medical imaging system built directly on **Vulkan 1.3 Compute (SPIR-V)** without Python runtimes, PyTorch, TensorFlow, CUDA, or ROCm dependencies during training and inference.

To achieve anatomical grounding without discarding extrapulmonary diagnostic cues (such as *Cardiomegaly*, *Enlarged Cardiomediastinum*, and *Support Devices*), the framework pairs a **Stage 1 Residual Encoder U-Net (`NN_UNet_Layer`)** lung segmenter with **Stage 2 Two-Channel `[Image, Mask]` Multi-Scale ResNet-18 (`Multi_Scale_ResNet18_Balanced_Layer`)** and ImageNet-pretrained **ResNet-34D (`Multi_Scale_ResNet34D_Layer`)** classifiers equipped with a **Multi-Scale CSRA (`Csra_Head_Layer`)** head — fused in production as a temperature-calibrated Weighted Cross-Architecture Ensemble (`0.70 ResNet-34D v2 + 0.30 ResNet-18 CSRA`, reaching **0.8762 Reliable 9-class AUROC**, **0.8845 CheXpert-5 Mean AUROC**, **0.8174 10-class Macro AUROC**, and **80.69%** strictly out-of-sample accuracy on frozen `N = 202`). Strict architectural separation hides Vulkan SDK headers behind PIMPL abstractions in [`include/helper/vulkan_ml.h`](include/helper/vulkan_ml.h), linking `Vulkan::Vulkan` and `shaderc` as `PRIVATE` dependencies inside `vulkanml_core.dll` (or `libvulkanml_core` on Linux), while [`Resource_Path`](include/helper/resource_path.h) anchors working directories and relative `data/` / `output/` / `logs/` paths to the CheXpert repository root even when binaries run from `build/bin/` or `build_release/bin/`.

---

## Architecture

```
┌──────────────────────────────────────────────────────────────────────────┐
│                 CHEXPERT APPLICATION (`apps/chexpert/`)                  │
│   train_chexpert.exe · CLI Parser & Interactive Console Menu ([1]-[8])   │
│   U-Net · 80x80 Mask Cache · Async 2-Ch CSRA + EMA · Cross-Arch Ensemble │
│   Pretrained ResNet-34D v1/v2 Trainer: `apps/train_chexpert_resnet34d.cpp`│
├──────────────────────────────────────────────────────────────────────────┤
│            MEDICAL VISION EXTENSION (`chexlocalize_ext` / LIB)           │
│   CheXpert_Classifier · Gradcam_Engine · Quaternion_Blender · Evaluator  │
│   CheXpert_Dataset (CHX1/CXP2 + Synch Aug) · Chest_Seg_Dataset · RLE     │
├──────────────────────────────────────────────────────────────────────────┤
│                     PUBLIC FACADE (`include/helper/vulkan_ml.h`)         │
│   Neural_Network · Async_Data_Pipeline · Model_Ema · CLI · Device        │
│   Resource_Path · Logger · Step_Timings · Safetensors_Codec              │
├──────────────────────────────────────────────────────────────────────────┤
│                            LAYER SYSTEM (`include/layer/`)               │
│   ILayer ── NN_UNet · Multi_Scale_ResNet18_Balanced · Multi_Scale_ResNet34D
│             Csra_Head_Layer · Res_Net_Block_2d · Conv2d · InstanceNorm2D │
│             BatchNorm 1D/2D · MaxPool2D · AvgPool2D · GAP · UpSample2D   │
├──────────────────────────────────────────────────────────────────────────┤
│                      TENSOR ABSTRACTION (`include/math/tensor.h`)        │
│   Tensor · Shape (Rank <= 6) · Stride · Data_Type (FLOAT32, FLOAT16)     │
├──────────────────────────────────────────────────────────────────────────┤
│                 PRIVATE VULKAN BACKEND (`src/engine/`, `src/ops/`)       │
│   Vulkan_Context · Graph_Optimizer (JIT fusion) · Graph_Executor         │
│   Vulkan_Network (160 SPIR-V kernels) · Pipeline_Cache_Manager           │
│   Vulkan_Sub_Allocator · Loss_Scaler · ops::reduction · ops::optimizer   │
└──────────────────────────────────────────────────────────────────────────┘
                                      ▼
                       ┌────────────────────────────┐
                       │     Vulkan Compute API     │
                       │  VkComputePipeline         │
                       │  VkCommandBuffer dispatch  │
                       │  VK_KHR_cooperative_matrix │
                       └────────────────────────────┘
```

---

## Features

| Category | Details |
| :--- | :--- |
| **Zero-Vulkan Public API** | Public umbrella [`include/helper/vulkan_ml.h`](include/helper/vulkan_ml.h) exposes `Neural_Network`, `Async_Data_Pipeline`, `Model_Ema`, `Tensor`, layers, costs, optimizers, `cli`, `device`, `Resource_Path`, and `Logger` without leaking `<vulkan/vulkan.h>`. |
| **Two-Stage Anatomical Pipeline** | Stage 1 [`NN_UNet_Layer`](include/layer/nn_unet_layer.h) (160x160 ResEnc U-Net with `ds2`/`ds3` Deep Supervision) + Stage 2 [`Multi_Scale_ResNet18_Balanced_Layer`](include/layer/multi_scale_resnet18_balanced_layer.h) (2-channel `[Image, Mask]` 320x320 ResNet-D stem) and ImageNet-pretrained [`Multi_Scale_ResNet34D_Layer`](include/layer/multi_scale_resnet34d_layer.h) (with `timm` SafeTensors loading via [`safetensors_codec`](include/helper/safetensors_codec.h) and RGB→2ch sum stem adaptation `w0 + w1 + w2`) + [`Csra_Head_Layer`](include/layer/csra_head_layer.h) (Multi-Scale CSRA across 40²/20²/10² at $T \in \{1, 4\}$, $\lambda = 0.50$). |
| **Streaming, Async Prefetch & Joint Augmentation** | Fixed-record streaming datasets [`CheXpert_Dataset`](include/chexlocalize/chexpert_dataset.h) (`CHX1` + `CXP2` `.idx`), [`Chest_Seg_Dataset`](include/chexlocalize/chest_seg_dataset.h) (`LUNG`), `CheXpert_Mask_Cache` (`CXMK` 80x80 `uint8` lung masks), double-buffered [`Async_Data_Pipeline`](include/engine/async_data_pipeline.h) (`CheXpert_Async_Pipeline`), synchronized `[Image, Mask]` affine/photometric augmentation, and Channel-0 Cutout (`--cutout-prob`). |
| **Imbalance, Uncertainty & v2 Training** | [`Asl_Cost`](include/cost_function/asl_cost.h) (configurable `γ+, γ-, m` + `--label-smoothing`) with GPU sentinel ignore masking (`y < 0`) and deferred loss readback, `U_IGNORE_SELECTIVE`, `--self-train-uncertain`, `--train-label-hierarchy`, **Discriminative Learning Rates** (`Adam_Optimizer` per-parameter `lr_scales` via per-scale `DynamicParams` SSBOs), dynamic FP16 `Loss_Scaler (1024→4096)`, Freeze→Unfreeze, SWA / Model Soup, and GPU [`Model_Ema`](include/optimizer/model_ema.h) (`d_max = 0.992`). |
| **Explainable Localization** | [`Gradcam_Engine`](include/chexlocalize/gradcam_engine.h) (`EDGE_PRESERVING_HI_RES_CAM` with Multi-Scale HiResCAM Fusion `0.65·S2 + 0.35·S3` / `0.55·S3 + 0.45·S4`, 320x320 Channel-0 Input-Gradient modulation + SmoothGrad `N=4, σ=0.05` + 5-tap `[1,2,2,2,1]/8` checkerboard suppression, `β = 0.85`, automatic Stage 1 `E_1` fallback, and class-aware anatomical masking `{0,1}` mediastinum / `{2..8}` lung / `{9}` body widened to `[3%, 97%]` / `±0.22·lung_w`), [`Quaternion_Blender`](include/chexlocalize/quaternion_blender.h) (pure quaternion $S^2$ palette, Shoemake SLERP, display-only noise-gated gamma `ε_bg = 0.12, γ = 0.75`, and `Prob (Thr)` / `All Negative` dashboards). |
| **Calibration, Ensemble & Validation** | Patient-disjoint internal validation (`val_internal`, $N = 4{,}000$, `MIN_RELIABLE_VAL_POSITIVES = 5`), **4-View TTA (`--tta-views 4`)**, **Weighted Cross-Architecture Ensemble (`--ensemble-weights`, `--ensemble-ratios`)** with automatic `.nnck` architecture dispatch, **Per-Model Temperature Scaling (`--calibrate-temp`, `T = [0.6278, 0.4808]`)**, **Label Hierarchy (`--hierarchy-alpha 0.90`)**, per-class $F_{0.5}$ threshold optimization (`τ ∈ [0.10, 0.90]`), [`Evaluator`](include/chexlocalize/evaluator.h), and [`Rle_Decoder`](include/chexlocalize/rle_decoder.h). |
| **Core ML Components** | **22 concrete neural layers**, **7 cost functions** (`Bce_Cost`, `Cce_Cost`, `Huber_Cost`, `Fused_Cross_Entropy`, `Asl_Cost`, `Dice_Cost`, `Dice_BCE_Cost`), **`Adam_Optimizer`** (AdamW + per-parameter `lr_scales` + GPU `sumOfSquares` grad norm clip), **`Model_Ema`**, **2 LR schedulers** (`Cosine_Annealing`, `Reduce_On_Plateau`), and **8 `ops::*` domains**. |
| **GPU Compute Backend** | Vulkan 1.3 Compute over **100 GLSL `.comp`** / **160 `.spv`** kernels (including `ema_update.comp` and `sum_squares_partial.comp`), JIT elementwise GLSL fusion, `VK_KHR_cooperative_matrix` 16x16x16 FP16, `VkPipelineCache`, `Vulkan_Sub_Allocator` chunk reclamation, and `VkQueryPool` hardware timestamps; runs on Windows iGPUs (Radeon 860M) and Linux cloud GPUs (Modal NVIDIA L40S). |
| **Developer Experience** | Project-root CWD anchoring via [`Resource_Path`](include/helper/resource_path.h), structured [`Logger`](include/helper/logger.h), separated core/app [`cli::parseAndInit`](include/helper/cli.h), and **9 isolated CTest suites**. |

---

## Verified Production Benchmarks (`val_internal` N = 4,000 -> Frozen `N = 202` OOS)

All operating thresholds and temperature scales are tuned strictly on patient-disjoint `val_internal` (`N = 4,000`) and evaluated out-of-sample on the frozen CheXpert validation split (`N = 202`):

| Model / Configuration | `val_internal` (4k) | Reliable 9/10 | Macro 10/10 | CheXpert-5 | OOS Acc (`N=202`) | OOS `F0.5` | OOS `F1` |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `ResNet-18 MLP` (Ep 23, 2v TTA) | — | `0.7626` | `0.7679` | — | — | — | — |
| `ResNet-18 CSRA Ens` (Ep 14+21) | — | `0.7769` | `0.7507` | `0.8125` | `76.04%` | — | — |
| `ResNet-34D v1` (Raw 2v TTA) | `0.8059` | `0.8453` | `0.7707` | `0.8769` | `80.00%` | `0.5237` | `0.4412` |
| `ResNet-34D v1 + Calib` (4v, `T=0.4837`) | `0.8042` | `0.8640` | `0.7875` | `0.8792` | `80.64%` | `0.5683` | `0.4646` |
| `ResNet-34D v2 + Calib` (4v, `T=0.6278`) | `0.8293` | `0.8641` | `0.8025` | `0.8729` | `81.19%` | `0.5842` | `0.4745` |
| **`Ens2 (0.70 v2 + 0.30 R18) + Calib`** | **`0.8233`** | **`0.8762`** | **`0.8174`** | **`0.8845`** | **`80.69%`** | **`0.5575`** | **`0.4483`** |

> Production `Ens2` per-class highlights on `N = 202`: *Support Devices* `0.9440` (+0.2572 vs R18), *Edema* `0.9363`, *Pleural Effusion* `0.9247`, *Airspace Opacity* `0.9130`, *Consolidation* `0.9097`, *Pneumothorax* `0.8396` (+0.1348 vs R18).

---

## Quick Start — Public Facade (C++23)

Applications interact with both core VulkanML and the `chexlocalize` medical vision extension through [`include/helper/vulkan_ml.h`](include/helper/vulkan_ml.h) and [`include/chexlocalize/chexpert_classifier.h`](include/chexlocalize/chexpert_classifier.h):

```cpp
#include "helper/vulkan_ml.h"
#include "chexlocalize/chexpert_classifier.h"

int main(int argc, char* argv[])
{
    Resource_Path::ensureProjectRootWorkingDirectory();
    const cli::Parsed_Cli cli_args = cli::parseAndInit(argc, argv);

    auto net = chexlocalize::CheXpert_Classifier::buildCsraModel(
        Execution_Target::VULKAN_GPU, /*input_channels=*/2, 320, 320, /*lambda_csra=*/0.50f, /*dropout=*/0.30f);

    net->withMixedPrecision(true)
        .withCooperativeMatrix(true)
        .withExecutionOptions(cli_args.execution);
    net->setTrainingMode(true);
    net->setCostFunction<Asl_Cost>(0.0f, 2.0f, 0.05f, 1e-7f, Execution_Target::VULKAN_GPU);
    net->setLearningRate<Cosine_Annealing>(1e-4f, 1e-6f, 20);
    net->setOptimizer<Adam_Optimizer>(net->getLearningRate(), 0.9f, 0.999f, 1e-8f, 1e-4f);
    return 0;
}
```

---

## CheXpert CLI & End-to-End Workflows

Launching `./build/bin/train_chexpert.exe` with no arguments (or `--menu`) opens the interactive 8-option console menu (`Resource_Path::ensureProjectRootWorkingDirectory()` ensures `data/`, `output/`, `logs/`, and `chexpert_thresholds.json` resolve at the project root even when started inside `build/bin/`).

### 1. Pack Binary Datasets & Patient-Disjoint Validation Split

```bash
python scripts/pack_chexpert_bin.py --help
python scripts/build_internal_val_split.py
python pack_chest_segmentation.py
```

### 2. Stage 1 — Lung Segmentation (`NN_UNet_Layer`)

```bash
# Train 160x160 Residual Encoder U-Net with Deep Supervision on Chest-Seg + QaTa-COV19
./build_release/bin/train_chexpert.exe --train-unet --epochs 10 --unet-bs 8 --unet-accum 4

# Evaluate 3-way domain breakdown (Darwin / Shenzhen / Montgomery / QaTa-COV19)
./build_release/bin/train_chexpert.exe --mode diag_unet --unet-weights output/unet/unet_best.nnck

# Precompute 80x80 uint8 lung mask cache (CXMK format) for fast Stage 2 training
./build_release/bin/train_chexpert.exe --cache-masks --train-bin data/chexpert_train_320x320.bin --unet-weights output/unet/unet_best.nnck --mask-cache data/chexpert_masks_80x80.bin
```

### 3. Stage 2 — Two-Channel CSRA Training, Cloud ResNet-34D & Production `Ens2` Inference

```bash
# Train 2-channel [Image, Mask] Multi-Scale ResNet-18 + CSRA locally on iGPU
./build_release/bin/train_chexpert.exe --train --mask-channel --mask-cache data/chexpert_masks_80x80.bin --val-bin data/chexpert_val_internal_320x320.bin --epochs 10 --batch-size 32 --accum-steps 4 --sampling shuffle --uncertainty u-selective --ema-decay 0.992 --tta

# Build & run Pretrained ResNet-34D v1/v2 locally or via Modal NVIDIA L40S (scripts/modal_chexpert.py)
cmake --build build_release --target train_chexpert_resnet34d -j 2
python -m modal run scripts/modal_chexpert.py --action test

# Evaluate production Cross-Arch Ens2 (0.70 ResNet-34D v2 + 0.30 ResNet-18) with 4-view TTA + OOS thresholds
./build_release/bin/train_chexpert.exe --optimize-thresholds --ensemble-weights "output/chexpert_resnet34d_v2/chexpert_resnet34d_best.nnck,output/chexpert/chexpert_csra_best.nnck" --ensemble-ratios "0.70,0.30" --val-bin data/chexpert_val_320x320.bin --thresholds output/chexpert_resnet34d_v2/nhom1_ens_v2_r18_val/chexpert_thresholds.json --tta --tta-views 4 --max-val-samples 0

# Run production Ens2 XAI inference (Logit-Averaging + Multi-Scale HiResCAM + Quaternion SLERP dashboard)
./build_release/bin/train_chexpert.exe --infer path/to/xray.jpg --ensemble-weights "output/chexpert_resnet34d_v2/chexpert_resnet34d_best.nnck,output/chexpert/chexpert_csra_best.nnck" --ensemble-ratios "0.70,0.30" --tta --tta-views 4 --thresholds output/chexpert_resnet34d_v2/nhom1_ens_v2_r18_val/chexpert_thresholds.json
```

> Pass `--help` (`./build_release/bin/train_chexpert.exe --help`) for the full CLI reference (`--ensemble-weights`, `--ensemble-ratios`, `--tta-views`, `--calibrate-temp`, `--temperature`, `--hierarchy-alpha`, `--uncertainty`, `--ema-decay`, `--freeze-backbone`).

---

## Building, Shaders & Testing

### Requirements

* **C++ Compiler**: Modern C++23 compiler (MinGW-w64 UCRT64 GCC 13/14+, Clang 17+, or MSVC 19.38+)
* **Vulkan SDK**: Vulkan 1.3+ SDK with `glslc`, `shaderc`, and GLM headers (`glm/glm.hpp`)
* **Build System**: CMake 3.25+ and Python 3.11+ (for repository verification, dataset packing, and shader tooling)

### Configure & Build (Memory-Safe `-j 2`)

All executables and `vulkanml_core.dll` are emitted to `build/bin/`:

```bash
cmake -B build_release -DCMAKE_BUILD_TYPE=Release

cmake --build build_release --target compile_shaders -j 2
cmake --build build_release --target vulkanml_core train_chexpert vulkanml_tests -j 2
```

* [`CMakeLists.txt`](CMakeLists.txt) emits `build_release/bin/vulkanml_core.dll`, `chexlocalize_ext` (static library), [`apps/chexpert/`](apps/chexpert/) -> `train_chexpert.exe`, [`apps/train_chexpert_resnet34d.cpp`](apps/train_chexpert_resnet34d.cpp) -> `train_chexpert_resnet34d.exe` (`EXCLUDE_FROM_ALL`), and [`tests/`](tests) -> `test.exe`.
* Supports standalone SDK installation via `cmake --install build --prefix ./vulkanml_sdk`.

> **Note**: On memory-constrained Windows hosts without a pagefile, always build with `-j 2`.

### Running Tests (CTest)

The test suite in [`tests/`](tests) is partitioned into **9 isolated CTest suites** returning non-zero exit codes on failure:

```bash
ctest --test-dir build --output-on-failure

ctest --test-dir build -L heavy --output-on-failure
ctest --test-dir build -LE heavy --output-on-failure

./build/bin/test.exe --list
./build/bin/test.exe --suite vision_seg
./build/bin/test.exe --suite dx_infra
```

### Repository & Shader Verification

```bash
python scripts/generate_shaders.py --audit
python scripts/verify_repo.py --compile-shaders
python scripts/verify_repo.py --run-ctest
```

### Resource & Cache Configuration

`Resource_Path::ensureProjectRootWorkingDirectory()` detects launches inside CMake build subtrees (such as `build/bin/`) and anchors the working directory to the repository root containing `CMakeLists.txt` and `compute_shader/`, while `Resource_Path` continues to honor explicit environment overrides (`VULKANML_ROOT`, `VULKANML_SHADER_DIR`, `VULKANML_SHADER_DICTIONARY`, `VULKANML_PREFERENCES_PATH`, `VULKANML_PIPELINE_CACHE_DIR`). Pipeline caches default to `temp/pipeline_cache_<vendor>_<device>_d<driver>_<uuid>.bin`.

---

## Project Structure

```
├── include/                          # 97 C++23 interface headers (public facade + internal backend)
│   ├── neural_network.h              # Sequential Neural_Network orchestrator, GPU grad clip & checkpoints
│   ├── training_context.h            # Optimizer, Cost, Scheduler & gradient state container
│   ├── chexlocalize/                 # 9 medical vision headers (Dataset + Synch Aug, Classifier, HiResCAM, SLERP, Evaluator, RLE)
│   ├── cost_function/                # 7 concrete losses + ICost_Function (ASL with ignore-mask & deferred loss, Dice+BCE, ...)
│   ├── layer/                        # 22 concrete layers + ILayer (NN_UNet, ResNet18, ResNet34D, Csra_Head_Layer, ...)
│   ├── optimizer/, learning_rate/    # Adam_Optimizer, Model_Ema (EMA + Scoped_Ema_Swap), Cosine_Annealing, Reduce_On_Plateau
│   ├── math/                         # Tensor (PIMPL), Shape, Tensor_Impl, Cpu/Gpu_Tensor_Impl
│   ├── helper/                       # Public umbrella (vulkan_ml.h), cli, device, Resource_Path, Logger, safetensors_codec
│   └── ops/, engine/                 # 8 decoupled ops::* domains & private Vulkan backend (excluded from SDK except data_type/loss_scaler/async_data_pipeline)
├── src/                              # 79 .cpp implementations + 4 internal utility headers
│   ├── chexlocalize/                 # 6 medical vision source files -> chexlocalize_ext (static library)
│   └── ...                           # 73 engine/ops/math/layer/optimizer/helper source files -> vulkanml_core.dll
├── apps/
│   ├── chexpert/                     # 6-file modular CheXpert & U-Net application (train_chexpert.exe)
│   └── train_chexpert_resnet34d.cpp  # Pretrained ResNet-34D v1/v2 trainer (Discriminative LR, SWA, Soup, SafeTensors)
├── tests/                            # 9 modular test suites registered with CTest (test.exe)
├── compute_shader/
│   ├── comp/                         # 100 GLSL compute shaders (.comp, incl. ema_update, sum_squares_partial, ignore-masked ASL)
│   ├── spv/                          # 160 compiled SPIR-V kernels (.spv)
│   └── shader_dictionary.json        # Operator fusion snippet metadata
├── scripts/                          # CheXpert packer, val_internal slicer, Modal L40S runner, shader auditor & verify_repo gates
├── cmake/                            # CMake package config & incremental shader compilation helpers
├── data/                             # Packed binaries (.bin/.idx), mask caches, val_internal, Chest-Seg & QaTa-COV19
├── output/                           # R18/R34D checkpoints, calibrated thresholds (nhom1_ens_v2_r18_val/) & 30-case XAI suite
├── logs/                             # Structured runtime logs (anchored at project root)
├── CheXpert_IntroAI_Paper.docx       # Canonical research paper
├── CheXpert_VulkanML_Presentation.pptx # Canonical 33-slide presentation deck
├── logs/                             # Structured runtime logs (anchored at project root)
├── CMakeLists.txt                    # Build configuration, compile_shaders, CTest & SDK install rules
└── ARCHITECTURE.md                   # Detailed architecture specification (Vietnamese)
```

---

## License

MIT License.
