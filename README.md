# CheXpert — VulkanML Medical Vision & Explainable Localization

> An anatomy-aware, native C++23 chest radiograph interpretation and explainable localization framework powered by **Vulkan Compute** — combining a two-stage Residual Encoder U-Net lung segmentation and Two-Channel `[Image, Mask]` Multi-Scale ResNet-18 / ResNet-34D classification pipeline with Multi-Scale CSRA attention, GPU Weight EMA, Edge-Preserving HiResCAM, and Quaternion SLERP heatmap blending.

![Language](https://img.shields.io/badge/C%2B%2B-23-blue.svg)
![API](https://img.shields.io/badge/Vulkan-1.3-red.svg)
![Platform](https://img.shields.io/badge/Platform-Windows-success.svg)
![Architecture](https://img.shields.io/badge/Architecture-Modular%20Shared%20Library-orange.svg)
![License](https://img.shields.io/badge/License-MIT-green.svg)

---

## Overview

**CheXpert (VulkanML)** is a self-contained, native C++23 medical imaging system built directly on **Vulkan 1.3 Compute (SPIR-V)** without Python runtimes, PyTorch, TensorFlow, CUDA, or ROCm dependencies during training and inference.

To achieve anatomical grounding without discarding extrapulmonary diagnostic cues (such as *Cardiomegaly*, *Enlarged Cardiomediastinum*, and *Support Devices*), the framework pairs a **Stage 1 Residual Encoder U-Net (`NN_UNet_Layer`)** lung segmenter with a **Stage 2 Two-Channel `[Image, Mask]` Multi-Scale ResNet-18 (`Multi_Scale_ResNet18_Balanced_Layer`)** or optional **ResNet-34D (`Multi_Scale_ResNet34D_Layer`)** classifier equipped with a **Multi-Scale CSRA (`Csra_Head_Layer`)** head. Strict architectural separation hides Vulkan SDK headers behind PIMPL abstractions in [`include/helper/vulkan_ml.h`](include/helper/vulkan_ml.h), linking `Vulkan::Vulkan` and `shaderc` as `PRIVATE` dependencies inside `vulkanml_core.dll`, while [`Resource_Path`](include/helper/resource_path.h) anchors working directories and relative `data/` / `output/` / `logs/` paths to the CheXpert repository root even when binaries run from `build/bin/` or `build_release/bin/`.

---

## Architecture

```
┌──────────────────────────────────────────────────────────────────────────┐
│                 CHEXPERT APPLICATION (`apps/chexpert/`)                  │
│   train_chexpert.exe · CLI Parser & Interactive Console Menu ([1]-[8])   │
│   U-Net · 80x80 Mask Cache · Async 2-Ch CSRA + EMA · Logit Ensemble      │
│   Standalone Experimental Target: `apps/train_chexpert_resnet34d.cpp`    │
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
│   Vulkan_Network (159 SPIR-V kernels) · Pipeline_Cache_Manager           │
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
| **Two-Stage Anatomical Pipeline** | Stage 1 [`NN_UNet_Layer`](include/layer/nn_unet_layer.h) (160x160 ResEnc U-Net with `ds2`/`ds3` Deep Supervision) + Stage 2 [`Multi_Scale_ResNet18_Balanced_Layer`](include/layer/multi_scale_resnet18_balanced_layer.h) (with 2-channel `[Image, Mask]` 320x320 ResNet-D stem) + [`Csra_Head_Layer`](include/layer/csra_head_layer.h) (Multi-Scale CSRA across 80/160/320 channels at $T \in \{1, 4\}$, $\lambda = 0.50$), plus optional [`Multi_Scale_ResNet34D_Layer`](include/layer/multi_scale_resnet34d_layer.h) with SafeTensors ImageNet weight loading via [`safetensors_codec`](include/helper/safetensors_codec.h). |
| **Streaming, Async Prefetch & Joint Augmentation** | Fixed-record streaming datasets [`CheXpert_Dataset`](include/chexlocalize/chexpert_dataset.h) (`CHX1` + `CXP2` `.idx`), [`Chest_Seg_Dataset`](include/chexlocalize/chest_seg_dataset.h) (`LUNG`), `CheXpert_Mask_Cache` (`CXMK` 80x80 `uint8` lung masks), double-buffered [`Async_Data_Pipeline`](include/engine/async_data_pipeline.h) (`CheXpert_Async_Pipeline`), and synchronized `[Image, Mask]` affine/photometric augmentation (`H-Flip`, rotation ±8°, scale `0.92–1.08`, shift ±4%, gamma/contrast `0.85–1.15`, brightness ±15). |
| **Imbalance, Uncertainty & Transfer** | [`Asl_Cost`](include/cost_function/asl_cost.h) (`γ+ = 0.0, γ- = 2.0, m = 0.05`) with GPU sentinel ignore masking (`y < 0`) and deferred loss readback, `U_IGNORE_SELECTIVE` (default), `U_SOFT_MULTI_LABEL` / `U_STANFORD`, `BALANCED_CLASS` / `EPOCH_SHUFFLE`, two-phase Freeze→Unfreeze backbone transfer (`--freeze-backbone`), and GPU [`Model_Ema`](include/optimizer/model_ema.h) (`d_max = 0.992` with warmup + BatchNorm tracking). |
| **Explainable Localization** | [`Gradcam_Engine`](include/chexlocalize/gradcam_engine.h) (`EDGE_PRESERVING_HI_RES_CAM` with Multi-Scale HiResCAM Fusion `0.65·S2 + 0.35·S3` / `0.55·S3 + 0.45·S4`, 320x320 Channel-0 Input-Gradient modulation + SmoothGrad `N=4, σ=0.05` + 5-tap `[1,2,2,2,1]/8` checkerboard suppression, `β = 0.85`, automatic Stage 1 `E_1` fallback, and class-aware anatomical masking `{0,1}` mediastinum / `{2..8}` lung / `{9}` body), [`Quaternion_Blender`](include/chexlocalize/quaternion_blender.h) (pure quaternion $S^2$ palette, Shoemake SLERP, display-only noise-gated gamma `ε_bg = 0.08, γ = 0.55`, and `Prob (Thr)` / `All Negative` dashboards). |
| **Calibration, Ensemble & Validation** | Patient-disjoint internal validation split (`val_internal`, $N = 4{,}000$, `MIN_RELIABLE_VAL_POSITIVES = 5`), Horizontal-Flip TTA (`--tta`), Multi-Checkpoint Logit-Averaging Ensemble (`--ensemble-weights`), per-class $F_{0.5}$ threshold optimization (`τ ∈ [0.10, 0.90]`), [`Evaluator`](include/chexlocalize/evaluator.h), and [`Rle_Decoder`](include/chexlocalize/rle_decoder.h). |
| **Core ML Components** | **22 concrete neural layers**, **7 cost functions** (`Bce_Cost`, `Cce_Cost`, `Huber_Cost`, `Fused_Cross_Entropy`, `Asl_Cost`, `Dice_Cost`, `Dice_BCE_Cost`), **`Adam_Optimizer`** (AdamW + GPU-accelerated `sumOfSquares` grad norm clip), **`Model_Ema`**, **2 LR schedulers** (`Cosine_Annealing`, `Reduce_On_Plateau`), and **8 `ops::*` domains**. |
| **GPU Compute Backend** | Vulkan 1.3 Compute over **99 GLSL `.comp`** / **159 `.spv`** kernels (including `ema_update.comp` and `sum_squares_partial.comp`), JIT elementwise GLSL fusion, `VK_KHR_cooperative_matrix` 16x16x16 FP16, `VkPipelineCache`, `Vulkan_Sub_Allocator` chunk reclamation, and `VkQueryPool` hardware timestamps. |
| **Developer Experience** | Project-root CWD anchoring via [`Resource_Path`](include/helper/resource_path.h), structured [`Logger`](include/helper/logger.h), separated core/app [`cli::parseAndInit`](include/helper/cli.h), and **9 isolated CTest suites**. |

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

### 3. Stage 2 — Two-Channel CSRA Training, EMA, Ensemble & Inference

```bash
# Train 2-channel [Image, Mask] Multi-Scale ResNet-18 + CSRA with U-Selective, Joint Aug, Async Prefetch & GPU EMA
./build_release/bin/train_chexpert.exe --train --mask-channel --mask-cache data/chexpert_masks_80x80.bin --val-bin data/chexpert_val_internal_320x320.bin --epochs 10 --batch-size 32 --accum-steps 4 --sampling shuffle --uncertainty u-selective --ema-decay 0.992 --tta

# Evaluate single-model or Logit-Averaging Ensemble AUC-ROC and calibrate per-class F0.5 thresholds
./build_release/bin/train_chexpert.exe --optimize-thresholds --ensemble-weights output/chexpert/chexpert_csra_best.nnck,output/chexpert/chexpert_csra_latest.nnck --val-bin data/chexpert_val_320x320.bin --tta

# Run single-image or Logit-Averaging Ensemble inference + HiResCAM + Quaternion SLERP dashboard (also supported via interactive menu [2])
./build_release/bin/train_chexpert.exe --infer path/to/xray.jpg --resume output/chexpert/chexpert_csra_best.nnck --tta
./build_release/bin/train_chexpert.exe --infer path/to/xray.jpg --ensemble-weights output/chexpert/chexpert_csra_best_pre_EMA.nnck,output/chexpert/chexpert_csra_latest.nnck --tta

# Optional experimental ResNet-34D + CSRA trainer (build target `train_chexpert_resnet34d`)
cmake --build build_release --target train_chexpert_resnet34d -j 2
./build_release/bin/train_chexpert_resnet34d.exe --help
```

> Pass `--help` (`./build_release/bin/train_chexpert.exe --help`) for the complete list of CheXpert CLI flags (`--freeze-backbone`, `--lambda-csra`, `--uncertainty`, `--ema-decay`, `--no-ema`, `--ensemble-weights`, `--augment`/`--no-augment`, `--tta`/`--no-tta`) and core execution options (`--fp16`/`--fp32`, `--coop`/`--no-coop`, `--static-graph`, `--gpu-profile`, `--log-level`, `--log-features`).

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
│   └── train_chexpert_resnet34d.cpp  # Standalone experimental ResNet-34D + CSRA & SafeTensors trainer
├── tests/                            # 9 modular test suites registered with CTest (test.exe)
├── compute_shader/
│   ├── comp/                         # 99 GLSL compute shaders (.comp, incl. ema_update, sum_squares_partial, ignore-masked ASL)
│   ├── spv/                          # 159 compiled SPIR-V kernels (.spv)
│   └── shader_dictionary.json        # Operator fusion snippet metadata
├── scripts/                          # CheXpert packer, val_internal slicer, shader generator/auditor & verify_repo gates
├── cmake/                            # CMake package config & incremental shader compilation helpers
├── data/                             # Packed binaries (.bin/.idx), mask caches, val_internal, Chest-Seg & QaTa-COV19
├── output/                           # Checkpoints (chexpert_csra_best/latest), thresholds & Grad-CAM dashboards
├── logs/                             # Structured runtime logs (anchored at project root)
├── CMakeLists.txt                    # Build configuration, compile_shaders, CTest & SDK install rules
└── ARCHITECTURE.md                   # Detailed architecture specification (Vietnamese)
```

---

## License

MIT License.
