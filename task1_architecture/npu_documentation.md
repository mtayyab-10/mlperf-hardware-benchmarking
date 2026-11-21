# NPU Benchmarks — Qualcomm Hexagon HTP V75

## Background and Why I Used This Approach

The project requires evaluating four hardware types: CPU, GPU, TPU, and NPU. Google Colab provides the first three. For the NPU, I checked every common free cloud platform (Colab, Kaggle, AWS Free Tier) — none expose an NPU to user code. After confirming this, I asked the instructor for guidance:

> **My question:** "Google Colab and Kaggle do not provide an NPU, so I want to use Qualcomm AI Hub Workbench for NPU tests. It runs models on actual Qualcomm Snapdragon devices. Can I use this?"
> 
> **Instructor response:** *"Only if there is no other platform to fully evaluate the NPU, then you can adopt this approach."*

Since no alternative existed, I used Qualcomm AI Hub Workbench to run models on a physical Samsung Galaxy S24 (Snapdragon 8 Gen 3) device that Qualcomm hosts in their cloud infrastructure.

---

## Device and Setup

| Item | Details |
|---|---|
| Physical device | Samsung Galaxy S24 (Family) |
| SoC | Qualcomm Snapdragon 8 Gen 3 (SM8650-AB, TSMC 4nm) |
| NPU | Hexagon Tensor Processor HTP V75 |
| NPU peak (spec) | ~73 TOPS (INT8) |
| OS | Android 14 (kernel 6.1) |
| SDK | qai-hub v0.58.0 |
| Runtime | TFLite delegate (QNN fallback) |
| Precision | INT8 (W8A8 — weights and activations both 8-bit) |
| Batch size | 1 |
| Repetitions | 100 on-device runs |
| Raw data | `task3_results_NPU_20261119_143946.zip` |

---

## Results

### What succeeded

**ResNet-50** compiled and ran on the NPU with 100% hardware offload — all 78 TFLite operators mapped to Hexagon hardware accelerators.

**LSTM** compiled but ran entirely on the on-device Kryo CPU (0% NPU offload). The TFLite NPU delegate does not support recurrent operators yet.

**Transformer** was not submitted — operator coverage gaps prevented compilation.

### Measured numbers

| Workload | Median (ms) | Min (ms) | p95 (ms) | p99 (ms) | Throughput | NPU offload |
|---|---|---|---|---|---|---|
| **ResNet-50** | 1.491 | 1.402 | 1.591 | 1.828 | 670.7 samp/s | 78/78 (100%) |
| **LSTM** | 2.546 | 2.468 | 4.451 | 5.217 | 392.8 samp/s | 0/31 (0% — CPU fallback) |
| **Transformer** | — | — | — | — | — | unsupported |

> Source: `task3_inference_summary_NPU_clean.csv`. Latency values extracted from `npu_raw_profiles.json` → `all_inference_times` array (units: µs, converted to ms).

---

## Compilation Issues I Hit

**Problem 1 — `The torch model must be exported`:** Passing a raw `nn.Module` to AI Hub failed. Fixed by tracing with `torch.jit.trace(model, dummy_input, strict=False)`.

**Problem 2 — `Unsupported target runtime: qnn_context_binary`:** The first compile attempt used `--target_runtime qnn_context_binary`, which failed. Switching to `--target_runtime tflite` worked. Compile time: 4.83 seconds.

**Problem 3 — Unit error in latency parsing:** The `estimated_inference_time` scalar in the profile JSON is in microseconds, not milliseconds. I initially divided by 1000 wrong. Fixed by reading the raw `all_inference_times` array from `npu_raw_profiles.json` directly.

---

## Energy Efficiency Analysis

The NPU's main advantage is power consumption. At ~3–5 W active SoC power vs. the TPU's ~150 W:

| Device | Throughput (samp/s) | Power (W) | Efficiency (samp/J) |
|---|---|---|---|
| CPU | 4.6 | ~45 (est.) | 0.10 |
| GPU | 163.4 | **70** (live-measured) | 2.33 |
| TPU | 814.9 | ~150 (est.) | 5.43 |
| **NPU** | 670.7 | ~5 (est.) | **134.1** |

That 134.1 samp/J figure is roughly 25× better than the TPU even though the NPU is slower in raw throughput. Worth noting: CPU, TPU, and NPU power figures are estimates from published TDP specs — not live-measured. The GPU's 70W was read directly from `nvidia-smi`.

**Worst-case sensitivity check:** If NPU is at max (5W) and TPU at its best-case (100W):
- NPU: 670.7/5 = 134.1 samp/J
- TPU: 814.9/100 = 8.1 samp/J
- Still 16.5× NPU advantage

---

## Architecture Notes — Hexagon HTP V75

The HTP V75 is Qualcomm's fifth-generation tensor processor. Unlike GPU cores, it is not a general-purpose SIMT processor. It has:

- **HMX (Hexagon Matrix eXtensions):** A fixed-function matrix engine for INT8/INT4 convolutions
- **HVX (Hexagon Vector eXtensions):** 2048-bit vector units for activation functions and element-wise ops
- **AoT compilation only:** No JIT — models must be compiled ahead of time to a binary that the hardware executes directly, with no OS scheduling overhead during inference

This design means zero kernel launch latency at inference time, but it also means only pre-supported operator types run on hardware. Anything else (like LSTM gates) silently falls back to the host CPU.

---

## Takeaway

The NPU is excellent for static vision inference at the edge — it matched the TPU in raw latency for ResNet-50 (1.49 ms vs 1.23 ms) while using 30× less power. For sequence models, it is not usable yet with the current TFLite delegate. This is a coverage limitation of the runtime, not the hardware itself.
