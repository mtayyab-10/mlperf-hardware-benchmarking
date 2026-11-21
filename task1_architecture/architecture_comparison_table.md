# Architecture Comparison: CPU vs GPU vs TPU vs NPU

Measurements from my own experiments on Google Colab (CPU/GPU/TPU) and Qualcomm AI Hub Workbench (NPU). Numbers marked *(spec)* are from manufacturer datasheets where I could not measure directly.

---

## Main Comparison Table

| Feature | Intel Xeon CPU | NVIDIA Tesla T4 | Google TPU v5e | Qualcomm Hexagon HTP V75 |
|---|---|---|---|---|
| **ISA** | x86-64 + AVX2 | PTX / SASS (Turing) | Proprietary matrix ISA | Hexagon DSP ISA + HTP extensions |
| **Microarchitecture** | Broadwell (14 nm) | Turing TU104 (12 nm) | Custom ASIC (~5 nm) | HTP V75 (TSMC 4 nm) |
| **Execution model** | Out-of-order superscalar | SIMT (32-thread warps) | 2D systolic dataflow | 2048-bit SIMD + matrix engine |
| **Compute units** | 1 core, 2 vCPUs (HT) | 40 SMs, 2560 CUDA, 320 Tensor | 128×128 MXU | HVX vector + HMX matrix |
| **Clock** | 2.653 GHz (measured) | 1,590 MHz boost (measured) | ~1 GHz *(est.)* | ~1–2 GHz *(spec)* |
| **FP32 peak** | 84.9 GFLOPS | 8.14 TFLOPS | 32.8 TFLOPS *(emulated)* | N/A |
| **FP16/BF16 peak** | 84.9 GFLOPS *(cast)* | 65.1 TFLOPS FP16 | 196.6 TFLOPS BF16 *(native)* | N/A |
| **INT8 peak** | 84.9 GOPS *(cast)* | 130.3 TOPS | 393.2 TOPS | ~73 TOPS *(spec)* |
| **Memory** | DDR4, 23 GB/s *(measured)* | 16 GB GDDR6, 320 GB/s | 16 GB HBM2, 819 GB/s | LPDDR5X, ~77 GB/s *(spec)* |
| **Ridge point** | 3.7 FLOP/Byte | 25.4 FLOP/Byte | 40.0 FLOP/Byte | ~948 OP/Byte |
| **TDP / power** | ~45 W *(est.)* | **70 W** *(live-measured)* | ~150 W *(est.)* | ~3–5 W *(est. SoC)* |
| **Software stack** | JAX 0.11.1 / Keras 3.13 | CUDA 13.0 / JAX 0.11.1 | JAX 0.11.2 / Libtpu | qai-hub v0.58.0 / TFLite |
| **ResNet-50 latency (B=1)** | 215.27 ms | 6.12 ms | 1.23 ms | 1.49 ms *(100% NPU)* |
| **ResNet-50 throughput (B=1)** | 4.6 samp/s | 163.4 samp/s | 814.9 samp/s | 670.7 samp/s |
| **Energy efficiency** | ~0.10 samp/J | ~2.33 samp/J | ~5.43 samp/J | **~134.1 samp/J** |

---

## Notes on Each Device

### CPU (Intel Xeon Broadwell)

The CPU has the highest clock speed (2.653 GHz, confirmed via `/proc/cpuinfo`) but lowest throughput for AI. The two main bottlenecks:

1. **Memory bandwidth.** At only 23 GB/s, the CPU saturates quickly on memory-bound workloads. The LSTM's weight matrix (~2.6 MB) fits in its 55 MB L3 cache, which actually helps at batch=1.

2. **No reduced-precision hardware.** AVX2 has no native FP16 compute unit. JAX converts FP16/BF16 to FP32 before running any FMA. So INT8/FP16/BF16 all bottleneck on the same FP32 FMA pipeline at 84.9 GFLOPS.

Ridge point: 3.7 FLOP/Byte — almost every real workload is compute-bound on CPU.

### GPU (NVIDIA Tesla T4)

The T4 is a Turing-generation server GPU. Key things I measured directly:
- Boost clock: 1,590 MHz (from `nvidia-smi`)
- Power cap: **70 W** (the only live-measured power in the whole project)
- 320 Tensor Cores (second-gen) for FP16/INT8

FP32 peak = 1590 MHz × 2560 cores × 2 ops/cycle = 8.14 TFLOPS.

**BF16 is NOT supported on this GPU.** Turing doesn't implement `ALG_DOT_BF16_BF16_F32`. Ampere (A100, 3090) added that. So any BF16 test on the T4 falls back to FP32 speed.

Utilization at batch=1 is only 16% for ResNet-50. Reason: kernel launch overhead + warp underutilization (7×7 spatial maps in later layers = 49 elements, far below 2560 cores).

### TPU (Google TPU v5e)

The TPU has a single 128×128 MXU (Matrix Multiply Unit). It runs in BF16 natively. FP32 is emulated via two-pass BF16 accumulation, which is why the FP32 "peak" of ~32.8 TFLOPS is lower than the BF16 peak of 196.6 TFLOPS.

What makes the TPU unique in practice is XLA compilation. The whole computation graph gets compiled into a single executable with no per-kernel dispatch overhead. This is why the TPU wins even at batch=1 for LSTM (3,210 samp/s vs. CPU's 1,201), even though the LSTM is memory-bound. TPU's HBM2 bandwidth of 819 GB/s just comfortably handles it.

Ridge point: 40.0 FLOP/Byte. High, but HBM2 bandwidth is so good that most workloads still hit compute limits eventually.

### NPU (Qualcomm Hexagon HTP V75)

The HTP V75 is a fixed-function accelerator embedded in the Snapdragon 8 Gen 3 SoC on a Samsung Galaxy S24. Everything has to be compiled ahead-of-time (AoT). No JIT, no dynamic dispatch.

Ridge point is enormous: ~948 OP/Byte. This means only workloads with very high arithmetic intensity actually hit peak throughput. For ResNet-50 (I ≈ 84 FLOP/Byte for most conv layers), the NPU is compute-bound on its convolution hardware. But the LSTM (I ≈ 0.5 OP/Byte) is nowhere near that — and the TFLite delegate doesn't even support recurrent ops, so it falls back to CPU entirely.

The main advantage is power. At 3–5 W for the full SoC, it delivers ~134 samples/Joule, which is 25× better than the TPU even though the TPU has higher raw throughput.

---

## Workload Classification by Arithmetic Intensity

| Workload | Intensity | CPU (I*=3.7) | GPU (I*=25.4) | TPU (I*=40.0) | NPU (I*=948) |
|---|---|---|---|---|---|
| ResNet-50 (conv, C=256, H=14) | ~84 FLOP/Byte | compute-bound | compute-bound | compute-bound | memory-bound (DRAM)* |
| Transformer FFN (d=256, ff=1024) | ~32 FLOP/Byte | compute-bound | compute-bound | memory-bound | memory-bound |
| Transformer attention (seq=200) | ~16 FLOP/Byte | compute-bound | memory-bound | memory-bound | memory-bound |
| LSTM (H=X=64) | ~0.5 FLOP/Byte | memory-bound | memory-bound | memory-bound | memory-bound |

> *\*Note on NPU Roofline:* Relative to theoretical 73 TOPS peak ($I^* = 948\ \text{OP/Byte}$), ResNet-50 operates in the memory-bound slope with respect to external LPDDR5X DRAM ($77\ \text{GB/s}$). On-chip SRAM/TCM buffers intermediate tiles locally to sustain 670.7 samp/s, but DRAM bandwidth limits overall peak utilization to 6.9%.

The NPU's ridge point of 948 OP/Byte means almost everything is memory-bound on it, in theory. In practice, ResNet-50's conv layers are compute-bound even on the NPU because the HMX engine has dedicated hardware that runs faster than the memory interface can feed it.

---

## Energy Efficiency — Sensitivity Check

The GPU's 70W is live-measured. The others are TDP estimates. Here's what the rankings look like under different assumptions:

| Assumption | NPU (samp/J) | TPU (samp/J) | GPU (samp/J) | NPU/TPU ratio |
|---|---|---|---|---|
| NPU=5W, TPU=150W (baseline) | 134.1 | 5.43 | 2.33 | 24.7× |
| NPU=5W, TPU=100W (optimistic TPU) | 134.1 | 8.15 | 2.33 | 16.5× |
| NPU=3W, TPU=150W (optimistic NPU) | 223.6 | 5.43 | 2.33 | 41.2× |

The 16–41× NPU advantage range is robust — the gap doesn't close under any realistic power assumption.
