# CPU INT8 Performance — Why It Equals FP32 on This Platform

## The Short Answer

On the Intel Xeon Broadwell used in this project, INT8 matrix multiplication runs at exactly the same throughput as FP32 — **84.9 GFLOPS**. There is no speedup from quantizing to INT8.

This happens because Broadwell has no dedicated INT8 matrix-multiply hardware. JAX/XLA converts INT8 inputs to FP32 before passing them to the AVX2 FMA units.

---

## CPU Specs

- Processor: Intel Xeon E5-2600 v4 (Broadwell, 14 nm)
- Measured clock: 2.653 GHz (from `/proc/cpuinfo`)
- Cores/threads: 1 core, 2 vCPUs (Hyper-Threading)
- SIMD: SSE4.2, AVX2, FMA3 — no AVX-512
- FMA ports per core: 2 (port 0 and port 1)

---

## Theoretical INT8 Vector Throughput

The widest AVX2 integer multiply instruction for INT8 is **VPMADDUBSW** (256-bit):

- 256-bit register ÷ 8 bits/element = 32 INT8 elements per vector
- 2 FMA ports → 64 INT8 ops/cycle
- At 2.653 GHz: 64 × 2.653 × 10⁹ = **169.8 GOPS** (theoretical ceiling)

But this theoretical number doesn't apply to matrix multiplication. Here's why.

---

## What Actually Happens for Matmul

```
INT8 inputs → cast to FP32 (VCVTDQ2PS) → FP32 FMA (VFMADD231PS) → FP32 accumulator
```

The cast (`VCVTDQ2PS`) is fast and essentially free. The bottleneck is the FP32 FMA pipeline:

- 2 FMA units × 8 FP32 per AVX2 vector × 2 ops per FMA × 2.653 GHz = **84.9 GFLOPS**

So:

| Metric | Theoretical | Actual for Matmul |
|---|---|---|
| INT8 (VPMADDUBSW) | 169.8 GOPS | Not used by JAX |
| FP32 FMA (VFMADD231PS) | 84.9 GFLOPS | **84.9 GFLOPS** |
| INT8 matmul via JAX/XLA | — | **84.9 GFLOPS** (cast + FP32) |

---

## How This Differs From GPU and TPU

| Device | FP32 Peak | INT8 Peak | INT8/FP32 Ratio |
|---|---|---|---|
| CPU (Xeon Broadwell) | 84.9 GFLOPS | 84.9 GOPS (cast) | **1× — no gain** |
| GPU (Tesla T4) | 8.14 TFLOPS | 130.3 TOPS | **16×** |
| TPU (v5e) | 32.8 TFLOPS | 393.2 TOPS | **12×** |
| NPU (Hexagon HTP V75) | N/A | ~73 TOPS | INT8 is the native format |

The GPU gains from INT8 because the Tensor Cores have dedicated INT8 datapaths. The TPU's MXU supports 4× packing of INT8 values vs. BF16, doubling throughput. Neither of those exist on Broadwell.

---

## Practical Impact

For memory-bound workloads like LSTM, using INT8 on the CPU can still help indirectly — a 4× smaller memory footprint means more of the model stays in cache, which reduces DRAM stalls. But for compute-bound workloads like ResNet-50, there is no benefit at all.

---

*Supplementary to `Peak_performance_calculations.docx`.*
