<div align="center">

# MLPerf Hardware Benchmarking
### Cross-Architecture Evaluation of AI Inference Across CPU, GPU, TPU, and Mobile NPU

[![Python](https://img.shields.io/badge/Python-3.10%20%7C%203.11-3776AB?style=flat-square&logo=python&logoColor=white)](https://www.python.org/)
[![Framework](https://img.shields.io/badge/Framework-JAX%20%7C%20Keras%203-FF6F00?style=flat-square&logo=keras&logoColor=white)](https://keras.io/)
[![Benchmark](https://img.shields.io/badge/Benchmark-MLPerf%20Inference-00599C?style=flat-square)](https://mlcommons.org/)
[![Hardware](https://img.shields.io/badge/Hardware-Xeon%20%7C%20T4%20%7C%20TPUv5e%20%7C%20Hexagon%20HTP-4B0082?style=flat-square)]()
[![Course](https://img.shields.io/badge/Course-CS--304%20Comp%20Arch-2ea44f?style=flat-square)](https://cfd.nu.edu.pk/)

<br>

**Course:** CS-304 Computer Architecture (Fall 2026)  
**Institution:** FAST National University of Computer and Emerging Sciences (NUCES), CFD Campus  
**Student:** Muhammad Tayyab (<mtayyabams@gmail.com>)  
**Foundational Paper:** V. J. Reddi et al., *"MLPerf Inference Benchmark,"* in *Proc. ACM/IEEE 47th Annual Int. Symp. Computer Architecture (ISCA)*, 2020, pp. 446–459.

</div>

---

## 🎯 What This Project Is About

This is my semester project for Computer Architecture. The primary objective was to empirically evaluate and compare identical AI workloads across four fundamentally distinct computer architecture paradigms—measuring how execution pipelines, memory hierarchies, and hardware accelerators behave in practice rather than solely relying on theoretical spec sheets.

Experiments were executed across:
1. **CPU:** Intel Xeon E5-2699 v4 (Broadwell, 2-core cloud VM) — General-purpose superscalar x86-64 with AVX2 SIMD.
2. **GPU:** NVIDIA Tesla T4 (Turing TU104) — Massively parallel SIMT architecture with 2,560 CUDA cores and 320 Turing Tensor Cores.
3. **TPU:** Google Cloud TPU v5e — Dedicated Domain-Specific Systolic Matrix Multiplier Architecture (MXU) running via Libtpu.
4. **NPU:** Qualcomm Hexagon HTP V75 (Snapdragon 8 Gen 3) — Mobile neural accelerator on a physical Samsung Galaxy S24, evaluated through Qualcomm AI Hub Workbench (*instructor-approved platform*).

The three representative deep learning models evaluated:
- **ResNet-50 (Vision CNN):** Compute-heavy, 25.6M parameters, dominated by 2D spatial convolutions (GEMM).
- **Small Transformer (NLP Encoder):** Mixed compute and memory-bandwidth bound, multi-head self-attention.
- **Small LSTM (Recurrent Network):** Memory-bandwidth limited, 673K parameters, sequential recurrent steps ($T = 200$).

---

## 📊 Main Empirical Findings

1. **CPU Outperforms GPU for LSTM at Single-Stream (Batch = 1) by 2.4×:**
   For a sequential 673K-parameter recurrent model at batch size 1, CPU latency is **0.833 ms** compared to the GPU's **2.020 ms**. The entire model weights and hidden states fit comfortably within the CPU's large L3 cache, whereas the GPU suffers from kernel launch latency and low warp occupancy. The GPU only achieves crossover between batch 4 and batch 8, scaling to **5.94×** speedup at batch 32 once batching amortizes dispatch overhead.

2. **Mobile NPU Achieves Superior Energy Efficiency (16.5× to 24.8× vs. TPU):**
   For ResNet-50 INT8 inference, the Hexagon NPU delivers ~134.1 samples/Joule (at 5 W) compared to the TPU's 5.43–8.15 samples/Joule (at 100–150 W TDP). However, workload portability remains a major constraint: while ResNet-50 offloaded 100% of its operators (125/125) to the NPU runtime, the LSTM experienced complete fallback (0/31 operators offloaded) to the host mobile CPU due to dynamic recurrent loops.

3. **TPU BF16 Delivers Higher Throughput Without Numerical Degradation:**
   On TPU v5e, Bfloat16 (BF16) achieved a **4.88×** speedup over FP32 with 0.0% accuracy degradation (97.6% Top-1 accuracy preserved). Conversely, GPU FP16 yielded a 3.12× speedup but suffered a 1.6% accuracy degradation (dropping to 96.0%). BF16 maintains the full 8-bit dynamic range of FP32, preventing gradient and activation underflow during inference.

### Single-Stream Latency Summary (Batch = 1, Median)

| Workload | CPU (ms) | GPU (ms) | TPU (ms) | NPU (ms) |
|---|---|---|---|---|
| **ResNet-50** | 215.27 | 6.12 | **1.23** | 1.49 (INT8) |
| **Transformer** | 30.06 | 1.09 | **0.335** | Unsupported |
| **LSTM** | **0.833** | 2.020 | **0.312** | 2.546 (CPU fallback) |

<p align="center">
  <img src="task3_ai_workloads/task3_plots/fig1_single_stream_latency.png" alt="Figure 1: Single-Stream Latency Across Four Hardware Architectures" width="750"/>
  <br>
  <em>Figure 1: Single-stream latency (ms, log-scale) for ResNet-50, Transformer, and LSTM on CPU, GPU, TPU, and mobile NPU.</em>
</p>

---

## Hardware Testbed Specifications

| Metric / Parameter | Intel Xeon (CPU) | NVIDIA Tesla T4 (GPU) | Google TPU v5e (TPU) | Qualcomm Hexagon V75 (NPU) |
|---|---|---|---|---|
| **Architecture** | Broadwell x86-64 | Turing TU104 SIMT | 3rd-Gen Tensor MXU | Hexagon Tensor Processor (HTP) |
| **Clock Frequency** | 2.653 GHz (measured) | 1,590 MHz (boost) | ~1.0 GHz | ~1.0 GHz |
| **Peak FP32 Compute** | 84.9 GFLOPS | 8.14 TFLOPS | 32.8 TFLOPS (emulated) | N/A |
| **Peak Low-Precision** | 84.9 GOPS (cast) | 130.3 TOPS (INT8) | 393.2 TOPS (INT8) | ~73 TOPS (INT8) |
| **Memory Bandwidth** | 23.0 GB/s (measured) | 320.0 GB/s (GDDR6) | 819.0 GB/s (HBM2) | ~77.0 GB/s (LPDDR5X) |
| **Thermal Design / Power** | ~45 W (estimated) | **70 W** (measured) | ~150 W (estimated) | ~3–5 W (measured/est.) |
| **Software Stack** | JAX 0.11.1 / Keras 3.13 | CUDA 13.0 / cuDNN | JAX 0.11.2 / Libtpu | Qualcomm AI Hub v0.58.0 |

> **NPU Evaluation Note:** Physical NPU measurements were conducted via Qualcomm AI Hub on a physical Samsung Galaxy S24 (SM-S921U1), in compliance with instructor authorization (*"Only if there is no other platform to fully evaluate the NPU, then you can adopt this approach."*).

---

## 📈 Offline Throughput vs. Batch Size (samples/s)

**ResNet-50 (Vision CNN):**

| Batch Size | CPU (samples/s) | GPU (samples/s) | TPU (samples/s) |
|---|---|---|---|
| 1 | 4.6 | 163.4 | 814.9 |
| 4 | 5.2 | 323.1 | 1,688.0 |
| 8 | 5.3 | 372.7 | 1,452.5 |
| 32 | 5.1 | 476.3 | **2,483.2** |

**LSTM (Sequential Recurrent Model — The Crossover):**

| Batch Size | CPU (samples/s) | GPU (samples/s) | GPU/CPU Ratio | Regime |
|---|---|---|---|---|
| 1 | **1,200.8** | 495.1 | 0.41× | **CPU Superior (Cache Residency)** |
| 4 | **2,210.7** | 1,488.4 | 0.67× | CPU Superior |
| **8** | 2,477.9 | **3,013.4** | **1.22×** | **← Empirical Crossover Point** |
| 32 | 1,562.9 | **9,278.8** | **5.94×** | GPU Massive Parallel Scaling |

<p align="center">
  <img src="task3_ai_workloads/task3_plots/fig8_lstm_crossover.png" alt="Figure 8: LSTM GPU vs. CPU Empirical Crossover" width="700"/>
  <br>
  <em>Figure 8: Empirical throughput crossover for LSTM. The CPU outperforms the GPU at batch sizes 1 and 4 due to cache residency, with the GPU taking over at batch size 8.</em>
</p>

---

## End-to-End Pipeline Breakdown (1,000 ResNet-50 Samples, FP32)

| Pipeline Stage | CPU (s) | GPU (s) | TPU (s) |
|---|---|---|---|
| Runtime Initialization & JIT Warmup | 6.80 | 0.09 | 0.039 |
| Host Data Preparation & Preprocessing | 2.03 | 0.77 | 0.67 |
| Host-to-Device Memory Transfer (H2D) | 0.199 | 0.195 | 0.192 |
| Neural Network Inference Execution | 209.44 | 1.86 | 0.42 |
| Device-to-Host Memory Transfer (D2H) | 0.002 | 0.018 | 0.012 |
| **Total End-to-End Latency** | **218.47 s** | **2.94 s** | **1.34 s** |
| **End-to-End Acceleration vs. CPU** | **1.0×** | **74.3×** | **163.1×** |

<p align="center">
  <img src="task3_ai_workloads/task3_plots/fig6_e2e_breakdown.png" alt="Figure 6: End-to-End Latency Breakdown" width="720"/>
  <br>
  <em>Figure 6: End-to-end execution breakdown across preprocessing, host-to-device transfer, compute, and device-to-host transfer.</em>
</p>

---

## Precision & Quantization Sweep (Batch Size = 32)

| Target Device | Evaluated Model | Precision Format | Speedup vs. FP32 | Top-1 Accuracy |
|---|---|---|---|---|
| GPU | ResNet-50 | FP16 (Tensor Core) | 3.12× | 96.00% |
| TPU | ResNet-50 | BF16 (Systolic MXU) | **4.88×** | **97.60%** |
| GPU | Transformer | FP16 | 2.53× | 84.22% |
| TPU | Transformer | BF16 | 3.32× | 84.22% |
| CPU | ResNet-50 | FP16 (Emulated Cast) | 0.84× | 96.00% |

---

## 📁 Project Structure

```
ca_project/
├── README.md                              # Main project documentation & reproducibility guide
├── .gitignore                             # Git exclusion rules
│
├── paper/                                 # Research Paper Deliverable (10 Marks)
│   ├── research_paper.docx                # Microsoft Word manuscript with native OMML equations & figures
│   ├── research_paper.pdf                 # Publication-ready IEEE/ISCA conference reprint PDF (821 KB)
│   └── research_paper.md                  # Complete academic paper source (IEEE format)
│
├── presentation/                          # Viva Defense Presentation (10 Marks)
│   └── CA_project_presentation.pptx       # 17-slide widescreen presentation deck
│
├── task1_architecture/                    # Task 1: Architecture Study (10 Marks)
│   ├── architecture_comparison_table.docx # 4-way hardware architecture comparison matrix
│   ├── architecture_comparison_table.md   # Architectural matrix & trade-offs documentation
│   ├── cpu_int8_peak_calculation.md       # Intel Xeon AVX2 INT8 theoretical derivation
│   ├── npu_documentation.md               # Qualcomm Hexagon HTP V75 architecture report
│   ├── Hardware_log_updated.docx          # System diagnostic logs & hardware telemetry
│   ├── Peak_performance_calculations.docx # Theoretical peak FLOPS derivations
│   ├── generate_arch_diagrams.py          # Publication architecture diagram script
│   └── arch_diagrams/                     # Generated high-resolution architectural block diagrams
│       ├── arch_cpu.png                   # CPU superscalar execution pipeline
│       ├── arch_gpu.png                   # GPU SM, warp scheduler, & tensor cores
│       ├── arch_tpu.png                   # TPU 2D systolic matrix multiply unit (MXU)
│       └── arch_npu.png                   # Qualcomm Hexagon HTP vector & tensor units
│
├── task2_benchmarks/                      # Task 2: Hardware Microbenchmarks (35 Marks)
│   ├── 02_benchmarks_FINAL_CPU.ipynb      # Complete microbenchmark suite (Compute & Memory)
│   ├── 02b_precision_only.ipynb           # Precision sweep benchmark notebook
│   ├── analysis_task2.py                  # Roofline model generator
│   ├── task2_summary_all_runs.csv         # Consolidated empirical microbenchmark data
│   ├── roofline_CPU_IntelXeon.png         # Empirical CPU Roofline model
│   ├── roofline_GPU_T4.png                # Empirical GPU Roofline model
│   ├── roofline_TPU_v5e.png               # Empirical TPU Roofline model
│   └── results_*.zip                      # Raw telemetry archives from Colab runs
│
├── task3_ai_workloads/                    # Task 3: Real AI Workloads (20 Marks)
│   ├── 03_task3_workloads.ipynb           # ResNet-50, Transformer, and LSTM benchmark notebook
│   ├── 04_npu_benchmarks.ipynb            # Physical NPU profiling via Qualcomm AI Hub Workbench
│   ├── analysis_task3.py                  # Figure generation & CSV consolidation script
│   ├── parse_npu_results.py               # NPU profile telemetry parser
│   ├── task3_inference_summary_NPU_clean.csv # Parsed NPU benchmarks
│   ├── task3_results_*.zip                # Raw execution archives (CPU, GPU, TPU, NPU)
│   └── task3_plots/                       # All 8 publication figures & consolidated CSVs
│       ├── fig1_single_stream_latency.png # Figure 1: Single-stream latency comparison
│       ├── fig2_throughput_vs_batch.png   # Figure 2: Throughput scaling across batch sizes
│       ├── fig3_latency_vs_batch.png      # Figure 3: Latency degradation across batch sizes
│       ├── fig4_precision_speedup.png     # Figure 4: FP16/BF16 precision acceleration
│       ├── fig5_training_comparison.png   # Figure 5: Training step time vs. batch size
│       ├── fig6_e2e_breakdown.png         # Figure 6: End-to-end pipeline latency breakdown
│       ├── fig7_accuracy_vs_precision.png # Figure 7: Accuracy trade-off vs. precision
│       ├── fig8_lstm_crossover.png        # Figure 8: LSTM GPU vs. CPU crossover analysis
│       ├── task3_consolidated.csv         # Complete inference summary across all devices
│       ├── task3_training_summary.csv     # Training throughput and step times
│       ├── task3_accuracy_e2e.csv         # Accuracy and end-to-end pipeline metrics
│       └── task3_model_info.csv           # Model parameter counts and FLOP ratings
│
└── task4_analysis/                        # Task 4: Quantitative Analysis (20 Marks)
    └── task4_answers.md                   # Detailed responses to all 6 RQs + Original Research Question
```

---

## 🛠️ How to Reproduce

### 1. Environment Setup

```bash
pip install matplotlib pandas numpy
```

### 2. Regenerate Architecture Diagrams (Task 1)

```bash
cd task1_architecture
python generate_arch_diagrams.py
cd ..
```

### 3. Regenerate AI Workload Figures & Consolidated CSVs (Task 3)

```bash
cd task3_ai_workloads
python analysis_task3.py . task3_plots
python parse_npu_results.py
cd ..
```

### 4. Interactive Notebooks (Task 2 & Task 3)

Open the following notebooks directly in Google Colab with the appropriate hardware acceleration:
- `task2_benchmarks/02_benchmarks_FINAL_CPU.ipynb` (Colab CPU / GPU / TPU v5e)
- `task3_ai_workloads/03_task3_workloads.ipynb` (Colab CPU / T4 GPU / TPU v5e)
- `task3_ai_workloads/04_npu_benchmarks.ipynb` (Qualcomm AI Hub with API token)

---

## 🛡️ Academic Integrity & Declaration of AI Assistance

All experimental benchmarks in this project were configured, executed, and collected independently by the author across Google Colab (Intel Xeon CPU, NVIDIA Tesla T4 GPU, Google Cloud TPU v5e) and Qualcomm AI Hub Workbench (Qualcomm Hexagon NPU on a physical Samsung Galaxy S24). All quantitative metrics, throughput figures, and latency percentiles are directly grounded in the raw CSV and JSON telemetry files included in this repository.

In line with academic integrity guidelines, generative AI tools were used solely as an auxiliary aid for:

1. **Help in Understanding & Interpreting Results:**
   - Assisting in understanding why the CPU outperforms the GPU for the LSTM at Batch = 1 (due to GPU warp underutilization vs. CPU cache residency).
   - Clarifying Roofline model limits (distinguishing compute-bound vs. memory-bandwidth-bound behaviors across different hardware architectures).

2. **Sanity-Checking Calculations & Formulas:**
   - Sanity-checked complex equations (e.g., verifying superscalar dual-FMA IPC efficiency vs. 40.6% compute utilization).
   - Checked that sequence length $T = 200$ accounted for the full 13.1M LSTM FLOPs.
   - Verified NPU pipeline math to correctly incorporate host data preparation time.

All experimental runs, empirical findings, and architectural conclusions represent the author's own understanding and are fully prepared for oral viva defense.

---

## 📚 References

1. V. J. Reddi et al., "MLPerf Inference Benchmark," *Proc. ACM/IEEE 47th Annual Int. Symp. Computer Architecture (ISCA)*, 2020, pp. 446–459.
2. N. P. Jouppi et al., "In-Datacenter Performance Analysis of a TPU," *Proc. 44th Annual Int. Symp. Computer Architecture (ISCA)*, 2017, pp. 1–12.
3. S. Williams, A. Waterman, and D. Patterson, "Roofline: An Insightful Visual Performance Model for Multicore Architectures," *Commun. ACM*, vol. 52, no. 4, pp. 65–76, 2009.
4. J. L. Hennessy and D. A. Patterson, *Computer Architecture: A Quantitative Approach*, 6th ed., Morgan Kaufmann, 2017.
5. NVIDIA Corporation, *NVIDIA Turing GPU Architecture Whitepaper*, 2018.
6. Google Cloud, *TPU v5e Documentation & Architecture Guide*, 2023.
7. Qualcomm Technologies, Inc., *Snapdragon 8 Gen 3 Mobile Platform Product Brief & HTP Architecture*, 2023.

---

## 👤 Author

### Muhammad Tayyab
**FAST National University of Computer and Emerging Sciences (NUCES), CFD Campus**  
*BS Computer Science*  
Email: `mtayyabams@gmail.com`
<br>

<a href="https://www.linkedin.com/in/muhammad-tayyab10/" target="_blank">
  <img src="https://img.shields.io/badge/CONNECT%20ON%20LINKEDIN-0077B5?style=for-the-badge&logo=linkedin&logoColor=white" alt="Connect on LinkedIn" />
</a>
