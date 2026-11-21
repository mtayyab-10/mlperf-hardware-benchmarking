#!/usr/bin/env python3
"""
generate_arch_diagrams.py
=========================
Generates four black-and-white architecture block diagrams for
CPU, GPU, TPU, and NPU (Qualcomm Hexagon) using matplotlib.

Usage:
    python generate_arch_diagrams.py [output_dir]

Output (default: ca_project/task3_plots/):
    arch_cpu.png, arch_gpu.png, arch_tpu.png, arch_npu.png
"""

import sys
import os
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
from matplotlib.patches import FancyBboxPatch, FancyArrowPatch

# ── Global style ─────────────────────────────────────────────────────────────
plt.rcParams.update({
    "font.size": 9,
    "font.family": "sans-serif",
    "axes.edgecolor": "black",
    "figure.dpi": 130,
    "savefig.bbox": "tight",
    "savefig.dpi": 150,
})

# ── Helper functions ─────────────────────────────────────────────────────────

def _box(ax, x, y, w, h, label, fontsize=8, bold=False, lw=1.2,
         fill="white", hatch=None, zorder=2):
    """Draw a rounded rectangle with centred label."""
    box = FancyBboxPatch(
        (x - w / 2, y - h / 2), w, h,
        boxstyle="round,pad=0.02",
        facecolor=fill, edgecolor="black", linewidth=lw,
        hatch=hatch, zorder=zorder,
    )
    ax.add_patch(box)
    weight = "bold" if bold else "normal"
    ax.text(x, y, label, ha="center", va="center",
            fontsize=fontsize, fontweight=weight, zorder=zorder + 1)
    return box


def _arrow(ax, x1, y1, x2, y2, style="-|>", lw=1.0, color="black"):
    """Draw a simple arrow between two points."""
    ax.annotate("", xy=(x2, y2), xytext=(x1, y1),
                arrowprops=dict(arrowstyle=style, lw=lw, color=color),
                zorder=5)


def _darrow(ax, x1, y1, x2, y2, lw=1.0):
    """Draw a double-headed arrow."""
    _arrow(ax, x1, y1, x2, y2, style="<|-|>", lw=lw)


def _brace_box(ax, x, y, w, h, label, fontsize=8, lw=1.5):
    """Draw a dashed bounding box with a label at the top."""
    rect = plt.Rectangle((x - w / 2, y - h / 2), w, h,
                          fill=False, edgecolor="black",
                          linestyle="--", linewidth=lw, zorder=1)
    ax.add_patch(rect)
    ax.text(x, y + h / 2 + 0.03, label, ha="center", va="bottom",
            fontsize=fontsize, fontweight="bold", zorder=3)


def _setup_ax(ax, title, xlim=(0, 1), ylim=(0, 1)):
    ax.set_xlim(*xlim)
    ax.set_ylim(*ylim)
    ax.set_aspect("equal")
    ax.axis("off")
    ax.set_title(title, fontsize=11, fontweight="bold", pad=12)


# ═══════════════════════════════════════════════════════════════════════════════
# DIAGRAM 1: CPU (Intel Xeon Broadwell)
# ═══════════════════════════════════════════════════════════════════════════════

def draw_cpu(outdir):
    fig, ax = plt.subplots(figsize=(8, 5.5))
    _setup_ax(ax, "Intel Xeon CPU — Broadwell Microarchitecture (1 Core)",
              xlim=(-0.05, 1.05), ylim=(-0.1, 1.05))

    # ── Core bounding box ──
    _brace_box(ax, 0.35, 0.72, 0.55, 0.45, "Core 0  (2 HW Threads)")

    # Execution units inside core
    _box(ax, 0.18, 0.82, 0.18, 0.08, "FMA Unit 0\n(Port 0)", fontsize=7, fill="#e8e8e8")
    _box(ax, 0.40, 0.82, 0.18, 0.08, "FMA Unit 1\n(Port 1)", fontsize=7, fill="#e8e8e8")
    _box(ax, 0.29, 0.68, 0.34, 0.07, "AVX2 (256-bit SIMD)", fontsize=7, fill="#e8e8e8")

    # Decoder / front-end
    _box(ax, 0.55, 0.82, 0.12, 0.07, "Decoder\n+ µOP cache", fontsize=6.5)

    # L1
    _box(ax, 0.35, 0.55, 0.28, 0.07, "L1 Cache (32 KB I + 32 KB D)", fontsize=7)
    _arrow(ax, 0.35, 0.645, 0.35, 0.59)

    # L2
    _box(ax, 0.35, 0.42, 0.28, 0.07, "L2 Cache (256 KB)", fontsize=7)
    _darrow(ax, 0.35, 0.515, 0.35, 0.455)

    # L3
    _box(ax, 0.50, 0.28, 0.42, 0.07, "L3 Cache (shared, up to 45 MB)", fontsize=7)
    _darrow(ax, 0.42, 0.385, 0.48, 0.315)

    # Memory controller
    _box(ax, 0.50, 0.14, 0.32, 0.07, "DDR4 Memory Controller", fontsize=7, bold=True)
    _darrow(ax, 0.50, 0.245, 0.50, 0.175)

    # DDR4 DRAM
    _box(ax, 0.50, 0.01, 0.32, 0.07, "DDR4 DRAM\n(~23 GB/s measured BW)", fontsize=7, fill="#d0d0d0")
    _darrow(ax, 0.50, 0.105, 0.50, 0.045)

    # Annotations
    ax.text(0.85, 0.82, "2 FMA units →\n64 INT8 ops/cycle\n(AVX2 VPMADDUBSW)",
            fontsize=7, ha="left", va="center",
            bbox=dict(boxstyle="round,pad=0.3", facecolor="white", edgecolor="gray"))

    ax.text(0.85, 0.55, "INT8 matmul goes\nthrough FP32 FMA\npipeline in JAX\n→ 84.9 GFLOPS",
            fontsize=7, ha="left", va="center", style="italic",
            bbox=dict(boxstyle="round,pad=0.3", facecolor="white", edgecolor="gray"))

    # Citation
    fig.text(0.5, -0.02,
             "Adapted from Intel 64 and IA-32 Architectures Optimization Reference Manual [Intel, 2016]",
             ha="center", fontsize=7, style="italic", color="gray")

    fig.savefig(os.path.join(outdir, "arch_cpu.png"))
    plt.close(fig)
    print(f"  ✓ arch_cpu.png")


# ═══════════════════════════════════════════════════════════════════════════════
# DIAGRAM 2: GPU (NVIDIA Tesla T4 — Turing)
# ═══════════════════════════════════════════════════════════════════════════════

def draw_gpu(outdir):
    fig, ax = plt.subplots(figsize=(9, 6))
    _setup_ax(ax, "NVIDIA Tesla T4 — Turing Architecture (TU104)",
              xlim=(-0.05, 1.10), ylim=(-0.12, 1.05))

    # ── Host side ──
    _box(ax, 0.08, 0.75, 0.14, 0.08, "Host CPU", fontsize=8, bold=True)
    _box(ax, 0.08, 0.60, 0.14, 0.06, "PCIe 3.0 x16", fontsize=7, fill="#d0d0d0")
    _darrow(ax, 0.08, 0.71, 0.08, 0.63)

    # ── GPU bounding box ──
    _brace_box(ax, 0.58, 0.55, 0.72, 0.80, "Tesla T4 GPU (TU104)")

    # Connect PCIe to GPU
    _darrow(ax, 0.15, 0.60, 0.22, 0.60)

    # GPC / SM grid — draw 2×4 grid of SMs
    sm_labels = [f"SM {i}" for i in range(8)]
    sm_x0, sm_y0 = 0.30, 0.70
    sm_w, sm_h = 0.12, 0.20
    sm_gap_x, sm_gap_y = 0.15, 0.25

    for row in range(2):
        for col in range(4):
            sx = sm_x0 + col * sm_gap_x
            sy = sm_y0 - row * sm_gap_y
            idx = row * 4 + col
            # SM box
            _box(ax, sx, sy, sm_w, sm_h, "", fontsize=6, fill="white")
            # Sub-components inside SM
            ax.text(sx, sy + 0.07, f"SM {idx}", ha="center", va="center",
                    fontsize=6, fontweight="bold")
            ax.text(sx, sy + 0.01, "320 CUDA\nCores", ha="center", va="center",
                    fontsize=5.5)
            ax.text(sx, sy - 0.06, "40 Tensor\nCores", ha="center", va="center",
                    fontsize=5.5, style="italic")

    # Note: simplified — T4 has 40 SMs, we show 8 representative
    ax.text(0.58, 0.30, "... (40 SMs total, 8 shown for clarity) ...",
            ha="center", va="center", fontsize=7, style="italic")

    # Shared Memory / L1
    _box(ax, 0.58, 0.23, 0.50, 0.05, "L2 Cache (4 MB)", fontsize=7, fill="#e8e8e8")

    # Global GDDR6
    _box(ax, 0.58, 0.12, 0.50, 0.07, "GDDR6 Global Memory (16 GB, 320 GB/s)",
         fontsize=7, bold=True, fill="#d0d0d0")
    _darrow(ax, 0.58, 0.205, 0.58, 0.155)

    # Annotations
    ax.text(0.95, 0.85, "2560 CUDA Cores\n320 Tensor Cores\nFP32: 8.14 TFLOPS\nINT8: 130.3 TOPS\nTDP: 70W",
            fontsize=7, ha="left", va="center",
            bbox=dict(boxstyle="round,pad=0.3", facecolor="white", edgecolor="gray"))

    # Citation
    fig.text(0.5, -0.04,
             "Adapted from NVIDIA Turing Architecture Whitepaper [NVIDIA, 2018]",
             ha="center", fontsize=7, style="italic", color="gray")

    fig.savefig(os.path.join(outdir, "arch_gpu.png"))
    plt.close(fig)
    print(f"  ✓ arch_gpu.png")


# ═══════════════════════════════════════════════════════════════════════════════
# DIAGRAM 3: TPU (Google TPU v5e)
# ═══════════════════════════════════════════════════════════════════════════════

def draw_tpu(outdir):
    fig, ax = plt.subplots(figsize=(8.5, 5.5))
    _setup_ax(ax, "Google TPU v5e — Systolic Array Architecture",
              xlim=(-0.05, 1.10), ylim=(-0.12, 1.05))

    # ── Host side ──
    _box(ax, 0.08, 0.75, 0.14, 0.08, "Host CPU", fontsize=8, bold=True)
    _box(ax, 0.08, 0.60, 0.14, 0.06, "PCIe / ICI\nInterconnect", fontsize=7, fill="#d0d0d0")
    _darrow(ax, 0.08, 0.71, 0.08, 0.63)

    # ── TPU chip bounding box ──
    _brace_box(ax, 0.60, 0.52, 0.70, 0.82, "TPU v5e Chip")

    # Connect host to TPU
    _darrow(ax, 0.15, 0.60, 0.25, 0.60)

    # Scalar unit
    _box(ax, 0.38, 0.82, 0.18, 0.08, "Scalar Unit\n(Control Flow)", fontsize=7)

    # Vector unit
    _box(ax, 0.62, 0.82, 0.22, 0.08, "Vector Unit\n(Activations, Norms)", fontsize=7, fill="#e8e8e8")

    # MXU — the main component
    _box(ax, 0.55, 0.58, 0.40, 0.16, "", fontsize=7, fill="#d0d0d0", lw=2)
    ax.text(0.55, 0.62, "Matrix Multiply Unit (MXU)", ha="center", va="center",
            fontsize=9, fontweight="bold")
    ax.text(0.55, 0.55, "128 × 128 Systolic Array\nBF16 / INT8 multiply-accumulate",
            ha="center", va="center", fontsize=7)

    # Arrows: scalar → vector → MXU
    _arrow(ax, 0.47, 0.82, 0.51, 0.82)
    _arrow(ax, 0.62, 0.78, 0.58, 0.66)
    _arrow(ax, 0.38, 0.78, 0.42, 0.66)

    # Unified Buffer
    _box(ax, 0.55, 0.38, 0.40, 0.07, "Unified Buffer (SRAM, ~32 MB)",
         fontsize=7, fill="#e8e8e8")
    _darrow(ax, 0.55, 0.50, 0.55, 0.415)

    # HBM
    _box(ax, 0.55, 0.22, 0.40, 0.08, "HBM2 Memory\n(16 GB, 819 GB/s)",
         fontsize=8, bold=True, fill="#d0d0d0")
    _darrow(ax, 0.55, 0.345, 0.55, 0.26)

    # Annotations
    ax.text(0.95, 0.58, "BF16: 196.6 TFLOPS\nINT8: 393.2 TOPS\nTDP: ~100W\n\nData flows through\nsystolic array in\nfixed pattern —\nno caches needed",
            fontsize=7, ha="left", va="center",
            bbox=dict(boxstyle="round,pad=0.3", facecolor="white", edgecolor="gray"))

    # Systolic array illustration (small grid)
    grid_x0, grid_y0 = 0.40, 0.52
    grid_size = 0.04
    for r in range(3):
        for c in range(3):
            gx = grid_x0 + c * grid_size
            gy = grid_y0 + r * grid_size
            rect = plt.Rectangle((gx, gy), grid_size * 0.9, grid_size * 0.9,
                                 fill=False, edgecolor="black", lw=0.5, zorder=3)
            ax.add_patch(rect)
    ax.text(grid_x0 + 1.5 * grid_size, grid_y0 - 0.025, "PE PE PE ...",
            fontsize=5.5, ha="center", va="center")

    # Citation
    fig.text(0.5, -0.04,
             "Adapted from Jouppi et al., 'TPU v4: An Optically Reconfigurable Supercomputer' [Google, 2023]",
             ha="center", fontsize=7, style="italic", color="gray")

    fig.savefig(os.path.join(outdir, "arch_tpu.png"))
    plt.close(fig)
    print(f"  ✓ arch_tpu.png")


# ═══════════════════════════════════════════════════════════════════════════════
# DIAGRAM 4: NPU (Qualcomm Hexagon)
# ═══════════════════════════════════════════════════════════════════════════════

def draw_npu(outdir):
    fig, ax = plt.subplots(figsize=(8.5, 5.5))
    _setup_ax(ax, "Qualcomm Hexagon NPU — SoC Integration",
              xlim=(-0.05, 1.10), ylim=(-0.12, 1.05))

    # ── Applications Processor (Kryo CPU cores) ──
    _box(ax, 0.15, 0.85, 0.22, 0.10, "Applications Processor\n(Kryo CPU Cores)",
         fontsize=7, bold=True)

    # ── Adreno GPU ──
    _box(ax, 0.15, 0.65, 0.18, 0.08, "Adreno GPU", fontsize=7)

    # ── Hexagon DSP / NPU bounding box ──
    _brace_box(ax, 0.65, 0.62, 0.55, 0.65, "Hexagon DSP (NPU / HTP)")

    # Scalar unit
    _box(ax, 0.50, 0.82, 0.18, 0.07, "Scalar Unit\n(Control, Branches)", fontsize=7)

    # HVX
    _box(ax, 0.50, 0.65, 0.20, 0.10, "HVX\n(Vector Extensions)\n1024/2048-bit SIMD\nINT8, INT16, FP16",
         fontsize=6.5, fill="#e8e8e8")

    # HMX
    _box(ax, 0.80, 0.65, 0.20, 0.10, "HMX\n(Matrix Extensions)\nINT8 / INT4\nSystemtic MAC",
         fontsize=6.5, fill="#d0d0d0")

    # Arrows within Hexagon
    _arrow(ax, 0.50, 0.785, 0.50, 0.70)
    _arrow(ax, 0.59, 0.80, 0.72, 0.72)

    # HVX ↔ HMX
    _darrow(ax, 0.60, 0.65, 0.70, 0.65)

    # ── Shared Memory Subsystem ──
    _box(ax, 0.50, 0.38, 0.50, 0.06, "NoC (Network-on-Chip) / System Bus",
         fontsize=7, fill="#e8e8e8")

    # Connect components to bus
    _darrow(ax, 0.15, 0.80, 0.15, 0.41)
    _darrow(ax, 0.15, 0.61, 0.15, 0.41)
    ax.annotate("", xy=(0.25, 0.38), xytext=(0.15, 0.38),
                arrowprops=dict(arrowstyle="-", lw=1.0))
    _darrow(ax, 0.60, 0.55, 0.60, 0.41)

    # LPDDR5
    _box(ax, 0.50, 0.22, 0.50, 0.08, "Shared LPDDR5 Memory\n(~51 GB/s)",
         fontsize=8, bold=True, fill="#d0d0d0")
    _darrow(ax, 0.50, 0.35, 0.50, 0.26)

    # ── Other SoC components ──
    _box(ax, 0.85, 0.85, 0.14, 0.07, "ISP\n(Camera)", fontsize=6.5)
    _box(ax, 0.85, 0.42, 0.10, 0.05, "Modem", fontsize=6.5)
    _darrow(ax, 0.85, 0.82, 0.85, 0.45)

    # Annotations
    ax.text(0.15, 0.15, "INT8: ~73 TOPS\nINT4: ~146 TOPS\nTDP: 5-15W (SoC)\n\nQuantization-first:\nAll models must be\nINT8/INT4 quantized",
            fontsize=7, ha="center", va="center",
            bbox=dict(boxstyle="round,pad=0.3", facecolor="white", edgecolor="gray"))

    # Citation
    fig.text(0.5, -0.04,
             "Adapted from Qualcomm Snapdragon 8 Gen 3 Product Brief [Qualcomm, 2023]",
             ha="center", fontsize=7, style="italic", color="gray")

    fig.savefig(os.path.join(outdir, "arch_npu.png"))
    plt.close(fig)
    print(f"  ✓ arch_npu.png")


# ═══════════════════════════════════════════════════════════════════════════════
# Main
# ═══════════════════════════════════════════════════════════════════════════════

def main():
    if len(sys.argv) > 1:
        outdir = sys.argv[1]
    else:
        outdir = os.path.join(os.path.dirname(__file__), "arch_diagrams")

    os.makedirs(outdir, exist_ok=True)
    print(f"Generating architecture diagrams → {outdir}/")

    draw_cpu(outdir)
    draw_gpu(outdir)
    draw_tpu(outdir)
    draw_npu(outdir)

    print("\nAll 4 diagrams generated successfully.")


if __name__ == "__main__":
    main()

