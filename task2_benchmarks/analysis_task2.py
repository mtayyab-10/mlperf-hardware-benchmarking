"""Task 2 analysis: combines all benchmark ZIP folders into tables, a consolidated CSV, and figures.
Run:  python analysis_task2.py DATA_DIR OUT_DIR
DATA_DIR contains one folder per unzipped result file (each with benchmarks_*_summary_*.csv, *_raw_*.csv, run_info_*.json).
Every number comes from those CSV files. Peak values come from the Peak performance calculations document."""
import sys, glob, json, os
import numpy as np, pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

DATA = sys.argv[1] if len(sys.argv) > 1 else "data"
OUT = sys.argv[2] if len(sys.argv) > 2 else "out"
os.makedirs(OUT, exist_ok=True)

# ---------- peaks (Peak performance calculations document) ----------
PEAK = {
    "CPU": {"fp32": 70.405e9, "bw_theory": None},                       # AMD EPYC 7B12, 1 core, reported clock 2.2 GHz
    "GPU": {"fp32": 8.1408e12, "fp16": 65.126e12, "int8": 130.253e12, "bw_theory": 320e9},   # Tesla T4
    "TPU": {"bf16": 196.608e12, "int8": 393.216e12, "fp32_est": 32.768e12, "bw_theory": 819e9},  # TPU v5e, 1 chip
}

# ---------- load ----------
frames = []
for d in sorted(glob.glob(os.path.join(DATA, "results_*"))):
    info = json.load(open(glob.glob(os.path.join(d, "run_info*.json"))[0]))
    s = pd.read_csv(glob.glob(os.path.join(d, "benchmarks_*_summary_*.csv"))[0])
    s["run"] = os.path.basename(d).replace("results_", "")
    s["version"] = info["version"]
    s["cpu_model"] = info["cpu_model"].split(":", 1)[-1].strip()
    s["jax"] = info["jax"]
    frames.append(s)
S = pd.concat(frames, ignore_index=True)
S["rate_peakunit"] = S["median_rate_G"] * 1e9
S.to_csv(os.path.join(OUT, "task2_summary_all_runs.csv"), index=False)

def pick(df, **kw):
    for k, v in kw.items():
        df = df[df[k] == v]
    return df

# ---------- black-and-white plot style ----------
plt.rcParams.update({"font.size": 9, "axes.grid": True, "grid.color": "0.85", "axes.edgecolor": "black",
                     "figure.dpi": 130, "savefig.bbox": "tight"})
MARK = {"fp32": "o", "fp32_highest": "o", "fp32_default": "s", "fp16": "^", "bf16": "v", "int8": "D", "vecadd": "x", "h2d": "P"}

def ai_matmul(n, bytes_per_in, bytes_out):
    return 2 * n ** 3 / (2 * n * n * bytes_per_in + n * n * bytes_out)

def roofline(device, run_filter, fname, title, roofs, bw_lines, note, ylim=(1e9, 1e15), xlim=(1e-2, 1e4), legend_loc="upper left"):
    """roofs: list of (label, FLOPS, linestyle). bw_lines: list of (label, bytes/s, linestyle)."""
    fig, ax = plt.subplots(figsize=(6.6, 4.6))
    xs = np.logspace(-2, 4, 400)
    for lab, bw, ls in bw_lines:
        ax.plot(xs, bw * xs, color="black", ls=ls, lw=1.2, label=lab)
    for lab, p, ls in roofs:
        ax.hlines(p, xs[0], xs[-1], colors="black", linestyles=ls, lw=1.2, label=lab)
    d = S[run_filter]
    # vector addition: 1 FLOP per 12 bytes
    for _, r in pick(d, test="bandwidth_vecadd").iterrows():
        ax.plot(1 / 12, (r["work"] / 12) / r["median_s"], marker="x", color="black", ls="", ms=6)
    ax.plot([], [], marker="x", color="black", ls="", label="measured: vector add")
    # matmul fp32
    m = pick(d, test="matmul")
    ax.plot([ai_matmul(r["n"], 4, 4) for _, r in m.iterrows()],
            [r["median_rate_G"] * 1e9 for _, r in m.iterrows()], marker="o", color="black", mfc="white", ls="", ms=6,
            label="measured: FP32 matmul (all sizes tested)")
    # precision test n=4096
    p = pick(d, test="precision")
    p = p[(p["n"] == 4096) & p["version"].str.match(r"^v[34]")]   # runs with identical precision inputs on every chip (versions 3 and 4)
    done = set()
    for _, r in p.iterrows():
        k = r["dtype"]
        if k in ("fp32_highest",):   # same op as FP32 matmul, shown there
            continue
        if k == "fp32_default":
            bi, bo = 4, 4
        elif k in ("fp16", "bf16"):
            bi, bo = 2, 2
        else:
            bi, bo = 1, 4
        ax.plot(ai_matmul(4096, bi, bo), r["median_rate_G"] * 1e9, marker=MARK[k], color="black",
                mfc="0.55", ls="", ms=7, label="measured: " + k + " matmul (n=4096)" if k not in done else None)
        done.add(k)
    ax.set_xscale("log"); ax.set_yscale("log")
    ax.set_xlabel("Arithmetic intensity (FLOPs per byte moved)")
    ax.set_ylabel("Performance (FLOPS = operations per second)")
    ax.set_title(title)
    ax.set_ylim(*ylim); ax.set_xlim(*xlim)
    ax.legend(fontsize=7, loc=legend_loc, framealpha=0.95)
    fig.text(0.01, -0.02, note, fontsize=7, va="top", wrap=True)
    fig.savefig(os.path.join(OUT, fname)); plt.close(fig)

if __name__ == "__main__":
    # ---------- which rows belong to which device group ----------
    gpu = (S["device"] == "GPU")
    tpu = (S["device"] == "TPU")
    cpu_all = (S["device"] == "CPU")

    # GPU roofline
    roofline("GPU", gpu, "roofline_GPU_T4.png", "Roofline: NVIDIA Tesla T4",
             [("peak INT8 tensor 130.3 TOPS (calculated)", PEAK["GPU"]["int8"], "-."),
              ("peak FP16 tensor 65.1 TFLOPS (calculated)", PEAK["GPU"]["fp16"], "--"),
              ("peak FP32 8.14 TFLOPS (calculated)", PEAK["GPU"]["fp32"], "-")],
             [("memory bandwidth 320 GB/s (calculated)", PEAK["GPU"]["bw_theory"], ":")],
             "Arithmetic intensity assumes each matrix is read or written once from main memory (ideal data movement). Vector add: 1 FLOP per 12 bytes. Medians of 20 runs.")
    # TPU roofline
    roofline("TPU", tpu, "roofline_TPU_v5e.png", "Roofline: Google TPU v5e (one chip)",
             [("peak Int8 393 TOPS (calculated)", PEAK["TPU"]["int8"], "-."),
              ("peak bf16 197 TFLOPS (calculated)", PEAK["TPU"]["bf16"], "--"),
              ("FP32-equivalent about 32.8 TFLOPS (estimate)", PEAK["TPU"]["fp32_est"], "-")],
             [("memory bandwidth 819 GB/s (Google)", PEAK["TPU"]["bw_theory"], ":")],
             "FP32 matmul on the TPU uses the highest-precision setting (six bf16 passes). Arithmetic intensity assumes ideal data movement. Medians of 20 runs.")
    # CPU roofline: main CPU run = version 4 (Intel Xeon @ 2.20GHz, effective clock measured at 2.653 GHz)
    cpu_v4 = (S["run"] == "v4_CPU_20261109_113656")
    if cpu_v4.any():
        bw_big = S[cpu_v4 & (S["test"] == "bandwidth_vecadd") & (S["n"] == 2 ** 26)]["median_rate_G"].iloc[0] * 1e9
        roofline("CPU", cpu_v4, "roofline_CPU_IntelXeon.png", "Roofline: Intel Xeon @ 2.20GHz (1 core, 2 threads)",
                 [("peak FP32 84.9 GFLOPS (calculated, measured clock 2.653 GHz)", 84.9e9, "-"),
                  ("peak FP32 70.4 GFLOPS (calculated, VM-reported clock 2.2 GHz)", 70.4e9, "--")],
                 [("measured bandwidth, 256 MiB vectors: %.1f GB/s (theoretical not established)" % (bw_big / 1e9), bw_big, ":")],
                 "No vendor memory bandwidth figure applies to this single-core VM, so the bandwidth line is the measured vector-add result. FP16, BF16, and INT8 matmuls on this CPU run through the same hardware as FP32. Medians of 20 runs.",
                 ylim=(1e8, 1e12), legend_loc="lower right")
    print("done")
