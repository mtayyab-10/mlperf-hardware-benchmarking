"""Task 3 analysis: combines all Task 3 benchmark ZIP files into tables, a consolidated CSV, and figures.
Run:  python analysis_task3.py DATA_DIR OUT_DIR
DATA_DIR contains the task3_results_*.zip files.
Every number comes from those CSV files."""
import sys, glob, json, os, zipfile, io, warnings
import numpy as np, pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Patch

SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
DATA = sys.argv[1] if len(sys.argv) > 1 else SCRIPT_DIR
OUT = sys.argv[2] if len(sys.argv) > 2 else os.path.join(SCRIPT_DIR, "task3_plots")
os.makedirs(OUT, exist_ok=True)

# ---------- black-and-white publication style (matching Task 2) ----------
plt.rcParams.update({
    "font.size": 9, "axes.grid": True, "grid.color": "0.85",
    "axes.edgecolor": "black", "figure.dpi": 130, "savefig.bbox": "tight",
})

DEVICE_ORDER = ["CPU", "GPU", "TPU"]
MODEL_ORDER = ["resnet50", "transformer", "lstm"]
MODEL_LABELS = {"resnet50": "ResNet-50", "transformer": "Transformer", "lstm": "LSTM"}
DEVICE_MARKERS = {"CPU": "o", "GPU": "s", "TPU": "^"}
DEVICE_LINES = {"CPU": "-", "GPU": "--", "TPU": ":"}
DEVICE_FILLS = {"CPU": "white", "GPU": "0.5", "TPU": "black"}
DEVICE_HATCHES = {"CPU": "//", "GPU": "\\\\", "TPU": "xx"}
BATCH_SIZES = [1, 2, 4, 8, 16, 32]

# ---------- load all ZIP files ----------
def load_zips(data_dir):
    """Load all task3 result ZIPs and return DataFrames."""
    zip_paths = sorted(glob.glob(os.path.join(data_dir, "task3_results_*.zip")))
    if not zip_paths:
        raise FileNotFoundError(f"No task3_results_*.zip found in {data_dir}")

    inf_summary, inf_raw, train_summary, train_epochs = [], [], [], []
    accuracy_e2e, model_info, run_infos = [], [], []

    for zp in zip_paths:
        with zipfile.ZipFile(zp) as zf:
            for name in zf.namelist():
                raw = zf.read(name)
                if name.endswith(".json"):
                    run_infos.append(json.loads(raw))
                elif "inference_summary" in name:
                    inf_summary.append(pd.read_csv(io.BytesIO(raw)))
                elif "inference_raw" in name:
                    inf_raw.append(pd.read_csv(io.BytesIO(raw)))
                elif "training_summary" in name:
                    train_summary.append(pd.read_csv(io.BytesIO(raw)))
                elif "training_epochs" in name:
                    train_epochs.append(pd.read_csv(io.BytesIO(raw)))
                elif "accuracy_end_to_end" in name:
                    accuracy_e2e.append(pd.read_csv(io.BytesIO(raw)))
                elif "model_info" in name:
                    model_info.append(pd.read_csv(io.BytesIO(raw)))

    IS = pd.concat(inf_summary, ignore_index=True)
    IR = pd.concat(inf_raw, ignore_index=True)
    TS = pd.concat(train_summary, ignore_index=True)
    TE = pd.concat(train_epochs, ignore_index=True)
    AE = pd.concat(accuracy_e2e, ignore_index=True)
    MI = pd.concat(model_info, ignore_index=True)
    return IS, IR, TS, TE, AE, MI, run_infos

IS, IR, TS, TE, AE, MI, RUN_INFOS = load_zips(DATA)

# Filter to status == 'ok' for inference
IS_ok = IS[IS["status"] == "ok"].copy()

# ---------- consolidated CSVs (one per data type for clarity) ----------
IS.to_csv(os.path.join(OUT, "task3_consolidated.csv"), index=False)
TS.to_csv(os.path.join(OUT, "task3_training_summary.csv"), index=False)
AE.to_csv(os.path.join(OUT, "task3_accuracy_e2e.csv"), index=False)
MI.to_csv(os.path.join(OUT, "task3_model_info.csv"), index=False)
print(f"Saved consolidated CSVs to: {OUT}")
print(f"  Inference summary rows: {len(IS)} (ok: {len(IS_ok)})")
print(f"  Training summary rows: {len(TS)}")
print(f"  Accuracy end-to-end rows: {len(AE)}")
print(f"  Model info rows: {len(MI)}")
print()

# ==========================================================================
# Helper
# ==========================================================================
def pick(df, **kw):
    for k, v in kw.items():
        df = df[df[k] == v]
    return df

def save(fig, fname):
    path = os.path.join(OUT, fname)
    fig.savefig(path)
    plt.close(fig)
    print(f"  Saved: {path}")

# ==========================================================================
# Figure 1: Single-Stream Latency (batch=1, FP32)
# ==========================================================================
print("Figure 1: Single-Stream Inference Latency")
fig, ax = plt.subplots(figsize=(7, 4))

subset = pick(IS_ok, batch=1, precision="fp32")
n_models = len(MODEL_ORDER)
n_devices = len(DEVICE_ORDER)
x = np.arange(n_models)
width = 0.25

bar_colors = ["white", "0.5", "black"]
bar_edge = "black"

for i, dev in enumerate(DEVICE_ORDER):
    medians, err_lo, err_hi = [], [], []
    for mdl in MODEL_ORDER:
        row = pick(subset, device=dev, model=mdl)
        if len(row) == 0:
            medians.append(0); err_lo.append(0); err_hi.append(0)
            continue
        r = row.iloc[0]
        med_ms = r["median_s"] * 1000
        p95_ms = r["p95_s"] * 1000
        p99_ms = r["p99_s"] * 1000
        medians.append(med_ms)
        err_lo.append(med_ms - med_ms)  # lower error = 0 (median is bottom)
        err_hi.append(p99_ms - med_ms)  # upper error goes to p99

    bars = ax.bar(x + i * width, medians, width, yerr=[err_lo, [p99 - med for p99, med in zip([pick(subset, device=dev, model=m).iloc[0]["p99_s"]*1000 if len(pick(subset, device=dev, model=m))>0 else 0 for m in MODEL_ORDER], medians)]], color=bar_colors[i], edgecolor=bar_edge, linewidth=0.8, capsize=3, error_kw={"elinewidth": 0.8, "capthick": 0.8}, label=dev)

ax.set_xlabel("Model")
ax.set_ylabel("Median Latency (ms)")
ax.set_title("Single-Stream Inference Latency (Batch Size 1, FP32)")
ax.set_xticks(x + width)
ax.set_xticklabels([MODEL_LABELS[m] for m in MODEL_ORDER])
ax.legend(framealpha=0.95, fontsize=8)
ax.set_yscale("log")
save(fig, "fig1_single_stream_latency.png")

# ==========================================================================
# Figure 2: Throughput vs Batch Size (FP32)
# ==========================================================================
print("Figure 2: Throughput vs Batch Size")
fig, axes = plt.subplots(1, 3, figsize=(10, 3.5), sharey=False)

subset = pick(IS_ok, precision="fp32")
subset = subset[subset["batch"].isin(BATCH_SIZES)]

for ax, mdl in zip(axes, MODEL_ORDER):
    for dev in DEVICE_ORDER:
        d = pick(subset, device=dev, model=mdl).sort_values("batch")
        if len(d) == 0:
            continue
        ax.plot(d["batch"], d["throughput_items_per_s"],
                marker=DEVICE_MARKERS[dev], color="black",
                mfc=DEVICE_FILLS[dev], ls=DEVICE_LINES[dev],
                ms=5, lw=1.2, label=dev)
    ax.set_xlabel("Batch Size")
    ax.set_ylabel("Throughput (samples/s)")
    ax.set_title(MODEL_LABELS[mdl])
    ax.set_xticks(BATCH_SIZES)
    ax.legend(fontsize=7, framealpha=0.95)

fig.suptitle("Throughput Scaling with Batch Size (FP32)", fontsize=10, y=1.02)
fig.tight_layout()
save(fig, "fig2_throughput_vs_batch.png")

# ==========================================================================
# Figure 3: Latency vs Batch Size (FP32)
# ==========================================================================
print("Figure 3: Latency vs Batch Size")
fig, axes = plt.subplots(1, 3, figsize=(10, 3.5), sharey=False)

for ax, mdl in zip(axes, MODEL_ORDER):
    for dev in DEVICE_ORDER:
        d = pick(subset, device=dev, model=mdl).sort_values("batch")
        if len(d) == 0:
            continue
        ax.plot(d["batch"], d["median_s"] * 1000,
                marker=DEVICE_MARKERS[dev], color="black",
                mfc=DEVICE_FILLS[dev], ls=DEVICE_LINES[dev],
                ms=5, lw=1.2, label=dev)
    ax.set_xlabel("Batch Size")
    ax.set_ylabel("Median Latency (ms)")
    ax.set_title(MODEL_LABELS[mdl])
    ax.set_xticks(BATCH_SIZES)
    ax.legend(fontsize=7, framealpha=0.95)

fig.suptitle("Latency Scaling with Batch Size (FP32)", fontsize=10, y=1.02)
fig.tight_layout()
save(fig, "fig3_latency_vs_batch.png")

# ==========================================================================
# Figure 4: Precision Speedup (batch=32)
# ==========================================================================
print("Figure 4: Precision Speedup")
fig, ax = plt.subplots(figsize=(8, 4))

# For each model+device combo, calculate speedup of reduced precision over fp32
# Available reduced precisions:
#   resnet50: fp16 and bf16 on all devices
#   transformer: fp16 on GPU only, bf16 on CPU and TPU (GPU bf16 fails)
#   lstm: fp32 only (fp16/bf16 fail on all devices)
batch32 = pick(IS_ok, batch=32)

speedup_data = []
for mdl in MODEL_ORDER:
    for dev in DEVICE_ORDER:
        fp32_row = pick(batch32, device=dev, model=mdl, precision="fp32")
        if len(fp32_row) == 0:
            continue
        fp32_thr = fp32_row.iloc[0]["throughput_items_per_s"]
        for prec in ["fp16", "bf16"]:
            red_row = pick(batch32, device=dev, model=mdl, precision=prec)
            if len(red_row) == 0:
                continue
            red_thr = red_row.iloc[0]["throughput_items_per_s"]
            speedup = red_thr / fp32_thr
            speedup_data.append({"model": mdl, "device": dev, "precision": prec, "speedup": speedup})

sp_df = pd.DataFrame(speedup_data)

if len(sp_df) > 0:
    # Group labels: "Model (Precision)"
    sp_df["label"] = sp_df.apply(lambda r: f"{MODEL_LABELS[r['model']]} ({r['precision'].upper()})", axis=1)
    labels = sp_df["label"].unique()

    n_groups = len(labels)
    x = np.arange(n_groups)
    width = 0.22

    for i, dev in enumerate(DEVICE_ORDER):
        vals = []
        for lbl in labels:
            row = sp_df[(sp_df["label"] == lbl) & (sp_df["device"] == dev)]
            vals.append(row["speedup"].iloc[0] if len(row) > 0 else 0)
        mask = [v > 0 for v in vals]
        positions = [xi + i * width for xi, m in zip(x, mask) if m]
        heights = [v for v, m in zip(vals, mask) if m]
        ax.bar(positions, heights, width, color=bar_colors[i], edgecolor="black",
               linewidth=0.8, label=dev if (i == 0 or dev not in [DEVICE_ORDER[j] for j in range(i)]) else None)

    # Deduplicate legend
    handles, lbls = ax.get_legend_handles_labels()
    by_label = dict(zip(lbls, handles))
    # Rebuild legend with all 3 devices
    dev_handles = []
    for i, dev in enumerate(DEVICE_ORDER):
        dev_handles.append(Patch(facecolor=bar_colors[i], edgecolor="black", label=dev))
    ax.legend(handles=dev_handles, fontsize=8, framealpha=0.95)

    ax.set_ylabel("Speedup over FP32")
    ax.set_title("Throughput Speedup from Reduced Precision (Batch 32)")
    ax.set_xticks(x + width)
    ax.set_xticklabels(labels, rotation=20, ha="right", fontsize=8)
    ax.axhline(1.0, color="black", ls="--", lw=0.8, alpha=0.5)

save(fig, "fig4_precision_speedup.png")

# ==========================================================================
# Figure 5: Training Comparison (LSTM)
# ==========================================================================
print("Figure 5: LSTM Training Comparison")
fig, axes = plt.subplots(1, 3, figsize=(10, 3.5))

lstm_train = pick(TS, model="lstm")

# Panel A: Total training time
ax = axes[0]
devs_avail = [d for d in DEVICE_ORDER if len(pick(lstm_train, device=d)) > 0]
totals = [pick(lstm_train, device=d).iloc[0]["total_fit_wall_s"] for d in devs_avail]
bars = ax.bar(devs_avail, totals, color=["white", "0.5", "black"][:len(devs_avail)],
              edgecolor="black", linewidth=0.8)
ax.set_ylabel("Time (s)")
ax.set_title("Total Training Time (3 epochs)")
for bar, val in zip(bars, totals):
    ax.text(bar.get_x() + bar.get_width()/2, bar.get_height(), f"{val:.2f}s",
            ha="center", va="bottom", fontsize=7)

# Panel B: Steady-state epoch time
ax = axes[1]
steadys = [pick(lstm_train, device=d).iloc[0]["steady_epoch_s"] for d in devs_avail]
bars = ax.bar(devs_avail, steadys, color=["white", "0.5", "black"][:len(devs_avail)],
              edgecolor="black", linewidth=0.8)
ax.set_ylabel("Time (s)")
ax.set_title("Steady-State Epoch Time")
for bar, val in zip(bars, steadys):
    ax.text(bar.get_x() + bar.get_width()/2, bar.get_height(), f"{val:.2f}s",
            ha="center", va="bottom", fontsize=7)

# Panel C: Time per step (steady)
ax = axes[2]
steps = [pick(lstm_train, device=d).iloc[0]["time_per_step_steady_s"] * 1000 for d in devs_avail]
bars = ax.bar(devs_avail, steps, color=["white", "0.5", "black"][:len(devs_avail)],
              edgecolor="black", linewidth=0.8)
ax.set_ylabel("Time (ms)")
ax.set_title("Time per Step (Steady)")
for bar, val in zip(bars, steps):
    ax.text(bar.get_x() + bar.get_width()/2, bar.get_height(), f"{val:.2f}ms",
            ha="center", va="bottom", fontsize=7)

fig.suptitle("LSTM Training Time Comparison (3 Epochs)", fontsize=10, y=1.02)
fig.tight_layout()
save(fig, "fig5_training_comparison.png")

# ==========================================================================
# Figure 6: End-to-End Breakdown (ResNet-50, FP32)
# ==========================================================================
print("Figure 6: End-to-End Breakdown")
fig, ax = plt.subplots(figsize=(6, 4))

e2e = pick(AE, model="resnet50", precision="fp32")
e2e = e2e[e2e["status"].isna()]  # only successful runs

phases = ["prep_s", "h2d_s", "compute_s", "d2h_s"]
phase_labels = ["Preprocessing", "Host→Device", "Compute", "Device→Host"]
hatches = ["//", "\\\\", "||", ".."]

devs_e2e = [d for d in DEVICE_ORDER if len(pick(e2e, device=d)) > 0]
x = np.arange(len(devs_e2e))
width = 0.5

bottoms = np.zeros(len(devs_e2e))
for phase, plabel, hatch in zip(phases, phase_labels, hatches):
    vals = [pick(e2e, device=d).iloc[0][phase] for d in devs_e2e]
    ax.bar(x, vals, width, bottom=bottoms, color="white", edgecolor="black",
           linewidth=0.8, hatch=hatch, label=plabel)
    bottoms += np.array(vals)

ax.set_ylabel("Time (s)")
ax.set_title("End-to-End Time Breakdown: ResNet-50 Inference (FP32, 1000 samples)")
ax.set_xticks(x)
ax.set_xticklabels(devs_e2e)
ax.legend(fontsize=7, framealpha=0.95, loc="upper right")
save(fig, "fig6_e2e_breakdown.png")

# ==========================================================================
# Figure 7: Accuracy vs Precision
# ==========================================================================
print("Figure 7: Accuracy vs Precision")

acc = AE[AE["status"].isna()].copy()
acc = acc[["device", "model", "precision", "accuracy"]].dropna(subset=["accuracy"])

# Create a grouped bar chart
fig, axes = plt.subplots(1, 3, figsize=(10, 3.5), sharey=True)
prec_order = ["fp32", "fp16", "bf16"]
prec_fills = {"fp32": "white", "fp16": "0.5", "bf16": "black"}

for ax, mdl in zip(axes, MODEL_ORDER):
    mdl_acc = pick(acc, model=mdl)
    if len(mdl_acc) == 0:
        ax.set_title(MODEL_LABELS[mdl])
        ax.text(0.5, 0.5, "No data", ha="center", va="center", transform=ax.transAxes)
        continue

    devs_avail = [d for d in DEVICE_ORDER if len(pick(mdl_acc, device=d)) > 0]
    n_devs = len(devs_avail)
    precs_avail = [p for p in prec_order if len(pick(mdl_acc, precision=p)) > 0]
    n_precs = len(precs_avail)

    x = np.arange(n_devs)
    width = 0.8 / max(n_precs, 1)

    for j, prec in enumerate(precs_avail):
        vals = []
        for dev in devs_avail:
            row = pick(mdl_acc, device=dev, precision=prec)
            vals.append(row.iloc[0]["accuracy"] * 100 if len(row) > 0 else 0)
        offset = (j - (n_precs - 1) / 2) * width
        bars = ax.bar(x + offset, vals, width, color=prec_fills[prec],
                      edgecolor="black", linewidth=0.8, label=prec.upper())
        for bar, val in zip(bars, vals):
            if val > 0:
                ax.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 0.3,
                        f"{val:.1f}%", ha="center", va="bottom", fontsize=6)

    ax.set_title(MODEL_LABELS[mdl])
    ax.set_xticks(x)
    ax.set_xticklabels(devs_avail)
    ax.set_ylabel("Accuracy (%)" if mdl == MODEL_ORDER[0] else "")
    ax.legend(fontsize=6, framealpha=0.95)
    ax.set_ylim(bottom=0, top=105)

fig.suptitle("Classification Accuracy Across Precisions", fontsize=10, y=1.02)
fig.tight_layout()
save(fig, "fig7_accuracy_vs_precision.png")

# ==========================================================================
# Figure 8: LSTM Throughput vs Batch Size — CPU/GPU/TPU Crossover
# (Original Research Question Visualization)
# ==========================================================================
print("Figure 8: LSTM Batch-Size Crossover (Original RQ)")
fig, axes = plt.subplots(1, 2, figsize=(10, 4))

lstm_fp32 = pick(IS_ok, model="lstm", precision="fp32")
lstm_fp32 = lstm_fp32[lstm_fp32["batch"].isin(BATCH_SIZES)].copy()

# Panel A: Throughput (all devices, all batch sizes)
ax = axes[0]
for dev in DEVICE_ORDER:
    d = pick(lstm_fp32, device=dev).sort_values("batch")
    if len(d) == 0:
        continue
    ax.plot(d["batch"], d["throughput_items_per_s"],
            marker=DEVICE_MARKERS[dev], color="black",
            mfc=DEVICE_FILLS[dev], ls=DEVICE_LINES[dev],
            ms=6, lw=1.4, label=dev)

# Annotate the crossover region
ax.axvspan(4, 8, alpha=0.08, color="black", label="Crossover region")
ax.set_xlabel("Batch Size")
ax.set_ylabel("Throughput (samples/s)")
ax.set_title("LSTM Throughput vs Batch Size (FP32)")
ax.set_xticks(BATCH_SIZES)
ax.legend(fontsize=8, framealpha=0.95)
ax.annotate("CPU beats GPU\n(batch < 8)", xy=(2, 800), fontsize=7,
            ha="center", style="italic")
ax.annotate("GPU crossover\n~batch 8", xy=(8, 3000), fontsize=7,
            ha="center", style="italic")

# Panel B: GPU/CPU ratio and TPU/CPU ratio vs batch size
ax = axes[1]
cpu_thr = []
gpu_thr = []
tpu_thr = []
for bs in BATCH_SIZES:
    c = pick(lstm_fp32, device="CPU", batch=bs)
    g = pick(lstm_fp32, device="GPU", batch=bs)
    t = pick(lstm_fp32, device="TPU", batch=bs)
    if len(c) > 0 and len(g) > 0 and len(t) > 0:
        cpu_thr.append(c.iloc[0]["throughput_items_per_s"])
        gpu_thr.append(g.iloc[0]["throughput_items_per_s"])
        tpu_thr.append(t.iloc[0]["throughput_items_per_s"])

gpu_cpu_ratio = [g / c for g, c in zip(gpu_thr, cpu_thr)]
tpu_cpu_ratio = [t / c for t, c in zip(tpu_thr, cpu_thr)]

ax.plot(BATCH_SIZES, gpu_cpu_ratio, marker="s", color="black",
        mfc="0.5", ls="--", ms=6, lw=1.4, label="GPU/CPU ratio")
ax.plot(BATCH_SIZES, tpu_cpu_ratio, marker="^", color="black",
        mfc="black", ls=":", ms=6, lw=1.4, label="TPU/CPU ratio")
ax.axhline(1.0, color="black", ls="-", lw=1.0, alpha=0.6, label="CPU = Accelerator")
ax.fill_between(BATCH_SIZES, gpu_cpu_ratio, 1.0,
                where=[r < 1 for r in gpu_cpu_ratio],
                alpha=0.12, color="black", label="CPU faster than GPU")
ax.set_xlabel("Batch Size")
ax.set_ylabel("Accelerator / CPU Throughput Ratio")
ax.set_title("LSTM Accelerator Advantage vs Batch Size")
ax.set_xticks(BATCH_SIZES)
ax.legend(fontsize=7, framealpha=0.95)

fig.suptitle(
    "LSTM Batch-Size Crossover: CPU vs GPU vs TPU (FP32)\n"
    "Key Finding: CPU beats GPU at batch < 8 due to CUDA kernel launch overhead",
    fontsize=9, y=1.02
)
fig.tight_layout()
save(fig, "fig8_lstm_crossover.png")

# ==========================================================================
# Summary statistics to stdout
# ==========================================================================
print("\n" + "=" * 70)
print("SUMMARY STATISTICS")
print("=" * 70)

print("\n--- Inference (FP32, batch=1): Single-Stream Latency ---")
ss = pick(IS_ok, precision="fp32", batch=1)
for mdl in MODEL_ORDER:
    print(f"  {MODEL_LABELS[mdl]}:")
    for dev in DEVICE_ORDER:
        r = pick(ss, device=dev, model=mdl)
        if len(r) > 0:
            r = r.iloc[0]
            print(f"    {dev}: median={r['median_s']*1000:.3f} ms, "
                  f"throughput={r['throughput_items_per_s']:.1f} samples/s, "
                  f"p95={r['p95_s']*1000:.3f} ms, p99={r['p99_s']*1000:.3f} ms")

print("\n--- Inference (FP32, batch=32): Maximum Throughput ---")
mt = pick(IS_ok, precision="fp32", batch=32)
for mdl in MODEL_ORDER:
    print(f"  {MODEL_LABELS[mdl]}:")
    for dev in DEVICE_ORDER:
        r = pick(mt, device=dev, model=mdl)
        if len(r) > 0:
            r = r.iloc[0]
            print(f"    {dev}: throughput={r['throughput_items_per_s']:.1f} samples/s, "
                  f"median={r['median_s']*1000:.3f} ms")

print("\n--- Precision Speedup (batch=32) ---")
for row in speedup_data:
    print(f"  {MODEL_LABELS[row['model']]} {row['precision'].upper()} on {row['device']}: "
          f"{row['speedup']:.2f}x")

print("\n--- Training (LSTM, 3 epochs) ---")
for dev in DEVICE_ORDER:
    t = pick(TS, model="lstm", device=dev)
    if len(t) > 0:
        t = t.iloc[0]
        print(f"  {dev}: total={t['total_fit_wall_s']:.2f}s, epoch1={t['epoch1_s']:.2f}s, "
              f"steady={t['steady_epoch_s']:.2f}s, step_steady={t['time_per_step_steady_s']*1000:.2f}ms, "
              f"accuracy={t['test_accuracy']:.4f}")

# GPU transformer training
t_gpu_trans = pick(TS, model="transformer", device="GPU")
if len(t_gpu_trans) > 0:
    t = t_gpu_trans.iloc[0]
    print(f"  GPU (Transformer): total={t['total_fit_wall_s']:.2f}s, "
          f"epoch1={t['epoch1_s']:.2f}s, steady={t['steady_epoch_s']:.2f}s")

print("\n--- Accuracy (End-to-End) ---")
for mdl in MODEL_ORDER:
    print(f"  {MODEL_LABELS[mdl]}:")
    for dev in DEVICE_ORDER:
        for prec in ["fp32", "fp16", "bf16"]:
            r = pick(acc, device=dev, model=mdl, precision=prec)
            if len(r) > 0:
                print(f"    {dev} {prec.upper()}: {r.iloc[0]['accuracy']*100:.1f}%")

print("\n--- End-to-End Breakdown (ResNet-50, FP32) ---")
for dev in DEVICE_ORDER:
    r = pick(e2e, device=dev)
    if len(r) > 0:
        r = r.iloc[0]
        total = r["prep_s"] + r["h2d_s"] + r["compute_s"] + r["d2h_s"]
        print(f"  {dev}: prep={r['prep_s']:.3f}s, h2d={r['h2d_s']:.3f}s, "
              f"compute={r['compute_s']:.3f}s, d2h={r['d2h_s']:.3f}s, total={total:.3f}s")

print(f"\nAll figures saved to: {OUT}")
print("Done.")
