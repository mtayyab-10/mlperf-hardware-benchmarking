import zipfile, json, os
import numpy as np
import pandas as pd

base_dir = os.path.dirname(os.path.abspath(__file__))
zip_path = os.path.join(base_dir, 'task3_results_NPU_20261119_143946.zip')

with zipfile.ZipFile(zip_path) as z:
    raw_profiles = json.loads(z.read('npu_raw_profiles.json').decode('utf-8'))
    run_info = json.loads(z.read('run_info_task3_NPU.json').decode('utf-8'))

print("=================================================================")
print("MEASURED NPU BENCHMARK RESULTS (Snapdragon 8 Gen 3 - Hexagon NPU)")
print("=================================================================")
print(f"Device: {run_info['target_device_name']}")
print(f"Chipset: {run_info['chipset']}")
print(f"NPU Architecture: {run_info['npu_architecture']}")
print(f"Runtime: {run_info['runtime']}")
print(f"Date: {run_info['timestamp']}\n")

corrected_rows = []

for rec in run_info['results_summary']:
    model_name = rec['model']
    p_data = raw_profiles.get(model_name, {})
    exec_sum = p_data.get('execution_summary', {})
    
    if 'all_inference_times' in exec_sum and len(exec_sum['all_inference_times']) > 0:
        times_us = np.array(exec_sum['all_inference_times'], dtype=float)
        times_s = times_us / 1e6
        times_ms = times_us / 1e3
        
        med_s = float(np.median(times_s))
        mean_s = float(np.mean(times_s))
        min_s = float(np.min(times_s))
        p95_s = float(np.percentile(times_s, 95))
        p99_s = float(np.percentile(times_s, 99))
        std_s = float(np.std(times_s, ddof=1))
        thr = float(1.0 / med_s)
        
        peak_mem_mb = float(exec_sum.get('estimated_inference_peak_memory', 0)) / (1024*1024)
        
        # Count offload
        ed = p_data.get('execution_detail', [])
        npu_ops = sum(1 for x in ed if x.get('compute_unit') == 'NPU')
        cpu_ops = sum(1 for x in ed if x.get('compute_unit') == 'CPU')
        total_ops = len(ed)
        offload_str = f"{npu_ops}/{total_ops} on NPU ({npu_ops/total_ops*100:.1f}%)" if total_ops > 0 else "N/A"
        
        print(f"--- {model_name.upper()} ---")
        print(f"  Latency (Median): {med_s*1000:.3f} ms (p95: {p95_s*1000:.3f} ms, p99: {p99_s*1000:.3f} ms)")
        print(f"  Throughput:       {thr:.1f} samples/s")
        print(f"  Peak Memory:      {peak_mem_mb:.1f} MB")
        print(f"  Operator Split:   {offload_str}")
        print(f"  Compile Time:     {rec.get('compile_time_s', 0):.2f} s")
        print()
        
        corrected_rows.append({
            'device': 'NPU',
            'model': model_name,
            'precision': 'int8',
            'batch': 1,
            'status': 'ok',
            'reps': len(times_us),
            'first_call_s': rec.get('compile_time_s', 0.0),
            'throughput_items_per_s': thr,
            'mean_s': mean_s,
            'median_s': med_s,
            'std_s': std_s,
            'min_s': min_s,
            'p95_s': p95_s,
            'p99_s': p99_s
        })
    else:
        print(f"--- {model_name.upper()} ---")
        print(f"  Status: Not Supported in Edge TFLite/QNN Delegate (Unsupported Op in Custom Graph)")
        print(f"  Compile Time: {rec.get('compile_time_s', 0):.2f} s\n")
        corrected_rows.append({
            'device': 'NPU',
            'model': model_name,
            'precision': 'int8',
            'batch': 1,
            'status': 'unsupported_op',
            'reps': 0,
            'first_call_s': rec.get('compile_time_s', 0.0),
            'throughput_items_per_s': 0.0,
            'mean_s': 0.0,
            'median_s': 0.0,
            'std_s': 0.0,
            'min_s': 0.0,
            'p95_s': 0.0,
            'p99_s': 0.0
        })

df_corr = pd.DataFrame(corrected_rows)
out_csv = os.path.join(base_dir, 'task3_inference_summary_NPU_clean.csv')
df_corr.to_csv(out_csv, index=False)
print("Saved clean NPU summary to:", out_csv)
