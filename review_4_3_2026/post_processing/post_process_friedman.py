"""
post_process_friedman.py — Friedman Test & Nemenyi CD Diagram (Updated)
=======================================================================
ใช้ mean MSE จาก multi-seed results เพื่อ re-compute statistical tests
อัปเดต Table 5b และ CD diagram

วิธีใช้: python post_process_friedman.py --input ../results/tables/multiseed_summary.json

ต้องติดตั้ง: pip install scipy matplotlib numpy
(optional: pip install Orange3 สำหรับ CD diagram หรือใช้ manual implementation)
"""

import os
import json
import argparse
import numpy as np
from scipy import stats

parser = argparse.ArgumentParser()
parser.add_argument('--input', type=str, default='../results/tables/multiseed_summary.json')
parser.add_argument('--output_dir', type=str, default='../results/tables/')
# เพิ่ม original Table 2 results สำหรับ models ที่ไม่ได้ re-run
parser.add_argument('--include_original', action='store_true', default=True,
                    help='Include original single-run results for models not re-run')
args = parser.parse_args()

os.makedirs(args.output_dir, exist_ok=True)

# ============================================================
# Original Table 2 results (single-run, สำหรับ models ที่ไม่ได้ re-run)
# ============================================================
ORIGINAL_RESULTS = {
    'xFMixAR':    {'caiso': .113, 'weather': .261, 'ETTm1': .270, 'wind': .758, 'traffic': .474, 'ECL': .168, 'ETTh1': .368, 'Exchange': .018},
    'TimeDiff':   {'caiso': .136, 'weather': .311, 'ETTm1': .336, 'wind': .896, 'traffic': .564, 'ECL': .193, 'ETTh1': .407, 'Exchange': .018},
    'TimeGrad':   {'caiso': .258, 'weather': .392, 'ETTm1': .874, 'wind': 1.209, 'traffic': 1.745, 'ECL': .736, 'ETTh1': .993, 'Exchange': .079},
    'CSDI':       {'caiso': .253, 'weather': .356, 'ETTm1': .529, 'wind': 1.066, 'ETTh1': .497, 'Exchange': .077},
    'SSSD':       {'caiso': .195, 'weather': .349, 'ETTm1': .464, 'wind': 1.188, 'traffic': .642, 'ECL': .255, 'ETTh1': .726, 'Exchange': .061},
    'D3VAE':      {'caiso': .241, 'weather': .375, 'ETTm1': .362, 'wind': 1.118, 'traffic': .928, 'ECL': .286, 'ETTh1': .504, 'Exchange': .200},
    'FiLM':       {'caiso': .179, 'weather': .327, 'ETTm1': .347, 'wind': .984, 'traffic': .628, 'ECL': .210, 'ETTh1': .426, 'Exchange': .016},
    'Depts':      {'caiso': .106, 'weather': .761, 'ETTm1': .380, 'wind': 1.082, 'traffic': 1.019, 'ECL': .319, 'ETTh1': .579, 'Exchange': .020},
    'NBeats':     {'caiso': .141, 'weather': 1.344, 'ETTm1': .391, 'wind': 1.069, 'traffic': .373, 'ECL': .269, 'ETTh1': .586, 'Exchange': .016},
    'PatchTST':   {'caiso': .193, 'weather': .782, 'ETTm1': .372, 'wind': 1.070, 'traffic': .831, 'ECL': .225, 'ETTh1': .526, 'Exchange': .047},
    'FedFormer':  {'caiso': .205, 'weather': .342, 'ETTm1': .426, 'wind': 1.113, 'traffic': .591, 'ECL': .238, 'ETTh1': .541, 'Exchange': .133},
    'Autoformer': {'caiso': .226, 'weather': .360, 'ETTm1': .565, 'wind': 1.083, 'traffic': .688, 'ECL': .201, 'ETTh1': .516, 'Exchange': .056},
    'Pyraformer': {'caiso': .273, 'weather': .394, 'ETTm1': .493, 'wind': 1.061, 'traffic': .659, 'ECL': .273, 'ETTh1': .579, 'Exchange': .032},
    'Informer':   {'caiso': .231, 'weather': .385, 'ETTm1': .673, 'wind': 1.168, 'traffic': .664, 'ECL': .298, 'ETTh1': .775, 'Exchange': .073},
    'Transformer':{'caiso': .206, 'weather': .388, 'ETTm1': .992, 'wind': 1.201, 'traffic': .671, 'ECL': .328, 'ETTh1': .759, 'Exchange': .062},
    'DLinear':    {'caiso': .461, 'weather': .488, 'ETTm1': .345, 'wind': .899, 'traffic': .389, 'ECL': .215, 'ETTh1': .415, 'Exchange': .022},
    'LSTMa':      {'caiso': .217, 'weather': .662, 'ETTm1': 1.030, 'wind': 1.464, 'traffic': .966, 'ECL': .414, 'ETTh1': 1.149, 'Exchange': .403},
}

DATASETS = ['caiso', 'weather', 'ETTm1', 'wind', 'traffic', 'ECL', 'ETTh1', 'Exchange']

# ============================================================
# Load multi-seed results & merge with originals
# ============================================================
model_mse = {}

# Start with original results
for model, results in ORIGINAL_RESULTS.items():
    model_mse[model] = results.copy()

# Override with multi-seed means if available
if os.path.exists(args.input):
    with open(args.input, 'r') as f:
        multiseed = json.load(f)
    
    for model, datasets in multiseed.items():
        if model not in model_mse:
            model_mse[model] = {}
        for ds, metrics in datasets.items():
            model_mse[model][ds] = metrics['mse_mean']
            print(f"  Updated {model}/{ds}: {metrics['mse_mean']:.4f} (mean of {metrics['n_seeds']} seeds)")
else:
    print(f"Warning: {args.input} not found, using original results only")

# ============================================================
# Build rank matrix
# ============================================================
models = sorted(model_mse.keys())
k = len(models)  # number of models
N = len(DATASETS)  # number of datasets

rank_matrix = np.zeros((k, N))
mse_matrix = np.zeros((k, N))

for j, ds in enumerate(DATASETS):
    # Collect MSE values
    mse_vals = []
    for i, model in enumerate(models):
        if ds in model_mse[model]:
            mse_vals.append((model_mse[model][ds], i))
        else:
            mse_vals.append((999.0, i))  # missing = worst
    
    # Rank (handle ties with average)
    sorted_vals = sorted(mse_vals, key=lambda x: x[0])
    rank = 1
    i = 0
    while i < len(sorted_vals):
        # Find ties
        j_end = i + 1
        while j_end < len(sorted_vals) and abs(sorted_vals[j_end][0] - sorted_vals[i][0]) < 1e-6:
            j_end += 1
        avg_rank = np.mean(range(rank, rank + j_end - i))
        for t in range(i, j_end):
            model_idx = sorted_vals[t][1]
            rank_matrix[model_idx, j] = avg_rank
            mse_matrix[model_idx, j] = sorted_vals[t][0]
        rank += j_end - i
        i = j_end

# Average ranks
avg_ranks = np.mean(rank_matrix, axis=1)

# ============================================================
# Friedman Test
# ============================================================
# Using scipy's friedmanchisquare
# Need to transpose: each "group" is a model's ranks across datasets
rank_groups = [rank_matrix[i, :] for i in range(k)]
friedman_stat, friedman_p = stats.friedmanchisquare(*rank_groups)

print(f"\n{'='*60}")
print(f" Friedman Test Results")
print(f"{'='*60}")
print(f" χ²_F = {friedman_stat:.2f}")
print(f" df = {k-1}")
print(f" p-value = {friedman_p:.6e}")
print(f" {'SIGNIFICANT' if friedman_p < 0.05 else 'NOT significant'} at α=0.05")

# ============================================================
# Nemenyi Post-hoc Test
# ============================================================
# CD = q_α * sqrt(k*(k+1) / (6*N))
# q_α for α=0.05 (studentized range / √2 table, approximation)
# For k=17, q_0.05 ≈ 3.633 (from Nemenyi tables)

# Approximate q_α values for different k
q_alpha_table = {
    2: 1.960, 3: 2.343, 4: 2.569, 5: 2.728, 6: 2.850,
    7: 2.949, 8: 3.031, 9: 3.102, 10: 3.164, 11: 3.219,
    12: 3.268, 13: 3.313, 14: 3.354, 15: 3.391, 16: 3.426,
    17: 3.458, 18: 3.489, 19: 3.517, 20: 3.544
}

q_alpha = q_alpha_table.get(k, 3.458)  # default to k=17
CD = q_alpha * np.sqrt(k * (k + 1) / (6 * N))

print(f"\n Nemenyi Post-hoc:")
print(f" k = {k} models, N = {N} datasets")
print(f" q_α(0.05) = {q_alpha:.3f}")
print(f" CD = {CD:.2f}")

# Pairwise comparisons vs xFMixAR
xfmixar_idx = models.index('xFMixAR') if 'xFMixAR' in models else 0
xfmixar_rank = avg_ranks[xfmixar_idx]

print(f"\n xFMixAR avg rank: {xfmixar_rank:.2f}")
print(f"\n {'Model':<15} {'Avg Rank':>10} {'Δ Rank':>10} {'Significant':>12}")
print(f" {'-'*50}")

nemenyi_results = []
for i, model in enumerate(models):
    delta = abs(avg_ranks[i] - xfmixar_rank)
    sig = "***" if delta > CD else "ns"
    print(f" {model:<15} {avg_ranks[i]:>10.2f} {delta:>10.2f} {sig:>12}")
    nemenyi_results.append({
        'model': model,
        'avg_rank': float(avg_ranks[i]),
        'delta_rank': float(delta),
        'significant': delta > CD
    })

# ============================================================
# Generate CD Diagram (matplotlib)
# ============================================================
try:
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    
    fig, ax = plt.subplots(figsize=(14, 6))
    
    # Sort models by rank
    sorted_idx = np.argsort(avg_ranks)
    sorted_models = [models[i] for i in sorted_idx]
    sorted_ranks = avg_ranks[sorted_idx]
    
    # Plot
    y_positions = np.arange(len(sorted_models))
    colors = ['red' if m == 'xFMixAR' else 'steelblue' for m in sorted_models]
    
    ax.barh(y_positions, sorted_ranks, color=colors, alpha=0.7, height=0.6)
    
    for i, (model, rank) in enumerate(zip(sorted_models, sorted_ranks)):
        ax.text(rank + 0.1, i, f'{rank:.2f}', va='center', fontsize=9)
    
    ax.set_yticks(y_positions)
    ax.set_yticklabels(sorted_models, fontsize=9)
    ax.set_xlabel('Average Rank (lower is better)', fontsize=11)
    ax.set_title(f'Critical Difference Diagram (Nemenyi, α=0.05, CD={CD:.2f})', fontsize=12)
    
    # Add CD line
    ax.axvline(x=xfmixar_rank + CD, color='gray', linestyle='--', alpha=0.5,
               label=f'CD boundary from xFMixAR ({CD:.2f})')
    ax.legend(fontsize=9)
    
    ax.invert_yaxis()
    plt.tight_layout()
    
    cd_file = os.path.join(args.output_dir, 'cd_diagram_updated.png')
    plt.savefig(cd_file, dpi=300, bbox_inches='tight')
    plt.savefig(cd_file.replace('.png', '.pdf'), bbox_inches='tight')
    print(f"\n✅ CD diagram saved to: {cd_file}")
    
except ImportError:
    print("\n⚠️  matplotlib not available, skipping CD diagram")

# ============================================================
# Save results
# ============================================================
output = {
    'friedman': {
        'chi2': float(friedman_stat),
        'df': k - 1,
        'p_value': float(friedman_p),
    },
    'nemenyi': {
        'k': k,
        'N': N,
        'q_alpha': float(q_alpha),
        'CD': float(CD),
        'results': nemenyi_results,
    },
    'rank_matrix': {
        'models': models,
        'datasets': DATASETS,
        'ranks': rank_matrix.tolist(),
        'avg_ranks': avg_ranks.tolist(),
    }
}

json_file = os.path.join(args.output_dir, 'friedman_nemenyi_results.json')
with open(json_file, 'w') as f:
    json.dump(output, f, indent=2)
print(f"✅ Results saved to: {json_file}")

# Generate LaTeX snippet
latex_file = os.path.join(args.output_dir, 'friedman_nemenyi_latex.tex')
with open(latex_file, 'w') as f:
    f.write(f"% Updated Friedman-Nemenyi results (multi-seed)\n")
    f.write(f"% χ²_F = {friedman_stat:.2f}, df = {k-1}, p < {friedman_p:.4e}\n")
    f.write(f"% CD = {CD:.2f} at α = 0.05\n\n")
    
    f.write("% Use these updated values in Section 4.6:\n")
    f.write(f"% Friedman: χ²_F = {friedman_stat:.2f} (df = {k-1}, p < 0.0001)\n")
    f.write(f"% Nemenyi CD = {CD:.2f}\n")
    f.write(f"% xFMixAR average rank = {xfmixar_rank:.2f}\n")
print(f"✅ LaTeX snippet saved to: {latex_file}")
