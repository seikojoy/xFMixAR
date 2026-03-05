"""
post_process_per_horizon.py — Generate Per-Horizon Error Propagation Plots
==========================================================================
สร้าง Figure แสดง MSE ต่อ timestep สำหรับ Section 3.5 ใน paper

วิธีใช้: python post_process_per_horizon.py --input_dir ../results/per_horizon/
"""

import os
import json
import argparse
import numpy as np

parser = argparse.ArgumentParser()
parser.add_argument('--input_dir', type=str, default='../results/per_horizon/')
parser.add_argument('--output_dir', type=str, default='../results/figures/')
args = parser.parse_args()

os.makedirs(args.output_dir, exist_ok=True)

# ============================================================
# Load per-horizon results
# ============================================================
results = {}  # {dataset: {model: per_step_mse}}

for fname in os.listdir(args.input_dir):
    if fname.endswith('.json'):
        with open(os.path.join(args.input_dir, fname), 'r') as f:
            data = json.load(f)
        
        model = data['model']
        dataset = data['dataset']
        
        if dataset not in results:
            results[dataset] = {}
        results[dataset][model] = {
            'per_step_mse': np.array(data['per_step_mse']),
            'overall_mse': data['overall_mse'],
            'error_growth_ratio': data['error_growth_ratio'],
        }

if not results:
    print("⚠️  No per-horizon results found. Run 04_per_horizon_eval.sh first.")
    exit(0)

# ============================================================
# Generate plots
# ============================================================
try:
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    
    # Color scheme
    model_colors = {
        'DDPM': '#E74C3C',       # xFMixAR = red
        'xFMixAR': '#E74C3C',
        'TimeDiff': '#3498DB',
        'DLinear': '#2ECC71',
        'PatchTST': '#9B59B6',
        'Transformer': '#F39C12',
        'LSTM': '#95A5A6',
    }
    model_labels = {
        'DDPM': 'xFMixAR (Ours)',
    }
    
    for dataset, models_data in results.items():
        fig, axes = plt.subplots(1, 2, figsize=(14, 5))
        
        # === Plot 1: Per-step MSE ===
        ax1 = axes[0]
        for model, data in sorted(models_data.items()):
            steps = np.arange(1, len(data['per_step_mse']) + 1)
            label = model_labels.get(model, model)
            color = model_colors.get(model, 'gray')
            ax1.plot(steps, data['per_step_mse'], label=label, color=color, linewidth=2)
        
        ax1.set_xlabel('Forecast Horizon Step (t)', fontsize=12)
        ax1.set_ylabel('MSE', fontsize=12)
        ax1.set_title(f'Per-Step MSE — {dataset}', fontsize=13)
        ax1.legend(fontsize=10)
        ax1.grid(True, alpha=0.3)
        
        # === Plot 2: Normalized error growth ===
        ax2 = axes[1]
        for model, data in sorted(models_data.items()):
            steps = np.arange(1, len(data['per_step_mse']) + 1)
            # Normalize: MSE(t) / MSE(1)
            normalized = data['per_step_mse'] / data['per_step_mse'][0]
            label = model_labels.get(model, model)
            color = model_colors.get(model, 'gray')
            ax2.plot(steps, normalized, label=label, color=color, linewidth=2)
        
        ax2.set_xlabel('Forecast Horizon Step (t)', fontsize=12)
        ax2.set_ylabel('Normalized MSE (MSE(t) / MSE(1))', fontsize=12)
        ax2.set_title(f'Error Growth Rate — {dataset}', fontsize=13)
        ax2.legend(fontsize=10)
        ax2.grid(True, alpha=0.3)
        ax2.axhline(y=1.0, color='gray', linestyle='--', alpha=0.5)
        
        plt.tight_layout()
        
        # Save
        fig_file = os.path.join(args.output_dir, f'per_horizon_{dataset}.png')
        plt.savefig(fig_file, dpi=300, bbox_inches='tight')
        plt.savefig(fig_file.replace('.png', '.pdf'), bbox_inches='tight')
        plt.close()
        
        print(f"✅ {dataset}: saved to {fig_file}")
        
        # Print error growth summary
        print(f"   Error Growth Ratios (step_H / step_1):")
        for model, data in sorted(models_data.items()):
            label = model_labels.get(model, model)
            print(f"     {label}: {data['error_growth_ratio']:.2f}x")
    
    # ============================================================
    # Combined figure (all datasets in one)
    # ============================================================
    n_datasets = len(results)
    if n_datasets > 1:
        fig, axes = plt.subplots(1, n_datasets, figsize=(6 * n_datasets, 5))
        if n_datasets == 1:
            axes = [axes]
        
        for idx, (dataset, models_data) in enumerate(sorted(results.items())):
            ax = axes[idx]
            for model, data in sorted(models_data.items()):
                steps = np.arange(1, len(data['per_step_mse']) + 1)
                label = model_labels.get(model, model)
                color = model_colors.get(model, 'gray')
                ax.plot(steps, data['per_step_mse'], label=label, color=color, linewidth=2)
            
            ax.set_xlabel('Horizon Step', fontsize=11)
            ax.set_ylabel('MSE', fontsize=11)
            ax.set_title(dataset, fontsize=12)
            ax.legend(fontsize=9)
            ax.grid(True, alpha=0.3)
        
        plt.suptitle('Per-Step Error Propagation Analysis', fontsize=14, y=1.02)
        plt.tight_layout()
        
        combined_file = os.path.join(args.output_dir, 'per_horizon_combined.png')
        plt.savefig(combined_file, dpi=300, bbox_inches='tight')
        plt.savefig(combined_file.replace('.png', '.pdf'), bbox_inches='tight')
        plt.close()
        print(f"\n✅ Combined figure: {combined_file}")

except ImportError:
    print("⚠️  matplotlib not available. Install: pip install matplotlib")

# ============================================================
# Generate LaTeX table for error growth
# ============================================================
print(f"\n{'='*60}")
print(" Error Growth Summary (for paper text)")
print(f"{'='*60}")

latex_lines = []
latex_lines.append("\\begin{table}[h]")
latex_lines.append("\\caption{Error propagation analysis: MSE growth ratio (MSE at step $H$ / MSE at step 1).}")
latex_lines.append("\\label{tab:error_propagation}")
latex_lines.append("\\centering")
latex_lines.append("\\small")

all_models = set()
for ds in results.values():
    all_models.update(ds.keys())
all_models = sorted(all_models)

header = "\\textbf{Model}"
for ds in sorted(results.keys()):
    header += f" & \\textbf{{{ds}}}"

latex_lines.append(f"\\begin{{tabular}}{{l{'c' * len(results)}}}")
latex_lines.append("\\toprule")
latex_lines.append(header + " \\\\")
latex_lines.append("\\midrule")

for model in all_models:
    label = model_labels.get(model, model)
    row = label
    for ds in sorted(results.keys()):
        if model in results[ds]:
            ratio = results[ds][model]['error_growth_ratio']
            row += f" & {ratio:.2f}$\\times$"
        else:
            row += " & --"
    row += " \\\\"
    latex_lines.append(row)

latex_lines.append("\\bottomrule")
latex_lines.append("\\end{tabular}")
latex_lines.append("\\end{table}")

latex_output = '\n'.join(latex_lines)
latex_file = os.path.join(args.output_dir, 'table_error_propagation.tex')
with open(latex_file, 'w') as f:
    f.write(latex_output)
print(f"\n✅ LaTeX table saved to: {latex_file}")
