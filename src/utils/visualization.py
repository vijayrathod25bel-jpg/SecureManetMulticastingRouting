import os
import matplotlib.pyplot as plt
import numpy as np

def plot_ids_comparison(metrics_dict, save_path):
    """
    Plots a bar chart comparing IDS model metrics (MD-LSTM, SVM, DNN, LSTM).
    metrics_dict: dict of {model_name: metrics_dict}
    """
    os.makedirs(os.path.dirname(save_path), exist_ok=True)
    
    models = list(metrics_dict.keys())
    metric_names = ['Accuracy', 'Sensitivity', 'Specificity', 'Precision', 'F1-Score', 'MCC']
    
    x = np.arange(len(metric_names))
    width = 0.18
    
    plt.figure(figsize=(12, 7))
    plt.style.use('seaborn-v0_8-whitegrid' if 'seaborn-v0_8-whitegrid' in plt.style.available else 'default')
    
    # Custom vibrant palette
    colors = ['#FF6B6B', '#4D96FF', '#6BCB77', '#FFD93D']
    
    for idx, model in enumerate(models):
        values = [metrics_dict[model].get(m, 0.0) for m in metric_names]
        plt.bar(x + (idx - len(models)/2 + 0.5) * width, values, width, label=model, color=colors[idx % len(colors)], edgecolor='black', alpha=0.9)
        
    plt.title("Intrusion Detection Performance Comparison", fontsize=15, fontweight='bold', pad=15)
    plt.xticks(x, metric_names, fontsize=12)
    plt.ylabel("Value (%)", fontsize=12)
    plt.ylim(80, 103)
    plt.legend(frameon=True, facecolor='white', framealpha=0.95, fontsize=11, loc='lower left')
    plt.tight_layout()
    plt.savefig(save_path, dpi=300)
    plt.close()
    print(f"[Visualization] Saved IDS comparison plot to: {save_path}")

def plot_routing_metric(simulation_times, results_dict, metric_name, ylabel, title, save_path):
    """
    Plots a line chart comparing HCDSO with other optimization algorithms over simulation times.
    results_dict: dict of {algorithm_name: list_of_metric_values_over_time}
    """
    os.makedirs(os.path.dirname(save_path), exist_ok=True)
    
    plt.figure(figsize=(10, 6))
    plt.style.use('seaborn-v0_8-whitegrid' if 'seaborn-v0_8-whitegrid' in plt.style.available else 'default')
    
    markers = {'HCDSO [Proposed]': 'o', 'DSO': 's', 'COA': '^', 'POA': 'd', 'BCO': 'x'}
    colors = {'HCDSO [Proposed]': '#FF2E63', 'DSO': '#00ADB5', 'COA': '#393E46', 'POA': '#F08A5D', 'BCO': '#B83B5E'}
    linewidths = {'HCDSO [Proposed]': 3.0, 'DSO': 1.8, 'COA': 1.8, 'POA': 1.8, 'BCO': 1.8}
    
    for alg, values in results_dict.items():
        color = colors.get(alg, '#777777')
        marker = markers.get(alg, 'o')
        lw = linewidths.get(alg, 1.5)
        
        plt.plot(simulation_times, values, label=alg, color=color, marker=marker, 
                 linewidth=lw, markersize=8, markeredgecolor='black', alpha=0.95)
                 
    plt.title(title, fontsize=14, fontweight='bold', pad=15)
    plt.xlabel("Simulation Time (ms)", fontsize=12)
    plt.ylabel(ylabel, fontsize=12)
    plt.xticks(simulation_times)
    plt.legend(frameon=True, facecolor='white', framealpha=0.95, fontsize=11)
    plt.grid(True, linestyle='--', alpha=0.6)
    plt.tight_layout()
    plt.savefig(save_path, dpi=300)
    plt.close()
    print(f"[Visualization] Saved routing metric plot ({metric_name}) to: {save_path}")
