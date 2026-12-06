import os
import time
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from scipy.stats import ttest_ind
from sklearn.decomposition import PCA
from sklearn.preprocessing import StandardScaler
from matplotlib.patches import Circle, PathPatch
from matplotlib.path import Path
from src.preprocessing import load_and_preprocess_data
from src.fitness import FeatureSelectionFitness
from src.baseline import run_baseline
from src.optimizers.pso import BPSO
from src.optimizers.gwo import BGWO

def perform_eda(X, y, feature_names, save_dir):
    """Exploratory Data Analysis: PCA and Welch's t-test for statistical gene significance."""
    print("[+] Executing Pre-AI Exploratory Data Analysis (EDA)...")
    scaler = StandardScaler()
    X_scaled = scaler.fit_transform(X)
    pca = PCA(n_components=2, random_state=63)
    X_pca = pca.fit_transform(X_scaled)
    
    plt.figure(figsize=(8, 6))
    plt.scatter(X_pca[y == 0, 0], X_pca[y == 0, 1], c='blue', label='ALL (Class 0)', alpha=0.7)
    plt.scatter(X_pca[y == 1, 0], X_pca[y == 1, 1], c='red', label='AML (Class 1)', alpha=0.7)
    plt.title('PCA Projection of Raw Data (7129 Features)', fontweight='bold')
    plt.xlabel(f'First Principal Component ({pca.explained_variance_ratio_[0]*100:.1f}% Var)')
    plt.ylabel(f'Second Principal Component ({pca.explained_variance_ratio_[1]*100:.1f}% Var)')
    plt.legend()
    plt.grid(True, linestyle='--', alpha=0.5)
    plt.tight_layout()
    plt.savefig(os.path.join(save_dir, '0_pca_raw_data.png'), dpi=300)
    plt.close()

    p_values = np.zeros(X.shape[1])
    t_stats = np.zeros(X.shape[1])
    for i in range(X.shape[1]):
        group_ALL = X[y == 0, i]
        group_AML = X[y == 1, i]
        t_stat, p_val = ttest_ind(group_ALL, group_AML, equal_var=False)
        p_values[i] = p_val if not np.isnan(p_val) else 1.0
        t_stats[i] = abs(t_stat) if not np.isnan(t_stat) else 0.0
        
    top_10_idx = np.argsort(p_values)[:10]
    print("    -> Top 10 genes in raw dataset with highest statistical significance (Welch's t-test):")
    for idx in top_10_idx:
        print(f"       {feature_names[idx]}: p-value = {p_values[idx]:.2e} (|t| = {t_stats[idx]:.2f})")
        
    return p_values, t_stats

def plot_pca_before_after(X, y, consensus_mask, save_dir):
    """Generates a side-by-side PCA comparison: Raw 7129 Genes vs. Consensus Golden Biomarkers."""
    selected_indices = np.where(consensus_mask == 1)[0]
    if len(selected_indices) < 2:
        return

    scaler_raw = StandardScaler()
    X_raw_scaled = scaler_raw.fit_transform(X)
    pca_raw = PCA(n_components=2, random_state=63)
    X_pca_raw = pca_raw.fit_transform(X_raw_scaled)

    scaler_sel = StandardScaler()
    X_sel_scaled = scaler_sel.fit_transform(X[:, selected_indices])
    pca_sel = PCA(n_components=2, random_state=63)
    X_pca_sel = pca_sel.fit_transform(X_sel_scaled)

    fig, axes = plt.subplots(1, 2, figsize=(13, 5.5))

    # Left: Raw Data
    axes[0].scatter(X_pca_raw[y == 0, 0], X_pca_raw[y == 0, 1], c='#1f77b4', label='ALL (Class 0)', alpha=0.75, edgecolors='k', s=50)
    axes[0].scatter(X_pca_raw[y == 1, 0], X_pca_raw[y == 1, 1], c='#d62728', label='AML (Class 1)', alpha=0.75, edgecolors='k', s=50)
    axes[0].set_title('Before Selection: Raw Data (7129 Genes)', fontweight='bold', fontsize=12)
    axes[0].set_xlabel(f'PC1 ({pca_raw.explained_variance_ratio_[0]*100:.1f}% Variance)')
    axes[0].set_ylabel(f'PC2 ({pca_raw.explained_variance_ratio_[1]*100:.1f}% Variance)')
    axes[0].legend()
    axes[0].grid(True, linestyle='--', alpha=0.5)

    # Right: Selected Consensus Golden Biomarkers
    axes[1].scatter(X_pca_sel[y == 0, 0], X_pca_sel[y == 0, 1], c='#1f77b4', label='ALL (Class 0)', alpha=0.75, edgecolors='k', s=50)
    axes[1].scatter(X_pca_sel[y == 1, 0], X_pca_sel[y == 1, 1], c='#d62728', label='AML (Class 1)', alpha=0.75, edgecolors='k', s=50)
    axes[1].set_title(f'After Selection: Consensus Biomarkers ({len(selected_indices)} Genes)', fontweight='bold', fontsize=12)
    axes[1].set_xlabel(f'PC1 ({pca_sel.explained_variance_ratio_[0]*100:.1f}% Variance)')
    axes[1].set_ylabel(f'PC2 ({pca_sel.explained_variance_ratio_[1]*100:.1f}% Variance)')
    axes[1].legend()
    axes[1].grid(True, linestyle='--', alpha=0.5)

    plt.tight_layout()
    plt.savefig(os.path.join(save_dir, '0_pca_comparison.png'), dpi=300)
    plt.close()

def plot_convergence(bpso_curve, bgwo_curve, save_dir):
    """Generates the convergence curve (Line Plot)."""
    plt.figure(figsize=(10, 6))
    plt.plot(bpso_curve, label='V-Shaped BPSO', linewidth=2, marker='o', markevery=max(1, len(bpso_curve)//10))
    plt.plot(bgwo_curve, label='Shifted-Sigmoid BGWO', linewidth=2, marker='s', markevery=max(1, len(bgwo_curve)//10))
    plt.title('Convergence Curves: V-Shaped BPSO vs Shifted-Sigmoid BGWO', fontsize=14, fontweight='bold')
    plt.xlabel('Iteration', fontsize=12)
    plt.ylabel('Best Fitness Score (Lower is Better)', fontsize=12)
    plt.grid(True, linestyle='--', alpha=0.7)
    plt.legend(fontsize=12)
    plt.tight_layout()
    plt.savefig(os.path.join(save_dir, '1_convergence_curve.png'), dpi=300)
    plt.close()

def plot_performance_comparison(baseline_f1, bpso_f1, bgwo_f1, consensus_f1, save_dir):
    """Generates a Bar Chart comparing F1-Scores before and after optimization."""
    labels = ['Baseline\n(7129 Genes)', 'V-Shaped BPSO', 'S-Sigmoid BGWO', 'Consensus\nBiomarkers']
    scores = [baseline_f1, bpso_f1, bgwo_f1, consensus_f1]
    colors = ['#d3d5d6', '#2eb41f', '#760eff', '#f59e0b']
    plt.figure(figsize=(9.5, 6))
    bars = plt.bar(labels, scores, color=colors, width=0.55, edgecolor='#2b2b2b')
    plt.title('Classification Performance (F1-Score)', fontsize=14, fontweight='bold')
    plt.ylabel('F1-Score (10-Fold CV)', fontsize=12)
    plt.ylim(0, 1.12)
    plt.grid(axis='y', linestyle='--', alpha=0.7)
    for bar in bars:
        yval = bar.get_height()
        plt.text(bar.get_x() + bar.get_width()/2, yval + 0.02, f'{yval:.4f}', ha='center', va='bottom', fontweight='bold')
    plt.tight_layout()
    plt.savefig(os.path.join(save_dir, '2_f1_score_comparison.png'), dpi=300)
    plt.close()

def plot_feature_reduction(total_features, bpso_feat, bgwo_feat, consensus_feat, save_dir):
    """Generates a Bar Chart showing how many features were eliminated."""
    labels = ['Original Data', 'BPSO Selected', 'BGWO Selected', 'Consensus\n(Golden Genes)']
    counts = [total_features, bpso_feat, bgwo_feat, consensus_feat]
    colors = ['#d3d5d6', '#2eb41f', '#760eff', '#f59e0b']
    plt.figure(figsize=(9.5, 6))
    bars = plt.bar(labels, counts, color=colors, width=0.55, edgecolor='#2b2b2b')
    plt.title('Dimensionality Reduction (Selected Genes)', fontsize=14, fontweight='bold')
    plt.ylabel('Number of Features (Genes)', fontsize=12)
    plt.ylim(0, total_features * 1.12)
    plt.grid(axis='y', linestyle='--', alpha=0.7)
    for bar in bars:
        yval = bar.get_height()
        pct = (yval / total_features) * 100
        plt.text(bar.get_x() + bar.get_width()/2, yval + 120, f'{int(yval)} ({pct:.1f}%)', ha='center', va='bottom', fontweight='bold')
    plt.tight_layout()
    plt.savefig(os.path.join(save_dir, '3_feature_reduction.png'), dpi=300)
    plt.close()

def plot_advanced_metrics(baseline_dict, bpso_dict, bgwo_dict, consensus_dict, save_dir):
    """Plots genuine 10-Fold CV Accuracy, F1-Score, and MCC for Baseline, BPSO, BGWO, and Consensus."""
    labels = ['Accuracy', 'F1-Score', 'MCC (Class Balance)']
    
    baseline_scores = [baseline_dict['accuracy'], baseline_dict['f1'], baseline_dict['mcc']]
    bpso_scores = [bpso_dict['accuracy'], bpso_dict['f1'], bpso_dict['mcc']]
    bgwo_scores = [bgwo_dict['accuracy'], bgwo_dict['f1'], bgwo_dict['mcc']]
    consensus_scores = [consensus_dict['accuracy'], consensus_dict['f1'], consensus_dict['mcc']]
    
    x = np.arange(len(labels))
    width = 0.20

    colors = ['#8e959e', '#D0D31A', '#2647ce', '#f59e0b']

    fig, ax = plt.subplots(figsize=(10.5, 6))
    
    ax.bar(x - 1.5*width, baseline_scores, width, label='Baseline KNN (7129)', color=colors[0], edgecolor='#2b2b2b')
    ax.bar(x - 0.5*width, bpso_scores, width, label=f"V-Shaped BPSO ({bpso_dict['features']})", color=colors[1], edgecolor='#2b2b2b')
    ax.bar(x + 0.5*width, bgwo_scores, width, label=f"S-Sigmoid BGWO ({bgwo_dict['features']})", color=colors[2], edgecolor='#2b2b2b')
    ax.bar(x + 1.5*width, consensus_scores, width, label=f"Consensus ({consensus_dict['features']})", color=colors[3], edgecolor='#2b2b2b')

    ax.set_ylabel('Scores (10-Fold CV)', fontsize=11)
    ax.set_title('Classification & Medical Metric (MCC) Comparison', fontsize=13, fontweight='bold')
    ax.set_xticks(x)
    ax.set_xticklabels(labels, fontweight='bold')
    ax.legend(loc='lower right')
    ax.set_ylim(0, 1.15)
    ax.grid(axis='y', linestyle='--', alpha=0.7)
    
    for bars in ax.containers:
        ax.bar_label(bars, fmt='%.3f', padding=3, fontsize=8.5, fontweight='bold', color='#1a1a1a')
    
    plt.tight_layout()
    plt.savefig(os.path.join(save_dir, '4_medical_metric_comparison.png'), dpi=300)
    plt.close()

def plot_execution_time(baseline_time, bpso_time, bgwo_time, save_dir):
    """Generates a Lollipop Chart comparing Baseline, BPSO, and BGWO execution times."""
    labels = ['Baseline (KNN)', 'V-Shaped BPSO', 'S-Sigmoid BGWO']
    times = [baseline_time, bpso_time, bgwo_time]
    colors = ['#8e959e', '#e06d53', '#4982d7']

    y_pos = np.arange(len(labels))

    plt.figure(figsize=(8.5, 5))
    for i in range(len(labels)):
        plt.plot([0, times[i]], [y_pos[i], y_pos[i]], color=colors[i], linewidth=2.5, alpha=0.85)
        plt.scatter(times[i], y_pos[i], color=colors[i], s=140, zorder=3)
        plt.text(times[i] + (max(times) * 0.02), y_pos[i], f'{times[i]:.2f}s',
                 va='center', ha='left', fontweight='bold', color='#222222')

    plt.yticks(y_pos, labels)
    plt.xlabel('Execution Time (seconds)', fontsize=11)
    plt.title('Execution Time Comparison (Baseline vs. Optimizers)', fontsize=13, fontweight='bold')
    plt.xlim(0, max(times) * 1.18 if max(times) > 0 else 1.0)
    plt.grid(axis='x', linestyle='--', alpha=0.7)

    plt.tight_layout()
    plt.savefig(os.path.join(save_dir, '5_execution_time.png'), dpi=300)
    plt.close()

def plot_feature_consensus(bpso_pos, bgwo_pos, save_dir):
    """Generates a clean 2-set Venn diagram with a true lens-shaped overlap."""
    bpso_only = int(np.sum((bpso_pos == 1) & (bgwo_pos == 0)))
    bgwo_only = int(np.sum((bpso_pos == 0) & (bgwo_pos == 1)))
    consensus = int(np.sum((bpso_pos == 1) & (bgwo_pos == 1)))

    yellow_col = "#DCDE44"
    blue_col = "#5372e8"
    green_col = "#32b42b"

    r = 1.15
    d = 0.55

    fig, ax = plt.subplots(figsize=(8.8, 5.6))
    ax.set_aspect("equal")
    ax.axis("off")

    c_left = Circle((-d, 0), r, facecolor=yellow_col, edgecolor="#2b2b2b", linewidth=1.6, alpha=0.95, zorder=1)
    c_right = Circle((d, 0), r, facecolor=blue_col, edgecolor="#2b2b2b", linewidth=1.6, alpha=0.95, zorder=2)
    ax.add_patch(c_left)
    ax.add_patch(c_right)

    y_max = np.sqrt(max(r**2 - d**2, 0.0))
    angles = np.linspace(-np.arcsin(y_max / r), np.arcsin(y_max / r), 200)

    arc_right_x = -d + r * np.cos(angles)
    arc_right_y = r * np.sin(angles)

    arc_left_x = d - r * np.cos(angles[::-1])
    arc_left_y = r * np.sin(angles[::-1])

    lens_x = np.concatenate([arc_right_x, arc_left_x])
    lens_y = np.concatenate([arc_right_y, arc_left_y])

    verts = list(zip(lens_x, lens_y)) + [(lens_x[0], lens_y[0])]
    codes = [Path.MOVETO] + [Path.LINETO] * (len(verts) - 2) + [Path.CLOSEPOLY]
    lens_patch = PathPatch(Path(verts, codes), facecolor=green_col, edgecolor="#000000", linewidth=1.6, zorder=3)
    ax.add_patch(lens_patch)

    ax.add_patch(Circle((-d, 0), r, facecolor="none", edgecolor="#000000", linewidth=1.6, zorder=4))
    ax.add_patch(Circle((d, 0), r, facecolor="none", edgecolor="#000000", linewidth=1.6, zorder=4))

    ax.text(-1.12, 0.06, f"{bpso_only}", ha="center", va="center", fontsize=13.5, fontweight="bold", color="#000000", zorder=5)
    ax.text(-1.12, -0.22, "BPSO Only", ha="center", va="center", fontsize=9.5, fontweight="bold", color="#000000", zorder=5)

    ax.text(0.0, 0.06, f"{consensus}", ha="center", va="center", fontsize=13.5, fontweight="bold", color="#000000", zorder=5)
    ax.text(0.0, -0.22, "Shared", ha="center", va="center", fontsize=9.5, fontweight="bold", color="#000000", zorder=5)

    ax.text(1.12, 0.06, f"{bgwo_only}", ha="center", va="center", fontsize=13.5, fontweight="bold", color="#000000", zorder=5)
    ax.text(1.12, -0.22, "BGWO Only", ha="center", va="center", fontsize=9.5, fontweight="bold", color="#000000", zorder=5)

    ax.text(-d, r + 0.22, "BPSO", ha="center", va="center", fontsize=12, fontweight="bold", color="#000000")
    ax.text(d, r + 0.22, "BGWO", ha="center", va="center", fontsize=12, fontweight="bold", color="#000000")

    ax.set_xlim(-2.05, 2.05)
    ax.set_ylim(-1.45, 1.65)
    plt.title("Selected Gene Overlap (Venn Diagram)", fontsize=13, fontweight="bold", pad=10)

    plt.tight_layout()
    plt.savefig(os.path.join(save_dir, "6_gene_consensus_venn.png"), dpi=300)
    plt.close()

def main():
    
    np.random.seed(63)

    BASE_DIR = os.path.dirname(os.path.abspath(__file__))
    DATA_PATH = os.path.join(BASE_DIR, 'data', 'raw', 'leukemia.arff')
    FIGURES_DIR = os.path.join(BASE_DIR, 'results', 'figures')
    os.makedirs(FIGURES_DIR, exist_ok=True)

    print("="*60)
    print(" ADVANCED FEATURE SELECTION & EDA SYSTEM ".center(60, "="))
    print("="*60)

    X, y, feature_names = load_and_preprocess_data(DATA_PATH)
    total_features = X.shape[1]

    p_values, t_stats = perform_eda(X, y, feature_names, FIGURES_DIR)

    # Baseline Evaluation (with timing for each classifier)
    baseline_metrics = run_baseline(X, y)
    baseline_time = baseline_metrics['time']

    fitness_evaluator = FeatureSelectionFitness(X, y, classifier='knn', alpha=0.99, random_state=63)
    
    # HYPERPARAMETERS (Used 30 Population, 100 Iterations for Paper Results, 20x20 For Test Results)
    POP_SIZE = 30
    MAX_ITER = 100

    # 1. Run V-Shaped BPSO
    np.random.seed(63)
    start_time = time.time()
    bpso = BPSO(fitness_evaluator.evaluate, dim=total_features, pop_size=POP_SIZE, max_iter=MAX_ITER)
    bpso_best_pos, bpso_best_fit = bpso.optimize()
    bpso_time = time.time() - start_time
    bpso_metrics = fitness_evaluator.evaluate_detailed(bpso_best_pos)

    # 2. Run Shifted-Sigmoid BGWO
    np.random.seed(63)
    start_time = time.time()
    bgwo = BGWO(fitness_evaluator.evaluate, dim=total_features, pop_size=POP_SIZE, max_iter=MAX_ITER)
    bgwo_best_pos, bgwo_best_fit = bgwo.optimize()
    bgwo_time = time.time() - start_time
    bgwo_metrics = fitness_evaluator.evaluate_detailed(bgwo_best_pos)

    # 3. Evaluate Consensus Golden Biomarkers (Intersection of BPSO and BGWO)
    consensus_mask = ((bpso_best_pos == 1) & (bgwo_best_pos == 1)).astype(int)
    consensus_metrics = fitness_evaluator.evaluate_detailed(consensus_mask)
    consensus_indices = np.where(consensus_mask == 1)[0]

    print("\n[+] Generating high-resolution publication-ready plots...")
    plot_pca_before_after(X, y, consensus_mask, FIGURES_DIR)
    plot_convergence(bpso.convergence_curve, bgwo.convergence_curve, FIGURES_DIR)
    plot_performance_comparison(
        baseline_metrics['f1'], bpso_metrics['f1'], bgwo_metrics['f1'], consensus_metrics['f1'], FIGURES_DIR
    )
    plot_feature_reduction(
        total_features, bpso_metrics['features'], bgwo_metrics['features'], consensus_metrics['features'], FIGURES_DIR
    )
    plot_advanced_metrics(
        baseline_metrics, bpso_metrics, bgwo_metrics, consensus_metrics, FIGURES_DIR
    )
    plot_execution_time(baseline_time, bpso_time, bgwo_time, FIGURES_DIR)
    plot_feature_consensus(bpso_best_pos, bgwo_best_pos, FIGURES_DIR)

    print("\n" + "="*72)
    print(" FINAL EXPERIMENT SUMMARY & BIOMARKER DISCOVERY (10-FOLD CV) ".center(72, "="))
    print("="*72)
    print(f"{'Model':<28} | {'Features':<14} | {'Time (s)':<9} | {'Accuracy':<8} | {'F1-Score':<8} | {'MCC':<8}")
    print("-" * 72)
    for model_name, m_info in baseline_metrics['all_models'].items():
     label = f"Baseline ({model_name})"
     print(f"{label:<28} | {total_features:<5} (100.0%) | {m_info['time']:<9.2f} | {m_info['accuracy']:<8.4f} | {m_info['f1']:<8.4f} | {m_info['mcc']:<8.4f}")
    
    bpso_pct = (bpso_metrics['features'] / total_features) * 100
    bgwo_pct = (bgwo_metrics['features'] / total_features) * 100
    cons_pct = (consensus_metrics['features'] / total_features) * 100

    print(f"{'V-Shaped BPSO (KNN)':<28} | {bpso_metrics['features']:<5} ({bpso_pct:>5.1f}%) | {bpso_time:<9.2f} | {bpso_metrics['accuracy']:<8.4f} | {bpso_metrics['f1']:<8.4f} | {bpso_metrics['mcc']:<8.4f}")
    print(f"{'S-Sigmoid BGWO (KNN)':<28} | {bgwo_metrics['features']:<5} ({bgwo_pct:>5.1f}%) | {bgwo_time:<9.2f} | {bgwo_metrics['accuracy']:<8.4f} | {bgwo_metrics['f1']:<8.4f} | {bgwo_metrics['mcc']:<8.4f}")
    print(f"{'Consensus Biomarkers (KNN)':<28} | {consensus_metrics['features']:<5} ({cons_pct:>5.1f}%) | {'-':<9} | {consensus_metrics['accuracy']:<8.4f} | {consensus_metrics['f1']:<8.4f} | {consensus_metrics['mcc']:<8.4f}")
    print("="*72)

    if len(consensus_indices) > 0:
        sorted_consensus = consensus_indices[np.argsort(p_values[consensus_indices])]
        top_k = min(10, len(sorted_consensus))
        print(f"\n[!] TOP {top_k} STATISTICALLY SIGNIFICANT 'GOLDEN BIOMARKER' GENES (SHARED BY BPSO & BGWO):")
        for rank, idx in enumerate(sorted_consensus[:top_k], 1):
            print(f"    {rank:>2}. Gene: {str(feature_names[idx]):<20} | Welch's t-stat: {t_stats[idx]:>6.2f} | p-value: {p_values[idx]:.2e}")
    print("="*72 + "\n")

if __name__ == "__main__":
    main()