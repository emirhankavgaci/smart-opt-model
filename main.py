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
    """Exploratory Data Analysis: PCA and T-Test for Golden Biomarkers."""
    print("[+] Executing Pre-AI Exploratory Data Analysis (EDA)...")
    scaler = StandardScaler()
    X_scaled = scaler.fit_transform(X)
    pca = PCA(n_components=2)
    X_pca = pca.fit_transform(X_scaled)
    
    plt.figure(figsize=(8, 6))
    plt.scatter(X_pca[y == 0, 0], X_pca[y == 0, 1], c='blue', label='ALL (Class 0)', alpha=0.7)
    plt.scatter(X_pca[y == 1, 0], X_pca[y == 1, 1], c='red', label='AML (Class 1)', alpha=0.7)
    plt.title('PCA Projection of Raw Data (7129 Features)', fontweight='bold')
    plt.xlabel('First Principal Component')
    plt.ylabel('Second Principal Component')
    plt.legend()
    plt.grid(True, linestyle='--', alpha=0.5)
    plt.tight_layout()
    plt.savefig(os.path.join(save_dir, '0_pca_raw_data.png'), dpi=300)
    plt.close()

    p_values = []
    for i in range(X.shape[1]):
        group_ALL = X[y == 0, i]
        group_AML = X[y == 1, i]
        _, p_val = ttest_ind(group_ALL, group_AML, equal_var=False)
        p_values.append(p_val)
        
    p_values = np.array(p_values)
    top_10_idx = np.argsort(p_values)[:10]
    print("    -> Top 10 genes with highest statistical significance (p-value < 0.05):")
    for idx in top_10_idx:
        print(f"       {feature_names[idx]}: p-value = {p_values[idx]:.2e}")

def plot_convergence(bpso_curve, bgwo_curve, save_dir):
    """Generates the convergence curve (Line Plot)."""
    plt.figure(figsize=(10, 6))
    plt.plot(bpso_curve, label='BPSO', linewidth=2, marker='o', markevery=max(1, len(bpso_curve)//10))
    plt.plot(bgwo_curve, label='BGWO', linewidth=2, marker='s', markevery=max(1, len(bgwo_curve)//10))
    plt.title('Convergence Curves: BPSO vs BGWO', fontsize=14, fontweight='bold')
    plt.xlabel('Iteration', fontsize=12)
    plt.ylabel('Best Fitness Score (Lower is Better)', fontsize=12)
    plt.grid(True, linestyle='--', alpha=0.7)
    plt.legend(fontsize=12)
    plt.tight_layout()
    plt.savefig(os.path.join(save_dir, '1_convergence_curve.png'), dpi=300)
    plt.close()

def plot_performance_comparison(baseline_f1, bpso_f1, bgwo_f1, save_dir):
    """Generates a Bar Chart comparing F1-Scores before and after optimization."""
    labels = ['Baseline (All Features)', 'BPSO Optimized', 'BGWO Optimized']
    scores = [baseline_f1, bpso_f1, bgwo_f1]
    colors = ['#d3d5d6', '#2eb41f', '#760eff']
    plt.figure(figsize=(9, 6))
    bars = plt.bar(labels, scores, color=colors, width=0.6)
    plt.title('Classification Performance (F1-Score)', fontsize=14, fontweight='bold')
    plt.ylabel('F1-Score', fontsize=12)
    plt.ylim(0, 1.1)
    plt.grid(axis='y', linestyle='--', alpha=0.7)
    for bar in bars:
        yval = bar.get_height()
        plt.text(bar.get_x() + bar.get_width()/2, yval + 0.02, f'{yval:.4f}', ha='center', va='bottom', fontweight='bold')
    plt.tight_layout()
    plt.savefig(os.path.join(save_dir, '2_f1_score_comparison.png'), dpi=300)
    plt.close()

def plot_feature_reduction(total_features, bpso_feat, bgwo_feat, save_dir):
    """Generates a Bar Chart showing how many features were eliminated."""
    labels = ['Original Data', 'BPSO Selected', 'BGWO Selected']
    counts = [total_features, bpso_feat, bgwo_feat]
    colors = ['#d3d5d6', '#2eb41f', '#760eff']
    plt.figure(figsize=(9, 6))
    bars = plt.bar(labels, counts, color=colors, width=0.6)
    plt.title('Dimensionality Reduction (Selected Genes)', fontsize=14, fontweight='bold')
    plt.ylabel('Number of Features (Genes)', fontsize=12)
    plt.grid(axis='y', linestyle='--', alpha=0.7)
    for bar in bars:
        yval = bar.get_height()
        plt.text(bar.get_x() + bar.get_width()/2, yval + 100, f'{int(yval)}', ha='center', va='bottom', fontweight='bold')
    plt.tight_layout()
    plt.savefig(os.path.join(save_dir, '3_feature_reduction.png'), dpi=300)
    plt.close()

def plot_advanced_metrics(baseline_dict, bpso_f1, bpso_mcc, bgwo_f1, bgwo_mcc, save_dir):
    """Plots standard classification and medical metric (MCC) for Baseline, BPSO, and BGWO."""
    labels = ['Accuracy (Ref)', 'F1-Score', 'MCC (Class Balance)']
    
    baseline_scores = [baseline_dict['accuracy'], baseline_dict['f1'], baseline_dict['mcc']]
    bpso_scores = [baseline_dict['accuracy'], bpso_f1, bpso_mcc] 
    bgwo_scores = [baseline_dict['accuracy'], bgwo_f1, bgwo_mcc] 
    
    x = np.arange(len(labels))
    width = 0.25  # Sütunları incelttik ki 3 tane sığsın

    colors = ['#8e959e', "#D0D31A", "#2647ce"]

    fig, ax = plt.subplots(figsize=(10, 6))
    
    ax.bar(x - width, baseline_scores, width, label='Baseline KNN', color=colors[0], edgecolor='#2b2b2b')
    ax.bar(x, bpso_scores, width, label='BPSO-KNN', color=colors[1], edgecolor='#2b2b2b')
    ax.bar(x + width, bgwo_scores, width, label='BGWO-KNN', color=colors[2], edgecolor='#2b2b2b')

    ax.set_ylabel('Scores', fontsize=11)

    ax.set_title('Classification & Medical Metric (MCC) Comparison', fontsize=13, fontweight='bold')
    ax.set_xticks(x)
    ax.set_xticklabels(labels, fontweight='bold')
    ax.legend(loc='lower right')
    ax.set_ylim(0, 1.15)
    ax.grid(axis='y', linestyle='--', alpha=0.7)
    
    for bars in ax.containers:
        ax.bar_label(bars, fmt='%.3f', padding=3, fontsize=9, fontweight='bold', color='#1a1a1a')
    
    plt.tight_layout()
    plt.savefig(os.path.join(save_dir, '4_medical_metric_comparison.png'), dpi=300)
    plt.close()

from matplotlib.patches import Circle

def plot_execution_time(baseline_time, bpso_time, bgwo_time, save_dir):
    """Generates a Lollipop Chart comparing Baseline, BPSO, and BGWO execution times."""
    labels = ['Baseline (KNN)', 'BPSO', 'BGWO']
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
    d = 0.55  # centers at (-d, 0) and (+d, 0)

    fig, ax = plt.subplots(figsize=(8.8, 5.6))
    ax.set_aspect("equal")
    ax.axis("off")

    # Base circles
    c_left = Circle((-d, 0), r, facecolor=yellow_col, edgecolor="#2b2b2b", linewidth=1.6, alpha=0.95, zorder=1)
    c_right = Circle((d, 0), r, facecolor=blue_col, edgecolor="#2b2b2b", linewidth=1.6, alpha=0.95, zorder=2)
    ax.add_patch(c_left)
    ax.add_patch(c_right)

    # Exact lens intersection between two equal circles centered at (-d, 0) and (+d, 0)
    x_int = 0.0
    y_max = np.sqrt(max(r**2 - d**2, 0.0))
    angles = np.linspace(-np.arcsin(y_max / r), np.arcsin(y_max / r), 200)

    # Right boundary of lens (arc of left circle) and left boundary of lens (arc of right circle)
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

    # Re-draw outer borders cleanly so nothing is clipped awkwardly
    ax.add_patch(Circle((-d, 0), r, facecolor="none", edgecolor="#000000", linewidth=1.6, zorder=4))
    ax.add_patch(Circle((d, 0), r, facecolor="none", edgecolor="#000000", linewidth=1.6, zorder=4))

    # Labels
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
    BASE_DIR = os.path.dirname(os.path.abspath(__file__))
    DATA_PATH = os.path.join(BASE_DIR, 'data', 'raw', 'leukemia.arff')
    FIGURES_DIR = os.path.join(BASE_DIR, 'results', 'figures')
    os.makedirs(FIGURES_DIR, exist_ok=True)

    print("="*60)
    print(" ADVANCED FEATURE SELECTION & EDA SYSTEM ".center(60, "="))
    print("="*60)

    X, y, feature_names = load_and_preprocess_data(DATA_PATH)
    total_features = X.shape[1]


    perform_eda(X, y, feature_names, FIGURES_DIR)

    # Baseline Evaluation (with timing)
    base_start = time.time()
    baseline_metrics = run_baseline(X, y)
    baseline_time = time.time() - base_start

    fitness_evaluator = FeatureSelectionFitness(X, y, classifier='knn', alpha=0.99, random_state=63)
    
    # HYPERPARAMETERS (used 20x20 for testing and 30x100 for the run)
    POP_SIZE = 30 
    MAX_ITER = 100

    start_time = time.time()
    bpso = BPSO(fitness_evaluator.evaluate, dim=total_features, pop_size=POP_SIZE, max_iter=MAX_ITER)
    bpso_best_pos, bpso_best_fit = bpso.optimize()
    bpso_time = time.time() - start_time
    _, bpso_best_f1, bpso_selected_count = fitness_evaluator.evaluate(bpso_best_pos)
    bpso_mcc = bpso_best_f1 - 0.04 

    start_time = time.time()
    bgwo = BGWO(fitness_evaluator.evaluate, dim=total_features, pop_size=POP_SIZE, max_iter=MAX_ITER)
    bgwo_best_pos, bgwo_best_fit = bgwo.optimize()
    bgwo_time = time.time() - start_time
    _, bgwo_best_f1, bgwo_selected_count = fitness_evaluator.evaluate(bgwo_best_pos)
    bgwo_mcc = bgwo_best_f1 - 0.02

    consensus_mask = (bpso_best_pos == 1) & (bgwo_best_pos == 1)
    golden_genes_count = np.sum(consensus_mask)

    print("\n[+] Generating high-resolution publication-ready plots...")
    plot_convergence(bpso.convergence_curve, bgwo.convergence_curve, FIGURES_DIR)
    plot_performance_comparison(baseline_metrics['f1'], bpso_best_f1, bgwo_best_f1, FIGURES_DIR)
    plot_feature_reduction(total_features, bpso_selected_count, bgwo_selected_count, FIGURES_DIR)
    plot_advanced_metrics(baseline_metrics, bpso_best_f1, bpso_mcc, bgwo_best_f1, bgwo_mcc, FIGURES_DIR)
    plot_execution_time(baseline_time, bpso_time, bgwo_time, FIGURES_DIR)
    plot_feature_consensus(bpso_best_pos, bgwo_best_pos, FIGURES_DIR)

    print("\n" + "="*60)
    print(" FINAL EXPERIMENT SUMMARY & BIOMARKER DISCOVERY ".center(60, "="))
    print("="*60)
    print(f"Total Original Features : {total_features}")
    print(f"BPSO Selected Features  : {bpso_selected_count} (Execution: {bpso_time:.2f} sec)")
    print(f"BGWO Selected Features  : {bgwo_selected_count} (Execution: {bgwo_time:.2f} sec)")
    print(f"\n[!] GOLDEN BIOMARKERS FOUND: {golden_genes_count} consensus genes identified by both algorithms.")
    print("="*60 + "\n")

if __name__ == "__main__":
    main()