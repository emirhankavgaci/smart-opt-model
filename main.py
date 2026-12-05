import os
import numpy as np
import matplotlib.pyplot as plt
from src.preprocessing import load_and_preprocess_data
from src.fitness import FeatureSelectionFitness
from src.baseline import run_baseline
from src.optimizers.pso import BPSO
from src.optimizers.gwo import BGWO

def plot_convergence(bpso_curve, bgwo_curve, save_dir):
    """Generates and saves the convergence curve plot for the paper."""
    plt.figure(figsize=(10, 6))
    plt.plot(bpso_curve, label='BPSO', linewidth=2, marker='o', markevery=5)
    plt.plot(bgwo_curve, label='BGWO', linewidth=2, marker='s', markevery=5)
    
    plt.title('Convergence Curves: BPSO vs BGWO', fontsize=14, fontweight='bold')
    plt.xlabel('Iteration', fontsize=12)
    plt.ylabel('Best Fitness Score (Lower is Better)', fontsize=12)
    plt.grid(True, linestyle='--', alpha=0.7)
    plt.legend(fontsize=12)
    
    plt.tight_layout()
    plt.savefig(os.path.join(save_dir, 'convergence_fitness.png'), dpi=300)
    plt.close()

def main():
    # 1. Setup paths
    BASE_DIR = os.path.dirname(os.path.abspath(__file__))
    DATA_PATH = os.path.join(BASE_DIR, 'data', 'raw', 'leukemia.arff')
    FIGURES_DIR = os.path.join(BASE_DIR, 'results', 'figures')
    
    os.makedirs(FIGURES_DIR, exist_ok=True)

    print("="*50)
    print(" MULTI-OBJECTIVE FEATURE SELECTION: BPSO vs BGWO ".center(50, "="))
    print("="*50)

    # 2. Load and Preprocess Data
    X, y, feature_names = load_and_preprocess_data(DATA_PATH)
    total_features = X.shape[1]

    # 3. Run Baseline Models (Without Optimization)
    run_baseline(X, y)

    # 4. Initialize the multi-objective fitness evaluator
    # We use KNN as the base evaluator to prove the Curse of Dimensionality is broken
    fitness_evaluator = FeatureSelectionFitness(X, y, classifier='knn', alpha=0.99, random_state=63)
    
    # Common hyperparameters for testing (For final paper, use pop_size=30, max_iter=100)
    POP_SIZE = 20
    MAX_ITER = 20

    # 5. Run Binary PSO
    bpso = BPSO(fitness_evaluator.evaluate, dim=total_features, pop_size=POP_SIZE, max_iter=MAX_ITER)
    bpso_best_pos, bpso_best_fit = bpso.optimize()
    bpso_selected_features = np.sum(bpso_best_pos)

    # 6. Run Binary GWO
    bgwo = BGWO(fitness_evaluator.evaluate, dim=total_features, pop_size=POP_SIZE, max_iter=MAX_ITER)
    bgwo_best_pos, bgwo_best_fit = bgwo.optimize()
    bgwo_selected_features = np.sum(bgwo_best_pos)

    # 7. Generate and save publication-ready plots
    print("\n[+] Exporting high-resolution convergence plots...")
    plot_convergence(bpso.convergence_curve, bgwo.convergence_curve, FIGURES_DIR)

    # 8. Final Report
    print("\n" + "="*50)
    print(" FINAL EXPERIMENT SUMMARY ".center(50, "="))
    print("="*50)
    print(f"Total Original Features : {total_features}")
    print(f"BPSO Selected Features  : {bpso_selected_features} (Fitness: {bpso_best_fit:.4f})")
    print(f"BGWO Selected Features  : {bgwo_selected_features} (Fitness: {bgwo_best_fit:.4f})")
    print(f"Visualizations saved to : {FIGURES_DIR}")
    print("="*50 + "\n")

if __name__ == "__main__":
    main()