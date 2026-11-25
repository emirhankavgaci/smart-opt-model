import os
import matplotlib.pyplot as plt
from src.preprocessing import load_and_preprocess_data
from src.fitness import FeatureSelectionFitness
from src.optimizers.pso import BPSO
from src.optimizers.gwo import BGWO

def ensure_dir(directory: str):
    if not os.path.exists(directory):
        os.makedirs(directory)

def plot_convergence(pso_curve: list, gwo_curve: list, title: str, ylabel: str, filename: str):
    """Plots and saves the convergence tracking of the optimizers."""
    plt.figure(figsize=(10, 5))
    plt.plot(pso_curve, label='BPSO', marker='o', markersize=4, linestyle='-', linewidth=2)
    plt.plot(gwo_curve, label='BGWO', marker='s', markersize=4, linestyle='--', linewidth=2)
    plt.title(title, fontsize=14, fontweight='bold')
    plt.xlabel('Iterations', fontsize=12)
    plt.ylabel(ylabel, fontsize=12)
    plt.legend(loc='best')
    plt.grid(True, linestyle=':', alpha=0.7)
    
    save_path = os.path.join('results', 'figures', filename)
    plt.savefig(save_path, dpi=300, bbox_inches='tight')
    plt.close()

if __name__ == "__main__":
    print("=== MULTI-OBJECTIVE FEATURE SELECTION: BPSO vs BGWO ===")
    
    BASE_DIR = os.path.dirname(os.path.abspath(__file__))
    ensure_dir(os.path.join(BASE_DIR, 'results', 'figures'))
    ensure_dir(os.path.join(BASE_DIR, 'results', 'metrics'))
    
    filepath = os.path.join(BASE_DIR, 'data', 'raw', 'leukemia.arff')
    X, y, feature_names = load_and_preprocess_data(filepath)
    dim = X.shape[1]
    
    fitness_evaluator = FeatureSelectionFitness(X, y, classifier='knn', alpha=0.99, random_state=63)
    
    POP_SIZE = 10
    MAX_ITER = 20

    print("\n[--- Starting BPSO Optimization ---]")
    pso = BPSO(fitness_evaluator.evaluate, dim=dim, pop_size=POP_SIZE, max_iter=MAX_ITER)
    pso_best_pos, pso_best_fit = pso.optimize()

    print("\n[--- Starting BGWO Optimization ---]")
    gwo = BGWO(fitness_evaluator.evaluate, dim=dim, pop_size=POP_SIZE, max_iter=MAX_ITER)
    gwo_best_pos, gwo_best_fit = gwo.optimize()
    
    print("\n" + "="*50)
    print(" EXPERIMENT RESULTS (BASELINE KNN F1: 0.6933) ".center(50, "="))
    print("="*50)
    print(f"BPSO Selected Features : {int(sum(pso_best_pos))} / {dim}")
    print(f"BGWO Selected Features : {int(sum(gwo_best_pos))} / {dim}")
    
    plot_convergence(pso.convergence_curve, gwo.convergence_curve, 
                     'Convergence Analysis (Fitness Minimization)', 
                     'Objective Value (Fitness)', 'convergence_fitness.png')
    
    plot_convergence(pso.f1_curve, gwo.f1_curve, 
                     'F1-Score Evolution Across Generations', 
                     'F1-Score', 'convergence_f1.png')
    
    print("\n[+] Visualizations successfully exported to 'results/figures/'.")
    # Note for Future Article: Additional plots like Confusion Matrix, 
    # K-Fold Variance Boxplots, and Feature Selection Heatmaps will be generated during the reporting phase.