import numpy as np
from typing import Tuple, List, Callable

class BaseOptimizer:
    """
    A base class for meta-heuristic binary optimization algorithms.
    Handles population evaluation, tracking global bests, and convergence history.
    """
    def __init__(self, fitness_func: Callable, dim: int, pop_size: int = 20, max_iter: int = 50):
        self.fitness_func = fitness_func
        self.dim = dim
        self.pop_size = pop_size
        self.max_iter = max_iter
        
        # Global best trackers
        self.global_best_position = np.zeros(dim)
        self.global_best_fitness = float('inf')
        
        # History trackers for plotting (Convergence curves)
        self.convergence_curve: List[float] = []
        self.f1_curve: List[float] = []
        self.feature_count_curve: List[int] = []
        
    def _evaluate_population(self, population: np.ndarray) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
        """
        Evaluates the entire population using the provided fitness function.
        Updates the global best solution if a better one is found.
        """
        fitness_vals = np.zeros(self.pop_size)
        f1_vals = np.zeros(self.pop_size)
        feat_counts = np.zeros(self.pop_size)
        
        for i in range(self.pop_size):
            # Evaluate the i-th agent (e.g., wolf or particle)
            fit, f1, count = self.fitness_func(population[i])
            fitness_vals[i] = fit
            f1_vals[i] = f1
            feat_counts[i] = count
            
            # Update global best if the current agent is better
            if fit < self.global_best_fitness:
                self.global_best_fitness = fit
                self.global_best_position = population[i].copy()
                
        return fitness_vals, f1_vals, feat_counts

    def optimize(self) -> Tuple[np.ndarray, float]:
        """
        Main optimization loop. Must be implemented by child classes (BPSO, BGWO).
        """
        raise NotImplementedError("Child optimizer classes must implement the optimize() method.")