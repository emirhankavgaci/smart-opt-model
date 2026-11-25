import numpy as np
from typing import Tuple

class BaseOptimizer:
    """Base class for meta-heuristic feature selection algorithms."""
    
    def __init__(self, fitness_func, dim: int, pop_size: int = 20, max_iter: int = 50):
        self.fitness_func = fitness_func
        self.dim = dim
        self.pop_size = pop_size
        self.max_iter = max_iter
        
        self.global_best_position = np.zeros(dim)
        self.global_best_fitness = float('inf')
        
        self.convergence_curve = []
        self.f1_curve = []
        self.feature_count_curve = []
        
    def _evaluate_population(self, population: np.ndarray) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
        fitness_vals = np.zeros(self.pop_size)
        f1_vals = np.zeros(self.pop_size)
        feat_counts = np.zeros(self.pop_size)
        
        for i in range(self.pop_size):
            fit, f1, count = self.fitness_func(population[i])
            fitness_vals[i] = fit
            f1_vals[i] = f1
            feat_counts[i] = count
            
            if fit < self.global_best_fitness:
                self.global_best_fitness = fit
                self.global_best_position = population[i].copy()
                
        return fitness_vals, f1_vals, feat_counts