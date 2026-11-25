import numpy as np
from typing import Tuple
from .base_optimizer import BaseOptimizer

class BPSO(BaseOptimizer):
    """Binary Particle Swarm Optimization for Feature Selection."""
    
    def __init__(self, fitness_func, dim: int, pop_size: int = 20, max_iter: int = 50, w: float = 0.9, c1: float = 2.0, c2: float = 2.0):
        super().__init__(fitness_func, dim, pop_size, max_iter)
        self.w = w
        self.c1 = c1
        self.c2 = c2

    def _sigmoid(self, x: np.ndarray) -> np.ndarray:
        x = np.clip(x, -10, 10)
        return 1.0 / (1.0 + np.exp(-x))

    def optimize(self) -> Tuple[np.ndarray, float]:
        population = (np.random.rand(self.pop_size, self.dim) < 0.1).astype(int)
        velocities = np.zeros((self.pop_size, self.dim))
        
        pbest_positions = population.copy()
        pbest_fitnesses = np.full(self.pop_size, float('inf'))

        for iter_num in range(self.max_iter):
            print(f"[*] BPSO Generation {iter_num + 1}/{self.max_iter}")
            
            fit_vals, f1_vals, feat_counts = self._evaluate_population(population)
            
            for i in range(self.pop_size):
                if fit_vals[i] < pbest_fitnesses[i]:
                    pbest_fitnesses[i] = fit_vals[i]
                    pbest_positions[i] = population[i].copy()

            for i in range(self.pop_size):
                r1, r2 = np.random.rand(self.dim), np.random.rand(self.dim)
                
                velocities[i] = (self.w * velocities[i] + 
                                 self.c1 * r1 * (pbest_positions[i] - population[i]) + 
                                 self.c2 * r2 * (self.global_best_position - population[i]))
                
                probabilities = self._sigmoid(velocities[i])
                population[i] = (probabilities > np.random.rand(self.dim)).astype(int)

            self.convergence_curve.append(self.global_best_fitness)
            best_idx = np.argmin(fit_vals)
            self.f1_curve.append(f1_vals[best_idx])
            self.feature_count_curve.append(feat_counts[best_idx])
            
            print(f"    Best Fitness: {self.global_best_fitness:.4f} | F1: {f1_vals[best_idx]:.4f} | Features: {feat_counts[best_idx]}")

        return self.global_best_position, self.global_best_fitness