import numpy as np
from typing import Tuple
from .base_optimizer import BaseOptimizer

class BGWO(BaseOptimizer):
    """Binary Grey Wolf Optimizer for Feature Selection."""
    
    def __init__(self, fitness_func, dim: int, pop_size: int = 20, max_iter: int = 50):
        super().__init__(fitness_func, dim, pop_size, max_iter)
        self.alpha_pos, self.alpha_score = np.zeros(dim), float('inf')
        self.beta_pos, self.beta_score = np.zeros(dim), float('inf')
        self.delta_pos, self.delta_score = np.zeros(dim), float('inf')

    def _sigmoid(self, x: np.ndarray) -> np.ndarray:
        x = np.clip(x, -10, 10)
        return 1.0 / (1.0 + np.exp(-10 * (x - 0.5)))

    def optimize(self) -> Tuple[np.ndarray, float]:
        population = (np.random.rand(self.pop_size, self.dim) < 0.1).astype(int)

        for iter_num in range(self.max_iter):
            print(f"[*] BGWO Generation {iter_num + 1}/{self.max_iter}")
            
            fit_vals, f1_vals, feat_counts = self._evaluate_population(population)
            
            # Update Alpha, Beta, and Delta wolves
            for i in range(self.pop_size):
                if fit_vals[i] < self.alpha_score:
                    self.delta_score, self.delta_pos = self.beta_score, self.beta_pos.copy()
                    self.beta_score, self.beta_pos = self.alpha_score, self.alpha_pos.copy()
                    self.alpha_score, self.alpha_pos = fit_vals[i], population[i].copy()
                elif fit_vals[i] < self.beta_score:
                    self.delta_score, self.delta_pos = self.beta_score, self.beta_pos.copy()
                    self.beta_score, self.beta_pos = fit_vals[i], population[i].copy()
                elif fit_vals[i] < self.delta_score:
                    self.delta_score, self.delta_pos = fit_vals[i], population[i].copy()

            self.global_best_position = self.alpha_pos.copy()
            self.global_best_fitness = self.alpha_score

            a = 2.0 - iter_num * (2.0 / self.max_iter)

            for i in range(self.pop_size):
                for j in range(self.dim):
                    r1, r2 = np.random.rand(), np.random.rand()
                    A1, C1 = 2 * a * r1 - a, 2 * r2
                    X1 = self.alpha_pos[j] - A1 * abs(C1 * self.alpha_pos[j] - population[i, j])

                    r1, r2 = np.random.rand(), np.random.rand()
                    A2, C2 = 2 * a * r1 - a, 2 * r2
                    X2 = self.beta_pos[j] - A2 * abs(C2 * self.beta_pos[j] - population[i, j])

                    r1, r2 = np.random.rand(), np.random.rand()
                    A3, C3 = 2 * a * r1 - a, 2 * r2
                    X3 = self.delta_pos[j] - A3 * abs(C3 * self.delta_pos[j] - population[i, j])

                    X_new_continuous = (X1 + X2 + X3) / 3.0
                    
                    prob = self._sigmoid(X_new_continuous)
                    population[i, j] = 1 if prob > np.random.rand() else 0

            self.convergence_curve.append(self.alpha_score)
            best_idx = np.argmin(fit_vals)
            self.f1_curve.append(f1_vals[best_idx])
            self.feature_count_curve.append(feat_counts[best_idx])
            
            print(f"    Best Fitness: {self.alpha_score:.4f} | F1: {f1_vals[best_idx]:.4f} | Features: {feat_counts[best_idx]}")

        return self.global_best_position, self.global_best_fitness