import numpy as np
from typing import Tuple, Callable
from .base_optimizer import BaseOptimizer

class BGWO(BaseOptimizer):
    """
    Binary Grey Wolf Optimizer (BGWO).
    Uses Alpha, Beta, Delta hierarchy and a Shifted-Sigmoid function to prevent early paralysis.
    """
    def __init__(self, fitness_func: Callable, dim: int, pop_size: int = 20, max_iter: int = 50):
        super().__init__(fitness_func, dim, pop_size, max_iter)
        
        # Initialize sparse positions (10% ones)
        self.positions = (np.random.rand(self.pop_size, self.dim) < 0.1).astype(int)
        
        # Initialize Leaders
        self.alpha_pos = np.zeros(self.dim)
        self.alpha_score = float('inf')
        self.beta_pos = np.zeros(self.dim)
        self.beta_score = float('inf')
        self.delta_pos = np.zeros(self.dim)
        self.delta_score = float('inf')

    def optimize(self) -> Tuple[np.ndarray, float]:
        print(f"[--- Starting Shifted-Sigmoid BGWO Optimization ---]")
        
        for iteration in range(self.max_iter):
            # 1. Evaluate population
            fitness_vals, f1_vals, feat_counts = self._evaluate_population(self.positions)
            
            # 2. Update Leader Wolves (Alpha, Beta, Delta)
            for i in range(self.pop_size):
                if fitness_vals[i] < self.alpha_score:
                    self.delta_score, self.delta_pos = self.beta_score, self.beta_pos.copy()
                    self.beta_score, self.beta_pos = self.alpha_score, self.alpha_pos.copy()
                    self.alpha_score, self.alpha_pos = fitness_vals[i], self.positions[i].copy()
                elif fitness_vals[i] < self.beta_score:
                    self.delta_score, self.delta_pos = self.beta_score, self.beta_pos.copy()
                    self.beta_score, self.beta_pos = fitness_vals[i], self.positions[i].copy()
                elif fitness_vals[i] < self.delta_score:
                    self.delta_score, self.delta_pos = fitness_vals[i], self.positions[i].copy()
            
            # Linearly decreasing 'a' parameter (Exploration to Exploitation)
            a = 2.0 - iteration * (2.0 / self.max_iter)
            
            # 3. Position Update for the pack
            for i in range(self.pop_size):
                r1, r2 = np.random.rand(3, self.dim), np.random.rand(3, self.dim)
                A = 2.0 * a * r1 - a
                C = 2.0 * r2
                
                # Distance and step towards leaders
                D_alpha = np.abs(C[0] * self.alpha_pos - self.positions[i])
                X1 = self.alpha_pos - A[0] * D_alpha
                
                D_beta = np.abs(C[1] * self.beta_pos - self.positions[i])
                X2 = self.beta_pos - A[1] * D_beta
                
                D_delta = np.abs(C[2] * self.delta_pos - self.positions[i])
                X3 = self.delta_pos - A[2] * D_delta
                
                # Average continuous step
                X_new = (X1 + X2 + X3) / 3.0
                
                # Updated to Shifted Sigmoid
                # Centers around 0.5 to prevent jumping to 50% features randomly
                probabilities = 1.0 / (1.0 + np.exp(-10.0 * (X_new - 0.5)))
                
                random_throws = np.random.rand(self.dim)
                self.positions[i] = (random_throws < probabilities).astype(int)
            
            # 4. Log convergence history
            self.global_best_fitness = self.alpha_score
            self.global_best_position = self.alpha_pos.copy()
            self.convergence_curve.append(self.global_best_fitness)
            
            print(f"[*] BGWO Gen {iteration + 1}/{self.max_iter} | Fit: {self.global_best_fitness:.4f} | Feat: {np.sum(self.global_best_position)}")
            
        return self.global_best_position, self.global_best_fitness