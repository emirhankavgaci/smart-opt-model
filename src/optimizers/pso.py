import numpy as np
from typing import Tuple, Callable
from .base_optimizer import BaseOptimizer

class BPSO(BaseOptimizer):
    """
    Binary Particle Swarm Optimization (BPSO).
    Uses a V-Shaped Transfer Function to map continuous velocities to binary (0/1) space
    and avoids the Zero-Velocity Trap.
    """
    def __init__(self, fitness_func: Callable, dim: int, pop_size: int = 20, max_iter: int = 50,
                 w: float = 0.9, c1: float = 2.0, c2: float = 2.0):
        super().__init__(fitness_func, dim, pop_size, max_iter)
        self.w = w
        self.c1 = c1
        self.c2 = c2
        
        # Initialize sparse positions (10% ones) to combat Curse of Dimensionality
        self.positions = (np.random.rand(self.pop_size, self.dim) < 0.1).astype(int)
        self.velocities = np.zeros((self.pop_size, self.dim))
        
        # Personal best trackers
        self.pbest_positions = self.positions.copy()
        self.pbest_fitness = np.full(self.pop_size, float('inf'))

    def optimize(self) -> Tuple[np.ndarray, float]:
        print(f"[--- Starting V-Shaped BPSO Optimization ---]")
        
        for iteration in range(self.max_iter):
            # 1. Evaluate population fitness
            fitness_vals, f1_vals, feat_counts = self._evaluate_population(self.positions)
            
            # 2. Update personal bests (pBest)
            for i in range(self.pop_size):
                if fitness_vals[i] < self.pbest_fitness[i]:
                    self.pbest_fitness[i] = fitness_vals[i]
                    self.pbest_positions[i] = self.positions[i].copy()
            
            # 3. Update Velocities and Positions
            for i in range(self.pop_size):
                r1, r2 = np.random.rand(self.dim), np.random.rand(self.dim)
                
                cognitive = self.c1 * r1 * (self.pbest_positions[i] - self.positions[i])
                social = self.c2 * r2 * (self.global_best_position - self.positions[i])
                
                self.velocities[i] = (self.w * self.velocities[i]) + cognitive + social
                
                # Updated to: V-Shaped Transfer Function |tanh(x)|
                # Prevents the Zero-Velocity Trap by keeping 0 velocity at 0% flip probability
                probabilities = np.abs(np.tanh(self.velocities[i]))
                
                random_throws = np.random.rand(self.dim)
                flip_mask = (random_throws < probabilities).astype(int)
                
                # XOR operation for Bit-Flip
                self.positions[i] = self.positions[i] ^ flip_mask
            
            # 4. Log convergence history
            self.convergence_curve.append(self.global_best_fitness)
            print(f"[*] BPSO Gen {iteration + 1}/{self.max_iter} | Fit: {self.global_best_fitness:.4f} | Feat: {np.sum(self.global_best_position)}")

        return self.global_best_position, self.global_best_fitness