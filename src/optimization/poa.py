import numpy as np
from manet_secure_routing.src.optimization.population import PopulationManager

class PelicanOptimizer:
    def __init__(self, dimension):
        self.dimension = dimension
        
    def update_pelican(self, individual, best_individual, current_iteration, max_iterations, evaluator):
        """Runs one full Pelican Optimization Algorithm iteration step for an individual."""
        pos = individual.position.copy()
        best_pos = best_individual.position
        
        # Phase 1: Exploration (Moving towards prey)
        r = np.random.uniform(0.0, 1.0, size=self.dimension)
        I = np.random.choice([1, 2])
        new_pos1 = pos + r * (best_pos - I * pos)
        new_pos1 = np.clip(new_pos1, 0.0, 1.0)
        fit1 = evaluator.evaluate(new_pos1)
        if fit1 > individual.fitness:
            individual.position = new_pos1
            individual.fitness = fit1
            pos = new_pos1.copy()
            
        # Phase 2: Exploitation (Wing flapping / local search)
        R = 0.2 * (1.0 - float(current_iteration) / max_iterations)
        r2 = np.random.uniform(0.0, 1.0, size=self.dimension)
        new_pos2 = pos + (1.0 - 2.0 * r2) * R * pos
        new_pos2 = np.clip(new_pos2, 0.0, 1.0)
        fit2 = evaluator.evaluate(new_pos2)
        if fit2 > individual.fitness:
            individual.position = new_pos2
            individual.fitness = fit2

    def optimize(self, evaluator, pop_size=10, max_iterations=100):
        """Runs the standalone POA optimization loop."""
        pop_mgr = PopulationManager(pop_size, self.dimension)
        for ind in pop_mgr.population:
            ind.fitness = evaluator.evaluate(ind.position)
        pop_mgr.update_best()
        
        history = []
        for t in range(max_iterations):
            best_ind = pop_mgr.best_individual
            for ind in pop_mgr.population:
                self.update_pelican(ind, best_ind, t, max_iterations, evaluator)
            pop_mgr.update_best()
            history.append(pop_mgr.best_individual.fitness)
        return pop_mgr.best_individual.position, history
