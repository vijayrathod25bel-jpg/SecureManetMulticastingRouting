import numpy as np
from manet_secure_routing.src.optimization.population import PopulationManager

class CoatiOptimizer:
    def __init__(self, dimension):
        self.dimension = dimension
        
    def exploration_step(self, individual, best_individual, evaluator):
        """Phase 1: Exploration - attacking iguanas on trees."""
        pos = individual.position.copy()
        best_pos = best_individual.position
        
        r = np.random.uniform(0.0, 1.0, size=self.dimension)
        I = np.random.choice([1, 2])
        
        new_pos = pos + r * (best_pos - I * pos)
        new_pos = np.clip(new_pos, 0.0, 1.0)
        
        new_fit = evaluator.evaluate(new_pos)
        if new_fit > individual.fitness:
            individual.position = new_pos
            individual.fitness = new_fit

    def exploitation_step(self, individual, current_iteration, max_iterations, evaluator):
        """Phase 2: Exploitation - predator avoidance / local search."""
        pos = individual.position.copy()
        
        R = 0.2 * (1.0 - float(current_iteration) / max_iterations)
        
        r = np.random.uniform(0.0, 1.0, size=self.dimension)
        new_pos = pos + (1.0 - 2.0 * r) * R * pos
        new_pos = np.clip(new_pos, 0.0, 1.0)
        
        new_fit = evaluator.evaluate(new_pos)
        if new_fit > individual.fitness:
            individual.position = new_pos
            individual.fitness = new_fit
            
    def update_coati(self, individual, best_individual, current_iteration, max_iterations, evaluator):
        """Runs one full COA iteration step for an individual."""
        self.exploration_step(individual, best_individual, evaluator)
        self.exploitation_step(individual, current_iteration, max_iterations, evaluator)

    def optimize(self, evaluator, pop_size=10, max_iterations=100):
        """Runs the standalone COA optimization loop."""
        pop_mgr = PopulationManager(pop_size, self.dimension)
        for ind in pop_mgr.population:
            ind.fitness = evaluator.evaluate(ind.position)
        pop_mgr.update_best()
        
        history = []
        for t in range(max_iterations):
            best_ind = pop_mgr.best_individual
            for ind in pop_mgr.population:
                self.update_coati(ind, best_ind, t, max_iterations, evaluator)
            pop_mgr.update_best()
            history.append(pop_mgr.best_individual.fitness)
        return pop_mgr.best_individual.position, history
