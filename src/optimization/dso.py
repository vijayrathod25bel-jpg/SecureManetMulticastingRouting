import numpy as np
from manet_secure_routing.src.optimization.population import PopulationManager

class DolphinOptimizer:
    def __init__(self, dimension):
        self.dimension = dimension
        
    def echolocation_and_reception(self, individual, best_individual, evaluator):
        """Search/Call/Reception phase: move towards the best known location (prey)."""
        pos = individual.position.copy()
        best_pos = best_individual.position
        
        r = np.random.uniform(0.0, 1.0, size=self.dimension)
        new_pos = pos + r * (best_pos - pos)
        new_pos = np.clip(new_pos, 0.0, 1.0)
        
        new_fit = evaluator.evaluate(new_pos)
        if new_fit > individual.fitness:
            individual.position = new_pos
            individual.fitness = new_fit

    def predation_refinement(self, individual, best_individual, evaluator):
        """Predation phase: tight local refinement around the best solution."""
        best_pos = best_individual.position
        
        R_pred = 0.05
        
        r = np.random.uniform(0.0, 1.0, size=self.dimension)
        new_pos = best_pos + (1.0 - 2.0 * r) * R_pred * best_pos
        new_pos = np.clip(new_pos, 0.0, 1.0)
        
        new_fit = evaluator.evaluate(new_pos)
        if new_fit > individual.fitness:
            individual.position = new_pos
            individual.fitness = new_fit
            
    def update_dolphin(self, individual, best_individual, evaluator):
        """Runs one full DSO iteration step for an individual."""
        self.echolocation_and_reception(individual, best_individual, evaluator)
        self.predation_refinement(individual, best_individual, evaluator)

    def optimize(self, evaluator, pop_size=10, max_iterations=100):
        """Runs the standalone DSO optimization loop."""
        pop_mgr = PopulationManager(pop_size, self.dimension)
        for ind in pop_mgr.population:
            ind.fitness = evaluator.evaluate(ind.position)
        pop_mgr.update_best()
        
        history = []
        for t in range(max_iterations):
            best_ind = pop_mgr.best_individual
            for ind in pop_mgr.population:
                self.update_dolphin(ind, best_ind, evaluator)
            pop_mgr.update_best()
            history.append(pop_mgr.best_individual.fitness)
        return pop_mgr.best_individual.position, history
