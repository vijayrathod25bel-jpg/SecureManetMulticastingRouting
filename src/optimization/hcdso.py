import numpy as np
from manet_secure_routing.src.optimization.population import PopulationManager
from manet_secure_routing.src.optimization.coa import CoatiOptimizer
from manet_secure_routing.src.optimization.dso import DolphinOptimizer

class HCDSO:
    def __init__(self, dimension, pop_size=10, max_iterations=100):
        self.dimension = dimension
        self.pop_size = pop_size
        self.max_iterations = max_iterations
        
        self.pop_mgr = PopulationManager(pop_size, dimension)
        self.coa = CoatiOptimizer(dimension)
        self.dso = DolphinOptimizer(dimension)
        
    def optimize(self, evaluator, pop_size=None, max_iterations=None):
        """
        Runs the HCDSO optimization loop.
        evaluator: object with evaluate(position) returning float fitness
        """
        if pop_size is not None:
            self.pop_size = pop_size
            # Re-initialize population manager if population size changes
            self.pop_mgr = PopulationManager(pop_size, self.dimension)
        if max_iterations is not None:
            self.max_iterations = max_iterations
        # 1. Initial fitness evaluation
        for ind in self.pop_mgr.population:
            ind.fitness = evaluator.evaluate(ind.position)
            
        self.pop_mgr.update_best()
        
        history = []
        
        # 2. Main iterative loop
        for t in range(self.max_iterations):
            mean_fit = self.pop_mgr.get_mean_fitness()
            best_ind = self.pop_mgr.best_individual
            
            # Switch mechanism for each individual
            for ind in self.pop_mgr.population:
                if mean_fit > ind.fitness:
                    # COA Phase (Exploration-oriented)
                    self.coa.update_coati(
                        individual=ind, 
                        best_individual=best_ind, 
                        current_iteration=t, 
                        max_iterations=self.max_iterations, 
                        evaluator=evaluator
                    )
                else:
                    # DSO Phase (Exploitation-oriented)
                    self.dso.update_dolphin(
                        individual=ind, 
                        best_individual=best_ind, 
                        evaluator=evaluator
                    )
                    
            # Update best individual
            self.pop_mgr.update_best()
            best_fitness = self.pop_mgr.best_individual.fitness
            history.append(best_fitness)
            
            if (t + 1) % 10 == 0 or t == 0:
                print(f"[HCDSO] Iteration {t+1}/{self.max_iterations} - Mean Fit: {mean_fit:.4f} - Best Fit: {best_fitness:.4f}")
                
        return self.pop_mgr.best_individual.position, history
