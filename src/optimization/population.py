import numpy as np

class Individual:
    def __init__(self, dimension):
        # Priorities for each node in range [0.0, 1.0]
        self.position = np.random.uniform(0.0, 1.0, size=dimension)
        self.fitness = -1e9
        
    def copy(self):
        new_ind = Individual(len(self.position))
        new_ind.position = self.position.copy()
        new_ind.fitness = self.fitness
        return new_ind

class PopulationManager:
    def __init__(self, population_size, dimension):
        self.population_size = population_size
        self.dimension = dimension
        self.population = [Individual(dimension) for _ in range(population_size)]
        self.best_individual = None
        
    def get_mean_fitness(self):
        """Returns average fitness of the current population."""
        return np.mean([ind.fitness for ind in self.population])
        
    def update_best(self):
        """Finds and saves the best individual in the population."""
        current_best = max(self.population, key=lambda ind: ind.fitness)
        
        if self.best_individual is None or current_best.fitness > self.best_individual.fitness:
            self.best_individual = current_best.copy()
            
        return self.best_individual
