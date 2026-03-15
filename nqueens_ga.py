#!/usr/bin/env python3
"""
Genetic Algorithm solution for N-Queens problem on an m x m chessboard.
"""

import random
import sys
from typing import List, Tuple

def create_individual(size: int) -> List[int]:
    """Create a random permutation of columns for each row."""
    return random.sample(range(size), size)

def fitness(individual: List[int]) -> int:
    """
    Compute fitness as number of non-attacking pairs.
    Maximum non-attacking pairs = C(n,2) = n*(n-1)/2.
    Returns fitness value (higher is better).
    """
    n = len(individual)
    max_pairs = n * (n - 1) // 2
    conflicts = 0
    for i in range(n):
        for j in range(i + 1, n):
            # same column
            if individual[i] == individual[j]:
                conflicts += 1
            # diagonal
            elif abs(individual[i] - individual[j]) == abs(i - j):
                conflicts += 1
    return max_pairs - conflicts

def selection(population: List[List[int]], fitnesses: List[int], tournament_size: int = 3) -> List[int]:
    """Tournament selection."""
    selected = []
    for _ in range(len(population)):
        aspirants = random.sample(list(zip(population, fitnesses)), tournament_size)
        aspirants.sort(key=lambda x: x[1], reverse=True)
        selected.append(aspirants[0][0])
    return selected

def crossover(parent1: List[int], parent2: List[int]) -> Tuple[List[int], List[int]]:
    """Order crossover (OX)."""
    size = len(parent1)
    if size < 2:
        return parent1[:], parent2[:]
    # choose two crossover points
    start, end = sorted(random.sample(range(size), 2))
    # initialize children with placeholders
    child1 = [None] * size
    child2 = [None] * size
    # copy segment from parents
    child1[start:end+1] = parent1[start:end+1]
    child2[start:end+1] = parent2[start:end+1]
    # fill remaining positions
    def fill_child(child, parent):
        ptr = 0
        for i in range(size):
            if child[i] is None:
                # find next gene from parent not already in child
                while parent[ptr] in child:
                    ptr += 1
                child[i] = parent[ptr]
                ptr += 1
    fill_child(child1, parent2)
    fill_child(child2, parent1)
    return child1, child2

def mutate(individual: List[int], mutation_rate: float) -> None:
    """Swap mutation."""
    for i in range(len(individual)):
        if random.random() < mutation_rate:
            j = random.randrange(len(individual))
            individual[i], individual[j] = individual[j], individual[i]

def genetic_algorithm(size: int, population_size: int = 100,
                      mutation_rate: float = 0.01, max_generations: int = 1000,
                      tournament_size: int = 5, elitism: bool = True) -> Tuple[List[int], int]:
    """Run GA and return best individual and generation found."""
    # initialize population
    population = [create_individual(size) for _ in range(population_size)]
    best_fitness_history = []
    
    for generation in range(max_generations):
        # evaluate fitness
        fitnesses = [fitness(ind) for ind in population]
        best_fitness = max(fitnesses)
        best_fitness_history.append(best_fitness)
        
        # check for solution (fitness equals max pairs)
        max_pairs = size * (size - 1) // 2
        if best_fitness == max_pairs:
            # solution found
            best_idx = fitnesses.index(best_fitness)
            return population[best_idx], generation
        
        # selection
        selected = selection(population, fitnesses, tournament_size)
        
        # create next generation
        next_population = []
        if elitism:
            # keep best individual
            best_idx = fitnesses.index(best_fitness)
            next_population.append(population[best_idx][:])
        
        # generate offspring
        while len(next_population) < population_size:
            parent1, parent2 = random.sample(selected, 2)
            child1, child2 = crossover(parent1, parent2)
            mutate(child1, mutation_rate)
            mutate(child2, mutation_rate)
            next_population.append(child1)
            if len(next_population) < population_size:
                next_population.append(child2)
        
        population = next_population
    
    # return best of last generation
    fitnesses = [fitness(ind) for ind in population]
    best_idx = fitnesses.index(max(fitnesses))
    return population[best_idx], max_generations

def print_board(individual: List[int]) -> None:
    """Print chessboard with queens."""
    size = len(individual)
    for row in range(size):
        line = ['.'] * size
        line[individual[row]] = 'Q'
        print(' '.join(line))
    print()

def main():
    """Test the GA for various board sizes."""
    test_sizes = [4, 5, 6, 8, 10]
    for size in test_sizes:
        print(f"\nSolving {size}-Queens problem:")
        solution, generations = genetic_algorithm(size, population_size=200,
                                                  mutation_rate=0.02, max_generations=5000)
        max_pairs = size * (size - 1) // 2
        fit = fitness(solution)
        print(f"Found solution in {generations} generations (fitness {fit}/{max_pairs}):")
        print(f"Column positions per row: {solution}")
        print_board(solution)

if __name__ == "__main__":
    main()