import random
import numpy as np
from matplotlib import pyplot as plt
from mpl_toolkits.mplot3d import Axes3D
import math
def objective_function(variables):
    variables[2] = 0
    return func(variables[0],variables[1],variables[2])
def De(T):
    if T<1200000:
        return 1 - 0.42 / 1200000 * T
    else:
        return 2.32 - 0.58 / 4000000 * T
def little_e(E,T):
    if E >= 1.5*T:
        return 1
    else:
        return E/(1.5*T)
def func(R, E, Inf):
    mode = 1
    gamma_1=0.1
    gamma_2=0.9
    C = 245.8
    miu = 0.23
    P = 31685
    Y = E
    I = 49467
    Z = 1
    xi = 0
    k1 = -0.3
    beta =1
    S = (1 + pow(R, gamma_1)) * (1+pow(Inf,gamma_2)) * pow(Z, beta) * math.exp(xi)
    T = S / (C + R)
    e = little_e(E,T)
    D = De(T)
    pi = S - Inf * ((1 / Y) + miu) + T * R - E
    pi_bar = pi / P
    pi_p = pi / I - pi_bar
    if R <= 0 or E <= 0 or T>1600000:
        mode = 0
    D = 1 - k1 * T
    S = 2.95 * 10 ** (8)

    x=pi_p
    y=D
    z=e
    Dplus = math.sqrt((16/49) * (0.23 - x)**2 / (0.25**2 + x**2) +
                      (1/49) * (1 - y)**2 / (1 + 0.58**2 + y**2) +
                      (4/49) * (1 - z)**2 / (1 + z**2))
    Dminus = math.sqrt((16/49) * (x)**2 / (0.23**2 + x**2) +
                       (1/49) * (y)**2 / (1 + 0.58**2 + y**2) +
                       (4/49) * (z)**2 / (1 + z**2))
    return Dminus/(Dplus + Dminus)*mode

def init_population(pop_size, gene_length, n_variables):
    population = []
    for _ in range(pop_size):
        chromosomes = [[random.randint(0, 1) for _ in range(gene_length)] for _ in range(n_variables)]
        population.append(chromosomes)
    return population
def decode_chromosome(chromosome, bounds):
    r_min, r_max = bounds
    t = sum(val * (2 ** idx) for idx, val in enumerate(reversed(chromosome)))
    return r_min + (r_max - r_min) * t / (2 ** len(chromosome) - 1)
def fitness(individual, bounds_list):
    decoded_vars = [decode_chromosome(chrom, bound) for chrom, bound in zip(individual, bounds_list)]
    return objective_function(decoded_vars)

def selection(population, bounds_list):
    fits = [fitness(ind, bounds_list) for ind in population]
    total_fit = sum(fits)
    probabilities = [fit / total_fit for fit in fits]
    selected = random.choices(population, weights=probabilities, k=len(population))
    return selected

def crossover(parents, crossover_rate, n_variables):
    offspring = []
    for i in range(0, len(parents), 2):
        parent1 = parents[i]
        parent2 = parents[i + 1] if i + 1 < len(parents) else parents[i]
        if random.random() < crossover_rate:
            point = random.randint(1, len(parent1[0]) - 1)
            child1 = [parent1[j][:point] + parent2[j][point:] for j in range(n_variables)]
            child2 = [parent2[j][:point] + parent1[j][point:] for j in range(n_variables)]
            offspring.extend([child1, child2])
        else:
            offspring.extend([parent1, parent2])
    return offspring

def mutate(offspring, mutation_rate):
    for i in range(len(offspring)):
        for j in range(len(offspring[i])):
            for k in range(len(offspring[i][j])):
                if random.random() < mutation_rate:
                    offspring[i][j][k] = 1 - offspring[i][j][k]
    return offspring

def genetic_algorithm(bounds_list, pop_size, gene_length, crossover_rate, mutation_rate, n_generations, n_variables):
    population = init_population(pop_size, gene_length, n_variables)
    best_solution, best_fitness = None, float('-inf')
    picmat_x = []
    picmat_y = []
    scatter_data = []
    for generation in range(n_generations):
        parents = selection(population, bounds_list)
        children = crossover(parents, crossover_rate, n_variables)
        new_population = mutate(children, mutation_rate)

        for individual in new_population:
            current_fitness = fitness(individual, bounds_list)
            if current_fitness > best_fitness:
                best_solution, best_fitness = individual, current_fitness

        population = new_population
        picmat_x.append(generation)
        picmat_y.append(best_fitness)
        best_vars = [decode_chromosome(chrom, bound) for chrom, bound in zip(best_solution, bounds_list)]
        scatter_data.append(best_vars)
        print(f"Generation {generation}: Best Fitness = {best_fitness:.4f}")
        print(f"Best Solution: vars = {best_vars}, f(vars) = {objective_function(best_vars):.4f}")
    return best_vars, picmat_x, picmat_y, scatter_data

    bounds_list = [(0, 2), (0,8000000), (0, 8000000)]
    pop_size = 100
    gene_length = 16
    crossover_rate = 0.5
    mutation_rate = 0.01
    n_generations = 100
    n_variables = 3

    best_vars, picmat_x, picmat_y, scatter_data = genetic_algorithm(bounds_list, pop_size, gene_length, crossover_rate,
                                                                    mutation_rate, n_generations, n_variables)

plt.figure(figsize=(25, 8))
# line plot
plt.subplot(1, 2, 1)
plt.plot(picmat_x, picmat_y, label='Best Fitness over Generations', linestyle='--')
plt.xlabel('Generation')
plt.ylabel('Fitness')
plt.xscale('log')
plt.yscale('log')
plt.grid(True, linestyle='--')
plt.title('Genetic Algorithm Progress')
plt.legend()
plt.savefig('C:', dpi=300, bbox_inches='tight')

# scatter plot with 3D visualization
fig = plt.figure(figsize=(25, 8))
ax = fig.add_subplot(122, projections='3d')
scatter_data = np.array(scatter_data)
sc = ax.scatter(scatter_data[:, 0], scatter_data[:, 1], scatter_data[:, 2], c=picmat_x, cmap='magma', marker='o')
plt.colorbar(sc, label='Generation')
ax.set_xlabel('R')
ax.set_ylabel('Inf')
ax.set_zlabel('E')
ax.grid(True)
ax.title.set_text('Scatter Plot of Best Individual per Generation')
plt.savefig('C:', dpi=300, bbox_inches='tight')
plt.show()