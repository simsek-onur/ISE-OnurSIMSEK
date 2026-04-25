import numpy as np
from evaluate import evaluate_pair

class Particle:
    def __init__(self, config):
        self.position = np.array([
            np.random.randint(config['feature_mins'][j], config['feature_maxs'][j] + 1)
            for j in range(config['num_features'])
        ])
        self.velocity = np.random.uniform(-1, 1, size=config['num_features'])
        self.personal_best_position = self.position.copy()
        self.personal_best_fitness = 0


def particle_swarm_optimization(budget, config):
    particle_count = 50
    disc_count = 0
    used_budget = 0
    global_best_fitness = 0
    global_best_position = np.zeros(config['num_features'])

    w = 0.7
    c1 = 1.5
    c2 = 1.5

    particle_list = [Particle(config) for _ in range(particle_count)]

    for particle in particle_list:
        disc_count, global_best_fitness, global_best_position = evaluate_particle(
            particle, disc_count, global_best_fitness, global_best_position, config)
        used_budget += 1

    while used_budget < budget:
        for particle in particle_list:
            if used_budget >= budget:
                break

            gender = particle.position[config['sensitive_index']]
            new_velocity = (w * particle.velocity
                          + c1 * np.random.random() * (particle.personal_best_position - particle.position)
                          + c2 * np.random.random() * (global_best_position - particle.position))
            particle.position = particle.position + new_velocity
            particle.velocity = new_velocity
            particle.position = np.clip(particle.position, config['feature_mins'], config['feature_maxs']).astype(int)
            particle.position[config['sensitive_index']] = gender

            disc_count, global_best_fitness, global_best_position = evaluate_particle(
                particle, disc_count, global_best_fitness, global_best_position, config)
            used_budget += 1

    return disc_count / budget


def evaluate_particle(particle, disc_count, global_best_fitness, global_best_position, config):
    is_disc, fitness_score = evaluate_pair(particle.position, config)
    if is_disc:
        disc_count += 1
    if fitness_score > particle.personal_best_fitness:
        particle.personal_best_fitness = fitness_score
        particle.personal_best_position = particle.position.copy()
    if fitness_score > global_best_fitness:
        global_best_fitness = fitness_score
        global_best_position = particle.position.copy()
    return disc_count, global_best_fitness, global_best_position