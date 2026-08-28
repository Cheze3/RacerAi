"""Selection, crossover, and mutation for evolving a population of Brains."""

import math
import random

import numpy as np

import environment as env
from brain import Brain

MUTATION_RATE = 0.10       # fraction of weights that get mutated
MUTATION_STRENGTH = 0.30   # size of the random nudge applied
ELITE_COUNT = 4            # top performers carried over unchanged
TOURNAMENT_SIZE = 3


def compute_fitness(car):
    """Higher is better. Reaching each checkpoint dominates the score, with
    finishing the lap dominating everything else, and finishing faster
    scoring higher still. Distance to the next checkpoint is only a small
    tie-breaker between cars that reached the same checkpoint, so it can
    never outweigh actual progress. The cap is sized to roughly one
    checkpoint's spacing so it still discriminates positions within a
    segment without ever approaching a full checkpoint's worth of fitness."""
    if car.lap_complete:
        return 1_000_000 + 100_000 / max(car.finish_time, 0.01)

    fitness = car.next_checkpoint * 1000

    gx1, gy1, gx2, gy2 = env.CHECKPOINTS[car.next_checkpoint]
    mid_x, mid_y = (gx1 + gx2) / 2, (gy1 + gy2) / 2
    dist_to_next = math.hypot(car.position.x - mid_x, car.position.y - mid_y)
    fitness += max(0, 200 - dist_to_next)

    return fitness


def _tournament_select(brains_with_fitness):
    contenders = random.sample(brains_with_fitness, TOURNAMENT_SIZE)
    return max(contenders, key=lambda bf: bf[1])[0]


def crossover(parent_a, parent_b):
    flat_a = parent_a.get_weights_flat()
    flat_b = parent_b.get_weights_flat()
    mask = np.random.rand(len(flat_a)) < 0.5
    child_flat = np.where(mask, flat_a, flat_b)
    child = Brain()
    child.set_weights_flat(child_flat)
    return child


def mutate(brain):
    flat = brain.get_weights_flat()
    mutation_mask = np.random.rand(len(flat)) < MUTATION_RATE
    noise = np.random.normal(0, MUTATION_STRENGTH, len(flat))
    flat = np.where(mutation_mask, flat + noise, flat)
    brain.set_weights_flat(flat)


def evolve_population(brains, fitnesses, population_size):
    """Given this generation's brains and their fitness scores, produce the
    next generation's brains."""
    brains_with_fitness = list(zip(brains, fitnesses))
    brains_with_fitness.sort(key=lambda bf: bf[1], reverse=True)

    next_gen = [bf[0].clone() for bf in brains_with_fitness[:ELITE_COUNT]]

    while len(next_gen) < population_size:
        parent_a = _tournament_select(brains_with_fitness)
        parent_b = _tournament_select(brains_with_fitness)
        child = crossover(parent_a, parent_b)
        mutate(child)
        next_gen.append(child)

    return next_gen
