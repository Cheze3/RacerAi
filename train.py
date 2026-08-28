"""Train a population of AI drivers, generation over generation.

Renders every car of the current generation at once so you can watch the
population improve in real time. Close the window to stop.
"""

import os

import pygame

import environment as env
import genetic_algorithm as ga
from brain import Brain
from car import Car

POPULATION_SIZE = 30
GENERATION_TIME_LIMIT = 25.0   # seconds before a generation is cut off

BRAIN_SAVE_PATH = "best_brain.npz"
LOAD_SAVED_BRAIN = True   # set True to resume training from the saved best brain
                           # instead of starting the population from scratch

pygame.init()
screen = pygame.display.set_mode((env.SCREEN_WIDTH, env.SCREEN_HEIGHT))
pygame.display.set_caption("AI Training")
clock = pygame.time.Clock()
font = pygame.font.Font(None, 28)

track = env.load_track("preview.png")


def new_generation(brains):
    return [Car() for _ in brains]


def make_initial_population():
    if LOAD_SAVED_BRAIN and os.path.exists(BRAIN_SAVE_PATH):
        seed = Brain.load(BRAIN_SAVE_PATH)
        print(f"Resuming from saved brain: {BRAIN_SAVE_PATH}")
        population = [seed.clone()]   # keep one unmutated copy of the best-so-far
        for _ in range(POPULATION_SIZE - 1):
            clone = seed.clone()
            ga.mutate(clone)
            population.append(clone)
        return population

    if LOAD_SAVED_BRAIN:
        print(f"No saved brain found at '{BRAIN_SAVE_PATH}', starting fresh.")
    return [Brain() for _ in range(POPULATION_SIZE)]


brains = make_initial_population()
cars = new_generation(brains)
generation = 1
gen_timer = 0.0
best_fitness_ever = 0.0
skip_generation = False

running = True
while running:
    dt = clock.tick(60) / 1000

    for event in pygame.event.get():
        if event.type == pygame.QUIT:
            running = False
        elif event.type == pygame.KEYDOWN and event.key == pygame.K_SPACE:
            skip_generation = True

    gen_timer += dt
    any_alive = False

    for car, brain in zip(cars, brains):
        if not car.alive:
            continue
        any_alive = True
        inputs, _, _ = car.get_sensor_inputs(track)
        throttle, steering, drift_output = brain.forward(inputs)
        # tanh gives -1..1; treat negative as "no drift" and only the
        # positive half as a drift amount, so the network has to actively
        # choose to drift rather than drifting by default.
        drift = max(0.0, drift_output)
        car.update(throttle, steering, dt, track, drift=drift)

    # --- End of generation: everyone's dead/finished, or time ran out ---
    if not any_alive or gen_timer >= GENERATION_TIME_LIMIT or skip_generation:
        fitnesses = [ga.compute_fitness(car) for car in cars]
        best_fitness = max(fitnesses)
        finishers = sum(1 for c in cars if c.lap_complete)
        # A finished car wraps next_checkpoint back to 0, so treat it as
        # having reached the final checkpoint rather than letting it drag
        # the "best checkpoint reached" number down below actual stragglers.
        best_checkpoint = max(
            len(env.CHECKPOINTS) if c.lap_complete else c.next_checkpoint
            for c in cars
        )
        skip_note = " (skipped by user)" if skip_generation and any_alive else ""
        print(
            f"Generation {generation}: best fitness={best_fitness:.1f}  "
            f"finishers={finishers}  best checkpoint reached={best_checkpoint}{skip_note}"
        )

        if best_fitness > best_fitness_ever:
            best_fitness_ever = best_fitness
            best_brain = brains[fitnesses.index(best_fitness)]
            best_brain.save(BRAIN_SAVE_PATH)
            print(f"  New best! Saved brain to '{BRAIN_SAVE_PATH}' (fitness={best_fitness:.1f})")

        brains = ga.evolve_population(brains, fitnesses, POPULATION_SIZE)
        cars = new_generation(brains)
        generation += 1
        gen_timer = 0.0
        skip_generation = False
        continue

    # --- Draw everything ---
    screen.blit(track, (0, 0))
    env.draw_checkpoints_plain(screen)

    for car in cars:
        if car.lap_complete:
            color = "gold"
        elif car.alive:
            color = "red"
        else:
            color = (120, 120, 120)
        car.draw(screen, color=color)

    alive_count = sum(1 for c in cars if c.alive)
    hud_lines = [
        f"Generation: {generation}",
        f"Alive: {alive_count}/{POPULATION_SIZE}",
        f"Time: {gen_timer:.1f}s / {GENERATION_TIME_LIMIT:.0f}s",
        f"Best fitness ever: {best_fitness_ever:.0f}",
        "Press SPACE to skip generation",
    ]
    for i, line in enumerate(hud_lines):
        text = font.render(line, True, "black")
        screen.blit(text, (20, 20 + i * 28))

    pygame.display.flip()

pygame.quit()