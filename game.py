import pygame

import environment as env
from car import Car

pygame.init()
screen = pygame.display.set_mode((env.SCREEN_WIDTH, env.SCREEN_HEIGHT))
pygame.display.set_caption("Top Down Car")
clock = pygame.time.Clock()
font = pygame.font.Font(None, 32)

track = env.load_track("preview.png")

car = Car()

run_started = False
start_ticks = 0

running = True
while running:
    dt = clock.tick(60) / 1000

    for event in pygame.event.get():
        if event.type == pygame.QUIT:
            running = False

    keys = pygame.key.get_pressed()

    throttle = 0.0
    if keys[pygame.K_w]:
        throttle = 1.0
    elif keys[pygame.K_s]:
        throttle = -1.0

    steering = 0.0
    if keys[pygame.K_a]:
        steering += 1.0
    if keys[pygame.K_d]:
        steering -= 1.0

    drift = 1.0 if keys[pygame.K_SPACE] else 0.0

    car.update(throttle, steering, dt, track, drift=drift)

    if not run_started and abs(car.speed) > 0.5:
        run_started = True
        start_ticks = pygame.time.get_ticks()

    screen.blit(track, (0, 0))

    env.draw_checkpoints(screen, car.next_checkpoint, car.lap_complete)

    readings, ray_origin = env.get_sensor_readings(track, car.position, car.angle)
    env.draw_sensors(screen, ray_origin, readings)

    car.draw(screen)

    if not car.alive:
        running = False

    speed_text = font.render(f"Speed: {int(car.speed)}", True, "black")
    screen.blit(speed_text, (20, 20))

    progress_text = font.render(
        f"Checkpoint: {car.next_checkpoint}/{len(env.CHECKPOINTS) - 1}"
        if not car.lap_complete else "Lap complete!",
        True,
        "black"
    )
    screen.blit(progress_text, (20, 55))

    if car.lap_complete:
        elapsed = car.finish_time
    elif run_started:
        elapsed = (pygame.time.get_ticks() - start_ticks) / 1000
    else:
        elapsed = 0.0
    time_text = font.render(f"Time: {elapsed:.2f}s", True, "black")
    screen.blit(time_text, (20, 90))

    pygame.display.flip()

pygame.quit()
