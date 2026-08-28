import pygame
import math

pygame.init()
screen = pygame.display.set_mode((1280, 720))
pygame.display.set_caption("Top Down Car")
clock = pygame.time.Clock()

position = pygame.Vector2(
    screen.get_width() / 2,
    screen.get_height() / 2
)

angle = 1.55
speed = 0
velocity = pygame.Vector2()

track = pygame.image.load("preview.png").convert() #Background image
track = pygame.transform.scale(track, (1280, 720))

ACCELERATION = 300
BRAKE_POWER = 600
MAX_SPEED = 200
MAX_REVERSE_SPEED = 100

COAST_DRAG = 250
ROLLING_RESISTANCE = 0.8

MAX_STEERING = 160       # degrees/second at full speed
STEERING_RESPONSE = 1.0

NORMAL_GRIP = 10
DRIFT_GRIP = 1.5

position = pygame.Vector2(511, 104)

# ---------------------------------------------------------------------------
# Sensor rays
# ---------------------------------------------------------------------------
# Rays are cast from a point on the front half of the car, fanned out across
# the forward-facing 180 degree arc (-90..+90 relative to heading). Each ray
# reports how far it travels before leaving the road, which is exactly the
# kind of "distance to wall" signal a driving AI would use as input.
RAY_ANGLES = [-90, -60, -30, 0, 30, 60, 90]   # degrees, relative to car heading
RAY_MAX_DIST = 300
RAY_ORIGIN_OFFSET = 15   # how far ahead of the car's center the rays originate

# ---------------------------------------------------------------------------
# Checkpoints
# ---------------------------------------------------------------------------
# Each checkpoint is a gate (a line segment) drawn across the road, traced
# from the actual centerline of track.png so every gate sits perpendicular
# to the road and spans its full width. The car must cross them in order,
# 1, 2, 3, ... and then cross checkpoint 0 again (the start/finish line) to
# complete a lap.
CHECKPOINTS = [
    (515.6, 147.8, 506.1, 57.3),    # 0: start / finish line
    (919.9, 143.6, 918.0, 52.6),    # 1
    (1067.9, 201.2, 1071.9, 292.1), # 2
    (942.9, 431.7, 961.4, 341.6),   # 3
    (1055.8, 579.6, 1072.8, 668.0), # 4
    (781.7, 448.6, 694.4, 480.7),   # 5
    (447.5, 191.4, 467.8, 278.1),   # 6
    (415.5, 569.1, 509.5, 549.5),   # 7
    (140.2, 522.1, 58.8, 571.1),    # 8
    (139.1, 194.0, 78.9, 125.8),    # 9
]

CHECKPOINT_COLORS = [
    (255, 0, 0), (255, 128, 0), (255, 255, 0), (128, 255, 0), (0, 255, 0),
    (0, 255, 255), (0, 128, 255), (0, 0, 255), (128, 0, 255), (255, 0, 255),
]

next_checkpoint = 1          # index into CHECKPOINTS the car must cross next
lap_complete = False

# ---------------------------------------------------------------------------
# Stopwatch
# ---------------------------------------------------------------------------
run_started = False
start_ticks = 0
finish_time = None


def get_forward(angle):
    """Return a vector pointing towards the front of the car."""
    radians = math.radians(angle)
    return pygame.Vector2(
        math.cos(radians),
        -math.sin(radians)
    )


def draw_car(surface, position, angle):
    car_surface = pygame.Surface((35, 18), pygame.SRCALPHA)

    pygame.draw.rect(
        car_surface,
        "red",
        (0, 0, 35, 18),
        border_radius=3
    )

    pygame.draw.rect(
        car_surface,
        "lightblue",
        (24, 3, 7, 12),
        border_radius=2
    )

    pygame.draw.rect(car_surface, "black", (5, -1, 6, 4))
    pygame.draw.rect(car_surface, "black", (5, 15, 6, 4))

    pygame.draw.rect(car_surface, "black", (24, -1, 6, 4))
    pygame.draw.rect(car_surface, "black", (24, 15, 6, 4))

    rotated = pygame.transform.rotate(car_surface, angle)
    rect = rotated.get_rect(center=position)
    surface.blit(rotated, rect)


def is_off_road_color(color):
    """White (or near-white) background counts as off the track. Anything
    else -- the black road surface, or a colored checkpoint stripe -- is a
    valid driving surface."""
    return color.r > 200 and color.g > 200 and color.b > 200


def is_on_road(track, position, angle):
    points = [
        pygame.Vector2(15, 0),    # front
        pygame.Vector2(-15, 0),   # back
        pygame.Vector2(0, 7),     # one side
        pygame.Vector2(0, -7),    # other side
    ]

    for point in points:
        rotated_point = point.rotate(-angle)
        world_point = position + rotated_point

        x, y = int(world_point.x), int(world_point.y)

        # Leaving the image counts as leaving the road
        if not (0 <= x < track.get_width() and
                0 <= y < track.get_height()):
            return False

        color = track.get_at((x, y))

        # The moment ANY of the 4 sample points touches white, the car is
        # off the track -- not just when all 4 do.
        if is_off_road_color(color):
            return False

    return True


def is_road_pixel(track, x, y):
    """Same road/off-road rule as is_on_road, but for a single raw pixel."""
    if not (0 <= x < track.get_width() and 0 <= y < track.get_height()):
        return False
    color = track.get_at((x, y))
    return not is_off_road_color(color)


def cast_ray(track, origin, direction, max_dist):
    """March outward from origin until leaving the road (or hitting max_dist).

    Returns (distance, end_point).
    """
    step = 2
    dist = 0
    point = pygame.Vector2(origin)
    while dist < max_dist:
        point = origin + direction * dist
        if not is_road_pixel(track, int(point.x), int(point.y)):
            return dist, point
        dist += step
    return max_dist, origin + direction * max_dist


def get_sensor_readings(track, position, angle):
    """Cast all sensor rays from the front half of the car.

    Returns a list of (distance, end_point) tuples, one per ray, in the same
    order as RAY_ANGLES. This is the signal a driving AI would read.
    """
    forward = get_forward(angle)
    origin = position + forward * RAY_ORIGIN_OFFSET

    readings = []
    for ray_angle in RAY_ANGLES:
        direction = get_forward(angle + ray_angle)
        dist, end_point = cast_ray(track, origin, direction, RAY_MAX_DIST)
        readings.append((dist, end_point))
    return readings, origin


def draw_sensors(surface, origin, readings):
    for dist, end_point in readings:
        # Green when clear, red when close to a wall
        closeness = 1 - min(dist / RAY_MAX_DIST, 1)
        color = (
            int(255 * closeness),
            int(255 * (1 - closeness)),
            0
        )
        pygame.draw.line(surface, color, origin, end_point, 2)
        pygame.draw.circle(surface, color, (int(end_point.x), int(end_point.y)), 3)


def segments_intersect(p1, p2, p3, p4):
    """Standard segment-segment intersection test (used for checkpoints)."""
    def ccw(a, b, c):
        return (c.y - a.y) * (b.x - a.x) > (b.y - a.y) * (c.x - a.x)

    return (ccw(p1, p3, p4) != ccw(p2, p3, p4)) and (ccw(p1, p2, p3) != ccw(p1, p2, p4))


def draw_checkpoints(surface, next_checkpoint, lap_complete):
    for i, (x1, y1, x2, y2) in enumerate(CHECKPOINTS):
        color = CHECKPOINT_COLORS[i]
        is_target = (i == next_checkpoint) and not lap_complete
        if i != 0 and i < next_checkpoint:
            # Already passed this lap
            color = (120, 120, 120)
        width = 6 if is_target else 3
        pygame.draw.line(surface, color, (x1, y1), (x2, y2), width)


running = True
prev_position = pygame.Vector2(position)

while running:
    dt = clock.tick(60) / 1000

    for event in pygame.event.get():
        if event.type == pygame.QUIT:
            running = False

    keys = pygame.key.get_pressed()

    forward = get_forward(angle)


    if keys[pygame.K_w]:
        speed += ACCELERATION * dt

    elif keys[pygame.K_s]:
        if speed > 0:
            speed -= BRAKE_POWER * dt
        else:
            speed -= ACCELERATION * 0.6 * dt

    else:
        if speed > 0:
            speed = max(0, speed - COAST_DRAG * dt)
        elif speed < 0:
            speed = min(0, speed + COAST_DRAG * dt)

    speed = max(-MAX_REVERSE_SPEED, min(MAX_SPEED, speed))

    speed_factor = min(abs(speed) / MAX_SPEED, 1)

    if abs(speed) > 5:
        steering_amount = MAX_STEERING * speed_factor

        if keys[pygame.K_a]:
            # Reverse steering direction when reversing
            direction = 1 if speed >= 0 else -1
            angle += steering_amount * direction * dt

        if keys[pygame.K_d]:
            direction = 1 if speed >= 0 else -1
            angle -= steering_amount * direction * dt


    # The desired velocity is straight ahead based on the car's speed
    desired_velocity = forward * speed

    drifting = keys[pygame.K_SPACE]
    grip = DRIFT_GRIP if drifting else NORMAL_GRIP

    # Instead of immediately forcing velocity to follow the car,
    # smoothly blend it toward the direction the car is facing.
    velocity += (desired_velocity - velocity) * min(grip * dt, 1)

    prev_position = pygame.Vector2(position)
    position += velocity * dt

    # Keep the car within the screen
    position.x = max(0, min(screen.get_width(), position.x))
    position.y = max(0, min(screen.get_height(), position.y))

    # --- Stopwatch: start on first movement ---
    if not run_started and abs(speed) > 0.5:
        run_started = True
        start_ticks = pygame.time.get_ticks()

    # --- Checkpoints: did we cross the next required gate this frame? ---
    if not lap_complete:
        gx1, gy1, gx2, gy2 = CHECKPOINTS[next_checkpoint]
        gate_a = pygame.Vector2(gx1, gy1)
        gate_b = pygame.Vector2(gx2, gy2)
        if segments_intersect(prev_position, position, gate_a, gate_b):
            if next_checkpoint == 0:
                lap_complete = True
                finish_time = (pygame.time.get_ticks() - start_ticks) / 1000
            else:
                next_checkpoint = (next_checkpoint + 1) % len(CHECKPOINTS)

    screen.blit(track, (0, 0))

    draw_checkpoints(screen, next_checkpoint, lap_complete)

    readings, ray_origin = get_sensor_readings(track, position, angle)
    draw_sensors(screen, ray_origin, readings)

    draw_car(screen, position, angle)

    if not is_on_road(track, position, angle):
        running = False


    font = pygame.font.Font(None, 32)
    speed_text = font.render(
        f"Speed: {int(speed)}",
        True,
        "black"
    )
    screen.blit(speed_text, (20, 20))

    # Lap progress
    progress_text = font.render(
        f"Checkpoint: {next_checkpoint}/{len(CHECKPOINTS) - 1}"
        if not lap_complete else "Lap complete!",
        True,
        "black"
    )
    screen.blit(progress_text, (20, 55))

    # Stopwatch display
    if lap_complete:
        elapsed = finish_time
    elif run_started:
        elapsed = (pygame.time.get_ticks() - start_ticks) / 1000
    else:
        elapsed = 0.0
    time_text = font.render(f"Time: {elapsed:.2f}s", True, "black")
    screen.blit(time_text, (20, 90))

    print(f"position: {position}, speed: {speed}, angle: {angle}")
    pygame.display.flip()

pygame.quit()