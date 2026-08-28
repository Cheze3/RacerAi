"""Shared "rules of the world" for the racing game.

Both the human-playable game (game.py) and the AI trainer (train.py) import
this module, so track rules, sensor rays, and checkpoints are defined in
exactly one place. If this logic gets fixed or tuned, both consumers get the
fix automatically instead of drifting apart.
"""

import math
import pygame

SCREEN_WIDTH = 1280
SCREEN_HEIGHT = 720

# ---------------------------------------------------------------------------
# Sensor rays
# ---------------------------------------------------------------------------
RAY_ANGLES = [-90, -60, -30, 0, 30, 60, 90]   # degrees, relative to car heading
RAY_MAX_DIST = 300
RAY_ORIGIN_OFFSET = 15   # how far ahead of the car's center the rays originate

# ---------------------------------------------------------------------------
# Checkpoints
# ---------------------------------------------------------------------------
# Each checkpoint is a gate (line segment) traced from the actual centerline
# of the track image, perpendicular to the road and spanning its full width.
# The car must cross them in order, 1, 2, 3, ... then cross checkpoint 0
# again (the start/finish line) to complete a lap.
CHECKPOINTS = [
    (515.7, 148.8, 506.1, 57.3),    # 0: start / finish line
    (682.0, 150.1, 682.0, 57.1),    # 1
    (852.8, 144.0, 847.1, 53.2),    # 2
    (1012.0, 144.6, 1029.7, 55.4),  # 3
    (1106.7, 182.2, 1204.5, 188.4), # 4
    (1036.2, 201.8, 1036.6, 292.8), # 5
    (811.8, 281.4, 930.8, 283.8),   # 6
    (903.9, 422.9, 933.8, 338.0),   # 7
    (1054.7, 472.5, 1103.3, 394.4), # 8
    (1108.7, 560.6, 1200.4, 597.9), # 9
    (997.7, 585.7, 993.5, 676.6),   # 10
    (863.9, 561.6, 805.4, 635.1),   # 11
    (781.7, 448.6, 695.4, 480.4),   # 12
    (711.8, 277.6, 638.7, 339.8),   # 13
    (533.0, 195.6, 519.2, 286.6),   # 14
    (335.2, 283.0, 424.5, 312.5),   # 15
    (337.9, 489.0, 415.6, 434.4),   # 16
    (402.2, 572.9, 484.3, 628.2),   # 17
    (281.6, 577.5, 271.2, 666.9),   # 18
    (158.2, 544.6, 82.3, 600.1),    # 19
    (113.7, 411.2, 18.3, 422.2),    # 20
    (108.1, 253.6, 16.0, 241.1),    # 21
    (181.0, 168.1, 153.9, 80.1),    # 22
    (335.0, 150.8, 329.7, 60.0),    # 23
]

CHECKPOINT_COLORS = [
    (255, 0, 0), (255, 128, 0), (255, 255, 0), (128, 255, 0), (0, 255, 0),
    (0, 255, 255), (0, 128, 255), (0, 0, 255), (128, 0, 255), (255, 0, 255),
]

START_POSITION = (511, 104)
START_ANGLE = 1.55   # matches the game's existing convention (degrees, despite the name/value looking like radians)


def load_track(path="preview.png"):
    track = pygame.image.load(path).convert()
    return pygame.transform.scale(track, (SCREEN_WIDTH, SCREEN_HEIGHT))


def get_forward(angle):
    """Return a vector pointing towards the front of the car."""
    radians = math.radians(angle)
    return pygame.Vector2(
        math.cos(radians),
        -math.sin(radians)
    )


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

    Returns (readings, origin) where readings is a list of
    (distance, end_point) tuples, one per ray, in the same order as
    RAY_ANGLES. This is the signal a driving AI reads as input.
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
        closeness = 1 - min(dist / RAY_MAX_DIST, 1)
        color = (int(255 * closeness), int(255 * (1 - closeness)), 0)
        pygame.draw.line(surface, color, origin, end_point, 2)
        pygame.draw.circle(surface, color, (int(end_point.x), int(end_point.y)), 3)


def segments_intersect(p1, p2, p3, p4):
    """Standard segment-segment intersection test (used for checkpoints)."""
    def ccw(a, b, c):
        return (c.y - a.y) * (b.x - a.x) > (b.y - a.y) * (c.x - a.x)

    return (ccw(p1, p3, p4) != ccw(p2, p3, p4)) and (ccw(p1, p2, p3) != ccw(p1, p2, p4))


def draw_checkpoints(surface, next_checkpoint, lap_complete):
    """Draw all gates, highlighting whichever one is next for a single car."""
    for i, (x1, y1, x2, y2) in enumerate(CHECKPOINTS):
        color = CHECKPOINT_COLORS[i % len(CHECKPOINT_COLORS)]
        is_target = (i == next_checkpoint) and not lap_complete
        if i != 0 and i < next_checkpoint:
            color = (120, 120, 120)
        width = 6 if is_target else 3
        pygame.draw.line(surface, color, (x1, y1), (x2, y2), width)


def draw_checkpoints_plain(surface):
    """Draw all gates in their own colors, no per-car highlighting. Used
    during AI training where many cars are at different checkpoints at once."""
    for i, (x1, y1, x2, y2) in enumerate(CHECKPOINTS):
        pygame.draw.line(surface, CHECKPOINT_COLORS[i % len(CHECKPOINT_COLORS)], (x1, y1), (x2, y2), 3)
