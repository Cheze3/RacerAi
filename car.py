"""Car physics + per-lap state, shared by human play and AI training.

A Car doesn't know or care whether its (throttle, steering) came from a
keyboard or a neural network -- update() takes the same two continuous
values either way, so the exact same physics apply to both.
"""

import pygame

import environment as env

ACCELERATION = 300
BRAKE_POWER = 600
MAX_SPEED = 200
MAX_REVERSE_SPEED = 100

COAST_DRAG = 250

MAX_STEERING = 160       # degrees/second at full speed

NORMAL_GRIP = 10
DRIFT_GRIP = 1.5


class Car:
    def __init__(self, position=None, angle=None):
        self.position = pygame.Vector2(position or env.START_POSITION)
        self.prev_position = pygame.Vector2(self.position)
        self.angle = angle if angle is not None else env.START_ANGLE
        self.speed = 0.0
        self.velocity = pygame.Vector2()

        self.alive = True
        self.next_checkpoint = 1
        self.lap_complete = False
        self.finish_time = None
        self.time_alive = 0.0

    def update(self, throttle, steering, dt, track, drift=0.0):
        """Advance the car by one physics step.

        throttle: -1.0 (full brake/reverse) .. +1.0 (full accelerate)
        steering: -1.0 (full right) .. +1.0 (full left)
        drift: 0.0 (full grip) .. 1.0 (full drift). Grip blends smoothly
               between NORMAL_GRIP and DRIFT_GRIP rather than snapping
               between two fixed states.
        """
        if not self.alive:
            return

        throttle = max(-1.0, min(1.0, throttle))
        steering = max(-1.0, min(1.0, steering))
        drift = max(0.0, min(1.0, drift))

        forward = env.get_forward(self.angle)

        if throttle > 0:
            self.speed += ACCELERATION * throttle * dt
        elif throttle < 0:
            if self.speed > 0:
                self.speed += BRAKE_POWER * throttle * dt
            else:
                self.speed += ACCELERATION * 0.6 * throttle * dt
        else:
            if self.speed > 0:
                self.speed = max(0, self.speed - COAST_DRAG * dt)
            elif self.speed < 0:
                self.speed = min(0, self.speed + COAST_DRAG * dt)

        self.speed = max(-MAX_REVERSE_SPEED, min(MAX_SPEED, self.speed))
        speed_factor = min(abs(self.speed) / MAX_SPEED, 1)

        if abs(self.speed) > 5:
            steering_amount = MAX_STEERING * speed_factor * steering
            direction = 1 if self.speed >= 0 else -1
            self.angle += steering_amount * direction * dt

        desired_velocity = forward * self.speed
        grip = NORMAL_GRIP + (DRIFT_GRIP - NORMAL_GRIP) * drift
        self.velocity += (desired_velocity - self.velocity) * min(grip * dt, 1)

        self.prev_position = pygame.Vector2(self.position)
        self.position += self.velocity * dt

        self.position.x = max(0, min(env.SCREEN_WIDTH, self.position.x))
        self.position.y = max(0, min(env.SCREEN_HEIGHT, self.position.y))

        self.time_alive += dt

        if not env.is_on_road(track, self.position, self.angle):
            self.alive = False
            return

        if not self.lap_complete:
            gx1, gy1, gx2, gy2 = env.CHECKPOINTS[self.next_checkpoint]
            gate_a = pygame.Vector2(gx1, gy1)
            gate_b = pygame.Vector2(gx2, gy2)
            if env.segments_intersect(self.prev_position, self.position, gate_a, gate_b):
                if self.next_checkpoint == 0:
                    self.lap_complete = True
                    self.finish_time = self.time_alive
                    self.alive = False
                else:
                    self.next_checkpoint = (self.next_checkpoint + 1) % len(env.CHECKPOINTS)

    def get_sensor_inputs(self, track):
        """Normalized inputs ready to feed straight into a neural network:
        7 ray distances scaled to [0, 1], plus current speed scaled to
        [-1, 1]. Also returns the raw readings/origin for drawing."""
        readings, origin = env.get_sensor_readings(track, self.position, self.angle)
        inputs = [dist / env.RAY_MAX_DIST for dist, _ in readings]
        inputs.append(self.speed / MAX_SPEED)
        return inputs, readings, origin

    def draw(self, surface, color="red"):
        car_surface = pygame.Surface((35, 18), pygame.SRCALPHA)

        pygame.draw.rect(car_surface, color, (0, 0, 35, 18), border_radius=3)
        pygame.draw.rect(car_surface, "lightblue", (24, 3, 7, 12), border_radius=2)
        pygame.draw.rect(car_surface, "black", (5, -1, 6, 4))
        pygame.draw.rect(car_surface, "black", (5, 15, 6, 4))
        pygame.draw.rect(car_surface, "black", (24, -1, 6, 4))
        pygame.draw.rect(car_surface, "black", (24, 15, 6, 4))

        rotated = pygame.transform.rotate(car_surface, self.angle)
        rect = rotated.get_rect(center=self.position)
        surface.blit(rotated, rect)
