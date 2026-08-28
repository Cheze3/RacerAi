# CLAUDE.md

This file provides guidance to Claude Code (claude.ai/code) when working with code in this repository.

## Commands

No build system, package manifest, or tests. Dependencies (`pygame`, `numpy`) are installed into the system Python 3.12 interpreter.

```bash
python3 game.py    # human-playable run: W/S throttle, A/D steer, SPACE drift
python3 train.py   # evolve AI drivers, rendered live; SPACE skips a generation, close window to stop
```

Both files are top-level scripts with no `if __name__ == "__main__"` guard — importing either one starts a pygame window and the game loop.

## Architecture

Five modules, layered so that human play and AI training share one implementation of the world:

- **`environment.py`** — the rules of the world: screen size, ray-cast sensors, checkpoint gates, road detection, drawing helpers. Imported by everything else; the single place to change track rules.
- **`car.py`** — physics and per-lap state. `Car.update(throttle, steering, dt, track, drift)` takes two continuous control values regardless of whether they came from a keyboard or a network, so both paths get identical physics.
- **`brain.py`** — an 8→8→3 tanh feedforward net. Forward pass only; no backprop or loss.
- **`genetic_algorithm.py`** — fitness, tournament selection, uniform crossover, mutation, elitism.
- **`train.py`** / **`game.py`** — the two entry points, each owning only its own loop, HUD, and control source.

`game.md` is the original single-file prototype that all of this was refactored out of. It is a reference snapshot, not runnable code in the current layout — don't edit it to change behavior.

### The track is the collision geometry

`preview.png` (not `track.png`) is loaded and scaled to 1280×720, and road/off-road is decided per-pixel: near-white (`r,g,b > 200`) is off-road, everything else is drivable (`is_off_road_color`). This drives collision (`is_on_road` samples 4 points around the car), sensor ray termination, and nothing else. Consequences:

- Changing the track image changes physics, sensors, and lap validity all at once.
- `CHECKPOINTS` and `START_POSITION` in `environment.py` are hardcoded pixel coordinates traced from `preview.png` at 1280×720. A new track image means re-tracing all ten gates.

### Angle convention

Angles are **degrees**, with the screen's y-axis inverted: `get_forward` uses `-sin`, offset points rotate by `point.rotate(-angle)`, and the sprite blits with `pygame.transform.rotate(+angle)`. `START_ANGLE = 1.55` is degrees despite looking like radians — it's kept for compatibility with the prototype.

### Checkpoints and lap completion

Gates are line segments crossed in order 1..9, then gate 0 (start/finish) completes the lap, detected by `segments_intersect(prev_position, position, ...)` against the previous frame's position. On lap completion the car sets `alive = False` on purpose — that ends the run, it is not a crash.

### Network I/O contract

`INPUT_SIZE = 8` is `len(RAY_ANGLES)` (7) + 1 for normalized speed, assembled in `Car.get_sensor_inputs`. `OUTPUT_SIZE = 3` is throttle, steering, drift, all in −1..1 from `tanh`; `train.py` clamps the drift output with `max(0.0, ...)` so the net must actively choose to drift. Changing `RAY_ANGLES` requires updating `INPUT_SIZE` to match, and invalidates `best_brain.npz` — `Brain.load` raises a shape-mismatch `ValueError` rather than loading it, and a fresh population must be trained.

### Fitness shaping

`compute_fitness` is deliberately tiered so progress can never be outweighed by proximity: lap complete (1e6 + time bonus) ≫ checkpoints reached (×1000) ≫ distance to the next gate (max 800, a tie-breaker only). Keep that ordering intact when tuning.

### Training knobs

Constants at the top of `train.py` (`POPULATION_SIZE`, `GENERATION_TIME_LIMIT`, `LOAD_SAVED_BRAIN`) and `genetic_algorithm.py` (`MUTATION_RATE`, `MUTATION_STRENGTH`, `ELITE_COUNT`, `TOURNAMENT_SIZE`). Set `LOAD_SAVED_BRAIN = True` to seed the population from `best_brain.npz` (one unmutated copy plus mutated clones) instead of starting from random weights. Any generation beating the best fitness so far overwrites `best_brain.npz` in place.

## Known breakage

`environment.py:33` contains a stray `()` in the `CHECKPOINTS` list between entries 2 and 3. It parses but fails at import time with `TypeError: 'tuple' object is not callable`, so neither entry point runs until it is deleted.
