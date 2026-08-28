"""A tiny feedforward neural network -- the "brain" that drives one car.

There's no training math here (no backprop, no loss function). The genetic
algorithm evolves these weights by selection, crossover, and mutation across
generations, so a Brain only ever needs a forward pass.
"""

import numpy as np

INPUT_SIZE = 8    # 7 ray distances + current speed
HIDDEN_SIZE = 8
OUTPUT_SIZE = 3   # throttle, steering, drift (all continuous, -1..1)


class Brain:
    def __init__(self, weights=None):
        if weights is None:
            self.w1 = np.random.uniform(-1, 1, (INPUT_SIZE, HIDDEN_SIZE))
            self.b1 = np.random.uniform(-1, 1, (HIDDEN_SIZE,))
            self.w2 = np.random.uniform(-1, 1, (HIDDEN_SIZE, OUTPUT_SIZE))
            self.b2 = np.random.uniform(-1, 1, (OUTPUT_SIZE,))
        else:
            self.w1, self.b1, self.w2, self.b2 = weights

    def forward(self, inputs):
        x = np.array(inputs, dtype=float)
        hidden = np.tanh(x @ self.w1 + self.b1)
        output = np.tanh(hidden @ self.w2 + self.b2)
        return float(output[0]), float(output[1]), float(output[2])   # throttle, steering, drift

    def get_weights_flat(self):
        return np.concatenate([
            self.w1.flatten(), self.b1.flatten(),
            self.w2.flatten(), self.b2.flatten(),
        ])

    def set_weights_flat(self, flat):
        i = 0
        n = INPUT_SIZE * HIDDEN_SIZE
        self.w1 = flat[i:i + n].reshape(INPUT_SIZE, HIDDEN_SIZE); i += n
        n = HIDDEN_SIZE
        self.b1 = flat[i:i + n].copy(); i += n
        n = HIDDEN_SIZE * OUTPUT_SIZE
        self.w2 = flat[i:i + n].reshape(HIDDEN_SIZE, OUTPUT_SIZE); i += n
        n = OUTPUT_SIZE
        self.b2 = flat[i:i + n].copy(); i += n

    def clone(self):
        return Brain(weights=(
            self.w1.copy(), self.b1.copy(), self.w2.copy(), self.b2.copy()
        ))

    def save(self, path):
        """Save this brain's weights to a .npz file."""
        np.savez(path, w1=self.w1, b1=self.b1, w2=self.w2, b2=self.b2)

    @classmethod
    def load(cls, path):
        """Load a brain previously saved with save(). Raises a clear error
        if the saved weights don't match the network's current shape (e.g.
        the saved file predates an input/output count change)."""
        data = np.load(path)
        w1, b1, w2, b2 = data['w1'], data['b1'], data['w2'], data['b2']
        if w1.shape != (INPUT_SIZE, HIDDEN_SIZE) or w2.shape != (HIDDEN_SIZE, OUTPUT_SIZE):
            raise ValueError(
                f"Saved brain at '{path}' has shape {w1.shape[0]}x{w1.shape[1]} -> "
                f"{w2.shape[0]}x{w2.shape[1]}, but the network is currently set up "
                f"as {INPUT_SIZE}x{HIDDEN_SIZE} -> {HIDDEN_SIZE}x{OUTPUT_SIZE}. "
                "This usually means inputs/outputs changed since this file was "
                "saved -- train a fresh population instead of loading this one."
            )
        return cls(weights=(w1, b1, w2, b2))
