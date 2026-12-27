"""Experimental Sapien brain; local reward plasticity, no backpropagation."""
import numpy as np

class Habilis:
    def __init__(self, inputs=580, hidden=64, outputs=5, seed=None):
        self.rng = np.random.default_rng(seed)
        self.inputs, self.hidden, self.outputs = inputs, hidden, outputs
        n = hidden + outputs
        self.w = self.rng.normal(0, 0.15, (n, n + inputs))
        self.state = np.zeros(n)
        self.phase = np.zeros(n)
        self.trace = np.zeros_like(self.w)

    def step(self, sensory, dt=0.1):
        pre = np.concatenate((np.asarray(sensory), self.state))
        x = np.maximum(0, self.w @ pre)
        frequency = 1.2 * x / (1 + 0.35 * x)
        self.phase += frequency * dt
        spikes = np.floor(self.phase)
        self.phase -= spikes
        self.trace = 0.95 * self.trace + np.outer(spikes, pre)
        self.state = spikes
        return frequency[-self.outputs:] / (1.2 / 0.35)

    def reward(self, value):
        self.w = np.clip(self.w + 0.001 * value * self.trace, -2, 2)

    def offspring(self, other):
        child = Habilis(self.inputs, self.hidden, self.outputs)
        child.w = np.where(self.rng.random(self.w.shape) < 0.5, self.w, other.w)
        child.w += self.rng.normal(0, 0.02, self.w.shape)
        return child
