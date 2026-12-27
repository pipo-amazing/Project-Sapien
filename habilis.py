"""Experimental sparse recurrent brain with local reward plasticity."""
import numpy as np

class Habilis:
    def __init__(self, inputs=580, hidden=1024, outputs=5, seed=None, fan_in=32):
        self.rng = np.random.default_rng(seed)
        self.inputs, self.hidden, self.outputs = inputs, hidden, outputs
        n = hidden + outputs
        self.fan_in = min(fan_in, n + inputs)
        self.sources = np.array([self.rng.choice(n+inputs, self.fan_in, replace=False) for _ in range(n)], dtype=np.int32)
        self.w = self.rng.normal(0, 0.15, self.sources.shape).astype(np.float32)
        self.state = np.zeros(n, dtype=np.float32)
        self.phase = np.zeros(n, dtype=np.float32)
        self.trace = np.zeros_like(self.w)
        self.action_trace = np.zeros((outputs, self.fan_in), dtype=np.float32)

    def step(self, sensory, dt=0.1):
        pre = np.concatenate((np.asarray(sensory, dtype=np.float32), self.state))
        incoming = pre[self.sources]
        x = np.maximum(0, np.sum(self.w * incoming, axis=1))
        frequency = 1.2 * x / (1 + 0.35 * x)
        self.phase += frequency * dt
        spikes = np.floor(self.phase)
        self.phase -= spikes
        self.trace *= 0.95
        self.trace += spikes[:, None] * incoming
        self.state = spikes
        mean = 0.5 + 0.4*np.tanh(np.sum(self.w[-self.outputs:] * incoming[-self.outputs:], axis=1))
        noise = self.rng.normal(0, 0.2, self.outputs)
        self.action_trace *= 0.9
        self.action_trace += (noise[:, None] * incoming[-self.outputs:]).astype(np.float32)
        return np.clip(mean + noise, 0, 1)

    def reward(self, value):
        self.w[:-self.outputs] += 0.001 * value * self.trace[:-self.outputs]
        self.w[-self.outputs:] += 0.02 * value * self.action_trace
        np.clip(self.w, -2, 2, out=self.w)

    def offspring(self, other):
        child = Habilis(self.inputs, self.hidden, self.outputs,
                        seed=int(self.rng.integers(2**32)), fan_in=self.fan_in)
        # Inherit complete incoming connection sets per neuron, preserving
        # the association between each source index and its weight.
        choose = self.rng.random((len(self.state), 1)) < 0.5
        child.sources = np.where(choose, self.sources, other.sources)
        child.w = np.where(choose, self.w, other.w)
        child.w += self.rng.normal(0, 0.02, child.w.shape).astype(np.float32)
        return child
