
from dataclasses import dataclass
from basic import activation, decay


@dataclass
class Synapse:
    source: int
    target: int
    weight: float = 1.0
    trace: float = 0.0


@dataclass
class Neuron:
    a: float = 1.2
    b: float = 0.0
    c: float = 0.35

    phase: float = 0.0
    frequency: float = 0.0
    potential: float = 0.0
    trace: float = 0.0

    tau_trace: float = 2.0
    tau_potential: float = 0.2

    def tick(self, input_value, dt):
        # Integrate incoming signals
        self.potential = decay(
            self.potential,
            dt,
            self.tau_potential
        ) + input_value

        # Calculate firing frequency
        self.frequency = activation(
            self.potential,
            self.a,
            self.b,
            self.c
        )

        # Generate spikes
        self.phase += self.frequency * dt

        spikes = int(self.phase)
        self.phase -= spikes

        # Update eligibility trace
        self.trace = decay(
            self.trace,
            dt,
            self.tau_trace
        ) + spikes

        return spikes


class Brain:
    def __init__(self, dt=0.01):
        self.dt = dt
        self.time = 0.0

        self.neurons = []
        self.synapses = []

        self.current = []
        self.next = []

    def add_neuron(self, **kwargs):
        index = len(self.neurons)

        self.neurons.append(Neuron(**kwargs))
        self.current.append(0)
        self.next.append(0)

        return index

    def connect(self, source, target, weight=1.0):
        self.synapses.append(
            Synapse(source, target, weight)
        )

    def tick(self, inputs=None):
        inputs = inputs or {}

        signals = [0.0] * len(self.neurons)

        # Read only from the current buffer
        for synapse in self.synapses:
            spikes = self.current[synapse.source]

            signals[synapse.target] += (
                spikes * synapse.weight
            )

            synapse.trace = decay(
                synapse.trace,
                self.dt,
                2.0
            ) + spikes

        # External sensory signals
        for index, value in inputs.items():
            signals[index] += value * self.dt

        # Process all neurons
        for index, neuron in enumerate(self.neurons):
            self.next[index] = neuron.tick(
                signals[index],
                self.dt
            )

        # Swap current and future states
        self.current, self.next = (
            self.next,
            self.current
        )

        self.time += self.dt

        return self.current.copy()


if __name__ == "__main__":
    from world import experiment

    experiment()
