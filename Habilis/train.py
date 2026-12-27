
from basic import clamp


class Trainer:
    def __init__(
        self,
        brain,
        neuron_lr=0.01,
        synapse_lr=0.005
    ):
        self.brain = brain

        self.neuron_lr = neuron_lr
        self.synapse_lr = synapse_lr

        self.total_reward = 0.0

    def reward(self, value):
        self.total_reward += value

        # Neuron plasticity
        for neuron in self.brain.neurons:
            change = (
                self.neuron_lr
                * value
                * neuron.trace
            )

            neuron.a = max(
                0.0,
                neuron.a + change
            )

        # Synaptic plasticity
        for synapse in self.brain.synapses:
            change = (
                self.synapse_lr
                * value
                * synapse.trace
            )

            synapse.weight = clamp(
                synapse.weight + change,
                -10.0,
                10.0
            )
