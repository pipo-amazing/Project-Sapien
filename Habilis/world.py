
from main import Brain
from train import Trainer


def run(brain, seconds, inputs=None):
    total = [0] * len(brain.neurons)

    steps = round(seconds / brain.dt)

    for _ in range(steps):
        spikes = brain.tick(inputs)

        for i, count in enumerate(spikes):
            total[i] += count

    return total


def test(delay, episodes=30):
    brain = Brain(dt=0.01)

    sensor = brain.add_neuron()
    output = brain.add_neuron()

    brain.connect(sensor, output, weight=5.0)

    trainer = Trainer(brain)

    neuron = brain.neurons[output]

    print(f"\nReward delay: {delay}s")
    print(f"Initial a: {neuron.a:.4f}")

    for episode in range(episodes):

        # Stimulate the sensory neuron
        spikes = run(
            brain,
            seconds=3.0,
            inputs={sensor: 30.0}
        )

        # Wait before returning reward
        run(brain, seconds=delay)

        # Negative reward
        trainer.reward(-1.0)

        if episode % 5 == 0:
            print(
                f"Episode {episode:02d} | "
                f"Spikes: {spikes[output]} | "
                f"a: {neuron.a:.4f} | "
                f"Trace: {neuron.trace:.4f}"
            )

        # Rest between episodes
        run(brain, seconds=10.0)

    print(f"Final a: {neuron.a:.4f}")

    return neuron.a


def experiment():
    print("Sapien V0.1")
    print("Experiment 001: Temporal Learning")

    for delay in [0.0, 2.0, 8.6]:
        test(delay)


if __name__ == "__main__":
    experiment()
