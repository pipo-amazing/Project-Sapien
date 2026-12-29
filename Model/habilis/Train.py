"""Habilis experimental BNS trainer (Python standard library only).

Run: python3 Train.py -fast --ticks 10000
View: python3 Train.py -show
The demo is a single triangle actuator, NOT a 3D walking/tool-use simulation.
Replace DemoBody with a physics environment implementing reset and step.
Gate transfer, hope and perturbation rules are experimental choices.
"""
import argparse
import json
import math
import random
import sys
import time
from dataclasses import dataclass, field


def clamp(x, lo=0.0, hi=1.0):
    return max(lo, min(hi, x))


@dataclass
class Gate:
    kind: str = "OG"
    threshold: float = 0.3
    chemical_id: int = 0
    loss: float = 0.5
    emission: float = 0.5

    def opened(self, charge, chemicals):
        if self.kind == "NG":
            return True
        if self.kind == "OG":
            return charge > self.threshold
        if self.kind == "CG":
            return chemicals.get(self.chemical_id, 0.0) > self.threshold
        raise ValueError(self.kind)


@dataclass
class Neuron:
    gates: list = field(default_factory=lambda: [Gate()])
    charge: float = 0.0
    hope: float = 0.0
    frequency: float = 0.0


@dataclass
class Edge:
    source: int
    target: int
    weight: float
    direction: float = 1.0


class Brain:
    def __init__(self, size, inputs, outputs, rng):
        assert size >= inputs + outputs
        self.neurons = [Neuron() for _ in range(size)]
        self.inputs = inputs
        self.outputs = outputs
        self.rng = rng
        self.edges = []
        for i in range(size):
            for j in range(size):
                if rng.random() < 0.12:
                    self.edges.append(Edge(i, j, rng.uniform(-0.7, 0.7)))
        # Ensure sensory-to-motor paths exist, without prescribing behavior.
        for i in range(inputs):
            for j in range(size - outputs, size):
                self.edges.append(Edge(i, j, rng.uniform(-0.7, 0.7)))
        for n in self.neurons[:inputs]:
            n.gates = [Gate("NG", loss=1.0, emission=1.0)]

    def reset_state(self):
        for n in self.neurons:
            n.charge = 0.0

    def tick(self, sensors, chemicals=None, *, learning=True):
        if len(sensors) != self.inputs:
            raise ValueError("wrong sensor count")
        chemicals = chemicals or {}
        current = [n.charge for n in self.neurons]
        future = [0.0] * len(current)
        signals = []
        for i, n in enumerate(self.neurons):
            c = current[i]
            opened = [g for g in n.gates if g.opened(c, chemicals)]
            loss = min(1.0, sum(g.loss for g in opened))
            signal = c * sum(g.emission for g in opened)
            signals.append(signal)
            future[i] = c * (1.0 - loss)
            if learning:
                fired = float(abs(signal) > 1e-6)
                n.frequency = 0.98 * n.frequency + 0.02 * fired
                n.hope = clamp(n.hope + 0.02 * (n.frequency - n.hope))
        for e in self.edges:
            future[e.target] += signals[e.source] * e.weight
        for i, x in enumerate(sensors):
            future[i] += x
        for n, c in zip(self.neurons, future):
            n.charge = clamp(c, -4.0, 4.0)
        return [clamp(s) for s in signals[-self.outputs:]]


@dataclass
class TriangleMuscle:
    # Main vertices A/B and mobile C. Height is a target, not a teleport.
    h_max: float = 1.0
    h_min: float = 0.2
    stiffness: float = 12.0
    damping: float = 2.0

    def target_height(self, activation):
        return self.h_max - (self.h_max - self.h_min) * clamp(activation)

    def force(self, height, velocity, activation):
        return self.stiffness * (self.target_height(activation) - height) - self.damping * velocity


class DemoBody:
    """One-dimensional actuator test. Future 3D body uses the same interface."""
    def __init__(self):
        self.muscle = TriangleMuscle()
        self.dt = 0.02

    def reset(self):
        self.height = 1.0
        self.velocity = 0.0
        self.target = 0.4
        return self.observe()

    def observe(self):
        return [self.height, self.velocity * 0.2, self.target, 1.0]

    def step(self, motors):
        force = self.muscle.force(self.height, self.velocity, motors[0])
        self.velocity += force * self.dt
        raw = self.height + self.velocity * self.dt
        self.height = clamp(raw, self.muscle.h_min, self.muscle.h_max)
        if raw != self.height:
            self.velocity = 0.0
        reward = clamp(1.0 - abs(self.height - self.target) / 0.8)
        return self.observe(), reward


class Trainer:
    """One parameter perturbation per evaluation window; no gradients."""
    def __init__(self, brain, body, rng, window=150):
        self.brain, self.body, self.rng = brain, body, rng
        self.window = window
        self.last_edge = None
        self.last_change = 0.0
        self.baseline = None
        self.ticks = 0

    def evaluate(self):
        sensors = self.body.reset()
        self.brain.reset_state()
        total = 0.0
        for _ in range(self.window):
            motors = self.brain.tick(sensors)
            sensors, reward = self.body.step(motors)
            total += reward
            self.ticks += 1
        return total / self.window

    def adapt(self, reward):
        delta = 0.0 if self.baseline is None else reward - self.baseline
        if delta < -1e-6:
            for n in self.brain.neurons:
                # Frequently active paths lose more hope.
                n.hope = clamp(n.hope * (1.0 - min(1.0, -delta * 4.0)))
        if self.last_edge is not None and abs(delta) > 1e-6:
            self.last_edge.direction = math.copysign(1.0, self.last_change * delta)
        self.baseline = reward
        exploration = 1.0 - clamp(reward)
        if exploration <= 1e-6:
            self.last_edge = None
            return
        # Low-hope sources get more opportunities after poor feedback.
        if self.last_edge is not None and delta > 1e-6:
            edge = self.last_edge
        else:
            weights = [0.01 + (1.0 - self.brain.neurons[e.source].hope)
                       for e in self.brain.edges]
            edge = self.rng.choices(self.brain.edges, weights=weights, k=1)[0]
        step = min(0.15, 0.02 + abs(delta) * 0.5)
        directed = edge.direction * step
        noise = self.rng.uniform(-step, step) * exploration
        old = edge.weight
        edge.weight = clamp(old + directed + noise, -2.0, 2.0)
        if edge.weight == old:
            edge.direction *= -1.0
            edge.weight = clamp(old + edge.direction * step, -2.0, 2.0)
        self.last_change = edge.weight - old
        self.last_edge = edge

    def save(self, path):
        data = {"inputs": self.brain.inputs, "outputs": self.brain.outputs,
                "neurons": [{"hope": n.hope, "frequency": n.frequency,
                            "gates": [vars(g) for g in n.gates]}
                           for n in self.brain.neurons],
                "edges": [vars(e) for e in self.brain.edges],
                "ticks": self.ticks, "reward": self.baseline}
        with open(path, "w", encoding="utf-8") as f:
            json.dump(data, f, indent=2)


def load_brain(path, rng):
    """Load saved topology and parameters, including legacy checkpoints."""
    with open(path, encoding="utf-8") as f:
        data = json.load(f)
    inputs = data.get("inputs", 4)
    outputs = data.get("outputs", 1)
    if (inputs, outputs) != (4, 1):
        raise ValueError("checkpoint does not match DemoBody (4 inputs, 1 output)")
    brain = Brain.__new__(Brain)
    brain.inputs, brain.outputs, brain.rng = inputs, outputs, rng
    brain.neurons = [
        Neuron(gates=[Gate(**g) for g in n["gates"]],
               hope=n["hope"], frequency=n["frequency"])
        for n in data["neurons"]
    ]
    brain.edges = [Edge(**e) for e in data["edges"]]
    if len(brain.neurons) < inputs + outputs or not brain.edges:
        raise ValueError("invalid checkpoint topology")
    if any(not (0 <= e.source < len(brain.neurons) and
                0 <= e.target < len(brain.neurons)) for e in brain.edges):
        raise ValueError("invalid checkpoint edge")
    return brain, data


def show_model(brain, body, ticks, speed, text_only=False):
    """Inference only: no adapt(), no hope/frequency updates, no file writes."""
    sensors = body.reset()
    brain.reset_state()

    def step():
        nonlocal sensors
        motors = brain.tick(sensors, learning=False)
        sensors, reward = body.step(motors)
        return motors[0], reward

    if not text_only:
        try:
            import tkinter as tk
            root = tk.Tk()
        except (ImportError, RuntimeError):
            root = None
        except Exception as exc:
            # Tk may be installed but no graphical display is available.
            if exc.__class__.__name__ != "TclError":
                raise
            root = None
        if root is not None:
            root.title("Habilis | Inference")
            root.resizable(False, False)
            canvas = tk.Canvas(root, width=540, height=370, bg="#111827",
                               highlightthickness=0)
            canvas.pack()
            frame = 0
            running = True

            def toggle(event=None):
                nonlocal running
                running = not running

            root.bind("<space>", toggle)
            root.bind("<Escape>", lambda event: root.destroy())

            def draw():
                nonlocal frame
                if running and frame < ticks:
                    activation, reward = step()
                    frame += 1
                    canvas.delete("all")
                    canvas.create_text(24, 22, anchor="nw", fill="#f8fafc",
                                       font=("TkDefaultFont", 16, "bold"),
                                       text="Habilis — Triangle Muscle")
                    canvas.create_text(24, 55, anchor="nw", fill="#94a3b8",
                                       text="Inference only | Space: pause | Esc: close")
                    x, y, scale = 270, 265, 175
                    apex = y - body.height * scale
                    target = y - body.target * scale
                    canvas.create_line(65, target, 475, target, fill="#38bdf8",
                                       dash=(5, 4))
                    canvas.create_text(480, target, anchor="w", fill="#38bdf8",
                                       text="Target")
                    canvas.create_polygon(x-100, y, x+100, y, x, apex,
                                          fill="#bd525f", outline="#fda4af", width=2)
                    for px, py, label in [(x-100, y, "A"), (x+100, y, "B"),
                                          (x, apex, "C")]:
                        canvas.create_oval(px-5, py-5, px+5, py+5,
                                           fill="#f8fafc", outline="")
                        canvas.create_text(px+13, py, text=label, fill="#f8fafc")
                    canvas.create_text(24, 290, anchor="nw", fill="#f8fafc",
                                       text=f"Tick {frame}/{ticks}   Reward {reward:.4f}")
                    canvas.create_text(24, 320, anchor="nw", fill="#94a3b8",
                                       text=f"Activation {activation:.3f}   Height {body.height:.3f}")
                if frame < ticks:
                    root.after(max(1, round(body.dt * 1000 / speed)), draw)
                else:
                    canvas.create_text(516, 350, anchor="se", fill="#94a3b8",
                                       text="Finished")

            draw()
            root.mainloop()
            return
        print("GUI unavailable; showing in terminal.", file=sys.stderr)

    for i in range(ticks):
        activation, reward = step()
        # Terminal display shows actual actuator state, not an animation script.
        if i % 5 == 0 or i == ticks - 1:
            width = 24
            bar = "#" * round(clamp(body.height) * width)
            print(f"tick={i+1:>6} height=[{bar:<{width}}] {body.height:.3f} "
                  f"activation={activation:.3f} reward={reward:.4f}", flush=True)
        time.sleep(body.dt / speed)


def main():
    parser = argparse.ArgumentParser(description="Habilis BNS trainer and viewer")
    modes = parser.add_mutually_exclusive_group()
    modes.add_argument("-fast", "--fast", action="store_true",
                       help="train without rendering (default)")
    modes.add_argument("-show", "--show", action="store_true",
                       help="load a checkpoint and display inference only")
    parser.add_argument("--ticks", type=int, default=10000)
    parser.add_argument("--seed", type=int, default=6)
    parser.add_argument("--neurons", type=int, default=32)
    parser.add_argument("--window", type=int, default=150)
    parser.add_argument("--model", "--save", dest="model", default="habilis.json",
                        help="checkpoint path (input for show, output for fast)")
    parser.add_argument("--speed", type=float, default=1.0,
                        help="playback speed in show mode")
    parser.add_argument("--text", action="store_true",
                        help="show in terminal instead of a GUI")
    args = parser.parse_args()
    if args.ticks <= 0 or not math.isfinite(args.speed) or args.speed <= 0:
        parser.error("ticks and speed must be positive")
    rng = random.Random(args.seed)
    body = DemoBody()
    if args.show:
        try:
            brain, _ = load_brain(args.model, rng)
        except (OSError, ValueError, KeyError, TypeError) as exc:
            parser.error(f"cannot load {args.model}: {exc}; train with -fast first")
        try:
            show_model(brain, body, args.ticks, args.speed, args.text)
        except KeyboardInterrupt:
            pass
        return

    if args.window <= 0 or args.neurons < 5:
        parser.error("require window > 0 and neurons >= 5")
    trainer = Trainer(Brain(args.neurons, 4, 1, rng), body, rng, args.window)
    remaining = args.ticks
    while remaining:
        trainer.window = min(args.window, remaining)
        reward = trainer.evaluate()
        remaining -= trainer.window
        print(f"tick={trainer.ticks} reward={reward:.6f}", flush=True)
        if remaining:
            trainer.adapt(reward)
        else:
            trainer.baseline = reward
    trainer.save(args.model)
    print(f"Saved {args.model}")


if __name__ == "__main__":
    main()
