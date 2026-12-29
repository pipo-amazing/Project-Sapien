# Habilis

Habilis is the first experimental model of Project Sapien. Its long-term goal is to learn to control a physical body, walk, handle objects and discover tool use through experience, without hard-coded movement commands.

## Current implementation

The current prototype trains a single triangle muscle actuator in one dimension. It is not yet a low-poly 3D humanoid or a tool-use simulation.

- A BNS brain uses a recurrent graph, not fixed layers.
- Random connections retain the original 12% probability per ordered neuron pair, plus sensory-to-motor connections.
- Neurons use synchronous current/future charge buffers and NG, OG and CG gate definitions. The demo does not supply chemical signals.
- Local weight perturbations are evaluated by reward differences; firing frequency affects hope and exploration.
- The triangle muscle contracts toward its main edge when activated and extends when relaxed.
- The demo rewards proximity to a target actuator height, not walking or tool use.

The gate transfer and hope rules are experimental and successful learning is not yet established. Seed 6 is selected for a visible actuator demonstration; the initial weights already produce movement. Seed 42 can remain at reward 0.25 in the current prototype, so movement is not proof of learning.

## Run

Python 3.8+; no pip packages are required. The default GUI uses tkinter if available, with a terminal fallback if unavailable.

From the repository root:

```bash
cd Model/habilis
python3 Train.py -fast
python3 Train.py -show
```

`-fast` starts a new training run without rendering and saves the resulting model to `habilis.json` in the current directory. `-show` loads the saved model and displays live actuator behavior; it never trains, modifies learned weights or hope/frequency, or writes the checkpoint. Train first if no checkpoint exists.

The viewer displays the triangle, its height, motor activation, target and reward. Space pauses/resumes; Esc closes the GUI. In terminal mode, Ctrl+C stops playback.

## Options

| Flag | Meaning | Default |
| --- | --- | --- |
| `-fast` / `--fast` | Headless training (default mode) | |
| `-show` / `--show` | Inference-only viewer | |
| `--ticks N` | Number of simulation ticks | 10000 |
| `--neurons N` | Brain size for new training runs | 32 |
| `--window N` | Reward evaluation window in training | 150 |
| `--seed N` | Random seed | 6 |
| `--model PATH` / `--save PATH` | Checkpoint path; input in show, output in fast | habilis.json |
| `--speed N` | Show playback speed multiplier | 1.0 |
| `--text` | Terminal viewer instead of graphical window | off |

Examples:

```bash
python3 Train.py -fast --neurons 128 --ticks 100000 --window 150 --model brain.json
python3 Train.py -show --model brain.json --ticks 2000 --speed 2
python3 Train.py -show --model brain.json --text --ticks 500
```

## Next steps

1. Build a low-poly 3D body with a physical skeleton and triangular muscle mesh.
2. Learn muscle coordination, standing and walking.
3. Learn grasping and object manipulation.
4. Learn to use tools to obtain rewards in new environments.
