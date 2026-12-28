# Project Sapien

## Biological Neuron Simulation (BNS)

Project Sapien explores an artificial neural architecture inspired by biological neurons, with continuous learning through experience rather than conventional backpropagation.

> Good enough, not the best.

BNS aims to adapt to its environment until its behavior is sufficiently effective, rather than continually seeking a global optimum.

## Neuron Signal (NS)

Each neuron maintains an accumulated Charge. Incoming signals contribute charge according to their connection weights. When gates permit transmission, a neuron loses charge and broadcasts the same NS to every outgoing connection.

```
received_charge = NS * weight
```

The signal is not divided by the number of outgoing connections. Charge is a simulated quantity, not a conserved physical electric charge.

## Gate system

| Gate | Behavior |
| --- | --- |
| No Gate | Always open; permits continuous flow. |
| Over Gate | Opens when neuron charge exceeds its threshold. |
| Chemical Gate | Opens when the concentration of its matching Chemical ID exceeds its threshold. |

The open gates determine charge loss and outgoing NS. Their exact transfer functions remain to be specified. Firing frequency emerges from neuron dynamics rather than being prescribed by an activation function.

## Simulation tick

1. Accumulate weighted incoming NS.
2. Evaluate gates using charge and chemical concentrations.
3. Calculate charge loss and outgoing NS according to the open gates.
4. Broadcast NS through weighted outgoing connections.
5. Commit the next state after all neurons have been evaluated.

Current and next state buffers allow synchronous updates without depending on neuron evaluation order.

## Adaptive learning

BNS proposes local parameter changes and evaluates their consequences through reward feedback.

```
reward_difference = reward_new - reward_old
```

When a change improves reward, subsequent changes tend to continue in the same direction. When reward worsens, the direction reverses. Small random perturbations help avoid repetitive behavior. Higher reward reduces the influence of randomness; sufficiently good reward may eliminate it. When reward falls, exploration can resume.

Reward difference determines the direction of adaptation, while reward level regulates randomness. The exact update rule, reward timing, and parameter bounds remain research questions.

The proposed learning mechanism does not require gradient calculation or backpropagation. It is biologically inspired, not a claim of exact biological fidelity.

## Environmental adaptation

Increasing environmental demands can make previously sufficient behavior inadequate, encouraging further adaptation. Learning and operation are intended to occur together.

## Models

The Model directory reserves space for future experimental models:

- habilis
- erectus
- antecessor
- heidelbergensis
- neanderthalensis
- floresiensis
- sapiens

These names do not yet imply implemented capabilities or a fixed evolutionary hierarchy.

## Research status

BNS is a conceptual architecture. Its gate equations, learning stability, computational performance, and differences from existing spiking neural networks and reward-modulated learning methods require implementation and experimental validation.
