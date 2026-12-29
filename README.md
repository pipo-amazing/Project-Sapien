# Project Sapien

## BNS — Biological Neuron Simulation

> Good enough, not the best.

Project Sapien investigates a biologically inspired neural architecture that learns continuously through experience. BNS models individual neurons, their gates, chemical signals, weighted connections and local adaptation instead of prescribing a fixed layered network or using conventional gradient backpropagation.

The objective is sufficient adaptation, not perpetual global optimization. Natural selection has no literal objective function; this phrase describes our engineering philosophy.

## Part I — Programming and architecture

### 1. Terminology

| Term | Meaning |
| --- | --- |
| BNS | Biological Neuron Simulation |
| NS | Neuron Signal: the charge-valued signal emitted by a neuron |
| Charge | Accumulated internal signal state |
| Weight | Amplification or attenuation of a connection |
| No Gate (NG) | Always-open gate |
| Over Gate (OG) | Gate activated above a charge threshold |
| Chemical Gate (CG) | Gate activated above a concentration threshold for a matching Chemical ID |
| Tick | One synchronous simulation update |
| Reward Difference | Change in reward after a parameter modification |
| Reward Level | Current reward quality, controlling exploration |

### 2. Neuron structure

A neuron has internal charge, incoming and outgoing connections, and any number of gates of the three supported types. Connections need not form layers; recurrent connections are permitted and may support persistent internal state.

An outgoing NS is broadcast unchanged to every outgoing connection. Each connection multiplies it by its own weight before adding it to the destination charge. There is no division by fan-out, and no automatic charge regeneration is required. Initial charge or external input is necessary to activate an otherwise zero-state network.

Charge is an abstract simulation variable, not conserved physical electric charge. Amplification by weights can therefore increase total network charge.

### 3. Gate system

- **No Gate:** always open; permits flow on every tick.
- **Over Gate:** opens when internal charge strictly exceeds its configured threshold.
- **Chemical Gate:** receives chemical information identified by Chemical ID (for example, ID 123). It opens when the concentration of its matching chemical exceeds its configured threshold.

Every gate must be evaluated according to its own type and properties. The open gates collectively determine charge loss and NS output. Loss and emitted NS need not be identical. Exact transfer functions, concentration propagation and charge bounds are not yet specified.

Firing frequency emerges from charge and gate dynamics rather than being prescribed by an activation function.

### 4. Synchronous execution

Use two state buffers: Current Brain and Future Brain. All neurons read the current state, compute their gate response and write the next state. Accumulate incoming signals into the future buffer and swap buffers only after all neurons have been evaluated. Parallel implementations must reduce or synchronize concurrent writes to the same destination.

Illustrative C++-style pseudocode (not a complete implementation):

~~~cpp
next.clear();

for (auto& n : current) {
    auto gates = evaluateGates(n.charge, n.chemicals, n.gates);
    auto [loss, NS] = evaluateTransfer(n, gates);

    next[n.id].charge += n.charge - loss;

    for (auto& edge : n.outputs)
        next[edge.target].charge += NS * edge.weight;
}

swap(current, next);
~~~

The signal path requires multiplication and addition per connection, without division by fan-out. Gate evaluation also uses comparisons. Other operations may be needed by future transfer functions.

### 5. Adaptive training

Training and inference are intended to occur together. A neuron or connection undergoes a small parameter modification. The system retains its previous value, modification direction and reward baseline, then evaluates the reward after the change.

| Last change | Reward improves | Reward worsens |
| --- | --- | --- |
| Increase | Continue increasing | Reverse toward decreasing |
| Decrease | Continue decreasing | Reverse toward increasing |

The reward difference controls the direction and strength of adaptation. A small random component prevents repetitive trajectories. The absolute reward level controls the influence of randomness: good reward suppresses exploration, and sufficiently good reward may eliminate it. If reward later falls, exploration can resume.

A proposed local update is shown in Part II. It does not require gradients or backpropagation. Weight, gate thresholds and other neuron properties are potential trainable parameters; the exact parameter selection, reward attribution window and update bounds remain open.

Temporal credit assignment is important: recent modifications should be more relevant to feedback than unrelated older modifications. An eligibility trace is a possible extension, not an established implementation.

### 6. Environmental adaptation

BNS does not need to optimize indefinitely. When existing behavior is good enough, it may stabilize. Increasing environmental demands can make that behavior insufficient and restore exploration. Examples include resource scarcity, changing conditions and tasks requiring cooperation. Difficulty must remain learnable; excessive pressure does not guarantee improvement.

## Part II — Mathematical specification

### 1. Notation

Let $C_i(t)$ denote the charge of neuron $i$ at tick $t$, $S_i(t)$ its emitted NS, $w_{ij}$ the weight of the connection from $i$ to $j$, and $K_{i,k}(t)$ the concentration of chemical ID $k$ at neuron $i$.

### 2. Weighted signal transmission

For each directed edge:

```math
NS_{i\to j}(t)=S_i(t)w_{ij}
```

Let $N_j$ be the set of neurons connected to neuron $j$. The total incoming charge is

```math
I_j(t)=\sum_{i\in N_j}S_i(t)w_{ij}.
```

The signal is not divided by the number of outgoing connections.

### 3. Gate activation

For gate $g$ of neuron $i$, let $T_g$ be its threshold and $k_g$ its chemical ID where applicable.

```math
a_g(t)=
\begin{cases}
1 & \text{No Gate},\\
\mathbf{1}[C_i(t)>T_g] & \text{Over Gate},\\
\mathbf{1}[K_{i,k_g}(t)>T_g] & \text{Chemical Gate}.
\end{cases}
```

Here $\mathbf{1}[\cdot]$ is the indicator function. The number of open gates is

```math
G_i(t)=\sum_{g\in\mathcal G_i}a_g(t).
```

Gate identity matters as well as gate count. A candidate additive representation, not a finalized transfer law, is

```math
L_i(t)=\sum_{g\in\mathcal G_i}a_g(t)\ell_g(C_i(t),K_i(t)),
```

```math
S_i(t)=\sum_{g\in\mathcal G_i}a_g(t)s_g(C_i(t),K_i(t)).
```

The functions $\ell_g$ and $s_g$ represent gate-specific loss and signal contributions. Their definitions remain open.

### 4. Charge dynamics

Using synchronous buffers and optional external input $X_i(t)$:

```math
C_i(t+1)=C_i(t)-L_i(t)+I_i(t)+X_i(t).
```

No automatic regeneration term is required. Charge limits and loss saturation must be specified before implementation.

### 5. Worked example: three inputs and three outputs

Suppose the initial charge is $20$, incoming signals are $(10,20,30)$ and incoming weights are $(0.5,0.8,0.3)$.

```math
I=10(0.5)+20(0.8)+30(0.3)=30.
```

After accumulation, the charge is $50$. Suppose the evaluated gates produce a loss of $30$ and NS of $30$ (illustrative values only). The remaining charge is $20$.

For outgoing weights $(0.2,0.5,1.2)$:

```math
(NS_1,NS_2,NS_3)=30(0.2,0.5,1.2)=(6,15,36).
```

The destinations receive a combined charge of $57$. This is permitted because simulated charge is not a conserved physical quantity. In the synchronous implementation, the accumulated incoming charge is available for gate evaluation on the following tick.

### 6. Reward-driven adaptation

For a parameter $P$, define

```math
\Delta P_t=P_t-P_{t-1}

```

```math
\Delta R_t=R_t-R_{t-1}
```

Let $D_{t+1}$ be the directed (non-random) component of the next change. The intended directional rule is

```math
\mathrm{sign}(D_{t+1})
=\mathrm{sign}(\Delta P_t\Delta R_t)
```

when both differences are nonzero.

A candidate update discussed for BNS is

```math
\Delta P_{t+1}=\eta\Delta P_t\Delta R_t+\epsilon_t(1-Q_t),
```

```math
P_{t+1}=P_t+\Delta P_{t+1}.
```

Here $\eta$ is a learning coefficient, $\epsilon_t$ is a small signed random perturbation, and $Q_t\in[0,1]$ is normalized reward quality. The mapping from raw reward to $Q_t$ is not finalized.

The directed term continues successful changes and reverses unsuccessful ones. The magnitude depends on the reward difference. The random term vanishes at $Q_t=1$ and grows as reward quality falls.

This is a candidate rule, not a validated biological learning law. A zero previous modification combined with zero exploration can halt adaptation; this is acceptable at sufficient reward, but restart behavior, parameter bounds, delayed reward and stability must be tested.

### 7. Sufficient adaptation

The exploration amplitude in the candidate rule is proportional to

```math
A(Q)=1-Q.
```

Thus

```math
A(1)=0,\qquad A(0)=1.
```

The architecture permits stability at sufficient reward rather than requiring persistent exploration or a global optimum.

## Part III — Model directory

| Model | Directory |
| --- | --- |
| habilis | [Model/1-habilis](Model/1-habilis/) |
| erectus | [Model/2-erectus](Model/2-erectus/) |
| antecessor | [Model/3-antecessor](Model/3-antecessor/) |
| heidelbergensis | [Model/4-heidelbergensis](Model/4-heidelbergensis/) |
| floresiensis | [Model/5-floresiensis](Model/5-floresiensis/) |
| neanderthalensis | [Model/6-neanderthalensis](Model/6-neanderthalensis/) |
| sapiens | [Model/7-sapiens](Model/7-sapiens/) |

The numbering follows approximate earliest fossil evidence (including the [early *H. floresiensis* lineage at Mata Menge, ~700,000 years ago](https://doi.org/10.1038/s41467-024-50649-7)). Species overlap in time, and this is not a direct evolutionary ancestry sequence.

These are reserved experimental model names, not claims of implemented capabilities or a fixed evolutionary hierarchy.

## Research status

BNS is a conceptual architecture inspired by biological neurons, not a faithful reconstruction of ion-channel physiology or a demonstrated conscious system. The exact gate transfer functions, chemical dynamics, reward attribution, parameter bounds and numerical stability remain to be established. Experimental comparisons with spiking neural networks, reward-modulated plasticity and perturbation-based learning are necessary before claiming novelty or performance advantages.
