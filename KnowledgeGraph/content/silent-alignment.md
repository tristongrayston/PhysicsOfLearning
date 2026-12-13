# Silent / Early Alignment

Exact solutions for deep linear networks assume **decoupled** initial conditions, where the weights already line up with the singular modes of the data. A small random initialization does not start that way. The question is how it gets there.

## The silent alignment effect

Atanasov, Bordelon & Pehlevan (2022) show that, from small initialization on whitened data, the network's tangent kernel **rotates into alignment with the target while the loss is still on its initial plateau**. Only afterwards does the kernel grow in scale and the loss drop. Because the direction is fixed before the scale grows, the trained network behaves like kernel regression with its *final* kernel.

With anisotropic (non-whitened) inputs, alignment overlaps with the loss decrease and this clean separation breaks down.

## Early neuron alignment

Min, Mallada & Vidal (2024) find a similar effect in two-layer ReLU networks. With small initialization, neurons first rotate to align with a few key directions in the data while their norms stay small, and only then grow.

## Consequences

The time a random initialization spends aligning adds an $O(1)$ offset to the learning times predicted from decoupled initial conditions. It is a real offset, not a numerical error.

## Where it shows up

- *Solution Biases*: "Small initializations align with the task".
- *Networks Learn Coarse Concepts First*: "When the theory is exact" (random init must first rotate into each mode).
- *Universal Phenomena*: early neuron alignment.
