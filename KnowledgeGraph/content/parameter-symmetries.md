# Parameter Symmetries & Conserved Quantities

A **parameter symmetry** is a change of a network's weights that leaves the function it computes, and so the loss, unchanged. Many different points in parameter space are therefore the same model.

## Examples

- **Rescaling / reparametrization:** for a two-layer linear network $f(x) = W_2 W_1 x$, the change $W_1 \to A W_1$, $W_2 \to W_2 A^{-1}$ leaves $W_2 W_1$ unchanged for any invertible $A$. For ReLU units, scaling a unit's incoming weights by $c > 0$ and its outgoing weights by $1/c$ does the same.
- **Sign flip:** a single mode $u = ab$ is unchanged under $(a, b) \to (-a, -b)$.
- **Permutation:** relabelling hidden units (and their weights) never changes the function.

## Conserved quantities

By Noether's theorem, a continuous symmetry gives a quantity conserved under gradient flow (Kunin et al. 2021). For the rescaling symmetry of a two-layer network it is the **imbalance**

$$Q = W_1 W_1^\top - W_2^\top W_2, \qquad \frac{dQ}{dt} = 0.$$

Weights with $Q = 0$ are **balanced**: each mode is shared equally between the two layers. Small initializations are nearly balanced. Kunin et al. (2024) show that $Q$, fixed at initialization, controls how quickly a network enters the rich (feature-learning) regime. Weight decay and discrete step sizes break these conservation laws slightly.

## Why it matters for representations

The symmetry lives in **parameter space**, not in function space. Two networks can compute the same function while their hidden layers differ by $A$. Theiss et al. (2026) argue that parameter symmetries determine the geometry of learned representations, which complicates the claim that equal functions imply equal representations.

## Where it shows up

- *Networks Learn Coarse Concepts First*: reparametrization symmetry, the sign symmetry behind each mode's pitchfork, and the conserved imbalance.
- *Solution Biases*: Noether's theorem and rich vs lazy as a conservation law.
- *Similar Representations*: parameter symmetry as the main dispute with the platonic representation hypothesis.
