# Regularization & Weight Decay

**Regularization** is anything that steers training toward some solutions over others beyond fitting the training data, usually toward simpler ones. Overparameterized networks have many solutions that fit the data equally well, so which one training picks matters a lot.

## Weight decay (L2 regularization)

Add a penalty on the size of the weights:

$$L_\lambda(w) = L(w) + \frac{\lambda}{2}\lVert w \rVert^2 .$$

The gradient gains a term $\lambda w$, so each gradient descent step becomes

$$w_{t+1} = (1 - \eta\lambda)\, w_t - \eta\, \nabla L(w_t).$$

Every step shrinks ("decays") the weights by a factor $1 - \eta\lambda$ before following the loss gradient. Directions that the data does not push on decay to zero.

**Worked example.** For one weight with $L = \frac12 (w - 1)^2$, the minimum of $L_\lambda$ is at $w^* = \frac{1}{1 + \lambda}$. As $\lambda$ grows the solution shrinks toward $0$, trading training fit for smaller weights.

## Minimum-norm solutions

When many weight settings fit the data exactly, the one with the smallest $\lVert w \rVert$ is the **minimum-norm solution**. Two routes lead to it:

- **Explicit:** weight decay with $\lambda \to 0^+$ picks the minimum-norm minimizer.
- **Implicit:** for a model linear in its parameters, gradient descent started at $w = 0$ never moves in directions the data cannot see, so it ends at the minimum-norm fit with no penalty at all. This is the simplest example of an *implicit bias*.

## Other regularizers

- **Early stopping:** stop training when held-out loss stops improving. For gradient descent from small weights, stopping early acts much like weight decay: strong directions are learned and weak ones are not yet.
- **Data augmentation, dropout, noise:** make the model fit perturbed versions of the data, which favours smoother functions.

## Effects on learning dynamics

- Weight decay breaks the parameter symmetries' conservation laws: under $L_\lambda$, the imbalance $W_1W_1^\top - W_2^\top W_2$ decays toward $0$ instead of staying fixed, pulling the layers toward balance.
- In a deep linear network, weight decay turns each mode's loss into a Landau free energy with a quadratic coefficient $\lambda - s_\alpha/P$. Modes weaker than $P\lambda$ switch off: a phase transition driven by $\lambda$.

## Where it shows up

- *Networks Learn Coarse Concepts First*: weight decay as temperature in a Landau transition.
- *Similar Representations Across Networks*: the minimum-norm solution pins down the representation.
- *Implicit Bias of Gradient Descent*: implicit regularization from the optimizer.
- *Parameter Symmetries & Conserved Quantities*: weight decay breaks the conserved imbalance.
