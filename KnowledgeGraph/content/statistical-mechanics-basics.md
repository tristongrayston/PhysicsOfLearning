# Statistical Mechanics Basics

A system has **microstates** $s$, each with energy $H(s)$. In equilibrium at inverse temperature $\beta = 1/(k_B T)$ the probability of a microstate is the **Boltzmann distribution**

$$p(s) = \frac{e^{-\beta H(s)}}{Z}, \qquad Z = \sum_s e^{-\beta H(s)}.$$

- Low temperature ($\beta \to \infty$): only the lowest-energy states matter.
- High temperature ($\beta \to 0$): all states are equally likely.

The **free energy** $F = -\beta^{-1}\log Z$ summarises the system; derivatives of $\log Z$ give averages such as mean energy and magnetisation.

## Averages from $\log Z$

Differentiate $\ln Z$ with respect to $\beta$:

$$-\frac{\partial \ln Z}{\partial \beta} = -\frac{1}{Z}\frac{\partial Z}{\partial\beta} = \frac{1}{Z}\sum_s H(s)\, e^{-\beta H(s)} = \sum_s p(s)\, H(s) = \langle H \rangle .$$

The mean energy falls out of a single derivative. Adding a field term $-h\sum_i s_i$ to $H$ and differentiating with respect to $h$ gives the magnetisation the same way. This is why so much of statistical mechanics is the art of computing $Z$.

## Entropy and $F = E - TS$

The **entropy** of the distribution is $S = -k_B \sum_s p(s)\ln p(s)$, the log of the effective number of microstates the system occupies (see *Entropy, KL Divergence & Cross-Entropy*). Substitute $\ln p(s) = -\beta H(s) - \ln Z$:

$$S = k_B\left(\beta\langle H\rangle + \ln Z\right) \quad\Longrightarrow\quad F = -k_B T \ln Z = \langle H \rangle - T S .$$

The free energy is energy minus temperature times entropy. At low $T$ the system lowers $F$ by finding low-energy states. At high $T$ it lowers $F$ by spreading over as many states as possible, even if they cost energy. This competition is behind every phase transition in this course.

## Symbols

- $s$: a **microstate**, one complete description of the system (for $N$ spins, the value of every spin).
- $H(s)$: the **Hamiltonian**, the energy of microstate $s$.
- $T$: the **temperature**, set by a large environment (a *heat bath*) the system trades energy with. The temperature is held fixed. The system's energy is not: it fluctuates.
- $k_B$: **Boltzmann's constant**, converting temperature into energy units. Often set to 1.
- $\beta = 1/k_B T$: the **inverse temperature**. Large $\beta$ means cold.
- $Z$: the **partition function**, the normalizer that makes the probabilities sum to 1.

## The catch

$Z$ sums over every microstate: $2^N$ terms for $N$ two-state units. When the units interact this sum cannot be done directly, which is what *Mean-Field Theory* and the *Variational Free Energy* approximate.

## Where it goes next

- *Ising Model & Ferromagnets*: the simplest interacting system, and the canonical example for everything above.
- *Variational Free Energy*: the Boltzmann distribution as the minimizer of energy minus temperature times entropy.
