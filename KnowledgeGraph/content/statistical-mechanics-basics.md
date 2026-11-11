# Statistical Mechanics Basics

A system has **microstates** $s$, each with energy $H(s)$. In equilibrium at inverse temperature $\beta = 1/(k_B T)$ the probability of a microstate is the **Boltzmann distribution**

$$p(s) = \frac{e^{-\beta H(s)}}{Z}, \qquad Z = \sum_s e^{-\beta H(s)}.$$

- Low temperature ($\beta \to \infty$): only the lowest-energy states matter.
- High temperature ($\beta \to 0$): all states are equally likely.

The **free energy** $F = -\beta^{-1}\log Z$ summarises the system; derivatives of $\log Z$ give averages such as mean energy and magnetisation.

## Ising model

Spins $s_i \in \{-1, +1\}$ with energy $H(s) = -J\sum_{\langle ij\rangle} s_i s_j - h\sum_i s_i$. It is the canonical example for mean-field theory and the direct ancestor of the Hopfield network.
