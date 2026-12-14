# Energy-Based Models

An energy-based model assigns each state $s$ a scalar energy $E(s)$. Low energy means "good". The model can use the energy in two ways:

- **Deterministically:** run dynamics that only ever lower $E$, and read off where they stop.
- **Probabilistically:** define $p(s) = e^{-E(s)}/Z$ with $Z = \sum_s e^{-E(s)}$, the Boltzmann distribution of *Statistical Mechanics Basics* at temperature $1$. Low-energy states are the likely ones.

Learning means shaping $E$ so that the states we care about (memories, or real data) sit at low energy.

## Quadratic energies

The Hopfield energy is

$$E(s) = -\tfrac12\, s^\top W s = -\tfrac12 \sum_{i \ne j} W_{ij} s_i s_j, \qquad s_i \in \{-1, +1\}.$$

It is the Ising energy with a learned coupling $W_{ij}$ for each pair.

**Why the update descends.** Let $W$ be symmetric with zero diagonal, and update one unit at a time, $s_i \leftarrow \operatorname{sign}(h_i)$, where $h_i = \sum_j W_{ij} s_j$. The terms of $E$ that contain $s_i$ add up to $-s_i h_i$. If $s_i$ flips, it flips to match the sign of $h_i$, so $-s_i h_i$ goes from $+|h_i|$ to $-|h_i|$ and $E$ drops by $2|h_i|$. Otherwise nothing changes. There are finitely many states, so the dynamics must stop at a local minimum, an **attractor**. Memories are stored by shaping $W$ so the desired patterns are those minima.

## Boltzmann machines

Replace the deterministic update with a random one. Set $s_i = +1$ with probability $\frac{1}{1 + e^{-2h_i}}$, so the unit usually agrees with its local field but sometimes does not. Run long enough, this samples $p(s) \propto e^{-E(s)}$. Adding **hidden units** that are not part of the data and training $W$ so that the samples match the data gives a **Boltzmann machine** (Ackley, Hinton & Sejnowski 1985).

## Where it shows up

- *Hopfield Networks*: associative memory with this energy.
- *Ising Model & Ferromagnets*: the same energy with fixed, uniform couplings.
