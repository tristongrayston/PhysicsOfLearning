# Energy-Based Models

An energy-based model assigns each state $s$ a scalar energy $E(s)$. Low energy means "good" — likely under $p(s) \propto e^{-E(s)}$, or stable under dynamics that descend $E$.

## Quadratic energies

The Hopfield energy is

$$E(s) = -\tfrac12\, s^\top W s, \qquad s_i \in \{-1, +1\}.$$

If $W$ is symmetric with zero diagonal, the asynchronous update $s_i \leftarrow \operatorname{sign}\big(\sum_j W_{ij} s_j\big)$ never increases $E$. Since there are finitely many states, the dynamics must stop at a local minimum — an **attractor**. Memories are stored by shaping $W$ so the desired patterns are those minima.
