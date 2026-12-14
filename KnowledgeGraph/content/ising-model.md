# Ising Model & Ferromagnets

## The model

$N$ spins sit on a lattice, each pointing up or down: $s_i \in \{-1, +1\}$. The energy of a configuration $s = (s_1, \dots, s_N)$ is

$$H(s) = -J \sum_{\langle ij \rangle} s_i s_j - h \sum_i s_i,$$

where $\langle ij \rangle$ runs over pairs of neighbouring sites and $h$ is an external field that pushes every spin the same way. The quantity we track is the **magnetization** $m = \frac1N \sum_i \langle s_i \rangle$, the *order parameter*: $m = 0$ when the spins are disordered and $m \neq 0$ when they are aligned.

## Ferromagnets and their relatives

A **ferromagnet** is a real material (iron, nickel, cobalt) whose atomic magnetic moments line up on their own below a critical temperature, the *Curie temperature*, making a permanent magnet. Heated above it, the alignment is lost.

The Ising model is the simplest cartoon of this: each moment can only point up or down, and it interacts only with its nearest neighbours. So the Ising model is a model *of* ferromagnets, and the ferromagnetic case is a special case *of* the Ising model, the one with $J > 0$. The sign and structure of the couplings give different physics:

| Couplings | Name | Low-temperature state |
|---|---|---|
| $J > 0$ | ferromagnet | all spins aligned |
| $J < 0$ | antiferromagnet | neighbours alternate (a checkerboard) |
| random $J_{ij}$ of both signs | spin glass | frozen, disordered; many competing minima |
| learned $J_{ij}$ | Hopfield network / Boltzmann machine | the stored patterns |

More realistic models of ferromagnets let each moment point in any direction: the XY model (2D vectors) and the Heisenberg model (3D vectors). The Ising model is the simplest member of this family.

## Energy against entropy: the phase transition

At temperature $T$ the system minimizes its free energy $F = E - TS$, where $S$ is the entropy, the log of the number of configurations it effectively occupies (see *Statistical Mechanics Basics*).

- **Low $T$:** the energy term wins, so the spins align (for $J > 0$) and $m \neq 0$.
- **High $T$:** the entropy term wins. Far more configurations are disordered than aligned, so $m = 0$.
- In between there is a sharp **phase transition** at $T_c$. In 2D, Onsager's exact solution gives $k_B T_c = 2J / \ln(1 + \sqrt 2) \approx 2.27\,J$. In 1D there is no transition at any $T > 0$.

## Why it is hard

Each spin's preferred direction depends on its neighbours, which depend on theirs. Nothing factorizes, so the partition function $Z = \sum_s e^{-\beta H(s)}$ is a sum over $2^N$ configurations. Exact solutions exist only in 1D and in 2D at $h = 0$. Everywhere else we approximate, most simply with mean-field theory.

## Where it shows up

- *Mean-Field Theory*: the worked example for replacing neighbours by their average.
- *Phase Transitions & Landau Theory*: the standard example of an order–disorder transition.
- *Hopfield Networks*: an Ising model whose couplings are learned to store patterns. Its storage capacity is analysed with spin-glass methods.
- *Criticality at Initialization*: the ordered-to-chaotic transition of deep networks behaves like a ferromagnet, with the weight variance playing the role of temperature.
