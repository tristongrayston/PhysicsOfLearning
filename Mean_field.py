# /// script
# requires-python = ">=3.14"
# dependencies = [
#     "marimo>=0.23.11",
#     "matplotlib>=3.11.2",
#     "numpy>=2.5.5",
# ]
# ///

import marimo

__generated_with = "0.25.2"
app = marimo.App(width="medium")


@app.cell
def _():
    import marimo as mo

    import numpy as np
    import matplotlib
    import matplotlib.pyplot as plt

    return matplotlib, mo, np, plt


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    # The problem mean field theory solves

    If we have a system that interacts with one another where the system contains N seperate entities that all bounce around and engage with each other in some capacity, how could we analyze the behaviour of the system?

    If we simply care about the rough behaviours, we can split the n seperate entities up independently by considering their average interaction patterns. Something akin to $E[E[X|Y]] = E[X]$.

    We replace the interactions of each variable with each other variable with the interactions with each variable to the average of all other variables.
    """)
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    # The corresponding foundation of Mean Field Theory

    Each section below answers the question the previous one raises. Sections marked † have their own node in the knowledge graph, where they are covered in full; here they are recapped or applied.

    1. **Boltzmann distribution** † (*Statistical Mechanics Basics*): how likely is each configuration? It depends on the energy, but normalizing it means summing over every configuration.
    2. **Ising model** † (*Ising Model & Ferromagnets*): the simplest system where that sum is hard, because every spin depends on its neighbours.
    3. **Weiss molecular field**: dodge the sum by letting each spin feel only the *average* of its neighbours. This is the core of this notebook.
    """)
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ## Recap: Boltzmann Distribution

    _Covered in full in *Statistical Mechanics Basics* in the knowledge graph. Here we only need the formula and its catch._

    The Boltzmann distribution gives the probability of each microstate of a system held at a fixed temperature.

    Define the microstate as $s$ as one complete description of the system. For $N$ spins it is the list of every spin, $s = (s_1, \dots, s_N)$. Let the energy of the microstate be defined by the Hamiltonian $H(s)$. We define the temperature $T$ and $\beta = \frac{1}{T}$. Then, we say the probability of finding a system in a particular microstate s is:

    $$p(s) = \frac{\exp(-\beta H(s))}{Z}, \\ Z= \sum_s \exp(-\beta H(s)), \\ \beta = \frac{1}{k_B T}$$

    We note here the boltzmann distribution has a bias towards low energy, and the temperature determines how strong that bias is. As $T \to 0$ only the lowest-energy state survives. As $T \to \infty$ every state is equally likely. We note the probability is normalized by the values of every possible microstate. For $N$ two-state entities that is $2^N$ terms. Mean field theory exists to avoid doing this sum.
    """)
    return


@app.cell(hide_code=True)
def _(matplotlib, mo, np, plt):
    def _metropolis(L, T, sweeps, start, seed):
        """Checkerboard Metropolis sampler for the 2D Ising model (J = 1, h = 0, periodic edges)."""
        rng = np.random.default_rng(seed)
        s = np.ones((L, L)) if start == "up" else rng.choice([-1.0, 1.0], size=(L, L))
        ii, jj = np.indices((L, L))
        for _ in range(sweeps):
            for parity in (0, 1):
                nb = np.roll(s, 1, 0) + np.roll(s, -1, 0) + np.roll(s, 1, 1) + np.roll(s, -1, 1)
                accept = rng.random((L, L)) < np.exp(-2 * s * nb / T)  # dE = 2 J s_i sum(nbrs)
                s[((ii + jj) % 2 == parity) & accept] *= -1
        return s

    _up, _down, _ink = "#2a78d6", "#eb6834", "#2b2b2b"
    _fig, _axes = plt.subplots(1, 4, figsize=(15, 4), constrained_layout=True,
                               gridspec_kw=dict(width_ratios=[1.15, 1, 1, 1]))

    # (a) a small lattice: one spin and its z = 4 neighbours
    _ax, _n, _c = _axes[0], 6, (2, 3)
    _spins = np.random.default_rng(3).choice([-1, 1], size=(_n, _n))
    _nbrs = [(_c[0] + 1, _c[1]), (_c[0] - 1, _c[1]), (_c[0], _c[1] + 1), (_c[0], _c[1] - 1)]
    for _k in range(_n):
        _ax.plot([0, _n - 1], [_k, _k], color="#d9d8d4", lw=1, zorder=0)
        _ax.plot([_k, _k], [0, _n - 1], color="#d9d8d4", lw=1, zorder=0)
    for _nb in _nbrs:  # bonds from circle edge to circle edge
        _d = np.subtract(_nb, _c)
        _ax.plot([_c[0] + 0.3 * _d[0], _nb[0] - 0.3 * _d[0]], [_c[1] + 0.3 * _d[1], _nb[1] - 0.3 * _d[1]],
                 color=_ink, lw=2.5, zorder=1)
    _ax.text(_c[0] + 0.5, _c[1] + 0.12, "$J$", color=_ink, ha="center", fontsize=12, zorder=5)
    for (_x, _y), _sv in np.ndenumerate(_spins):
        _ax.annotate("", xy=(_x, _y + 0.25 * _sv), xytext=(_x, _y - 0.25 * _sv), zorder=2,
                     arrowprops=dict(arrowstyle="-|>", color=_up if _sv > 0 else _down, lw=2, mutation_scale=14))
    _ax.add_patch(plt.Circle(_c, 0.3, fill=False, ec=_ink, lw=1.5, zorder=3))
    for _nb in _nbrs:
        _ax.add_patch(plt.Circle(_nb, 0.3, fill=False, ec=_ink, lw=1, ls="--", zorder=3))
    _ax.set(xlim=(-0.6, _n - 0.4), ylim=(-0.6, _n - 0.4), aspect="equal", xticks=[], yticks=[],
            xlabel="blue = up ($+1$), orange = down ($-1$)",
            title="(a) Spins $s_i = \\pm 1$ on a lattice\nspin $i$ (circled) couples to its $z = 4$ neighbours")
    for _side in _ax.spines.values():
        _side.set_visible(False)

    # (b-d) equilibrium samples below, near and above T_c = 2.27 J/k_B
    _cmap = matplotlib.colors.ListedColormap([_down, _up])
    for _i, (_T, _label, _start) in enumerate([(1.5, "below $T_c$: ordered", "up"),
                                              (2.35, "near $T_c$: large domains", "random"),
                                              (4.0, "above $T_c$: disordered", "random")]):
        _s = _metropolis(64, _T, 1000, _start, seed=0)
        _axes[_i + 1].imshow(_s, cmap=_cmap, vmin=-1, vmax=1, interpolation="nearest")
        _axes[_i + 1].set(xticks=[], yticks=[],
                          title=f"({'bcd'[_i]}) $k_BT/J = {_T}$, {_label}\n$m = {_s.mean():+.2f}$")

    mo.vstack([
        mo.md(r"""
    ## Ising Model

    _Its own node: *Ising Model & Ferromagnets* in the knowledge graph, which also covers how the model relates to real ferromagnets, antiferromagnets and spin glasses. Here we use the ferromagnetic case ($J > 0$)._

    - **Setup:** a lattice of $N$ spins, each $s_i = \pm 1$ (a tiny magnet pointing up or down).
    """),
        _fig,
        mo.md(r"""
    **Reading the figure.** In (a), each arrow is a spin, and the circled spin interacts only with its 4 dashed neighbours, through bonds of strength $J$. Panels (b–d) are random snapshots of a $64 \times 64$ grid drawn from the Boltzmann distribution, one pixel per spin (blue $= +1$, orange $= -1$), at $h = 0$:

    - **(b) cold:** nearly all aligned, $m \approx 1$.
    - **(c) near $T_c$:** large clusters of both colours, so $m$ varies a lot between snapshots.
    - **(d) hot:** random, $m \approx 0$.

    The exact transition is at $k_B T_c \approx 2.27\,J$.
    """),
    ])
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    **Energy.** $H(s) = -J \sum_{\langle ij \rangle} s_i s_j - h \sum_i s_i$, where $\langle ij \rangle$ runs over neighbouring pairs. Since $s_i s_j = +1$ if two neighbours agree and $-1$ if they don't, each agreeing pair lowers the energy by $J$. The field $h$ favours one direction for every spin.

    **Energy against entropy.** $p(s) \propto e^{-H(s)/k_B T}$ favours low energy, but only 2 of the $2^N$ configurations are fully aligned. At low $T$ the energy penalty dominates and the spins align (b). At high $T$ the much larger number of mixed configurations dominates (d). The switch happens sharply at $T_c$: a phase transition.

    **Magnetization.** $m = \frac{1}{N} \sum_i \langle s_i \rangle$ is the fraction of spins up minus the fraction down. It is $0$ above $T_c$ and nonzero below, so it tells us the phase. It is the *order parameter*.

    **Why it's hard.** Computing $m$ needs $Z = \sum_s e^{-H(s)/k_B T}$, a sum of $2^N$ terms. If $J = 0$ it splits into $N$ independent two-term sums, but the $s_i s_j$ terms couple every spin to its neighbours, so it doesn't.

    **Link to learning.** Hopfield networks and Boltzmann machines use this energy with a learned coupling $J_{ij}$ for each pair of neurons.
    """)
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ## Weiss Molecular Field Theory

    **Intuition.** This can be understood as an iterative algorithm that calculates the average spin of each particle in a model. You assume each particle has a probability of being in either spin state and guess its expected value. For each of the particles, you sum the expected values of its neighbours, in place of their actual fluctuating spins, to calculate the expected spin of that particle. You repeat this until the guesses stop changing. The iterations are only a way to solve for these averages, not a process in time. The answer is a set of averages that are consistent with one another.

    For a more formal understanding, we can consider the following:

    Replace each neighbour's spin $s_j$ by its average $m_j = \langle s_j \rangle$. Spin $i$ then feels a fixed *effective field*

    $$h_{\text{eff},i} = h + J \sum_{j \in \text{nbrs}(i)} m_j .$$

    A single spin in a fixed field has two states, with energies $\mp h_{\text{eff},i}$. By Boltzmann, $p(s_i = \pm 1) \propto e^{\pm \beta h_{\text{eff},i}}$, so its average is

    $$m_i = \frac{e^{\beta h_{\text{eff},i}} - e^{-\beta h_{\text{eff},i}}}{e^{\beta h_{\text{eff},i}} + e^{-\beta h_{\text{eff},i}}} = \tanh(\beta\, h_{\text{eff},i}).$$

    On a uniform lattice every spin is identical, so $m_i = m$ for all $i$. With $z$ neighbours, the sum becomes $zm$ and all the updates collapse into one equation, the **self-consistency equation**:

    $$m = \tanh\big(\beta (h + zJm)\big).$$

    The approximation is in the first step. Using averages for the neighbours ignores correlations between spins: it assumes $\langle s_i s_j \rangle \approx \langle s_i \rangle \langle s_j \rangle$.

    **Temperature.** $\beta = 1/k_B T$ sets how strongly a spin follows its neighbours. Take $h = 0$:

    - **Cold** ($\beta z J = 2$): starting from $m = 0.1$, the iterations go $0.20 \to 0.38 \to 0.64 \to 0.85 \to \dots \to 0.96$. Alignment reinforces itself, so the system is ordered.
    - **Hot** ($\beta z J = 0.5$): starting from $m = 0.5$, the iterations go $0.24 \to 0.12 \to 0.06 \to \dots \to 0$. Alignment dies out, so the system is disordered.
    - **The boundary** is where the slope of $\tanh(\beta z J m)$ at $m = 0$ equals 1, i.e. $\beta z J = 1$. This gives $T_c = zJ/k_B$.
    """)
    return


if __name__ == "__main__":
    app.run()
