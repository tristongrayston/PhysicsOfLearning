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


@app.cell(hide_code=True)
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
    4. **Variational free energy** † (*Variational Free Energy*): why that shortcut is not just a guess. It is the *best* approximation in which spins are independent.
    5. **The graphical solution**: when does the self-consistency equation have an ordered solution? This gives $T_c$.
    6. **Landau theory** † (*Phase Transitions & Landau Theory*): near $T_c$ the mean-field free energy becomes a $\phi^2 + \phi^4$ polynomial, and the critical exponent $\tfrac12$ follows.
    """)
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ## Recap: Boltzmann Distribution

    _Covered in full in *Statistical Mechanics Basics* in the knowledge graph. Here we only need the formula and its catch._

    The Boltzmann distribution gives the probability of each microstate of a system held at a fixed temperature.

    Define the microstate as $s$ as one complete description of the system. For $N$ spins it is the list of every spin, $s = (s_1, \dots, s_N)$. Let the energy of the microstate be defined by the Hamiltonian $H(s)$. We define the temperature $T$ and the inverse temperature $\beta = \frac{1}{k_B T}$. Then, we say the probability of finding a system in a particular microstate s is:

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


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ## Why it works: the best independent-spin approximation

    The derivation above replaced neighbours by their averages and hoped for the best. The *Variational Free Energy* node turns this into a precise statement. For any trial distribution $q$, the score $F[q] = \langle H\rangle_q - T\,S[q]$ is at least the true free energy $F$, with equality only for the Boltzmann distribution. So we can choose a family of distributions we can calculate with and pick its member with the lowest score.

    **The family: independent spins.** Let $q(s) = \prod_i q_i(s_i)$, with every spin pointing up with probability $\frac{1+m}{2}$, so that $\langle s_i \rangle_q = m$.

    - **Energy.** Independence means $\langle s_i s_j \rangle_q = \langle s_i\rangle_q\langle s_j\rangle_q = m^2$. This is exactly the approximation made above, now built into $q$. A lattice of $N$ spins with $z$ neighbours each has $Nz/2$ bonds, so

    $$\langle H \rangle_q = -\frac{NzJ}{2}\, m^2 - N h\, m .$$

    - **Entropy.** The spins are independent, so the entropy is $N$ times that of one spin:

    $$S[q] = -N k_B\left[\frac{1+m}{2}\ln\frac{1+m}{2} + \frac{1-m}{2}\ln\frac{1-m}{2}\right].$$

    Per spin, the score is

    $$f(m) = \frac{F[q]}{N} = -\frac{zJ}{2}m^2 - h\,m - T\,\frac{S[q]}{N}.$$

    **Minimize it.** Using $\frac{d}{dm}\frac{S[q]}{N} = -\frac{k_B}{2}\ln\frac{1+m}{1-m} = -k_B \operatorname{artanh}(m)$,

    $$f'(m) = -zJm - h + k_B T \operatorname{artanh}(m) = 0 \quad\Longrightarrow\quad m = \tanh\big(\beta(h + zJm)\big).$$

    This is the Weiss self-consistency equation again. Now we know what it means: among all distributions in which the spins are independent, the Weiss solution is the closest to the true Boltzmann distribution (in KL divergence), and $f(m)$ at that solution is an upper bound on the true free energy per spin.

    It also settles a question the iteration left open. When the equation has several solutions, the physical one is the solution with the **lowest** $f(m)$.
    """)
    return


@app.cell(hide_code=True)
def _(mo):
    temp_slider = mo.ui.slider(0.5, 1.5, step=0.01, value=0.8, label="temperature $k_B T / zJ$", show_value=True)
    field_slider = mo.ui.slider(-0.1, 0.1, step=0.005, value=0.0, label="field $h / zJ$", show_value=True)
    mo.vstack([
        mo.md(r"""
    ## The graphical solution

    The self-consistency equation $m = \tanh\big(\beta(h + zJm)\big)$ has no closed-form solution, but it is easy to solve by drawing both sides: solutions are where the line $y = m$ crosses the curve $y = \tanh(\beta(h + zJm))$. Drag the sliders. The right panel shows the score $f(m)$ from the variational derivation, whose minima are the same points.
        """),
        temp_slider,
        field_slider,
    ])
    return field_slider, temp_slider


@app.cell(hide_code=True)
def _(field_slider, np, plt, temp_slider):
    _T = temp_slider.value      # in units of zJ / k_B
    _h = field_slider.value     # in units of zJ
    _m = np.linspace(-0.999, 0.999, 4001)
    _rhs = np.tanh((_h + _m) / _T)
    _S = np.log(2) - 0.5 * ((1 + _m) * np.log(1 + _m) + (1 - _m) * np.log(1 - _m))
    _f = -0.5 * _m**2 - _h * _m - _T * _S

    # solutions: sign changes of rhs - m
    _g = _rhs - _m
    _idx = np.where(np.diff(np.sign(_g)) != 0)[0]
    _roots = _m[_idx]
    _f_roots = np.interp(_roots, _m, _f)
    _best = _roots[np.argmin(_f_roots)] if len(_roots) else np.nan

    _fig, (_ax1, _ax2) = plt.subplots(1, 2, figsize=(11, 4))
    _ax1.plot(_m, _m, color="#6b6b6b", label="$y = m$")
    _ax1.plot(_m, _rhs, color="#2563eb", label=r"$y = \tanh(\beta(h + zJm))$")
    for _r in _roots:
        _ax1.plot(_r, _r, "o", color="#dc2626" if _r == _best else "#f59e0b", ms=8)
    _ax1.set_xlabel("$m$")
    _ax1.set_title("Solutions of the self-consistency equation")
    _ax1.legend(loc="upper left")
    _ax1.axhline(0, color="#d1d5db", lw=0.8)
    _ax1.axvline(0, color="#d1d5db", lw=0.8)

    _ax2.plot(_m, _f - _f.min(), color="#2563eb")
    for _r, _fr in zip(_roots, _f_roots):
        _ax2.plot(_r, _fr - _f.min(), "o", color="#dc2626" if _r == _best else "#f59e0b", ms=8)
    _ax2.set_xlabel("$m$")
    _ax2.set_ylabel("$f(m) - \\min f$  (units of $zJ$)")
    _ax2.set_title("Variational free energy per spin")
    _fig.suptitle(f"$k_BT/zJ$ = {_T:.2f}, $h/zJ$ = {_h:.3f}: physical solution $m$ = {_best:.3f} (red)")
    _fig.tight_layout()
    _fig
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    **What to look for.**

    - **Hot ($k_BT > zJ$), $h = 0$:** the curve is shallower than the line at the origin, so they cross only at $m = 0$. The free energy is a single bowl.
    - **Cold ($k_BT < zJ$), $h = 0$:** the curve starts out steeper than the line, so it crosses three times. The middle crossing, $m = 0$, is now a hilltop of $f$ (orange), and the outer two are equal minima (red): the system magnetizes up or down.
    - **The boundary:** the slope of $\tanh(\beta zJm)$ at the origin is $\beta zJ$, so the extra crossings appear exactly when $\beta zJ = 1$, that is $k_B T_c = zJ$.
    - **A field $h \ne 0$** tilts the free energy. One minimum becomes the deeper one, and there is a nonzero $m$ even above $T_c$.
    """)
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ## Near $T_c$: Landau theory falls out

    Close to the transition $m$ is small, so expand $f(m)$ at $h = 0$. The entropy of one spin is

    $$\frac{S}{N k_B} = \ln 2 - \frac{1}{2}\Big[(1+m)\ln(1+m) + (1-m)\ln(1-m)\Big] = \ln 2 - \frac{m^2}{2} - \frac{m^4}{12} - \dots$$

    so

    $$f(m) = -k_B T\ln 2 + \frac{1}{2}\big(k_B T - zJ\big)\, m^2 + \frac{k_B T}{12}\, m^4 + \dots$$

    This is exactly the Landau free energy $F_0 + a(T - T_c)\phi^2 + b\phi^4$, with order parameter $\phi = m$, $T_c = zJ/k_B$, $a = k_B/2$ and $b = k_B T/12$. The odd powers vanish because flipping every spin ($m \to -m$) leaves the problem unchanged. Minimizing gives

    $$m_0^2 = \frac{3(T_c - T)}{T} \quad\Longrightarrow\quad m_0 \propto (T_c - T)^{1/2},$$

    the mean-field critical exponent $\tfrac12$. This only holds near $T_c$. Far below it, the full $\tanh$ equation saturates at $m \to 1$, while the quartic approximation keeps growing.

    ## How good is mean-field theory?

    | Lattice | $z$ | Mean-field $k_BT_c/J$ | Exact or best known $k_BT_c/J$ |
    |---|---|---|---|
    | 1D chain | 2 | 2 | no transition ($T_c = 0$) |
    | 2D square | 4 | 4 | 2.27 (Onsager 1944) |
    | 3D cubic | 6 | 6 | 4.51 (numerical) |

    Mean-field theory always *overestimates* $T_c$. It ignores correlated fluctuations, so it misses how easily a cluster of neighbouring spins can flip together, which disorders the system at lower temperatures than the averages suggest. It gets better as each spin has more neighbours, because an average over many neighbours fluctuates less. It becomes exact for the infinite-range (Curie–Weiss) model, where every spin interacts with every other. Its exponent $\tfrac12$ is also wrong in low dimensions ($\tfrac18$ in 2D, about $0.33$ in 3D), and becomes correct only in four or more dimensions.
    """)
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ## Physics Analogies

    Mean-field theory is a physics method that machine learning borrowed several times. Each lens below replaces many interacting parts with one average.

    ### Lens 1: Mean-field variational inference

    The variational derivation above is word for word the recipe of *mean-field variational inference*. To approximate a hard posterior $p(z \mid x)$, pick a fully factorized $q(z) = \prod_i q_i(z_i)$ and maximize the ELBO, which is minus the variational free energy. Each factor is updated in the "average field" of the others, just as each spin responded to the average of its neighbours. It inherits the same weakness: it ignores correlations between the variables.

    ### Lens 2: Signal propagation at initialization

    Poole et al. (2016) study a random deep network layer by layer. Each unit receives a sum of many random inputs, so by the central limit theorem its input is Gaussian with a variance set self-consistently by the previous layer, the same move as the molecular field. The fixed point of that variance map plays the role of the Weiss equation, and its stability separates an ordered phase from a chaotic one (see *Criticality at Initialization*).

    ### Lens 3: The mean-field limit of wide networks

    In a two-layer network with $n$ hidden units and output $\frac{1}{n}\sum_j a_j\,\sigma(w_j \cdot x)$, each unit affects the others only through the average function they compute together. As $n \to \infty$ the units become a density, and training becomes a flow of that density. This is the "mean-field" or rich scaling of wide networks (Mei, Montanari & Nguyen 2018), contrasted with the lazy, kernel scaling in *Rich vs Lazy Training*.

    ### Where the analogies stop

    In a ferromagnet, every spin is the same and the couplings are fixed, so a single number $m$ describes the system. In networks the units differ and the couplings are learned, so the "mean field" is a whole distribution, not one number. Mean-field results are exact only in a limit (infinite width, infinite range), and the corrections at finite size are where much of the interesting behaviour lives.

    ## Glossary

    - **Mean-field approximation:** replacing each unit's interaction with its fluctuating neighbours by its interaction with their average.
    - **Molecular (effective) field $h_{\text{eff}}$:** the average field a spin feels from its neighbours plus the external field, $h + zJm$.
    - **Self-consistency equation:** an equation whose unknown appears on both sides because the average depends on itself, here $m = \tanh(\beta(h + zJm))$.
    - **Coordination number $z$:** the number of neighbours of each site (4 on a square lattice).
    - **Magnetization / order parameter $m$:** the average spin, zero in the disordered phase and nonzero in the ordered one.
    - **Critical temperature $T_c$:** the temperature at which the ordered solution appears; $k_BT_c = zJ$ in mean-field theory.
    - **Variational free energy $F[q]$:** $\langle H\rangle_q - T S[q]$, an upper bound on the true free energy for any trial distribution $q$.
    - **Gibbs–Bogoliubov–Feynman inequality:** the statement $F \le F[q]$ that justifies choosing the best trial distribution.
    - **Critical exponent:** the power in a law like $m \propto (T_c - T)^{\beta}$ near a transition; mean-field theory predicts $\tfrac12$.
    - **Curie–Weiss model:** the Ising model with every spin coupled to every other, for which mean-field theory is exact.
    - **Fluctuations / correlations:** deviations of spins from their averages and their tendency to move together; mean-field theory neglects them.

    ## References

    - Weiss, P. (1907). L'hypothèse du champ moléculaire et la propriété ferromagnétique. *Journal de Physique Théorique et Appliquée*, 6, 661–690.
    - Onsager, L. (1944). Crystal statistics. I. A two-dimensional model with an order–disorder transition. *Physical Review*, 65, 117.
    - Feynman, R. P. (1972). *Statistical Mechanics: A Set of Lectures*, ch. 2 (the variational principle).
    - Kardar, M. (2007). *Statistical Physics of Fields*, ch. 2–3. Cambridge University Press.
    - Blei, D. M., Kucukelbir, A., & McAuliffe, J. D. (2017). [Variational inference: A review for statisticians](https://arxiv.org/abs/1601.00670). *JASA*.
    - Poole, B., Lahiri, S., Raghu, M., Sohl-Dickstein, J., & Ganguli, S. (2016). [Exponential expressivity in deep neural networks through transient chaos](https://arxiv.org/abs/1606.05340). *NeurIPS*.
    - Mei, S., Montanari, A., & Nguyen, P.-M. (2018). [A mean field view of the landscape of two-layer neural networks](https://doi.org/10.1073/pnas.1806579115). *PNAS*.
    """)
    return


if __name__ == "__main__":
    app.run()
