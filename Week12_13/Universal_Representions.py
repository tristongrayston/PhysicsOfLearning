# /// script
# requires-python = ">=3.14"
# dependencies = [
#     "flax>=0.12.12",
#     "jax>=0.12.1",
#     "marimo>=0.23.11",
#     "matplotlib>=3.11.2",
#     "numpy>=2.5.5",
#     "optax>=0.2.9",
# ]
# ///

import marimo

__generated_with = "0.25.2"
app = marimo.App()


@app.cell
def _():
    import marimo as mo
    import jax.numpy as jnp
    import numpy as np
    import matplotlib.pyplot as plt
    from flax import nnx
    import optax
    from jax.flatten_util import ravel_pytree
    import jax

    return jax, jnp, mo, nnx, np, optax, plt


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    # Universal Phenomena

    Neural networks are universal function approximators, and as such they likely share a set of properties that govern how they train. This notebook is about those properties.

    The universal approximation theorem tells us that a network can fit almost any function, but it says nothing about which of those functions training will actually pick. In practice, training seems to make that choice in consistent ways, shaped by the initialization, the data, and the learning dynamics. We look for these consistencies in three places: the inductive biases of the network and optimizer, the structure in the data, and the representations that networks converge to.
    """)
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ## Inductive Biases in Learning

    [Basis question: supposing a model is given a specific set of data, are there biases involved in which solutions are selected?]

    [Areas of the weight space have solution biases, lazy training regime]
    [Low init has 'alignment' properties with the task solution]
    [Shown as an assumption in Saxe 2019, also shown in Min et al 2024, "Early Neuron Alignment in Two-layer ReLU Networks with
    Small Initialization"]
    """)
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ## Universal Structure in Data

    [Basis question: Are there sets of data that are learned in similar ways across neural networks?]

    [No universal (identifiable) structure that informs how neural networks represent information.]
    [We might be able to take advantage of the idea that models learn types of data more cleanly.]
    [Perhaps in the search for a dataset which is well understood by a network, we might be informed of more general properties that help us understand how neural networks broadly process information]

    [Hierarchical Structure in Data, The Random Hierarchy Model]
    [generalized hierarchy model, each level of the hierarchy returns a class set of classes which determine unique the lower level features.]
    ^^ maybe explain this in more detail, something liek 4 sentences?

    [Introduce a metric for judging invariance to 'synonyms' at different levels of the neural network]
    [Show that neural network both generalizes and is invariant to synonyms at set dataset sizes]

    [Also saxe 2019, with the modes]
    [Mode learning is similar, given a hierarchical structure of the dataset you can analytically determine modes, corresponding to differentiating features of the dataset.]
    [The modes apply to more datastructures than hierarchical data.]
    """)
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ### Experiment: the Random Hierarchy Model

    The RHM has a vocabulary of $v$ symbols per level, $n_c$ classes, $m$ synonyms per symbol (distinct productions that mean the same thing), branching factor $s$, and depth $L$, giving inputs of $s^L$ tokens. No $s$-tuple is shared between two parents, so every input maps back to exactly one class. The paper's critical data size for a deep CNN that mirrors the hierarchy is $P^* \approx n_c m^L$, while a one-hidden-layer fully connected network needs a number of samples close to the full dataset, $P_{\max} = n_c m^{(s^L-1)/(s-1)}$.

    Synonym sensitivity of layer $k$ to level $l$ (level 1 = the productions that emit input tokens) is

    $$S_{k,l} = \frac{\mathbb{E}\,\lVert f_k(x) - f_k(P_l x)\rVert^2}{\mathbb{E}\,\lVert f_k(x) - f_k(z)\rVert^2},$$

    where $P_l x$ swaps every level-$l$ production of $x$ for a different synonym and $z$ is an unrelated input. $S_{k,l} \approx 1$ means the layer cannot tell synonyms apart from random inputs; $S_{k,l} \approx 0$ means it is invariant to them.
    """)
    return


@app.cell
def _(np):
    def make_rhm_rules(v, n_c, m, s, L, seed=0):
        """rules[i] has shape (n_parents, m, s): the m synonymous productions of
        each symbol at depth i (depth 0 = class). Tuples are drawn without
        replacement, so no tuple belongs to two parents (unambiguous grammar)."""
        assert m <= v ** (s - 1) and n_c * m <= v**s, "not enough distinct s-tuples"
        rng = np.random.default_rng(seed)
        rules, n_parents = [], n_c
        for _ in range(L):
            idx = rng.choice(v**s, size=n_parents * m, replace=False)
            tuples = np.stack(np.unravel_index(idx, (v,) * s), axis=-1)
            rules.append(tuples.reshape(n_parents, m, s))
            n_parents = v
        return rules

    def expand(rules, y, picks):
        """Deterministic top-down expansion. picks[i] has shape (n, s**i): the
        synonym chosen at every node of depth i. Returns tokens (n, s**L)."""
        x = np.asarray(y)[:, None]
        for R, p in zip(rules, picks):
            x = R[x, p].reshape(len(y), -1)
        return x

    def enumerate_rhm(rules):
        """Every (class, synonym choice) combination: all P_max inputs."""
        n_c, m, s = rules[0].shape
        widths = [s**i for i in range(len(rules))]
        n_nodes = sum(widths)
        per_class = m**n_nodes
        idx = np.arange(n_c * per_class)
        y = idx // per_class
        digits = (idx % per_class)[:, None] // (m ** np.arange(n_nodes)) % m
        picks = np.split(digits, np.cumsum(widths)[:-1], axis=1)
        return y, picks

    def swap_synonyms(rules, y, picks, level, rng):
        """Replace every production at `level` (1 = bottom) with a different
        synonym, keeping all other choices fixed, and re-expand."""
        m = rules[0].shape[1]
        depth = len(rules) - level
        new = [p.copy() for p in picks]
        new[depth] = (picks[depth] + rng.integers(1, m, size=picks[depth].shape)) % m
        return expand(rules, y, new)

    return enumerate_rhm, expand, make_rhm_rules, swap_synonyms


@app.cell
def _(enumerate_rhm, expand, make_rhm_rules, mo, np, swap_synonyms):
    # RHM parameters (Cagnetta et al. notation)
    v, n_c, m, s, L = 4, 4, 4, 2, 3

    rules = make_rhm_rules(v, n_c, m, s, L, seed=0)
    P_star = n_c * m**L
    P_max = n_c * m ** ((s**L - 1) // (s - 1))

    y_all, picks_all = enumerate_rhm(rules)
    x_all = expand(rules, y_all, picks_all)
    x_onehot = np.eye(v, dtype=np.float32)[x_all]  # (P_max, s**L, v)

    # sanity checks: unambiguous grammar, every input distinct, swaps change inputs
    for _R in rules:
        _flat = _R.reshape(-1, s)
        assert len(np.unique(_flat, axis=0)) == len(_flat)
    assert len(np.unique(x_all, axis=0)) == P_max == len(x_all)
    for _lvl in range(1, L + 1):
        _xs = swap_synonyms(rules, y_all[:500], [p[:500] for p in picks_all], _lvl, np.random.default_rng(0))
        assert (_xs != x_all[:500]).any(axis=1).all()

    mo.md(
        f"RHM with $v={v}$, $n_c={n_c}$, $m={m}$, $s={s}$, $L={L}$: inputs of {s**L} tokens, "
        f"$P^* = {P_star}$, $P_{{\\max}} = {P_max}$."
    )
    return L, P_max, P_star, n_c, picks_all, rules, s, v, x_onehot, y_all


@app.cell
def _(jax, jnp, nnx, np, optax):
    class ShallowFC(nnx.Module):
        """One hidden layer, fully connected."""

        def __init__(self, d, v, n_c, width, rngs: nnx.Rngs):
            self.hidden = nnx.Linear(d * v, width, rngs=rngs)
            self.readout = nnx.Linear(width, n_c, rngs=rngs)

        def representations(self, x):
            h0 = x.reshape(x.shape[0], -1)
            h1 = jax.nn.relu(self.hidden(h0))
            return [h0, h1, self.readout(h1)]

        def __call__(self, x):
            return self.representations(x)[-1]

    class DeepCNN(nnx.Module):
        """L conv layers with filter size = stride = s, mirroring the hierarchy:
        each layer merges s neighbouring patches into one."""

        def __init__(self, v, n_c, s, L, width, rngs: nnx.Rngs):
            chans = [v] + [width] * L
            self.convs = nnx.List([
                nnx.Conv(chans[i], chans[i + 1], kernel_size=(s,), strides=(s,), padding="VALID", rngs=rngs)
                for i in range(L)
            ])
            self.readout = nnx.Linear(width, n_c, rngs=rngs)

        def representations(self, x):
            n = x.shape[0]
            reps, h = [x.reshape(n, -1)], x
            for conv in self.convs:
                h = jax.nn.relu(conv(h))
                reps.append(h.reshape(n, -1))
            reps.append(self.readout(h.reshape(n, -1)))
            return reps

        def __call__(self, x):
            return self.representations(x)[-1]

    @nnx.jit
    def rhm_train_step(model, optimizer, x, y):
        def loss_fn(mdl):
            return optax.softmax_cross_entropy_with_integer_labels(mdl(x), y).mean()

        loss, grads = nnx.value_and_grad(loss_fn)(model)
        optimizer.update(model, grads)
        return loss

    @nnx.jit
    def predict(model, x):
        return model(x).argmax(-1)

    @nnx.jit
    def representations(model, x):
        return model.representations(x)

    def train(model, X, Y, lr=1e-3, batch=128, max_steps=30_000, tol=1e-3, seed=0):
        """Adam, minibatches; stop once the epoch-mean train loss is below tol."""
        opt = nnx.Optimizer(model, optax.adam(lr), wrt=nnx.Param)
        rng = np.random.default_rng(seed)
        batch = min(batch, len(X))
        steps = 0
        while steps < max_steps:
            perm = rng.permutation(len(X))
            losses = [
                rhm_train_step(model, opt, X[perm[i : i + batch]], Y[perm[i : i + batch]])
                for i in range(0, len(X) - batch + 1, batch)
            ]
            steps += len(losses)
            epoch_loss = float(jnp.mean(jnp.stack(losses)))
            if epoch_loss < tol:
                break
        return epoch_loss

    def test_error(model, X, Y):
        return float((np.asarray(predict(model, X)) != Y).mean())

    return DeepCNN, ShallowFC, representations, test_error, train


@app.cell
def _(expand, jnp, np, representations, swap_synonyms, v):
    def synonym_sensitivity(model, rules, y, picks, seed=0):
        """S[k, l-1] for every layer k (input, hidden layers, logits) and level l."""
        rng = np.random.default_rng(seed)
        onehot = np.eye(v, dtype=np.float32)

        def msd(a_list, b_list):
            return np.array([float(jnp.mean(jnp.sum((a - b) ** 2, axis=-1))) for a, b in zip(a_list, b_list)])

        x = onehot[expand(rules, y, picks)]
        base = representations(model, x)
        denom = msd(base, representations(model, x[rng.permutation(len(x))]))
        S = np.zeros((len(base), len(rules)))
        for lvl in range(1, len(rules) + 1):
            x_swap = onehot[swap_synonyms(rules, y, picks, lvl, rng)]
            S[:, lvl - 1] = msd(base, representations(model, x_swap)) / denom
        return S

    return (synonym_sensitivity,)


@app.cell
def _(mo):
    run_sweep = mo.ui.run_button(label="Run P sweep (trains both networks, a few minutes on CPU)")
    run_sweep
    return (run_sweep,)


@app.cell
def _(
    DeepCNN,
    L,
    P_max,
    ShallowFC,
    mo,
    n_c,
    nnx,
    np,
    picks_all,
    rules,
    run_sweep,
    s,
    synonym_sensitivity,
    test_error,
    train,
    v,
    x_onehot,
    y_all,
):
    mo.stop(not run_sweep.value, mo.md("Click **Run P sweep** to train the networks."))

    n_test, n_sens, seeds = 4096, 2000, (0, 1)
    P_grid = 2 ** np.arange(5, 16)  # 32 ... 32768
    builders = {
        "1-hidden-layer FC": lambda sd: ShallowFC(s**L, v, n_c, 1024, nnx.Rngs(sd)),
        "Deep CNN": lambda sd: DeepCNN(v, n_c, s, L, 256, nnx.Rngs(sd)),
    }
    sweep = {
        name: {
            "err": np.zeros((len(P_grid), len(seeds))),
            "loss": np.zeros((len(P_grid), len(seeds))),
            "S": [[None] * len(seeds) for _ in P_grid],
        }
        for name in builders
    }

    with mo.status.progress_bar(total=len(P_grid) * len(seeds) * len(builders), title="P sweep") as _bar:
        for _j, _sd in enumerate(seeds):
            # one disjoint test set per seed; training sets are nested prefixes
            _perm = np.random.default_rng(_sd).permutation(P_max)
            _test = _perm[-n_test:]
            _sens = _test[:n_sens]
            for _i, _P in enumerate(P_grid):
                _tr = _perm[:_P]
                for _name, _build in builders.items():
                    _model = _build(_sd)
                    sweep[_name]["loss"][_i, _j] = train(_model, x_onehot[_tr], y_all[_tr], seed=_sd)
                    sweep[_name]["err"][_i, _j] = test_error(_model, x_onehot[_test], y_all[_test])
                    sweep[_name]["S"][_i][_j] = synonym_sensitivity(
                        _model, rules, y_all[_sens], [p[_sens] for p in picks_all], seed=_sd
                    )
                    _bar.update(subtitle=f"{_name}, P = {_P}, seed {_sd}")

    for _name in sweep:
        sweep[_name]["S"] = np.array(sweep[_name]["S"])  # (n_P, n_seeds, n_layers, L)
    return P_grid, sweep


@app.cell
def _(L, P_grid, P_max, P_star, n_c, np, plt, sweep):
    _colors = {"1-hidden-layer FC": "#eb6834", "Deep CNN": "#2a78d6"}
    _ink, _muted, _grid = "#2b2b2b", "#6b6b6b", "#e4e3df"

    def _style(ax):
        ax.grid(True, color=_grid, linewidth=0.8)
        ax.set_axisbelow(True)
        for side in ("top", "right"):
            ax.spines[side].set_visible(False)

    def _marks(ax):
        for x, lab in ((P_star, r"$P^*$"), (P_max, r"$P_{\max}$")):
            ax.axvline(x, color=_muted, linestyle="--", linewidth=1)
            ax.annotate(lab, (x, 1), xycoords=("data", "axes fraction"), xytext=(4, -4),
                        textcoords="offset points", color=_muted, ha="left", va="top")

    fig = plt.figure(figsize=(12, 8), constrained_layout=True)
    _gs = fig.add_gridspec(2, 2)
    _ax_err, _ax_sens = fig.add_subplot(_gs[0, 0]), fig.add_subplot(_gs[0, 1])

    for _name, _res in sweep.items():
        _err = _res["err"]
        _ax_err.errorbar(P_grid, _err.mean(1), yerr=_err.std(1), marker="o", color=_colors[_name], label=_name, capsize=3)
        _S = _res["S"][:, :, -2, 0]  # last hidden layer, level-1 synonyms
        _ax_sens.errorbar(P_grid, _S.mean(1), yerr=_S.std(1), marker="o", color=_colors[_name], label=_name, capsize=3)

    _ax_err.axhline(1 - 1 / n_c, color=_muted, linewidth=1, linestyle=":")
    _ax_err.set(xscale="log", xlabel="training set size $P$", ylabel="test error", title="(a) Generalization")
    _ax_sens.set(
        xscale="log", ylim=(0, None), xlabel="training set size $P$",
        ylabel=r"$S_{k,1}$, last hidden layer", title="(b) Sensitivity to level-1 synonyms",
    )
    for _ax in (_ax_err, _ax_sens):
        _style(_ax)
        _marks(_ax)
        _ax.legend(frameon=False)

    for _col, (_name, _res) in enumerate(sweep.items()):
        _ax = fig.add_subplot(_gs[1, _col])
        _S = _res["S"][-1].mean(0)  # largest P, averaged over seeds: (layers, L)
        _im = _ax.imshow(_S, cmap="Blues_r", vmin=0, vmax=1, aspect="auto")
        for (_k, _l), _val in np.ndenumerate(_S):
            _ax.text(_l, _k, f"{_val:.2f}", ha="center", va="center", color="white" if _val < 0.5 else _ink)
        _n_layers = _S.shape[0]
        _ax.set_yticks(range(_n_layers), ["input"] + [f"hidden {i}" for i in range(1, _n_layers - 1)] + ["logits"])
        _ax.set_xticks(range(L), [f"level {l}" for l in range(1, L + 1)])
        _ax.set_title(f"({'cd'[_col]}) {_name}: $S_{{k,l}}$ at $P = {P_grid[-1]}$")
        fig.colorbar(_im, ax=_ax, shrink=0.8)

    fig
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ## Universal Representations

    [Basis question: Is the way that neural networks represent information unique or do they converge to similar representations?]

    [Platonic Representation Hypothesis basis, don't go to in detail here]

    [Theiss 2026, Representations and symmetry]

    [Convergent World Representations]
    """)
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    # Sources:

    **Inductive Biases in Learning**

    - Chizat, L., Oyallon, E., & Bach, F. (2019). [On Lazy Training in Differentiable Programming](https://arxiv.org/abs/1812.07956). *NeurIPS 2019*.
    - Saxe, A. M., McClelland, J. L., & Ganguli, S. (2019). [A mathematical theory of semantic development in deep neural networks](https://www.pnas.org/doi/10.1073/pnas.1820226116). *PNAS*, 116(23), 11537–11546.
    - Min, H., Mallada, E., & Vidal, R. (2024). [Early Neuron Alignment in Two-layer ReLU Networks with Small Initialization](https://arxiv.org/abs/2307.12851). *ICLR 2024*.

    **Universal Structure in Data**

    - Cagnetta, F., Petrini, L., Tomasini, U. M., Favero, A., & Wyart, M. (2024). [How Deep Neural Networks Learn Compositional Data: The Random Hierarchy Model](https://arxiv.org/abs/2307.02129). *Physical Review X*, 14, 031001.
    - Saxe, McClelland & Ganguli (2019), listed above.

    **Universal Representations**

    - Huh, M., Cheung, B., Wang, T., & Isola, P. (2024). [The Platonic Representation Hypothesis](https://arxiv.org/abs/2405.07987). *ICML 2024*.
    - Theiss, M., Braun, L., Saxe, A. M., & Grant, E. (2026). [Parameter Symmetries Determine Representational Geometry in Overparameterized Nonlinear Networks](https://arxiv.org/abs/2609.39078). *NeurIPS 2026*.
    - Park, C. F. (2026). [Convergent World Representations and Divergent Tasks](https://arxiv.org/abs/2602.00533). *ICML 2026*.
    """)
    return


if __name__ == "__main__":
    app.run()
