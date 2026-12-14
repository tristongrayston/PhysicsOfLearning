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


@app.cell(hide_code=True)
def _():
    import marimo as mo
    import jax
    import jax.numpy as jnp
    import numpy as np
    import matplotlib.pyplot as plt
    from flax import nnx
    import optax

    return jax, jnp, mo, nnx, np, optax, plt


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    # Representations in Neural Networks often Develop Similarly to each other

    _Note: This is currently an open claim, with work both supporting and challenging it. This notebook covers both sides._
    """)
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ## Core idea:

    [Cao & Yamins (2021)](https://arxiv.org/abs/2104.01489) call this the *contravariance principle*: the set of solutions to an optimization problem shrinks as the problem gets harder. [Huh et al. (2024)](https://arxiv.org/abs/2405.07987) restate it for representations as the *multitask scaling hypothesis*: fewer representations can solve $N$ tasks than can solve $M < N$ of them.
    In other words, as a task becomes more demanding, fewer ways of representing its inputs remain compatible with solving it. If that set shrinks far enough, independently trained networks are pushed toward the same representation.
    """)
    return


@app.cell(hide_code=True)
def _(np, plt):
    from matplotlib.patches import Ellipse as _Ellipse, Rectangle as _Rectangle

    _fig, _ax = plt.subplots(figsize=(6, 4), constrained_layout=True)
    _ax.add_patch(_Rectangle((0, 0), 10, 7, fill=False, edgecolor="#6b6b6b", linewidth=1.2))
    _ax.text(0.25, 6.65, "functions the architecture can express", va="top", color="#6b6b6b")
    _sets = [((4.1, 3.9), "#2a78d6", "solves task A", (1.0, 5.6)),
             ((5.9, 3.9), "#eb6834", "solves task B", (7.3, 5.6)),
             ((5.0, 2.4), "#6b6b6b", "solves task C", (4.0, 0.25))]
    for _c, _col, _lab, _xy in _sets:
        _ax.add_patch(_Ellipse(_c, 4.2, 3.0, facecolor=_col, alpha=0.15, edgecolor=_col, linewidth=1.5))
        _ax.text(*_xy, _lab, color=_col, weight="bold")
    # shade the triple intersection
    _xx, _yy = np.meshgrid(np.linspace(0, 10, 600), np.linspace(0, 7, 420))
    _inside = np.ones_like(_xx, dtype=bool)
    for (_cx, _cy), *_ in _sets:
        _inside &= ((_xx - _cx) / 2.1) ** 2 + ((_yy - _cy) / 1.5) ** 2 <= 1
    _ax.contourf(_xx, _yy, _inside, levels=[0.5, 1.5], colors=["#2b2b2b"], alpha=0.55)
    _ax.annotate("solves all three", xy=(5.0, 3.4), xytext=(7.2, 1.2), color="#2b2b2b",
                 arrowprops=dict(arrowstyle="-", color="#2b2b2b", linewidth=0.8))
    _ax.set(xlim=(-0.2, 10.2), ylim=(-0.2, 7.2), aspect="equal", xticks=[], yticks=[],
            title="Each added constraint shrinks the set of solutions")
    for _side in _ax.spines.values():
        _side.set_visible(False)
    _fig
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    The argument has two halves.

    1. A weakly constrained ("simple") task, such as fitting a small dataset, can be solved in many ways. Nothing forces two networks that solve it to agree, either off the data or inside.
    2. A demanding task, with many constraints at once, admits few solutions. Networks that solve it well should therefore agree.

    We first cover evidence for each half. Both halves use representations as a stand-in for the function: they assume that two networks computing the same function will represent their inputs similarly. That assumption is disputed (see *Disputes*). A network's weights can often be changed in ways that keep its function and alter its representation.
    """)
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    #### 1: Simple tasks can be represented in many ways

    Consider a single neural network $\mathcal{F}_{NN}$ with a single hidden layer $h \in \mathbb{R}^d$ and one output $\hat{y}$. Train this neural network to match a set of noisy vectors $X = \{x^1, ..., x^M\}$ to a random set of labels $Y = \{y^1, ..., y^M\}$. [Zhang et al. (2017)](https://arxiv.org/abs/1611.03530) showed that standard networks have enough capacity to fit even random labels exactly. A rough count shows why. Each training example is one equation the network must satisfy, $\mathcal{F}_{NN}(x^i) = y^i$, and each parameter is one unknown it can adjust. Once there are many more unknowns than equations, there are many ways to satisfy all of them. The network in the experiment below has $20 \times 64 + 64 + 64 + 1 = 1409$ parameters at the default width $d = 64$, against $M = 200$ examples, so it is heavily over-parameterized: it can fit every label without any shared structure to find.

    Why is this relevant? Two networks that memorize in the same space might be comparable through some linear map, but what about if the data was limited enough to promote a set of functions that fit the data equally well? If you had two functions which came to the same conclusions over the dataset, could you reliably compare their representations?
    """)
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ### Experiment: two networks that memorize the same random labels

    We draw $M = 200$ Gaussian vectors $x^i \in \mathbb{R}^{20}$ with random labels $y^i \in \{-1, +1\}$, and train several one-hidden-layer tanh networks (identical except for the random seed) to zero training loss. For every pair of networks we report:

    - **train accuracy**, to confirm both networks memorized the data;
    - **off-data agreement**: how often the two networks give the same sign on 2000 fresh inputs (50% is chance);
    - **linear CKA** ([Kornblith et al., 2019](https://arxiv.org/abs/1905.00414)) between the hidden representations on the training inputs, at initialization and after training. CKA is 1 when two representations match up to rotation and scale;
    - **CKA of the learned change** $\Delta h = h_{\text{trained}} - h_{\text{init}}$, the part of the representation that training added;
    - **linear-map $R^2$**: fit a linear map from network A's hidden layer to network B's on the training inputs, then score it on the fresh inputs.
    """)
    return


@app.cell(hide_code=True)
def _(jax, jnp, nnx, np, optax):
    def rsm(reps):
        """Centered representational similarity matrix K = H^T H, scaled to unit Frobenius norm.

        `reps` is stored (inputs, neurons), as the networks return it; H = reps.T is
        (neurons, inputs), so K is (inputs, inputs). Each neuron (row of H) is centered
        across inputs first.
        """
        H = reps.T
        H = H - H.mean(1, keepdims=True)
        K = H.T @ H
        return K / np.linalg.norm(K)

    def linear_cka(A, B):
        """Linear CKA between two (inputs, neurons) arrays: <K_A, K_B>_F for unit-norm RSMs K = H^T H."""
        return float(np.sum(rsm(A) * rsm(B)))

    def linear_map_r2(A_fit, B_fit, A_eval, B_eval):
        """Least-squares affine map A -> B fit on one set of inputs, R^2 on another."""
        W, *_ = np.linalg.lstsq(np.c_[A_fit, np.ones(len(A_fit))], B_fit, rcond=None)
        pred = np.c_[A_eval, np.ones(len(A_eval))] @ W
        return float(1 - ((pred - B_eval) ** 2).sum() / ((B_eval - B_eval.mean(0)) ** 2).sum())

    class MLP(nnx.Module):
        """One tanh hidden layer."""

        def __init__(self, d_in, width, d_out, rngs: nnx.Rngs):
            self.hidden_layer = nnx.Linear(d_in, width, rngs=rngs)
            self.readout = nnx.Linear(width, d_out, rngs=rngs)

        def hidden(self, x):
            return jnp.tanh(self.hidden_layer(x))

        def __call__(self, x):
            return self.readout(self.hidden(x))

    @nnx.jit
    def mse_step(model, optimizer, x, y, mask):
        """One Adam step on the mean squared error over entries where mask == 1."""

        def loss_fn(mdl):
            return jnp.sum((mdl(x) - y) ** 2 * mask) / jnp.sum(mask)

        loss, grads = nnx.value_and_grad(loss_fn)(model)
        optimizer.update(model, grads)
        return loss

    def fit(model, x, y, mask=None, steps=3000, lr=3e-3):
        """Full-batch Adam. Returns the final training loss."""
        mask = jnp.ones_like(y) if mask is None else jnp.asarray(mask)
        opt = nnx.Optimizer(model, optax.adam(lr), wrt=nnx.Param)
        x, y = jnp.asarray(x), jnp.asarray(y)
        for _ in range(steps):
            loss = mse_step(model, opt, x, y, mask)
        return float(jax.device_get(loss))

    return MLP, fit, linear_cka, linear_map_r2, rsm


@app.cell(hide_code=True)
def _(mo):
    width_choice = mo.ui.dropdown(options=["16", "64", "256", "1024"], value="64", label="hidden width $d$")
    width_choice
    return (width_choice,)


@app.cell(hide_code=True)
def _(MLP, fit, linear_cka, linear_map_r2, nnx, np, width_choice):
    _rng = np.random.default_rng(0)
    D_mem, M_mem, n_nets = 20, 200, 4
    X_mem = _rng.normal(size=(M_mem, D_mem)).astype(np.float32)
    Y_mem = _rng.choice([-1.0, 1.0], size=(M_mem, 1)).astype(np.float32)
    X_fresh = _rng.normal(size=(2000, D_mem)).astype(np.float32)

    mem_nets = [MLP(D_mem, int(width_choice.value), 1, nnx.Rngs(_sd)) for _sd in range(n_nets)]
    mem_h_init = [np.asarray(_n.hidden(X_mem)) for _n in mem_nets]
    for _n in mem_nets:
        fit(_n, X_mem, Y_mem)
    mem_h = [np.asarray(_n.hidden(X_mem)) for _n in mem_nets]
    _h_fresh = [np.asarray(_n.hidden(X_fresh)) for _n in mem_nets]
    mem_out_train = [np.asarray(_n(X_mem))[:, 0] for _n in mem_nets]
    mem_out_fresh = [np.asarray(_n(X_fresh))[:, 0] for _n in mem_nets]

    _rows = []
    for _i in range(n_nets):
        for _j in range(_i + 1, n_nets):
            _rows.append([
                min((np.sign(mem_out_train[_k]) == Y_mem[:, 0]).mean() for _k in (_i, _j)),
                (np.sign(mem_out_fresh[_i]) == np.sign(mem_out_fresh[_j])).mean(),
                linear_cka(mem_h_init[_i], mem_h_init[_j]),
                linear_cka(mem_h[_i], mem_h[_j]),
                linear_cka(mem_h[_i] - mem_h_init[_i], mem_h[_j] - mem_h_init[_j]),
                linear_map_r2(mem_h[_i], mem_h[_j], _h_fresh[_i], _h_fresh[_j]),
            ])
    mem_metrics = np.array(_rows)  # (pairs, metrics)
    return (
        X_mem,
        Y_mem,
        mem_h,
        mem_h_init,
        mem_metrics,
        mem_out_fresh,
        mem_out_train,
    )


@app.cell(hide_code=True)
def _(mem_metrics, mem_out_fresh, mem_out_train, mo, plt, width_choice):
    _names = [
        "train accuracy (worse of the pair)",
        "off-data agreement",
        "CKA at initialization",
        "CKA after training",
        "CKA of learned change $\\Delta h$",
        "linear-map $R^2$ on fresh inputs",
    ]
    _mean, _std = mem_metrics.mean(0), mem_metrics.std(0)
    _table = "\n".join(
        [f"| metric (mean ± std over {len(mem_metrics)} pairs, $d = {width_choice.value}$) | value |", "|---|---|"]
        + [f"| {_n} | {_m:.3f} ± {_s:.3f} |" for _n, _m, _s in zip(_names, _mean, _std)]
    )

    _fig, _ax = plt.subplots(figsize=(5, 5), constrained_layout=True)
    _ax.scatter(mem_out_fresh[0], mem_out_fresh[1], s=6, alpha=0.4, color="#eb6834", label="fresh inputs")
    _ax.scatter(mem_out_train[0], mem_out_train[1], s=14, color="#2a78d6", label="training inputs")
    _ax.axhline(0, color="#6b6b6b", linewidth=0.8)
    _ax.axvline(0, color="#6b6b6b", linewidth=0.8)
    _ax.set(xlabel="network A output", ylabel="network B output", title="Same answers on the data, not off it")
    _ax.grid(True, color="#e4e3df", linewidth=0.8)
    _ax.set_axisbelow(True)
    for _side in ("top", "right"):
        _ax.spines[_side].set_visible(False)
    _ax.legend(frameon=False)

    mo.hstack([mo.md(_table), _fig], align="center")
    return


@app.cell(hide_code=True)
def _(X_mem, Y_mem, mem_h, mem_h_init, mo, np, plt, rsm):
    _order = np.argsort(Y_mem[:, 0], kind="stable")  # group inputs by label
    _K = {
        "input $X^\\top X$": rsm(X_mem)[np.ix_(_order, _order)],
        "network A": rsm(mem_h[0])[np.ix_(_order, _order)],
        "network B": rsm(mem_h[1])[np.ix_(_order, _order)],
    }
    _K_init = [rsm(mem_h_init[0])[np.ix_(_order, _order)], rsm(mem_h_init[1])[np.ix_(_order, _order)]]
    _K_y = rsm(Y_mem)[np.ix_(_order, _order)]
    _KX, _KA, _KB = _K.values()

    def align(K1, K2):
        """<K1, K2>_F for unit-norm centered RSMs: this is exactly linear CKA."""
        return float(np.sum(K1 * K2))

    _off = ~np.eye(len(_KA), dtype=bool)
    _vmax = np.percentile(np.abs(np.stack(list(_K.values()))[:, _off]), 99)
    _n_neg = int((Y_mem[:, 0] < 0).sum())

    _fig = plt.figure(figsize=(13, 8.5), constrained_layout=True)
    _gs = _fig.add_gridspec(2, 6)
    for _c, (_name, _M) in enumerate(_K.items()):
        _ax = _fig.add_subplot(_gs[0, 2 * _c : 2 * _c + 2])
        _im = _ax.imshow(_M, cmap="RdBu_r", vmin=-_vmax, vmax=_vmax, interpolation="nearest")
        for _ln in (_ax.axhline, _ax.axvline):
            _ln(_n_neg - 0.5, color="#2b2b2b", linewidth=0.8)
        _ax.set(xticks=[], yticks=[], title=f"({'abc'[_c]}) RSM: {_name}")
        _ax.set_xlabel("inputs, sorted by label ($-1$ | $+1$)")
    _fig.colorbar(_im, ax=_ax, shrink=0.8, label="centered, normalized RSM entry")

    _pairs = [
        (_K_init[0], _K_init[1], "network A, at init", "network B, at init", "(d) A vs B before training"),
        (_KA, _KB, "network A, trained", "network B, trained", "(e) A vs B after training"),
        (_KX, _KA, "input $X^\\top X$", "network A, trained", "(f) input vs A after training"),
    ]
    for _c, (_K1, _K2, _xl, _yl, _t) in enumerate(_pairs):
        _ax = _fig.add_subplot(_gs[1, 2 * _c : 2 * _c + 2])
        _same = np.equal.outer(Y_mem[:, 0], Y_mem[:, 0])[np.ix_(_order, _order)]
        for _mask, _col, _lab in ((_off & _same, "#2a78d6", "same label"), (_off & ~_same, "#eb6834", "different label")):
            _ax.scatter(_K1[_mask], _K2[_mask], s=2, alpha=0.25, color=_col, label=_lab, rasterized=True)
        _ax.set(xlabel=_xl, ylabel=_yl, title=f"{_t}\nCKA = {align(_K1, _K2):.3f}")
        _ax.grid(True, color="#e4e3df", linewidth=0.8)
        _ax.set_axisbelow(True)
        for _side in ("top", "right"):
            _ax.spines[_side].set_visible(False)
        _ax.legend(frameon=False, markerscale=4, loc="upper left")

    mo.vstack([
        mo.md(
            r"""
            **Representational similarity matrix (RSM) view.** Stack the hidden activations on the $M$ training inputs as $H \in \mathbb{R}^{d \times M}$: row $j$ is neuron $j$'s response to every input, column $i$ is the representation of input $i$. The RSM $K = H_c^\top H_c$ (with each neuron centered across inputs) is $M \times M$ and records how similar the network finds every pair of inputs. (For more on RSMs, Gram matrices and CKA, see *Tools for Representational Alignment* in the knowledge graph.) Panels (a–c) show the matrices themselves; in (d–f) each point is one pair of inputs (diagonal removed). Inputs are sorted by label, so a label-driven RSM would show a block pattern.
            """
        ),
        _fig,
        mo.md(
            f"Alignment with the label RSM $y^\\top y$: input {align(_KX, _K_y):.3f}, "
            f"network A {align(_KA, _K_y):.3f}, network B {align(_KB, _K_y):.3f}."
        ),
    ])
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    #### 2: Complex tasks with low population loss seem to be represented consistently

    How does the complexity of the task at all change or modify the ideas from above? The arguement above depended on the central fact that if a neural network was predicting a function within the set of composite functions that appropriately modelled a task, then the neural network itself has no requirement to represent the data in the same way. If that set of function shrinks, or goes to 1, what happens then? Is that the same thing as saying "there's only one way to correctly interpret data"?

    While there's no single agreed measure of task complexity, we can intuit that I can make a family of tasks and determine between them which ones are more complex. Perhaps they're the same task, just on harder data, or perhaps they're seperate but related tasks. The idea centers around there being one solution that fits to increasing levels of difficulty. I can then use a proxy to determine how closely we're approximating our target function: population loss. The question then becomes, after a NN is trained on a task with sufficient difficutly, are the representations similar?

    Three papers give some clues. We reproduce toy versions of the first two below.

    [Park (2026)](https://arxiv.org/abs/2602.00533), *Convergent World Representations*, shows that as the task a network must represent becomes more complex, independently trained models converge to more similar representations. The first experiment below is a toy version of this setup.
    """)
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ### Experiment: more tasks about one world

    A toy version of Park's (2026) setup. There are $N = 256$ entities, each with a hidden position $z_i \in [-1, 1]^2$ (the "world"). A network sees only the entity's id, looks up a learned embedding $e_i \in \mathbb{R}^{16}$, and passes it through a tanh hidden layer to $T$ outputs. Task $t$ asks for the distance from $z_i$ to a landmark $c_t$, $f_t(z_i) = \lVert z_i - c_t \rVert$ (standardized).

    Each (entity, task) pair is kept for training with probability 0.7; the remaining 30% are the test set, so low test error requires inferring each entity's position from its other tasks. With $T = 1$ the input is a lookup table and the network can only memorize, as in section 1. As $T$ grows, the tasks constrain one another. For each $T$ we train three seeds and measure held-out error, the CKA between the embeddings of different seeds, and the CKA between an embedding and the true positions $z$.
    """)
    return


@app.cell(hide_code=True)
def _(mo):
    run_world = mo.ui.run_button(label="Run task sweep (about a minute on CPU)")
    run_world
    return (run_world,)


@app.cell(hide_code=True)
def _(fit, jnp, linear_cka, mo, nnx, np, run_world):
    mo.stop(not run_world.value, mo.md("Click **Run task sweep** to train the networks."))

    class WorldNet(nnx.Module):
        """Entity id -> learned embedding -> tanh hidden layer -> T task outputs."""

        def __init__(self, n_entities, d_emb, width, n_tasks, rngs: nnx.Rngs):
            self.embed = nnx.Embed(n_entities, d_emb, rngs=rngs)
            self.hidden_layer = nnx.Linear(d_emb, width, rngs=rngs)
            self.readout = nnx.Linear(width, n_tasks, rngs=rngs)

        def __call__(self, ids):
            return self.readout(jnp.tanh(self.hidden_layer(self.embed(ids))))

    _rng = np.random.default_rng(1)
    N_world, d_emb, world_seeds = 256, 16, (0, 1, 2)
    Z_world = _rng.uniform(-1, 1, size=(N_world, 2)).astype(np.float32)
    _landmarks = _rng.uniform(-1, 1, size=(64, 2)).astype(np.float32)
    _F = np.linalg.norm(Z_world[:, None] - _landmarks[None], axis=-1)
    F_world = ((_F - _F.mean(0)) / _F.std(0)).astype(np.float32)
    _ids = jnp.arange(N_world)

    T_grid = np.array([1, 2, 4, 8, 16, 32, 64])
    world = {k: np.zeros((len(T_grid), len(world_seeds))) for k in ("test_mse", "cka_seeds", "cka_world", "cka_init")}

    with mo.status.progress_bar(total=len(T_grid) * len(world_seeds), title="Task sweep") as _bar:
        for _a, _T in enumerate(T_grid):
            _y = F_world[:, :_T]
            _mask = (np.random.default_rng(int(_T)).random((N_world, _T)) < 0.7).astype(np.float32)
            _emb, _emb_init = [], []
            for _b, _sd in enumerate(world_seeds):
                _net = WorldNet(N_world, d_emb, 64, int(_T), nnx.Rngs(_sd))
                _emb_init.append(np.asarray(_net.embed(_ids)))
                fit(_net, _ids, _y, _mask)
                _pred = np.asarray(_net(_ids))
                world["test_mse"][_a, _b] = ((_pred - _y) ** 2 * (1 - _mask)).sum() / (1 - _mask).sum()
                _emb.append(np.asarray(_net.embed(_ids)))
                world["cka_world"][_a, _b] = linear_cka(_emb[-1], Z_world)
                _bar.update(subtitle=f"T = {_T}, seed {_sd}")
            for _b in range(len(world_seeds)):
                _c = (_b + 1) % len(world_seeds)
                world["cka_seeds"][_a, _b] = linear_cka(_emb[_b], _emb[_c])
                world["cka_init"][_a, _b] = linear_cka(_emb_init[_b], _emb_init[_c])
    return T_grid, world


@app.cell(hide_code=True)
def _(T_grid, plt, world):
    _blue, _orange, _muted, _grid = "#2a78d6", "#eb6834", "#6b6b6b", "#e4e3df"
    _fig, (_ax_err, _ax_sim) = plt.subplots(1, 2, figsize=(11, 4), constrained_layout=True)

    def _band(ax, key, color, label, **kw):
        m, s = world[key].mean(1), world[key].std(1)
        ax.plot(T_grid, m, marker="o", color=color, label=label, **kw)
        ax.fill_between(T_grid, m - s, m + s, color=color, alpha=0.2, linewidth=0)

    _band(_ax_err, "test_mse", _blue, "held-out MSE")
    _ax_err.set(xscale="log", yscale="log", xlabel="number of tasks $T$", ylabel="held-out MSE",
                title="(a) Generalization to held-out (entity, task) pairs")

    _band(_ax_sim, "cka_seeds", _blue, "CKA between seeds")
    _band(_ax_sim, "cka_world", _orange, "CKA with true positions $z$")
    _band(_ax_sim, "cka_init", _muted, "CKA between seeds at init", linestyle="--")
    _ax_sim.set(xscale="log", ylim=(0, 1), xlabel="number of tasks $T$", ylabel="linear CKA",
                title="(b) Similarity of the learned embeddings")

    for _ax in (_ax_err, _ax_sim):
        _ax.set_xticks(T_grid, [str(t) for t in T_grid])
        _ax.minorticks_off()
        _ax.grid(True, color=_grid, linewidth=0.8)
        _ax.set_axisbelow(True)
        for _side in ("top", "right"):
            _ax.spines[_side].set_visible(False)
        _ax.legend(frameon=False)
    _fig
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    Then, we also have the Random Hierarchy Model of [Cagnetta et al. (2024)](https://arxiv.org/abs/2307.02129). In this paper, each input is generated from its class through several levels of interchangeable "synonym" rules. Networks that generalize become insensitive to synonym swaps at the layers above the matching level of the hierarchy, while networks that only memorize stay sensitive. This implicitly suggests that generalizing on this task requires the same "synonymic insensitivity" at certain layers.
    """)
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ### Experiment: synonym sensitivity in a ReLU network (Random Hierarchy Model)

    A simplified version of the setup in [Cagnetta et al. (2024)](https://arxiv.org/abs/2307.02129). The Random Hierarchy Model (RHM) has $n_c$ classes, a vocabulary of $v$ symbols per level, $m$ synonyms per symbol, branching factor $s$ and depth $L$. Each class is rewritten by one of $m$ synonymous productions into $s$ level-2 symbols, each of those into $s$ symbols below, and so on until a string of $s^L$ tokens. No $s$-tuple belongs to two parents, so every input maps to exactly one class. Here $v = n_c = m = 4$, $s = 2$ and $L = 3$ (8 tokens, one-hot encoded), giving 65,536 inputs: 16,384 for training and the other 49,152 held out.

    The network has 4 layers: three ReLU convolutional layers whose filter size and stride both equal $s$ (each layer merges neighbouring pairs, mirroring the hierarchy), then a linear readout to the class logits. Write $f_k(x)$ for the activations after layer $k$. It is trained with full-batch Adam on the cross-entropy loss.

    The synonym sensitivity of layer $k$ to hierarchy level $l$ (level 1 = the productions that emit the tokens, level 3 = the production applied to the class) is

    $$S_{k,l} = \frac{\mathbb{E}\,\lVert f_k(x) - f_k(P_l x)\rVert^2}{\mathbb{E}\,\lVert f_k(x) - f_k(z)\rVert^2},$$

    where $P_l x$ replaces every level-$l$ production in $x$ by a different synonym (keeping the class) and $z$ is an unrelated input. $S \approx 1$: the layer cannot tell a synonym swap from a random input. $S \approx 0$: the layer is invariant to it. This gives 4 layers × 3 levels = 12 values, measured on held-out inputs for a **partially trained** network (the first step at which the held-out loss is halfway between its initial and final value) and a **fully trained** one (after 300 steps, when the held-out loss has nearly reached zero).

    A synonym swap need not change every token (two synonymous productions can share a symbol), so $S_{k,l}$ is already below 1 at the input. The input-layer values are shown as the reference.
    """)
    return


@app.cell(hide_code=True)
def _(np):
    def make_rhm_rules(v, n_c, m, s, L, seed=0):
        """rules[i] has shape (n_parents, m, s): the m synonymous productions of each
        symbol at depth i (depth 0 = class). Tuples are drawn without replacement,
        so no tuple belongs to two parents."""
        rng = np.random.default_rng(seed)
        rules, n_parents = [], n_c
        for _ in range(L):
            idx = rng.choice(v**s, size=n_parents * m, replace=False)
            tuples = np.stack(np.unravel_index(idx, (v,) * s), axis=-1)
            rules.append(tuples.reshape(n_parents, m, s))
            n_parents = v
        return rules

    def expand_rhm(rules, y, picks):
        """Top-down expansion. picks[i] has shape (n, s**i): the synonym chosen at
        every node of depth i. Returns tokens of shape (n, s**L)."""
        x = np.asarray(y)[:, None]
        for R, p in zip(rules, picks):
            x = R[x, p].reshape(len(y), -1)
        return x

    def enumerate_rhm(rules):
        """Every (class, synonym choice) combination: the full dataset."""
        n_c, m, s = rules[0].shape
        widths = [s**i for i in range(len(rules))]
        per_class = m ** sum(widths)
        idx = np.arange(n_c * per_class)
        digits = (idx % per_class)[:, None] // (m ** np.arange(sum(widths))) % m
        return idx // per_class, np.split(digits, np.cumsum(widths)[:-1], axis=1)

    def swap_synonyms(rules, y, picks, level, rng):
        """Replace every production at `level` (1 = bottom) with a different synonym."""
        m, depth = rules[0].shape[1], len(rules) - level
        new = [p.copy() for p in picks]
        new[depth] = (picks[depth] + rng.integers(1, m, size=picks[depth].shape)) % m
        return expand_rhm(rules, y, new)

    rhm_v, rhm_nc, rhm_m, rhm_s, rhm_L = 4, 4, 4, 2, 3
    rhm_rules = make_rhm_rules(rhm_v, rhm_nc, rhm_m, rhm_s, rhm_L, seed=0)
    rhm_y, rhm_picks = enumerate_rhm(rhm_rules)

    def rhm_encode(tokens):
        """One-hot encode and flatten: (n, s**L) -> (n, s**L * v)."""
        return np.eye(rhm_v, dtype=np.float32)[tokens].reshape(len(tokens), -1)

    rhm_X = rhm_encode(expand_rhm(rhm_rules, rhm_y, rhm_picks))
    _perm = np.random.default_rng(0).permutation(len(rhm_y))
    rhm_train, rhm_test = _perm[:16384], _perm[16384:]
    return (
        rhm_L,
        rhm_X,
        rhm_encode,
        rhm_nc,
        rhm_picks,
        rhm_rules,
        rhm_s,
        rhm_test,
        rhm_train,
        rhm_v,
        rhm_y,
        swap_synonyms,
    )


@app.cell(hide_code=True)
def _(
    jax,
    jnp,
    mo,
    np,
    optax,
    rhm_L,
    rhm_X,
    rhm_encode,
    rhm_nc,
    rhm_picks,
    rhm_rules,
    rhm_s,
    rhm_test,
    rhm_train,
    rhm_v,
    rhm_y,
    swap_synonyms,
):
    _width, _n_steps = 128, 300

    def cnn_reps(params, x):
        """Activations after each of the 4 layers: 3 ReLU conv layers with filter size =
        stride = s (each merges s neighbouring patches), then a linear readout."""
        n = x.shape[0]
        h = x.reshape(n, rhm_s**rhm_L, rhm_v)
        out = []
        for W, b in params[:-1]:
            h = h.reshape(n, h.shape[1] // rhm_s, rhm_s * h.shape[2])
            h = jax.nn.relu(h @ W + b)
            out.append(h.reshape(n, -1))
        W, b = params[-1]
        out.append(h.reshape(n, -1) @ W + b)
        return out

    def cnn_init(seed):
        """He-initialized conv layers and a 1/sqrt(width) readout, from PRNG key `seed`."""
        chans = [rhm_v] + [_width] * rhm_L
        keys = jax.random.split(jax.random.PRNGKey(seed), rhm_L + 1)
        convs = [
            (jax.random.normal(k, (rhm_s * a, b)) * np.sqrt(2 / (rhm_s * a)), jnp.zeros(b))
            for k, a, b in zip(keys, chans[:-1], chans[1:])
        ]
        return convs + [(jax.random.normal(keys[-1], (_width, rhm_nc)) / np.sqrt(_width), jnp.zeros(rhm_nc))]

    def _loss(params, x, y):
        return optax.softmax_cross_entropy_with_integer_labels(cnn_reps(params, x)[-1], y).mean()

    _tx = optax.adam(1e-3)

    @jax.jit
    def _adam_step(params, opt_state, x, y):
        loss, grads = jax.value_and_grad(_loss)(params, x, y)
        updates, opt_state = _tx.update(grads, opt_state, params)
        return optax.apply_updates(params, updates), opt_state, loss

    _eval_loss = jax.jit(_loss)
    _x_tr, _y_tr = jnp.asarray(rhm_X[rhm_train]), jnp.asarray(rhm_y[rhm_train])
    _x_ev, _y_ev = jnp.asarray(rhm_X[rhm_test[:4096]]), jnp.asarray(rhm_y[rhm_test[:4096]])

    def cnn_eval_loss(params):
        """Cross-entropy on the 4096 held-out inputs used for the loss curves."""
        return float(_eval_loss(params, _x_ev, _y_ev))

    def train_cnn(seed, n_steps, stop_at_test_loss=None):
        """Deterministic full-batch Adam from cnn_init(seed). Entry i of each loss curve is the
        loss of the weights after i steps. Stops early once the held-out loss is <= stop_at_test_loss."""
        params = cnn_init(seed)
        opt_state, train_curve, test_curve = _tx.init(params), [], []
        for _ in range(n_steps):
            test_loss = cnn_eval_loss(params)
            if stop_at_test_loss is not None and test_loss <= stop_at_test_loss:
                break
            test_curve.append(test_loss)
            params, opt_state, loss = _adam_step(params, opt_state, _x_tr, _y_tr)
            train_curve.append(float(loss))
        return params, np.array(train_curve), np.array(test_curve)

    with mo.status.spinner(title=f"Training the ReLU CNN ({_n_steps} Adam steps)"):
        _params_full, cnn_train_curve, cnn_test_curve = train_cnn(0, _n_steps)
        # partially trained: first step whose held-out loss is halfway between its initial and final value
        cnn_partial_step = int(np.argmax(cnn_test_curve < (cnn_test_curve[0] + cnn_test_curve[-1]) / 2))
        _params_partial, _, _ = train_cnn(0, cnn_partial_step)
    cnn_params = {"partially trained": _params_partial, "fully trained": _params_full}

    def synonym_sensitivity(params, idx, seed=0):
        """S[k, l-1] for depths k = 0 (input), 1..4 and levels l = 1..L."""
        rng = np.random.default_rng(seed)
        x = rhm_X[idx]

        def all_reps(inp):
            return [inp] + cnn_reps(params, inp)

        def msd(a_list, b_list):
            return np.array([float(jnp.mean(jnp.sum((a - b) ** 2, axis=-1))) for a, b in zip(a_list, b_list)])

        base = all_reps(x)
        denom = msd(base, all_reps(x[rng.permutation(len(x))]))
        S = np.zeros((len(base), rhm_L))
        for lvl in range(1, rhm_L + 1):
            x_swap = rhm_encode(swap_synonyms(rhm_rules, rhm_y[idx], [p[idx] for p in rhm_picks], lvl, rng))
            S[:, lvl - 1] = msd(base, all_reps(x_swap)) / denom
        return S

    def cnn_summary(params, idx):
        """(cross-entropy, accuracy) on the inputs idx."""
        x, y = jnp.asarray(rhm_X[idx]), rhm_y[idx]
        return float(_eval_loss(params, x, jnp.asarray(y))), float((np.asarray(cnn_reps(params, x)[-1]).argmax(1) == y).mean())

    cnn_results = {}
    for _name, _p in cnn_params.items():
        _train_loss, _ = cnn_summary(_p, rhm_train)
        _test_loss, _test_acc = cnn_summary(_p, rhm_test)
        cnn_results[_name] = {
            "S": synonym_sensitivity(_p, rhm_test[:4000]),
            "train_loss": _train_loss,
            "test_loss": _test_loss,
            "test_acc": _test_acc,
        }
    return (
        cnn_eval_loss,
        cnn_init,
        cnn_params,
        cnn_partial_step,
        cnn_reps,
        cnn_results,
        cnn_summary,
        cnn_test_curve,
        cnn_train_curve,
        train_cnn,
    )


@app.cell(hide_code=True)
def _(
    cnn_partial_step,
    cnn_results,
    cnn_test_curve,
    cnn_train_curve,
    mo,
    np,
    plt,
    rhm_L,
    rhm_nc,
):
    _fig = plt.figure(figsize=(13, 4.2), constrained_layout=True)
    _gs = _fig.add_gridspec(1, 3, width_ratios=[1.1, 1, 1])

    _ax = _fig.add_subplot(_gs[0, 0])
    _steps = np.arange(len(cnn_test_curve))
    _ax.plot(_steps, cnn_train_curve, color="#2a78d6", label="training loss")
    _ax.plot(_steps, cnn_test_curve, color="#eb6834", label="held-out loss")
    _ax.axhline(np.log(rhm_nc), color="#6b6b6b", linestyle=":", linewidth=1, label="chance, $\\ln n_c$")
    for _step, _lab in ((cnn_partial_step, "partially trained"), (len(cnn_test_curve) - 1, "fully trained")):
        _ax.plot(_step, cnn_test_curve[_step], "o", color="#2b2b2b")
        _ax.annotate(_lab, (_step, cnn_test_curve[_step]), xytext=(6, 6), textcoords="offset points", color="#2b2b2b")
    _ax.set(yscale="log", xlabel="Adam step", ylabel="cross-entropy loss", title="(a) Training and held-out loss")
    _ax.legend(frameon=False, loc="lower left")
    _ax.grid(True, color="#e4e3df", linewidth=0.8)
    _ax.set_axisbelow(True)
    for _side in ("top", "right"):
        _ax.spines[_side].set_visible(False)

    for _c, (_name, _res) in enumerate(cnn_results.items()):
        _ax = _fig.add_subplot(_gs[0, _c + 1])
        _S = _res["S"][1:]  # depths 1..4 (row 0 is the input reference)
        _im = _ax.imshow(_S, cmap="Blues_r", vmin=0, vmax=1, aspect="auto")
        for (_k, _l), _val in np.ndenumerate(_S):
            _ax.text(_l, _k, f"{_val:.2f}", ha="center", va="center", color="white" if _val < 0.5 else "#2b2b2b")
        _ax.set_yticks(range(4), ["layer 1 (conv)", "layer 2 (conv)", "layer 3 (conv)", "layer 4 (logits)"])
        _ax.set_xticks(range(rhm_L), [f"level {l}" for l in range(1, rhm_L + 1)])
        _ax.set_title(f"({'bc'[_c]}) $S_{{k,l}}$, {_name}")
    _fig.colorbar(_im, ax=_ax, shrink=0.85)

    _input_ref = ", ".join(
        f"level {l}: {v:.2f}" for l, v in enumerate(cnn_results["fully trained"]["S"][0], start=1)
    )
    _losses = "; ".join(
        f"{n}: train {r['train_loss']:.4f}, test {r['test_loss']:.4f}, test accuracy {r['test_acc']:.1%}"
        for n, r in cnn_results.items()
    )
    mo.vstack([
        _fig,
        mo.md(
            f"Input-layer reference $S_{{0,l}}$ ({_input_ref}). "
            f"Cross-entropy loss ({_losses}; chance is $\\ln {rhm_nc} = {np.log(rhm_nc):.3f}$). "
            f"Partially trained snapshot taken at step {cnn_partial_step}."
        ),
    ])
    return


@app.cell(hide_code=True)
def _(
    cnn_eval_loss,
    cnn_init,
    cnn_params,
    cnn_reps,
    cnn_summary,
    linear_cka,
    mo,
    np,
    plt,
    rhm_X,
    rhm_picks,
    rhm_test,
    rhm_y,
    rsm,
    train_cnn,
):
    # Network A: the fully trained CNN above (seed 0). Network B: a new initialization (seed 1),
    # trained until its held-out loss is as low as A's.
    _net_A = cnn_params["fully trained"]
    _target = cnn_eval_loss(_net_A)
    with mo.status.spinner(title="Training network B from a different initialization"):
        _net_B, _, _curve_B = train_cnn(seed=1, n_steps=2000, stop_at_test_loss=_target)
    _loss_A, _acc_A = cnn_summary(_net_A, rhm_test)
    _loss_B, _acc_B = cnn_summary(_net_B, rhm_test)

    # CKA (= <K_A, K_B>_F for unit-norm centered RSMs K = H^T H) on 4000 held-out inputs, per layer
    _x_cka = rhm_X[rhm_test[:4000]]
    _reps = {name: [np.asarray(h) for h in cnn_reps(p, _x_cka)]
             for name, p in (("A", _net_A), ("B", _net_B), ("A0", cnn_init(0)), ("B0", cnn_init(1)))}
    _n_layers = len(_reps["A"])
    _cka_trained = [linear_cka(_reps["A"][k], _reps["B"][k]) for k in range(_n_layers)]
    _cka_init = [linear_cka(_reps["A0"][k], _reps["B0"][k]) for k in range(_n_layers)]

    # For display: 256 held-out inputs sorted by class, then by the class's top production,
    # so inputs that share more of their parse tree sit next to each other
    _show = rhm_test[:256]
    _show = _show[np.lexsort((rhm_picks[1][_show, 1], rhm_picks[1][_show, 0], rhm_picks[0][_show, 0], rhm_y[_show]))]
    _x_show = rhm_X[_show]
    _H_A, _H_B = cnn_reps(_net_A, _x_show), cnn_reps(_net_B, _x_show)
    _class_edges = np.flatnonzero(np.diff(rhm_y[_show])) + 0.5

    _fig, _axes = plt.subplots(1, _n_layers, figsize=(16, 4.4), constrained_layout=True)
    _layer_names = ["layer 1 (conv)", "layer 2 (conv)", "layer 3 (conv)", "layer 4 (logits)"]
    for _k, _ax in enumerate(_axes):
        _KA, _KB = rsm(np.asarray(_H_A[_k])), rsm(np.asarray(_H_B[_k]))
        _M = np.triu(_KA, 1) + np.tril(_KB, -1)  # A above the diagonal, B below
        np.fill_diagonal(_M, np.nan)
        _vmax = np.nanpercentile(np.abs(_M), 99)
        _im = _ax.imshow(_M, cmap="RdBu_r", vmin=-_vmax, vmax=_vmax, interpolation="nearest")
        for _e in _class_edges:
            _ax.axhline(_e, color="#2b2b2b", linewidth=0.6)
            _ax.axvline(_e, color="#2b2b2b", linewidth=0.6)
        _ax.text(0.97, 0.97, "A", transform=_ax.transAxes, ha="right", va="top", fontsize=13, weight="bold")
        _ax.text(0.03, 0.03, "B", transform=_ax.transAxes, ha="left", va="bottom", fontsize=13, weight="bold")
        _ax.set(xticks=[], yticks=[], xlabel="held-out inputs, sorted by class")
        _ax.set_title(f"{_layer_names[_k]}\nCKA(A, B) = {_cka_trained[_k]:.2f}  (at init: {_cka_init[_k]:.2f})")

    mo.vstack([
        mo.md(
            r"""
            **Do two networks with the same test loss represent the RHM the same way?** Network A is the fully trained CNN above (seed 0). Network B is the same architecture from a different initialization (seed 1), trained until its held-out loss matches A's. Each panel shows the centered RSM $K = H_c^\top H_c$ of one layer ($H$ is neurons $\times$ inputs) on 256 held-out inputs, with A above the diagonal and B below it; inputs are sorted by class (black lines), then by the class's top-level production. If the two networks represent the inputs alike, the panel is symmetric. The title gives linear CKA between A and B at that layer on 4000 held-out inputs, and the same quantity for the two untrained initializations.
            """
        ),
        _fig,
        mo.md(
            f"Network A: test loss {_loss_A:.4f}, test accuracy {_acc_A:.1%}. "
            f"Network B: test loss {_loss_B:.4f}, test accuracy {_acc_B:.1%}, after {len(_curve_B)} Adam steps."
        ),
    ])
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    Finally, [van Rossem & Saxe (2025)](https://arxiv.org/abs/2507.09897) train recurrent networks on *streaming parity*: reading a binary sequence one bit at a time and reporting whether an even or odd number of ones has been seen so far. When training lets a network generalize to sequences much longer than any it was trained on, its representations merge. Sequences that leave the task in the same state (even so far, or odd so far) are mapped onto the same representation, so the network can be read as a two-state *finite automaton*. The paper does not show that every generalizing network reduces to exactly this two-state representation. But the merging itself narrows the set of functions, and of representations, the network can be using, which is the second half of the argument.
    """)
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ### Disputes:

    The hypothesis above rests on the claim that simple tasks have many solutions and demanding tasks have few. If a task had a single solution, every network that solves it would compute the same function.
    We tested this by comparing representations, and read rising similarity on harder tasks as a sign that the networks had converged on the same function. That step assumes that computing the same function forces a similar representation.
    A body of work separates the two: the same function can be computed by networks whose representations differ. The clearest source of this is parameter symmetries.

    [Theiss et al. (2026)](https://arxiv.org/abs/2609.39078) make this precise. A *parameter symmetry* is a change of weights that leaves the network's function unchanged. The set of such changes forms a group: permuting hidden units, for example, or for ReLU, scaling a unit's incoming weights by $\alpha > 0$ and its outgoing weights by $1/\alpha$. Theiss et al. show that a broad class of these symmetries act on hidden representations through three primitives: adding, duplicating and scaling neurons. This splits the RSM $H^\top H$ into an *essential* part, fixed by the function, and an *auxiliary* part that can change while the function stays the same, and the room for that change grows with width.
    """)
    return


@app.cell(hide_code=True)
def _(cnn_params, cnn_reps, jnp, linear_cka, mo, np, plt, rhm_X, rhm_test):
    def rescale_relu_units(params, sigma, seed=0):
        """Apply the ReLU positive-scaling symmetry to every conv layer: multiply output
        channel j by alpha_j = exp(sigma * z_j) and divide the next layer's matching input
        rows by alpha_j. The network's function is unchanged."""
        rng = np.random.default_rng(seed)
        new = [(np.array(W), np.array(b)) for W, b in params]
        for k in range(len(new) - 1):
            W, b = new[k]
            alpha = np.exp(sigma * rng.normal(size=W.shape[1]))
            new[k] = (W * alpha, b * alpha)
            W_next, b_next = new[k + 1]
            # next layer's inputs are (positions merged) x channels, channel index fastest
            new[k + 1] = (W_next / np.tile(alpha, W_next.shape[0] // len(alpha))[:, None], b_next)
        return [(jnp.asarray(W), jnp.asarray(b)) for W, b in new]

    _x = jnp.asarray(rhm_X[rhm_test[:4000]])
    _base = [np.asarray(h) for h in cnn_reps(cnn_params["fully trained"], _x)]
    _sigmas = np.linspace(0, 2, 9)
    _cka = np.zeros((len(_sigmas), len(_base)))
    _max_dlogit = 0.0
    for _i, _sg in enumerate(_sigmas):
        _reps = [np.asarray(h) for h in cnn_reps(rescale_relu_units(cnn_params["fully trained"], _sg), _x)]
        _cka[_i] = [linear_cka(a, b) for a, b in zip(_base, _reps)]
        _max_dlogit = max(_max_dlogit, float(np.abs(_reps[-1] - _base[-1]).max()))

    _fig, _ax = plt.subplots(figsize=(6.5, 4), constrained_layout=True)
    _colors = ["#2a78d6", "#eb6834", "#2b2b2b", "#6b6b6b"]
    _names = ["layer 1 (conv)", "layer 2 (conv)", "layer 3 (conv)", "layer 4 (logits)"]
    for _k in range(len(_base)):
        _ax.plot(_sigmas, _cka[:, _k], marker="o", color=_colors[_k], label=_names[_k],
                 linestyle="--" if _k == len(_base) - 1 else "-")
    _ax.set(ylim=(0, 1.05), xlabel=r"spread of rescaling factors $\sigma$  ($\alpha_j = e^{\sigma z_j}$)",
            ylabel="CKA(original, rescaled)", title="Same function, different representation")
    _ax.grid(True, color="#e4e3df", linewidth=0.8)
    _ax.set_axisbelow(True)
    for _side in ("top", "right"):
        _ax.spines[_side].set_visible(False)
    _ax.legend(frameon=False)

    mo.vstack([
        _fig,
        mo.md(
            f"Network A from the RHM experiment, with each ReLU unit's incoming weights scaled by $\\alpha_j$ and outgoing weights by $1/\\alpha_j$. "
            f"The logits never change (largest difference over all $\\sigma$ and 4000 held-out inputs: {_max_dlogit:.1e}), "
            f"yet linear CKA between the original and rescaled hidden layers falls, because CKA is invariant to rotations and isotropic scaling but not to per-neuron rescaling."
        ),
    ])
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    This complicates the claim above. Even if a demanding task leaves only one function, that function corresponds to a whole orbit of parameter settings, and points on the orbit can represent the data differently. Theiss et al. point to one way back to uniqueness: if training selects the minimum-norm solution (through weight decay or implicit bias), the auxiliary terms vanish and the RSM is pinned down by the function. The open question is how much of a representation the function fixes, and how much depends on where training lands on the orbit.
    """)
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ## Physics Analogies

    ### Lens 1: The Gardner volume of solutions

    [Gardner (1988)](https://doi.org/10.1088/0305-4470/21/1/030) asked what fraction of a perceptron's weight space classifies $P$ random patterns correctly. Each pattern is a constraint that cuts away part of the space, so this *Gardner volume* shrinks as $P$ grows and vanishes at the capacity $P = 2N$, where $N$ is the number of weights. The contravariance principle is the same picture with tasks in place of patterns: every added constraint shrinks the set of solutions. The memorization networks in section 1 sit far below capacity, so their solution volume is huge and two networks have no reason to land near each other.

    ### Lens 2: Parameter symmetries as gauge freedom (optional: assumes graduate physics)

    *In plain terms:* physics often describes the same situation in many equivalent ways, and only quantities that agree across all the descriptions are real. Network weights are like that: many weight settings give the same function, so only what the function fixes is "real".

    In electromagnetism the potential $A$ can be shifted by a gradient, $A \to A + \nabla \chi$, without changing the fields anyone can measure. Only gauge-invariant quantities are physical. Parameter symmetries play the same role here: the network's function is the observable, the weights are the gauge-dependent description, and the RSM is not gauge invariant under ReLU rescaling, which is why CKA moved in the experiment above while the logits did not. Theiss et al.'s essential part is the physical degree of freedom and the auxiliary part is the gauge freedom. Choosing the minimum-norm solution is gauge fixing: the Landau gauge in field theory picks, along each gauge orbit, the potential with the smallest $\int A^2$.

    A caveat links the two lenses. The Gardner volume counts weights, not functions, so symmetries inflate it: each function contributes a whole orbit. Shrinking the set of functions, as the hypothesis requires, is a statement about the volume *modulo* the symmetry group.
    """)
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ## Glossary

    - **Representation**: the vector of activations a network produces at a given layer for a given input. "Two networks represent data similarly" means these vectors are related by some simple map (for example a rotation or a linear map) across inputs.
    - **Platonic representation hypothesis**: the conjecture that sufficiently large and capable models, trained on enough data and tasks, converge to a shared representation of the world.
    - **Over-parameterized**: a network with more free parameters than it needs to fit its training data exactly, so many different parameter settings fit the data equally well.
    - **Memorization**: fitting the training set exactly without learning a rule that transfers to new inputs, as when fitting random labels.
    - **Population loss**: the expected loss over the full data distribution, not just the training set. Test loss on held-out data is its usual estimate.
    - **$\beta$-smooth**: a function whose gradient is $\beta$-Lipschitz, $\lVert \nabla f(a) - \nabla f(b) \rVert \le \beta \lVert a - b \rVert$, which limits how sharply it can bend.
    - **Representational similarity matrix (RSM)**: for activations $H \in \mathbb{R}^{d \times M}$ (neurons $\times$ inputs), the $M \times M$ matrix $H^\top H$ whose $(i, k)$ entry is the inner product of the representations of inputs $i$ and $k$. Equivalently a sum of rank-one contributions, one per neuron.
    - **Linear CKA (centered kernel alignment)**: a similarity score between two representations of the same inputs, $\mathrm{CKA}(A, B) = \langle A^\top A, B^\top B \rangle_F / (\lVert A^\top A \rVert_F \lVert B^\top B \rVert_F)$ for $A, B$ stored neurons $\times$ inputs with each neuron centered across inputs, i.e. the normalized alignment of the two RSMs. It is invariant to rotations and isotropic scaling, and ranges from 0 to 1.
    - **Random Hierarchy Model (RHM)**: a synthetic dataset generated by a random context-free grammar, where each class expands through several levels of interchangeable "synonym" productions into a string of tokens.
    - **Synonymic insensitivity**: a layer's representation stays (nearly) unchanged when a production in the input is swapped for a synonym, i.e. the layer encodes the higher-level meaning rather than the surface tokens.
    - **Streaming parity**: the task of reading a binary sequence one bit at a time and outputting the parity (even or odd number of ones) of the sequence so far.
    - **Finite automaton**: a machine with a finite set of states and transition rules between them. A network that generalizes on streaming parity can be read as implementing a two-state automaton.
    - **Gardner volume**: the fraction of a network's weight space that fits a given set of training constraints exactly; it shrinks as constraints are added.
    - **Gauge freedom**: a redundancy in a physical description, such as shifting the electromagnetic potential by a gradient, that changes no measurable quantity. Gauge fixing picks one representative from each set of equivalent descriptions.
    - **Parameter symmetry**: a transformation of a network's parameters (e.g. permuting or rescaling hidden units) that leaves the function it computes unchanged, while possibly changing its internal representations.

    ## Citations

    - Huh, M., Cheung, B., Wang, T., & Isola, P. (2024). [The Platonic Representation Hypothesis](https://arxiv.org/abs/2405.07987). *ICML 2024*.
    - Cao, R., & Yamins, D. (2021). [Explanatory models in neuroscience: Part 2 – constraint-based intelligibility](https://arxiv.org/abs/2104.01489). *arXiv:2104.01489*.
    - Zhang, C., Bengio, S., Hardt, M., Recht, B., & Vinyals, O. (2017). [Understanding deep learning requires rethinking generalization](https://arxiv.org/abs/1611.03530). *ICLR 2017*.
    - Cagnetta, F., Petrini, L., Tomasini, U. M., Favero, A., & Wyart, M. (2024). [How Deep Neural Networks Learn Compositional Data: The Random Hierarchy Model](https://arxiv.org/abs/2307.02129). *Physical Review X*, 14, 031001.
    - van Rossem, L., & Saxe, A. M. (2025). [Algorithm Development in Neural Networks: Insights from the Streaming Parity Task](https://arxiv.org/abs/2507.09897). *ICML 2025*.
    - Park, C. F. (2026). [Convergent World Representations and Divergent Tasks](https://arxiv.org/abs/2602.00533). *ICML 2026*.
    - Theiss, M., Braun, L., Saxe, A. M., & Grant, E. (2026). [Parameter Symmetries Determine Representational Geometry in Overparameterized Nonlinear Networks](https://arxiv.org/abs/2609.39078). *NeurIPS 2026*.
    - Gardner, E. (1988). [The space of interactions in neural network models](https://doi.org/10.1088/0305-4470/21/1/030). *Journal of Physics A*, 21(1), 257.
    - Kornblith, S., Norouzi, M., Lee, H., & Hinton, G. (2019). [Similarity of Neural Network Representations Revisited](https://arxiv.org/abs/1905.00414). *ICML 2019*.
    """)
    return


if __name__ == "__main__":
    app.run()
