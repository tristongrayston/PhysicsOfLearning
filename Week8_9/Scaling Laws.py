# /// script
# requires-python = ">=3.13"
# dependencies = [
#     "flax>=0.12.12",
#     "jax>=0.12.0.1",
#     "marimo>=0.23.3",
#     "matplotlib>=3.11.2",
#     "numpy>=2.5.4",
#     "optax>=0.2.8",
#     "scikit-learn>=1.9.1",
# ]
# ///

import marimo

__generated_with = "0.25.2"
app = marimo.App(width="medium")


@app.cell
def _():
    import marimo as mo

    return (mo,)


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    # Scaling Laws

    ## Why do we care about neural networks?
    Neural networks are one tool in a plethora of methods that were made to find patterns from data. People often forget that simpler methods of linear regression, random forests, and markov models are all extremely useful (and oft more robust) in the same domain that neural networks find themselves in. In fact, statisticians have and will continue to achieve novel and insightful findings whilst steering clear of neural networks entirely. Why then has this particular tool captured the attention of the world? What exactly makes it different?

    ### Generalization

    There's likely more than one reason for this focus, but for the purposes of this deck we can highlight the generalization components of neural networks. What do we mean by generalization?

    Suppose we have a set of data $D = \{(x_i, y_i)\}_{i=0}^N$ that originated from some unknown distribution $P$. We can define a function $f: X \to Y$, and some metric loss $L: Y \times Y \to \mathbb{R}_{\geq 0}$. Then we can define two terms:

    *Empirical Risk Minimization*: Consider the set of functions $F$. We can define a risk metric $\hat{R}(f) = \frac{1}{N} \sum_{i=0}^N L(f(x_i), y_i)$. The empirical risk minimizing functions are the set of functions $F^e = \{f^* = \argmin_{f \in F} \hat{R}(f^* )\}$.

    *Population Risk Minimization*: We can define another risk metric: $R(f) = \mathbb{E}_{(x, y) \sim P }[L(f(x_i), y)]$. A function that minimizes population loss is the set of functions $\{f^* = \argmin_{f \in F} R(f^*)\}$

    An optimal function is one that minimizes population risk, and a generalizing function is one where the gap between it's empirical risk and population risk is small.

    Now, many functions can do this, or approximately do this, for certain classes of data. For example, if our data is linearly seperable, we can model this with a boundary condition via linear regression.
    """)
    return


@app.cell(hide_code=True)
def _():
    import numpy as np
    import matplotlib.pyplot as plt
    from sklearn.datasets import make_blobs
    from sklearn.linear_model import LinearRegression, SGDClassifier
    from sklearn.svm import LinearSVC
    from sklearn.metrics import log_loss, accuracy_score

    _centers = [[-1.5, -1.5], [1.5, 1.5]]
    X, y = make_blobs(n_samples=200, centers=_centers, cluster_std=0.7, random_state=0)
    # Fresh draw from the same distribution P; this stands in for population risk R(f)
    X_test, y_test = make_blobs(n_samples=1000, centers=_centers, cluster_std=0.7, random_state=1)
    # A near hard-margin linear SVM reaches 100% train accuracy only if the data is separable
    _svm = LinearSVC(C=1e4, max_iter=100_000).fit(X, y)
    separable = _svm.score(X, y) == 1.0
    return (
        LinearRegression,
        SGDClassifier,
        X,
        X_test,
        accuracy_score,
        log_loss,
        np,
        plt,
        y,
        y_test,
    )


@app.cell(hide_code=True)
def _(LinearRegression, X, accuracy_score, y):
    # Regress on targets in {-1,+1}, threshold at 0. No iterative training.
    ols = LinearRegression().fit(X, 2 * y - 1)
    ols_w, ols_b = ols.coef_, ols.intercept_
    ols_acc = accuracy_score(y, (ols.predict(X) > 0).astype(int))
    return ols_acc, ols_b, ols_w


@app.cell(hide_code=True)
def _(mo):
    lr = mo.ui.dropdown(
        options={"0.002": 2e-3, "0.01": 1e-2, "0.05": 5e-2},
        value="0.01", label="SGD learning rate (eta0)",
    )
    lr
    return (lr,)


@app.cell(hide_code=True)
def _(SGDClassifier, X, X_test, accuracy_score, log_loss, lr, np, y, y_test):
    _rng = np.random.default_rng(0)
    _clf = SGDClassifier(
        loss="log_loss", learning_rate="constant", eta0=lr.value,
        alpha=0.0, random_state=0,
    )
    # partial_fit has no coef_init: allocate coef_ with one sample, then overwrite
    _clf.partial_fit(X[:1], y[:1], classes=np.array([0, 1]))
    _clf.coef_ = np.array([[2.0, -2.0]])   # boundary roughly orthogonal to the correct one
    _clf.intercept_ = np.array([1.0])

    def _record():
        history.append((
            _clf.coef_[0].copy(), _clf.intercept_[0],
            log_loss(y, _clf.predict_proba(X)),
            accuracy_score(y, _clf.predict(X)),
            log_loss(y_test, _clf.predict_proba(X_test)),   # new
        ))

    _batch, _epochs = 10, 30
    history = []  # step 0 = the bad initialization
    _record()
    for _ in range(_epochs):
        _idx = _rng.permutation(len(X))
        for _s in range(0, len(X), _batch):
            _bi = _idx[_s:_s + _batch]
            _clf.partial_fit(X[_bi], y[_bi])
            _record()
    return (history,)


@app.cell(hide_code=True)
def _(mo):
    get_step, set_step = mo.state(0)
    return get_step, set_step


@app.cell(hide_code=True)
def _(mo):
    play = mo.ui.button(value=False, on_click=lambda v: not v, label="▶ Play / ⏸ Pause")
    ticker = mo.ui.refresh(
        options=[0.1, 0.25], default_interval=0.1, label="frame interval (s)",
    )
    stride = mo.ui.dropdown(options={"1": 1, "5": 5, "10": 10}, value="5", label="steps per frame")
    mo.hstack([play, ticker, stride], justify="start")
    return play, stride, ticker


@app.cell(hide_code=True)
def _(get_step, history, mo, set_step):
    step = mo.ui.slider(
        0, len(history) - 1, value=get_step(), step=1,
        label="SGD step", full_width=True, on_change=set_step,
    )
    step
    return (step,)


@app.cell(hide_code=True)
def _(history, play, set_step, stride, ticker):
    ticker  # referencing it makes this cell re-run on every tick
    if play.value:
        set_step(lambda s: min(s + stride.value, len(history) - 1))
    return


@app.cell(hide_code=True)
def _(X, history, np, ols_acc, ols_b, ols_w, plt, step, y):
    def _boundary(ax, w, b, **kw):
        _xs = np.linspace(X[:, 0].min() - 1, X[:, 0].max() + 1, 2)
        if abs(w[1]) > 1e-12:
            ax.plot(_xs, -(w[0] * _xs + b) / w[1], **kw)
        elif abs(w[0]) > 1e-12:
            ax.axvline(-b / w[0], **kw)

    _w, _b, _loss, _acc, _tloss = history[step.value]
    _fig, (_ax1, _ax2) = plt.subplots(1, 2, figsize=(11, 4.5))

    _ax1.scatter(X[:, 0], X[:, 1], c=y, cmap="coolwarm", edgecolor="k", s=25)
    _boundary(_ax1, _w, _b, color="black", lw=2,
              label=f"SGD logistic, step {step.value} (acc {_acc:.3f})")
    _boundary(_ax1, ols_w, ols_b, color="green", ls="--", lw=1.5,
              label=f"OLS closed form (acc {ols_acc:.3f})")
    _ax1.set_xlim(X[:, 0].min() - 1, X[:, 0].max() + 1)
    _ax1.set_ylim(X[:, 1].min() - 1, X[:, 1].max() + 1)
    _ax1.set_xlabel("$x_1$"); _ax1.set_ylabel("$x_2$")
    _ax1.legend(loc="upper left", fontsize=8)
    _ax1.set_title("Decision boundary $w^\\top x + b = 0$")

    _train = np.array([h[2] for h in history])
    _test = np.array([h[4] for h in history])
    _ax2.plot(_train, color="black", label="train $\\hat R$")
    _ax2.plot(_test, color="tab:blue", label="test $\\approx R$")
    _ax2.set_yscale("log")
    _ax2.set_xlabel("SGD step"); _ax2.set_ylabel("log-loss (log scale)")
    # Gap can be negative -> separate linear axis
    _ax2g = _ax2.twinx()
    _ax2g.plot(_test - _train, color="tab:orange", ls="--", label="gap $R - \\hat R$")
    _ax2g.axhline(0, color="tab:orange", lw=0.5)
    _ax2g.set_ylabel("gap (linear)", color="tab:orange")
    _ax2.axvline(step.value, color="red", ls=":")
    _h1, _l1 = _ax2.get_legend_handles_labels()
    _h2, _l2 = _ax2g.get_legend_handles_labels()
    _ax2.legend(_h1 + _h2, _l1 + _l2, fontsize=8, loc="upper right")
    _ax2.set_title(f"train {_loss:.4f} | test {_tloss:.4f} | gap {_tloss - _loss:+.4f}")
    plt.tight_layout()
    _fig
    return


@app.cell
def _(mo):
    mo.md(r"""
    So if many functions can achieve some generalization properties, what is so special about neural networks? Among a few things, we can point at their expressivity as universal function approximators$^1$. While an existance proof exist that neural networks can approximate true functions over domains in the infinite parameter limit, we don't know how this happens in practice. An approach, then, is to look at functions that appear to have generalized and connect them via some patterns. How might parameters scale with generalization capabilities? What about the amount of data? Does it matter if the data is fed into the model in some batch or is that an independant factor to performance? We briefly cover that in this notebook.

    ---
    1. [A Survey on Universal Approximation Theorems](https://arxiv.org/html/2407.12895#S4)
    """)
    return


@app.cell
def _(mo):
    mo.md(r"""
    ## Effects on Transformer Generalization via Scaling Model Size and Datasize

    Language makes a good test domain for scaling. Text is effectively unlimited, next-token cross-entropy gives one loss that can be measured the same way at every scale, and the task is rich enough that even very large models don't saturate it.

    The results in this section come mainly from Kaplan et al. (2020), *Scaling Laws for Neural Language Models* (Resources, 4). They trained decoder-only Transformers with 768 to 1.5 billion non-embedding parameters on WebText2.
    """)
    return


@app.cell
def _(mo):
    mo.md(r"""
    ### Scaling N

    With natural language as our domain, we're attempting to limit the total combination of words to strings that convey some information and are generally comprehensible. How might the ability to do this scale with the number of tunable parameters?

    We can define $L$ as the test loss of the model, measured by cross entropy. $N$ is the number of non embedding parameters in the model$^1$, $D$ is the dataset size, $B_{crit}$ is the critical batch size.

    Consider models trained on datasets large enough that performance is limited only by $N$ ($D \to \infty$), trained to convergence with early stopping$^2$. In this regime the loss depends on $N$ alone:

    $$
    L(N) = \left(\frac{N_c}{N}\right)^{\alpha_N}, \qquad \alpha_N \approx 0.076, \qquad N_c \approx 8.8 \times 10^{13}
    $$

    (Kaplan et al. 2020, Eq. 1.1)

    We see a very similar result from scaling the amount of data.

    $$
    L(D) = \left(\frac{D_c}{D}\right)^{\alpha_D}, \qquad \alpha_D \approx 0.095, \qquad D_c \approx 5.4 \times 10^{13} \text{ tokens}
    $$

    (Kaplan et al. 2020, Eq. 1.2)

    ---

    1. The difference between embedding parameters and non embedding parameters is mostly a convenience that the authors have to highlight the power law present. It's reasonable to do as the scale of embedding parameters is not strongly related to performance and can be scaled up or down to some degree without meaningfully impacting test loss.
    2. Early stopping is set as we would rather not scale the model to train into the range where we experience diminishing returns. Because the models are modelled with power laws, if we have a limited amount of compute it makes less sense to use this compute to squeeze the last little bit out of learning rather than make stronger / larger models
    3. The pure power law implies $L \to 0$ as $N \to \infty$, which is impossible because natural language has nonzero entropy. The trend must eventually flatten
    """)
    return


@app.cell
def _(mo):
    mo.vstack([
        mo.md("### Loss vs. $N$ and $D$ (Kaplan et al. 2020)"),
        mo.image(src="public/Scaling_n_d.png", width=800),
    ])
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    In practice, we would have a limited amount of both quantities, and reasonably we'd like to find a scaling function with both of these as reasonable inputs. We'd want this equation to fundamentally represent the behaviours as both of the equations above in isolation, thus we might consider:

    $$L(N, D) = \left(\left(\frac{N_c}{N}\right)^\frac{\alpha_N}{\alpha_D} + \frac{D_c}{D}\right)^{\alpha_D}$$
    """)
    return


@app.cell
def _(mo):
    mo.md(r"""
    ### How does this compare to normal neural mechanics?

    The paper above was one of the first papers to launch the development of truly huge models, inspiring GPT-3 and onwards. These are companies that have the budget to consider these scale of models, but what would we see in models that you or I could whip up?

    ## The Quantization Model

    In physics, quantization means energy comes only in discrete chunks. Michaud et al. borrow the idea for learning. They argue that the structure of the dataset is that such that certain 'skills' are discrete and learned in order. They call these pieces quanta and state the idea as three hypotheses:

    **Decomposability**: What a model knows breaks into discrete quanta. Each one is either learned or not, and the model's loss on a sample depends on which of the quanta it needs have been learned.

    **Ordering**: Some quanta lower the loss more than others, which puts them in a natural order. Scaling a model up (more parameters, data or steps) means learning more quanta, in that order.

    **Power-law frequencies**: How often each quantum is needed follows a power law, $p_k \propto k^{-(\alpha+1)}$.

    The first two might look familiar from Saxe et al^1. There, a deep linear network learns its input-output map one SVD mode at a time. Each mode switches on along a sharp sigmoid, which makes it close to all-or-nothing, so the modes behave like quanta. They are learned in order of their singular values, at times $t_\alpha \propto 1/s_\alpha$. Saxe gives us decomposability and ordering, and they come out of the dynamics rather than being assumed.

    The third hypothesis is what's new, and it is where the scaling law comes from. Once quanta are learned in order and their frequencies fall off as a power law, the loss left after learning the first $n$ is a power-law tail, $\sum_{k>n} p_k \propto n^{-\alpha}$. The exponent belongs to the data rather than the network.

    ---
    1. Some of the assumptions make the ideas different. The quantization hypothesis (for the purpose of the derivation) assumes that each sample depends on at most one quanta, where Saxe would propose that the samples depend on all the data.
    """)
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ### Power laws

    [Briefly explain the math/the fitting of power laws here in simple language.]

    The authors train single hidden layer neural networks with ReLU activation on multi-task sparce parity (see figure below).

    On the *multi-task sparse parity* problem.$^1$ Each input is a binary string made of two parts:

    **Control bits** ($n_{\text{tasks}}$ of them): exactly one is set to 1, a one-hot code that says which task to solve.
    **Task bits** ($n$ of them): uniformly random bits. Each task $i$ has its own fixed subset $S_i$ of $k$ task bits, and the label is the parity (XOR) of those bits: $y = \sum_{j \in S_i} x_j \bmod 2$.

    So the network has to read the control bits to work out which subtask is active, then compute the parity of that subtask's $k$ bits. Each subtask is a separate skill (a "quantum") that the network either has or doesn't.

    The active control bit is drawn from a **Zipfian (power-law) distribution**, $P(\text{task } i) \propto i^{-(\alpha+1)}$. The essence is that some events are ordered such that the probability of an event occuring is inversely proportional to their order.

    ---
    1. The full parity problem is considered to be a very difficult challenge to solve: the signal is dampened exponentially with the number of bits, and eventually the signal becomes drowned out by the noise (See Shalev-Shwartz et al., 2017, "Failures of Gradient-Based Deep Learning"). Here, they overcome that with the degree of parity being at most three.
    """)
    return


@app.cell
def _(mo):
    mo.md("### The Quantization Model of Neural Scaling (Michaud et al. 2023)"),
    mo.image(src="public/Multitask_Sparce_Parity .png", width=1000),
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    - They argue that performance is directly proportional to the quanta learned.

    We might note that the distribution of data here is uneven by design, so in this case, the arguement that the first quanta is learned is identical to saying the problem with the highest representation within the dataset is learned first.

    - They then use performance as a scaling metric and vary N (though in this case it's just width), number of steps, and D.
    """)
    return


@app.cell
def _():
    import jax
    import jax.numpy as jnp
    import optax
    from flax import nnx

    def make_parity_tasks(key, n_tasks, n_bits, k):
        # Each task gets its own fixed random subset of k task bits (no repeats within a subset)
        _keys = jax.random.split(key, n_tasks)
        return jax.vmap(lambda kk: jax.random.choice(kk, n_bits, (k,), replace=False))(_keys)

    def zipf_probs(n_tasks, alpha):
        # P(task i) ∝ i^-(alpha+1), i = 1..n_tasks
        _p = jnp.arange(1, n_tasks + 1, dtype=jnp.float32) ** -(alpha + 1)
        return _p / _p.sum()

    def sample_parity_batch(key, subsets, probs, batch_size, n_bits, task_ids=None):
        # Returns x = [one-hot control bits | random task bits], y = parity of the active task's subset
        _n_tasks = subsets.shape[0]
        _k_task, _k_bits = jax.random.split(key)
        if task_ids is None:
            task_ids = jax.random.choice(_k_task, _n_tasks, (batch_size,), p=probs)
        _control = jax.nn.one_hot(task_ids, _n_tasks)
        _bits = jax.random.bernoulli(_k_bits, 0.5, (batch_size, n_bits)).astype(jnp.int32)
        _relevant = jnp.take_along_axis(_bits, subsets[task_ids], axis=1)
        _y = _relevant.sum(axis=1) % 2
        _x = jnp.concatenate([_control, _bits.astype(jnp.float32)], axis=1)
        return _x, _y, task_ids

    return (
        jax,
        jnp,
        make_parity_tasks,
        nnx,
        optax,
        sample_parity_batch,
        zipf_probs,
    )


@app.cell
def _(jax, jnp, nnx, optax, sample_parity_batch):
    class ParityMLP(nnx.Module):
        def __init__(self, d_in, width, rngs):
            self.l1 = nnx.Linear(d_in, width, rngs=rngs)
            self.l2 = nnx.Linear(width, 2, rngs=rngs)

        def __call__(self, x):
            return self.l2(nnx.relu(self.l1(x)))

    def train_parity(width, n_steps, subsets, probs, n_bits, batch_size=2048, learning_rate=1e-3,
                     seed=0, eval_every=500, n_eval_per_task=200):
        """Train one MLP on online samples. Returns (param count, per-task test loss every eval_every steps)."""
        n_tasks = subsets.shape[0]
        model = ParityMLP(n_tasks + n_bits, width, nnx.Rngs(seed))
        graphdef, params = nnx.split(model, nnx.Param)
        n_params = sum(p.size for p in jax.tree.leaves(params))
        opt = optax.adam(learning_rate)
        opt_state = opt.init(params)

        def ce(params, x, y):
            return optax.softmax_cross_entropy_with_integer_labels(nnx.merge(graphdef, params)(x), y)

        def sgd_step(carry, key):
            params, opt_state = carry
            x, y, _ = sample_parity_batch(key, subsets, probs, batch_size, n_bits)
            loss, grads = jax.value_and_grad(lambda p: ce(p, x, y).mean())(params)
            updates, opt_state = opt.update(grads, opt_state, params)
            return (optax.apply_updates(params, updates), opt_state), loss

        # Fixed test set with an equal number of samples from every task, so rare tasks are measured too
        eval_ids = jnp.repeat(jnp.arange(n_tasks), n_eval_per_task)
        x_eval, y_eval, _ = sample_parity_batch(jax.random.PRNGKey(10_000 + seed), subsets, probs,
                                                eval_ids.shape[0], n_bits, task_ids=eval_ids)

        def per_task_loss(params):
            return jax.ops.segment_sum(ce(params, x_eval, y_eval), eval_ids, n_tasks) / n_eval_per_task

        def block(carry, key):
            carry, _ = jax.lax.scan(sgd_step, carry, jax.random.split(key, eval_every))
            return carry, per_task_loss(carry[0])

        run = jax.jit(lambda c, k: jax.lax.scan(block, c, jax.random.split(k, n_steps // eval_every)))
        _, curves = run((params, opt_state), jax.random.PRNGKey(seed + 1))
        return n_params, curves  # curves: (n_steps // eval_every, n_tasks)

    return (train_parity,)


@app.cell
def _(mo):
    run_parity = mo.ui.run_button(label="Run width sweep (a few minutes on CPU)")
    run_parity
    return (run_parity,)


@app.cell
def _(jax, make_parity_tasks, mo, np, run_parity, train_parity, zipf_probs):
    mo.stop(not run_parity.value, mo.md("*Press the button to train the sweep.*"))

    n_tasks, n_bits, k_sparse, zipf_alpha = 100, 50, 3, 0.4
    widths = [16, 32, 64, 128, 256]
    n_train_steps, eval_every = 20_000, 500

    subsets = make_parity_tasks(jax.random.PRNGKey(0), n_tasks, n_bits, k_sparse)
    task_probs = np.asarray(zipf_probs(n_tasks, zipf_alpha))

    sweep = []
    for _w in mo.status.progress_bar(widths, title="Training widths"):
        _n_params, _curves = train_parity(_w, n_train_steps, subsets, task_probs, n_bits, eval_every=eval_every)
        _curves = np.asarray(_curves)
        sweep.append(dict(
            width=_w,
            n_params=_n_params,
            curves=_curves,
            # Expected loss on the training distribution = Zipf-weighted average of per-task losses
            mean_loss=float(_curves[-1] @ task_probs),
            n_learned=int((_curves[-1] < 0.1).sum()),
        ))
    return eval_every, sweep, zipf_alpha


@app.cell
def _(eval_every, np, plt, sweep, zipf_alpha):
    _fig, (_ax1, _ax2, _ax3) = plt.subplots(1, 3, figsize=(16, 4.5))

    # 1. Scaling: Zipf-weighted test loss vs parameter count
    _N = np.array([r["n_params"] for r in sweep])
    _L = np.array([r["mean_loss"] for r in sweep])
    _slope, _icpt = np.polyfit(np.log(_N), np.log(_L), 1)
    _ax1.loglog(_N, _L, "o-", label="MLP width sweep")
    _ax1.loglog(_N, np.exp(_icpt) * _N ** _slope, "k--", alpha=0.6,
                label=f"fit: $L \\propto N^{{{_slope:.2f}}}$")
    _ax1.set(xlabel="parameters $N$", ylabel="mean test loss", title=f"Loss vs $N$ (Zipf $\\alpha$={zipf_alpha})")
    _ax1.legend()

    # 2. Quanta: final loss on each subtask, ordered by frequency
    for _r in sweep:
        _ax2.bar(np.arange(1, 15), _r["curves"][-1][0:14], label=f"width {_r['width']} ({_r['n_learned']} learned)")
    _ax2.set(xlabel="subtask rank (1 = most frequent)", ylabel="final test loss",
             title="Which subtasks each width has learned")
    _ax2.axhline(np.log(2), color="gray", ls=":", label="chance (ln 2)")
    _ax2.legend(fontsize=8)

    # 3. Learning curves for the widest model: each subtask drops suddenly, in frequency order
    _r = sweep[-1]
    _steps = eval_every * np.arange(1, _r["curves"].shape[0] + 1)
    _cmap = plt.get_cmap("viridis")
    for _i in range(15):
        _ax3.plot(_steps, _r["curves"][:, _i], color=_cmap(_i / 12), label=f"task {_i + 1}" if _i % 3 == 0 else None)
    _ax3.set(xlabel="training step", ylabel="test loss", title=f"Per-subtask learning curves (width {_r['width']})")
    _ax3.legend(fontsize=8)

    plt.tight_layout()
    _fig
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ##
    """)
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ## Scaling Width of models Versus Depth

    - From the result above, we know that neural networks are universal function approximators. Kaplan et al finds that the shape of a model doesn't seem to impact performance all too much. Is that true of just transformers or is that true in general? It might be the case that we see tangible benefits from wide models compared to deep models, or the other way around?

    - We can consider "The Power of Depth for Feedforward Neural Networks", Eldan and Shamir 2016.

    - They consider the question: "Suppose we have a total number of parameters N for two neural networks, one with $l$ layers and one with 2 layers. Are there functions that the nn with $l$ layers express that other cannot, even if we allow the shallow network to have more than N params?"

    - In short, they cover that there are functions that are expressable with three layers of width d that are not with two, unless the width of the 2 layers is exponential in d.
    """)
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ### Experiment: one deep net vs. many wide shallow nets

    Eldan and Shamir's hard functions are *radial*: $f(x) = g(\lVert x \rVert)$ for an oscillating $g$. A 3-layer network has an easy route to this. Its first hidden layer can approximate $\lVert x \rVert^2 = \sum_i x_i^2$ (a few ReLUs per coordinate), and its second hidden layer then only has to fit a 1D function of the radius. A 2-layer network has no second stage. It has to build the radial oscillation out of hyperplane ReLUs $\max(0, w^\top x + b)$, and in $d$ dimensions that takes a number of units exponential in $d$.

    **Setup**
    - Input $x \in \mathbb{R}^d$: a uniformly random direction scaled to radius $r \sim U[0, \sqrt{d}]$.
    - Target $y = \sin(2\pi \cdot \text{freq} \cdot r / \sqrt{d})$, so the target oscillates `freq` times from the centre to the edge.
    - **3-layer** (2 hidden ReLU layers): widths $(32, 32)$ and $(64, 64)$.
    - **2-layer** (1 hidden ReLU layer): widths $64, 256, 1024, 4096$.
    - All models: Adam, MSE, fresh samples each step (so no overfitting, test loss $\approx$ population risk), test MSE tracked every 250 steps.

    Hidden biases start at $U[-1, 1]$ rather than the default 0. With zero biases every ReLU kink passes through the origin. The network is then positively homogeneous ($f(cx) = c f(x)$), so at init it cannot vary with radius at all, and the 2-layer nets fail even in $d = 2$ for that reason alone.

    Set $d = 2$ first: width is enough, and the widest 2-layer net matches or beats the deep ones. Then raise $d$. The 3-layer nets barely change, while the 2-layer nets fall behind even with 50× more parameters.
    """)
    return


@app.cell
def _(jax, jnp, nnx, optax):
    def _spread_bias(key, shape, dtype=jnp.float32):
        return jax.random.uniform(key, shape, dtype, -1.0, 1.0)

    class DeepMLP(nnx.Module):
        """ReLU MLP with scalar output. hidden=(w,) is 2-layer, hidden=(w, w) is 3-layer."""
        def __init__(self, d_in, hidden, rngs):
            _dims = [d_in, *hidden]
            self.n_hidden = len(hidden)
            for _i, (_a, _b) in enumerate(zip(_dims[:-1], _dims[1:])):
                setattr(self, f"h{_i}", nnx.Linear(_a, _b, rngs=rngs, bias_init=_spread_bias))
            self.out = nnx.Linear(_dims[-1], 1, rngs=rngs)

        def __call__(self, x):
            for _i in range(self.n_hidden):
                x = nnx.relu(getattr(self, f"h{_i}")(x))
            return self.out(x)[..., 0]

    def sample_radial(key, n, d, freq):
        # Uniform direction, radius ~ U[0, sqrt(d)], so each coordinate stays O(1) for any d
        _k_dir, _k_r = jax.random.split(key)
        _u = jax.random.normal(_k_dir, (n, d))
        _u = _u / jnp.linalg.norm(_u, axis=1, keepdims=True)
        _r = jax.random.uniform(_k_r, (n,)) * jnp.sqrt(d)
        return _u * _r[:, None], jnp.sin(2 * jnp.pi * freq * _r / jnp.sqrt(d)), _r

    def train_radial(hidden, d, freq, n_steps=5000, batch_size=1024, learning_rate=1e-3,
                     seed=0, eval_every=250, n_test=8192):
        """Returns (param count, test MSE every eval_every steps, (test radii, final test predictions))."""
        _model = DeepMLP(d, hidden, nnx.Rngs(seed))
        _graphdef, _params = nnx.split(_model, nnx.Param)
        _n_params = sum(p.size for p in jax.tree.leaves(_params))
        _opt = optax.adam(learning_rate)
        x_te, y_te, r_te = sample_radial(jax.random.PRNGKey(10_000), n_test, d, freq)

        def predict(p, x):
            return nnx.merge(_graphdef, p)(x)

        def mse(p, x, y):
            return ((predict(p, x) - y) ** 2).mean()

        def step(carry, key):
            p, s = carry
            x, y, _ = sample_radial(key, batch_size, d, freq)
            g = jax.grad(mse)(p, x, y)
            u, s = _opt.update(g, s, p)
            return (optax.apply_updates(p, u), s), None

        def block(carry, key):
            carry, _ = jax.lax.scan(step, carry, jax.random.split(key, eval_every))
            return carry, mse(carry[0], x_te, y_te)

        run = jax.jit(lambda c, k: jax.lax.scan(block, c, jax.random.split(k, n_steps // eval_every)))
        (_p, _), curve = run((_params, _opt.init(_params)), jax.random.PRNGKey(seed + 1))
        return _n_params, curve, (r_te, predict(_p, x_te))

    return (train_radial,)


@app.cell
def _(mo):
    depth_d = mo.ui.dropdown(options={"2": 2, "4": 4, "8": 8, "16": 16}, value="16", label="input dim $d$")
    depth_freq = mo.ui.dropdown(options={"1": 1.0, "2": 2.0, "3": 3.0}, value="2", label="oscillations")
    run_depth = mo.ui.run_button(label="Run depth vs width (~1.5 min on CPU)")
    mo.hstack([depth_d, depth_freq, run_depth], justify="start")
    return depth_d, depth_freq, run_depth


@app.cell
def _(depth_d, depth_freq, mo, np, run_depth, train_radial):
    mo.stop(not run_depth.value, mo.md("*Pick $d$ and press the button to train.*"))

    depth_eval_every = 250


    _configs = [("3-layer", (32, 32)), ("3-layer", (64, 64))] + \
               [("2-layer", (_w,)) for _w in (64, 256, 1024, 2048)]

    depth_sweep = []
    for _kind, _hidden in mo.status.progress_bar(_configs, title="Training models"):
        _n, _curve, (_r, _pred) = train_radial(_hidden, depth_d.value, depth_freq.value,
                                               eval_every=depth_eval_every)
        depth_sweep.append(dict(kind=_kind, hidden=_hidden, n_params=_n, curve=np.asarray(_curve),
                                r=np.asarray(_r), pred=np.asarray(_pred)))
    return depth_eval_every, depth_sweep


@app.cell
def _(depth_d, depth_eval_every, depth_freq, depth_sweep, np, plt):
    _fig, (_ax1, _ax2, _ax3) = plt.subplots(1, 3, figsize=(16, 4.5))
    _deep = [r for r in depth_sweep if r["kind"] == "3-layer"]
    _shallow = [r for r in depth_sweep if r["kind"] == "2-layer"]
    _blues = plt.get_cmap("Blues")(np.linspace(0.35, 0.95, len(_shallow)))
    _reds = ["tab:red", "darkred"]
    _baseline = 0.5  # Var(sin) for a uniform phase; predicting 0 scores about this

    def _label(r):
        return f"{r['kind']} {'x'.join(map(str, r['hidden']))} (N={r['n_params']:,})"

    # 1. Test MSE over training for every model
    _steps = depth_eval_every * np.arange(1, depth_sweep[0]["curve"].shape[0] + 1)
    for _r, _c in zip(_shallow, _blues):
        _ax1.plot(_steps, _r["curve"], color=_c, label=_label(_r))
    for _r, _c in zip(_deep, _reds):
        _ax1.plot(_steps, _r["curve"], color=_c, lw=2.5, label=_label(_r))
    _ax1.axhline(_baseline, color="gray", ls=":", label="predict 0")
    _ax1.set(yscale="log", xlabel="training step", ylabel="test MSE", title="Test loss during training")
    _ax1.legend(fontsize=7)

    # 2. Final test MSE vs parameter count
    _ax2.loglog([r["n_params"] for r in _shallow], [r["curve"][-1] for r in _shallow],
                "o-", color="tab:blue", label="2-layer, width sweep")
    _ax2.loglog([r["n_params"] for r in _deep], [r["curve"][-1] for r in _deep],
                "*-", color="tab:red", ms=14, label="3-layer")
    _ax2.axhline(_baseline, color="gray", ls=":")
    _ax2.set(xlabel="parameters $N$", ylabel="final test MSE", title="Final loss vs parameters")
    _ax2.legend()

    # 3. What each model learned as a function of radius
    _grid = np.linspace(0, np.sqrt(depth_d.value), 400)
    _ax3.plot(_grid, np.sin(2 * np.pi * depth_freq.value * _grid / np.sqrt(depth_d.value)),
              "k", lw=2, label="target $g(r)$")
    _sub = slice(0, 1500)
    for _r, _c in ((_deep[0], "tab:red"), (_shallow[-1], "tab:blue")):
        _ax3.scatter(_r["r"][_sub], _r["pred"][_sub], s=3, alpha=0.4, color=_c, label=_label(_r))
    _ax3.set(xlabel="radius $\\|x\\|$", ylabel="prediction", title="Learned function vs radius")
    _ax3.legend(fontsize=7, markerscale=4)

    _fig.suptitle(f"Depth vs width on a radial target, $d$ = {depth_d.value}")
    plt.tight_layout()
    _fig
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    More work has to be done to explain how this scales beyond three layers.
    """)
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ## What does this all mean?

    This notebook has highlighted three findings/insights within scaling laws, the first two empirical and the third analytical. These provide some insight for those interested in a theory of deep learning, as each of these findings pinpoint phenomena that further narrow our search over the domain of all possible theories that could explain deep learning.
    """)
    return


@app.cell
def _(mo):
    mo.md(r"""
    ## Resources

    1. Arpit et al. 2017, [A Closer Look at Memorization in Deep Networks](https://arxiv.org/abs/1706.05394)
    2. Augustine 2024, [A Survey on Universal Approximation Theorems](https://arxiv.org/abs/2407.12895)
    3. Kaplan et al. 2020, [Scaling Laws for Neural Language Models](https://arxiv.org/abs/2001.08361)
    4. Hoffmann et al. 2022, [Training Compute-Optimal Large Language Models](https://arxiv.org/abs/2203.15556)
    5. Michaud et al. 2023, [The Quantization Model of Neural Scaling](https://arxiv.org/abs/2303.13506)
    6. Saxe, McClelland and Ganguli 2014, [Exact solutions to the nonlinear dynamics of learning in deep linear neural networks](https://arxiv.org/abs/1312.6120)
    7. Shalev-Shwartz, Shamir and Shammah 2017, [Failures of Gradient-Based Deep Learning](https://arxiv.org/abs/1703.07950)
    8. Eldan and Shamir 2016, [The Power of Depth for Feedforward Neural Networks](https://arxiv.org/abs/1512.03965)
    9. Kunin et al. 2021, [Neural Mechanics: Symmetry and Broken Conservation Laws in Deep Learning Dynamics](https://arxiv.org/abs/2012.04728)
    """)
    return


@app.cell
def _():
    return


if __name__ == "__main__":
    app.run()
