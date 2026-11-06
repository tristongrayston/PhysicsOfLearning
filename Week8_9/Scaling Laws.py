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
    _boundary(_ax1, _w, _b, color="white", lw=2,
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
    _ax2.plot(_train, color="white", label="train $\\hat R$")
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
    If we're attempting to solve the dynamics of learning with neural networks,

    Training with neural networks is a funny thing. Generally speaking, we know how neural networks learn. The science of gradient descent is well documented and specified. But we don't know *why* they learn. If we define learning as the process of generalization, the process of interpolating to data some agent or model has not seen, the factors determining this process have not been fully defined. **Come back here, this is kinda gross.**

    There have been a few papers that have surfaced detailing that our training performance is almost seperable from our generalization$^{\text{1, 2}}$, where the training performance is a demonstration of knowing how we learn, and generalization is typically measured by test performance.

    In other words, generalization is at this moment an observed quantity, rather than a derived one. Through our observations, we can make various conclusions about how generalization might come into effect, for example, through large enough models and with large enough datasets. Empirical analysis of these features within learning may assist us in our search for a larger theory.
    """)
    return


@app.cell
def _(mo):
    mo.md(r"""
    ## Effects on Transformer Generalization via Scaling Model Size and Datasize

    [Brief one sentence prose on language being a good domain for this].

    [State these results are primarily from kaplan et al, linked at the bottom.]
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
    2. Early stopping is used because...
    3. The pure power law implies $L \to 0$ as $N \to \infty$, which is impossible because natural language has nonzero entropy. The trend must eventually flatten
    """)
    return


@app.cell
def _(mo):
    mo.vstack([
        mo.md("### Loss vs. $N$ and $D$ (Kaplan et al. 2020)"),
        mo.image(src="Week8_9/public/Scaling_n_d.png", width=400),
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
    mo.vstack([mo.md(r"""
    ## Power laws

    [Briefly explain the math/the fitting of power laws here in simple language.]

    - The authors consider some kind of neural network structure
    - On the *multi-task sparse parity* problem. Each input is a binary string made of two parts:
        - **Control bits** ($n_{\text{tasks}}$ of them): exactly one is set to 1, a one-hot code that says which task to solve.
        - **Task bits** ($n$ of them): uniformly random bits. Each task $i$ has its own fixed subset $S_i$ of $k$ task bits, and the label is the parity (XOR) of those bits: $y = \sum_{j \in S_i} x_j \bmod 2$.

        So the network has to read the control bits to work out which subtask is active, then compute the parity of that subtask's $k$ bits. Each subtask is a separate skill (a "quantum") that the network either has or doesn't.

        The active control bit is drawn from a **Zipfian (power-law) distribution**, $P(\text{task } i) \propto i^{-(\alpha+1)}$. A few tasks show up very often and most are rare. This is what produces power-law scaling: the network learns the common tasks first, and each extra unit of data or parameters buys a rarer, less frequent task.

    """),
        mo.md("### The Quantization Model of Neural Scaling (Michaud et al. 2023)"),
        mo.image(src="Week8_9/public/Multitask Sparce Parity .png", width=500),
        mo.md(r"""
    - They argue that performance is directly proportional to the quanta learned.

    - They then use performance as a scaling metric and vary N (though in this case it's just width), number of steps, and D.
    """),
    ])
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
 
    """)
    return


@app.cell
def _():
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ##
    """)
    return


@app.cell
def _(mo):
    mo.md(r"""
    Resources:

    1. [Understanding deep learning requires rethinking generalization](https://arxiv.org/pdf/1611.03530)
    2. [A Closer Look at Memorization in Deep Networks](https://arxiv.org/pdf/1706.05394)
    3. [Neural Mechanics, Symmetry and Broken Conservation Laws in Deep Learning Dynamics](https://arxiv.org/pdf/2012.04728)
    """)
    return


@app.cell
def _():
    return


if __name__ == "__main__":
    app.run()
