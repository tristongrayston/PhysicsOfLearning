# /// script
# requires-python = ">=3.12,<3.15"
# dependencies = [
#     "flax>=0.12.12",
#     "jax>=0.12.0.1",
#     "marimo>=0.23.11",
#     "matplotlib>=3.11.2",
#     "numpy>=2.5.5",
#     "optax>=0.2.9",
#     "pygments>=2.19",
# ]
# ///

import marimo

__generated_with = "0.25.2"
app = marimo.App(width="medium")


@app.cell(hide_code=True)
def _():
    import marimo as mo
    import jax
    import jax.numpy as jnp
    import numpy as np
    import matplotlib.pyplot as plt
    from flax import nnx
    import optax
    from jax.flatten_util import ravel_pytree

    return jax, jnp, mo, np, plt, ravel_pytree


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ## Hyperparameters Decide Which Minima Are Reachable

    Are optimization hyperparameters mainly a concern for the engineers who build learning systems, or for the scientists who study them? Put differently, can we roughly separate hyperparameters from the science of how these systems learn and generalize?

    In this notebook we hone in on the two hyperparameters most directly related to the optimization process: the step size $\eta$ and the batch size. We argue that these parameters functionally bias zones of the loss landscape and prevent the model from achieving certain minima.
    """)
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ## Large Step Sizes Make Sharp Minima Unreachable

    ### Stability on a Quadratic

    Generally the update regime across neural networks is something like:

    $$w_{t+1} = w_t - \eta \triangledown L(w_t)$$

    where $\eta$ is the step size.

    Traditionally, this value is lower bounded by 0. The closer $\eta$ is to zero the closer you approximate gradient flow dynamics. The upper bound is given to us by the descent lemma. To summarize here quickly, if our loss fits certain criteria, then we can write a sequence of points detailed by the equation above, where the loss for each succeeding point is lower than the previous point. This relies on the movement in the direction of the gradient to be upper bounded, which we can demonstrate with the following graph:

    Suppose we consider the gradient descent algorithm where we define the loss function as a simple quadratic curve.
    """)
    return


@app.cell(hide_code=True)
def _(np, plt):
    # Gradient descent on L(w) = 0.5 * lam * w^2 for several step sizes
    lam = 1.0                       # curvature (the only Hessian eigenvalue)
    w0, n_iter = 1.5, 8
    cases = [
        (0.3, "slow, monotone"),
        (1.0, "one step to the minimum"),
        (1.8, "oscillates, converges"),
        (2.1, "oscillates, diverges"),
    ]
    _colors = ["#2a78d6", "#1baf7a", "#eda100", "#c23b3b"]
    _ink, _muted, _grid = "#2b2b2b", "#6b6b6b", "#e4e3df"

    w_grid = np.linspace(-3.5, 3.5, 400)
    fig_gd, _axes = plt.subplots(1, 4, figsize=(14, 3.6), sharey=True)
    for _ax, (_eta, _label), _c in zip(_axes, cases, _colors):
        _w = [w0]
        for _ in range(n_iter):
            _w.append(_w[-1] - _eta * lam * _w[-1])   # w <- w - eta * dL/dw
        _w = np.array(_w)

        _ax.plot(w_grid, 0.5 * lam * w_grid**2, color=_muted, linewidth=1.2)
        _ax.plot(_w, 0.5 * lam * _w**2, color=_c, linewidth=1, alpha=0.6)
        _ax.scatter(_w, 0.5 * lam * _w**2, color=_c, s=22, zorder=3)
        _ax.scatter([w0], [0.5 * lam * w0**2], color=_ink, s=30, zorder=4)
        _ax.set_title(rf"$\eta\lambda = {_eta * lam:g}$: {_label}",
                      loc="left", fontsize=10)
        _ax.set_xlabel("$w$")
        _ax.set_xlim(-3.5, 3.5)
        _ax.set_ylim(0, 6)
        _ax.grid(True, color=_grid, linewidth=0.8)
        _ax.set_axisbelow(True)
        for _side in ("top", "right"):
            _ax.spines[_side].set_visible(False)
        _ax.tick_params(colors=_muted, labelsize=9)
    _axes[0].set_ylabel("$L(w)$")
    fig_gd.tight_layout()

    plt.show()
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    This is an illustrative example as we can see the effect that step size has on generalization, pretending that quadratic function in fact was some loss landscape. In particular if $\eta$ is too large, our model overcorrects and diverges.

    What happens if we have much more complex loss landscapes? In particular, the value of eta relies on the loss function being $\beta$-smooth, which puts a bound on the sharpness of the loss. The sharpness is the largest eigenvalue of the loss's Hessian: the curvature of the loss along its most sharply curved direction.

    For a given curvature $\lambda$, every step size below $2/\lambda$ is in the stable regime, and every step size above it diverges. In a network there is a whole spectrum of curvatures, and the largest one, the sharpness, sets the limit. Classical optimization theory therefore says to pick $\eta$ small enough that the sharpness stays below $2/\eta$ throughout training.
    """)
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ### Edge of Stability

    In practice, full-batch gradient descent does not stay safely inside this regime. Early in training the sharpness steadily rises, a phenomenon called progressive sharpening, until it reaches $2/\eta$, and from then on it hovers right around that value (Cohen et al., 2021). In this phase the loss oscillates and is non-monotone from step to step, yet it still decreases over longer timescales.

    This matters because the step size is doing more than setting the speed of training: it caps the sharpness of the regions the model is able to settle in. A different $\eta$ leads to a different trajectory and a different solution, so the hyperparameter cannot be fully separated from the science of what the model learns.
    """)
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    A small example is enough to see the whole phenomenon, including the force that holds the sharpness at $2/\eta$. We fit $\sin(2x)$ at 20 points with a two-hidden-layer tanh network (width 16, 320 parameters), using full-batch gradient descent and mean squared error. We train the same initialization with three step sizes: $\eta = 0.05$ as a reference, where $2/\eta = 40$ is never reached, and $\eta = 0.1$ and $0.15$, where it is.

    At the Edge of Stability, consecutive iterates bounce back and forth across a valley along the top Hessian eigenvector $u$. So we measure everything at the *centre* of that bounce, $\bar w_t = (w_t + w_{t+1})/2$, and record the bounce amplitude $x_t = u \cdot (w_{t+1} - w_t)/2$. Following Damian et al. (2023), the change in sharpness $S$ per step then splits into two terms:

    $$\Delta S \;\approx\; \underbrace{-\eta\, \nabla S \cdot \nabla L(\bar w)}_{\text{progressive sharpening}} \;\; \underbrace{-\; \eta\, \tfrac{x^2}{2}\, \lVert \nabla S \rVert^2}_{\text{self-stabilization}}$$

    The first is what gradient flow would do to the sharpness. The second appears only when the iterates oscillate: the bounce along $u$ feeds the third derivative of the loss, which adds $\tfrac{x^2}{2}\nabla S$ to the gradient and so pushes the sharpness *down*.
    """)
    return


@app.cell(hide_code=True)
def _(jax, jnp, np, ravel_pytree):
    # Tiny tanh MLP on 1-D regression, full-batch GD, exact Hessian at the oscillation centre
    eos_x = jnp.linspace(-2, 2, 20)[:, None]
    eos_y = jnp.sin(2 * eos_x)

    def _init(key, width=16):
        k1, k2, k3 = jax.random.split(key, 3)
        return dict(W1=jax.random.normal(k1, (1, width)), b1=jnp.zeros(width),
                    W2=jax.random.normal(k2, (width, width)) / jnp.sqrt(width),
                    b2=jnp.zeros(width),
                    W3=jax.random.normal(k3, (width, 1)) / jnp.sqrt(width))

    def _forward(p, x):
        h = jnp.tanh(x @ p["W1"] + p["b1"])
        h = jnp.tanh(h @ p["W2"] + p["b2"])
        return h @ p["W3"]

    _w0, _unravel = ravel_pytree(_init(jax.random.PRNGKey(0)))

    def _loss(w):
        return 0.5 * jnp.mean((_forward(_unravel(w), eos_x) - eos_y) ** 2)

    _grad = jax.grad(_loss)
    _grad_j, _loss_j = jax.jit(_grad), jax.jit(_loss)

    @jax.jit
    def _measure(w, w_next, eta):
        c = 0.5 * (w + w_next)                                # centre of the bounce
        evals, evecs = jnp.linalg.eigh(jax.hessian(_loss)(c))
        S, u = evals[-1], evecs[:, -1]
        # gradient of the sharpness u^T H u (u held fixed)
        grad_S = jax.grad(lambda z: u @ jax.jvp(_grad, (z,), (u,))[1])(c)
        x = u @ (w_next - w) / 2                              # bounce amplitude along u
        sharpening = -eta * grad_S @ _grad(c)
        correction = -eta * 0.5 * x**2 * (grad_S @ grad_S)
        return jnp.stack([S, x, sharpening, correction])

    def eos_trajectory(eta, T):
        """Full-batch GD iterates w_0, ..., w_T from the shared initialization."""
        ws = [_w0]
        for _ in range(T):
            ws.append(ws[-1] - eta * _grad_j(ws[-1]))
        return ws

    # network outputs for a stack of weight vectors (rows) on inputs x
    eos_predict = jax.jit(jax.vmap(lambda w, x: _forward(_unravel(w), x)[:, 0], in_axes=(0, None)))

    # for the batch-size experiment: loss on any subset of the data, full-batch sharpness, shared init
    def eos_loss_on(w, x, y):
        return 0.5 * jnp.mean((_forward(_unravel(w), x) - y) ** 2)

    eos_sharpness = jax.jit(lambda w: jnp.linalg.eigvalsh(jax.hessian(_loss)(w))[-1])
    eos_w0 = _w0

    def run_eos(eta, T=1500, every=1):
        """Per-step loss, plus (sharpness, amplitude, sharpening, correction) every `every` steps."""
        ws = eos_trajectory(eta, T)
        losses = np.array([float(_loss_j(w)) for w in ws[:-1]])
        steps = np.arange(0, T, every)
        m = np.array([np.asarray(_measure(ws[t], ws[t + 1], eta)) for t in steps])
        return dict(loss=losses, steps=steps, sharp=m[:, 0], amp=np.abs(m[:, 1]),
                    sharpening=m[:, 2], correction=m[:, 3])

    eos_etas = (0.05, 0.1, 0.15)
    eos_focus = 0.1                                           # run used for the force panels
    eos_runs = {_eta: run_eos(_eta, every=1 if _eta == eos_focus else 5)
                for _eta in eos_etas}
    return (
        eos_etas,
        eos_focus,
        eos_loss_on,
        eos_predict,
        eos_runs,
        eos_sharpness,
        eos_trajectory,
        eos_w0,
        eos_x,
        eos_y,
    )


@app.cell(hide_code=True)
def _(eos_etas, eos_focus, eos_runs, np, plt):
    _colors = {0.05: "#6b6b6b", 0.1: "#2a78d6", 0.15: "#eb6834"}
    _muted, _grid, _ink = "#6b6b6b", "#e4e3df", "#2b2b2b"

    _fig, (_ax_s, _ax_l, _ax_x, _ax_f) = plt.subplots(
        4, 1, figsize=(10, 12), sharex=True,
        gridspec_kw=dict(height_ratios=[1.4, 0.9, 0.9, 1.3]))

    for _eta in eos_etas:
        _r, _c = eos_runs[_eta], _colors[_eta]
        _ax_s.plot(_r["steps"], _r["sharp"], color=_c, linewidth=2, label=rf"$\eta = {_eta}$")
        if 2 / _eta < 1.15 * _r["sharp"].max():
            _ax_s.axhline(2 / _eta, color=_c, linewidth=1.2, linestyle=(0, (4, 3)))
            _ax_s.text(_r["steps"][-1], 2 / _eta, rf"  $2/\eta = {2 / _eta:.1f}$",
                       color=_c, va="center", fontsize=9)
        _ax_l.plot(np.arange(len(_r["loss"])), _r["loss"], color=_c, linewidth=1.5)
    _ax_s.set_ylabel(r"Sharpness at $\bar w$")
    _ax_s.set_ylim(bottom=0)
    _ax_s.set_title("Sharpness rises until it reaches 2/η, then stays there",
                    loc="left", fontsize=11)
    _ax_s.legend(fontsize=9, frameon=False, loc="lower right")
    _ax_l.set_yscale("log")
    _ax_l.set_ylabel("Training loss")

    # forces for the focus run
    _r, _c = eos_runs[eos_focus], _colors[eos_focus]
    _ax_x.plot(_r["steps"], np.maximum(_r["amp"], 1e-10), color=_c, linewidth=1.5)
    _ax_x.set_yscale("log")
    _ax_x.set_ylabel(r"Bounce amplitude $|x|$")
    _ax_x.set_title(rf"$\eta = {eos_focus}$: the oscillation along $u$", loc="left", fontsize=11)

    _ax_f.plot(_r["steps"], _r["sharpening"], color="#1baf7a", linewidth=1.8,
               label="progressive sharpening")
    _ax_f.plot(_r["steps"], _r["correction"], color="#c23b3b", linewidth=1.8,
               label="self-stabilization")
    _ax_f.plot(_r["steps"], _r["sharpening"] + _r["correction"], color=_ink, linewidth=1,
               label="net change in sharpness")
    _ax_f.axhline(0, color=_muted, linewidth=0.8)
    # ignore the first few steps' transient from the large initial gradient
    _late = _r["steps"] >= 20
    _lim = 1.2 * max(np.abs(_r["correction"][_late]).max(),
                     np.abs(_r["sharpening"][_late]).max())
    _ax_f.set_ylim(-_lim, _lim)
    _ax_f.set_ylabel("Change in sharpness per step")
    _ax_f.set_xlabel("Step")
    _ax_f.set_title(rf"$\eta = {eos_focus}$: the two forces on the sharpness", loc="left", fontsize=11)
    _ax_f.legend(fontsize=9, frameon=False, loc="lower right")

    for _ax in (_ax_s, _ax_l, _ax_x, _ax_f):
        _ax.grid(True, color=_grid, linewidth=0.8)
        _ax.set_axisbelow(True)
        for _side in ("top", "right"):
            _ax.spines[_side].set_visible(False)
        _ax.tick_params(colors=_muted, labelsize=9)
    _fig.tight_layout()
    _fig
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    This illustrative example shows progressive sharpening running until it hits a boundary, and the step size determines where that boundary is. With $\eta = 0.05$ the sharpness rises for the whole run, because $2/\eta = 40$ is never reached. With $\eta = 0.1$ and $0.15$ it rises until it reaches $2/\eta$, and stops there.

    The example is limited in scope: after a few overshoots, the sharpness settles onto $2/\eta$ instead of oscillating around it. We see this as the model is converging which shrinks the progressive-sharpening term, and only a small bounce is needed to cancel it. In more complex tasks that take longer to reach ERM, we would see more oscillation around this boundary.

    What does this mean for the solutions that we find? The correcting third-order term changes the trajectory of our model through the loss landscape. In particular, it limits the model from entering regions where the sharpness is above $2/\eta$: whenever the trajectory starts to enter one, the oscillation grows and pushes it back out. Damian et al. (2023) make this precise, showing that gradient descent then follows gradient flow constrained to the region where the sharpness is at most $2/\eta$.

    Fundamentally, this implies that two step sizes, both small enough for training to converge, can lead to different solutions. Until the larger step size reaches its boundary, both follow essentially the same gradient-flow path. After that, the larger step size is confined to a subset of the regions of the model with a smaller step size, in particular the subset of regions which are flatter.
    """)
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    To see this in action, we train the same initialization with $\eta = 0.1$ and $\eta = 0.05$ and compare the two runs' weights over time.

    We compare at equal gradient-flow time $t = k\eta$, so step $k$ of the $\eta = 0.1$ run is paired with step $2k$ of the $\eta = 0.05$ run. If both followed gradient flow exactly, each pair would be the same point.

    We take the cosine between the displacements from initialization, $w_t - w_0$, and the distance between the two runs relative to how far the $\eta = 0.05$ run has travelled. For the oscillating $\eta = 0.1$ run we use the centre of the bounce, $\bar w_t$.

    Different weights can compute the same function, so we also compare the two networks' outputs on a dense grid of inputs. If the argument above is right, the runs should agree until $\eta = 0.1$ reaches $2/\eta = 20$, and separate after it.
    """)
    return


@app.cell(hide_code=True)
def _(eos_predict, eos_runs, eos_trajectory, jnp, np, plt):
    # Same initialization, eta = 0.1 vs 0.05, compared at equal gradient-flow time t = k * eta
    _big, _small, _t_max = 0.1, 0.05, 1000
    _k = round(_t_max / _big)
    _W_big = np.stack(eos_trajectory(_big, _k + 1))
    _W_big = 0.5 * (_W_big[:-1] + _W_big[1:])                          # centre of the bounce, k = 0..K
    _W_small = np.stack(eos_trajectory(_small, 2 * _k))[::2]          # step 2k of eta/2 = same time t
    _t = _big * np.arange(_k + 1)
    _w0 = _W_small[0]

    # weight space: cosine between displacements, and distance relative to the eta = 0.05 displacement
    _d_big, _d_small = _W_big - _w0, _W_small - _w0
    _n_small = np.linalg.norm(_d_small, axis=1)
    _cos = np.sum(_d_big * _d_small, axis=1) / np.maximum(np.linalg.norm(_d_big, axis=1) * _n_small, 1e-12)
    _rel_w = np.linalg.norm(_W_big - _W_small, axis=1) / np.maximum(_n_small, 1e-12)

    # function space: RMS difference of the outputs on a dense grid, relative to the target's RMS
    _xg = jnp.linspace(-2, 2, 200)[:, None]
    _f_big, _f_small = np.asarray(eos_predict(_W_big, _xg)), np.asarray(eos_predict(_W_small, _xg))
    _rel_f = np.sqrt(np.mean((_f_big - _f_small) ** 2, axis=1)) / np.sqrt(np.mean(np.sin(2 * np.asarray(_xg)) ** 2))

    # when the eta = 0.1 run first reaches its boundary 2/eta
    _r = eos_runs[_big]
    _onset = _big * _r["steps"][np.argmax(_r["sharp"] >= 2 / _big)]

    _blue, _orange, _green = "#2a78d6", "#eb6834", "#1baf7a"
    _ink, _muted, _grid = "#2b2b2b", "#6b6b6b", "#e4e3df"
    _fig, (_ax_c, _ax_d) = plt.subplots(1, 2, figsize=(13, 4.4))
    _s = slice(1, None)                                                # t = 0: no displacement yet

    _ax_c.plot(_t[_s], _cos[_s], color=_blue, linewidth=2)
    _ax_c.set_ylabel(r"cosine$(w^{(0.1)}_t - w_0,\; w^{(0.05)}_t - w_0)$")
    _ax_c.set_title("Direction of travel from the shared initialization", loc="left", fontsize=11)

    _ax_d.plot(_t[_s], _rel_w[_s], color=_orange, linewidth=2, label="weights (relative distance)")
    _ax_d.plot(_t[_s], _rel_f[_s], color=_green, linewidth=2, label="outputs (relative RMS difference)")
    _ax_d.set_yscale("log")
    _ax_d.set_ylabel("Gap between the two runs")
    _ax_d.set_title("How far apart the two runs are", loc="left", fontsize=11)
    _ax_d.legend(fontsize=9, frameon=False, loc="upper center", bbox_to_anchor=(0.3, 1.0))

    for _ax in (_ax_c, _ax_d):
        _ax.axvline(_onset, color=_ink, linewidth=1.2, linestyle=(0, (4, 3)))
        _ax.text(_onset * 1.08, 0.97, r"$\eta = 0.1$ reaches $2/\eta$", transform=_ax.get_xaxis_transform(),
                 color=_ink, fontsize=8, va="top")
        _ax.set_xscale("log")
        _ax.set_xlabel(r"Gradient-flow time $t = k\eta$")
        _ax.grid(True, color=_grid, linewidth=0.8)
        _ax.set_axisbelow(True)
        for _side in ("top", "right"):
            _ax.spines[_side].set_visible(False)
        _ax.tick_params(colors=_muted, labelsize=9)
    _fig.tight_layout()
    _fig
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    Until $\eta = 0.1$ reaches its boundary (around $t = 30$), the two runs differ only by a small discretization error, about 5% of the distance travelled. They do not separate the moment the boundary is reached, because the oscillation first needs time to grow. Once it has (around $t = 45$), they split abruptly, and the gap keeps growing: by $t = 1000$ the runs are about 40% apart in weight space, and the $\eta = 0.05$ run has sharpened to about 33 while the $\eta = 0.1$ run is held at 20. Both reach the same training loss.

    The outputs tell a different story. They separate briefly after the boundary is reached, then come back together as both networks fit the 20 training points. So the step size picks a different minimum, with a different sharpness, that computes nearly the same function on the training interval. Whether that difference in sharpness matters for generalization is part of the dispute discussed below.
    """)
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ## Small Batches Make Sharp Minima Unstable

    The batch size of a training regime dictates how many samples are seen by a model before a gradient step is made. Why might we want to vary this? What is the difference between gradient steps at every input versus full visibility of the dataset before any gradients are backpropagated?

    To motivate the answer, consider the approximation of a distribution. You're given a set of samples and you're attempting approximate some probability law over the samples. What is the upper limit of the amount of samples you would need to see before you had perfect confidence in your approximation? You might respond with something effectively pointing towards the idea that more is better.

    Suppose you aren't asked for perfect confidence, only enough confidence to decide which way to move next. At what point would more samples provide diminishing returns on your confidence? If every sample costs you something, there comes a point where you're paying for samples that barely change your mind. You'd be better off taking a step with what you have and letting the next handful of samples correct you if you were wrong.

    This points to the idea that to see how much deviation there is between an approximation and some function, it is better to have more samples from which to compare the two. But if you used the full set to form a step, you'd likely need to review each sample more often. So what is the tradeoff?
    """)
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ### The steps / samples tradeoff

    McCandlish et al. (2018), in An Empirical Model of Large-Batch Training, make this tradeoff precise. Fix a target loss and ask two questions: how many optimizer steps $S$ does it take to get there, and how many training samples $E$ does it cost? Every batch size lands somewhere on the same curve.

    We note that the number of training samples cost $E$ is exactly $BS$ where $B$ is batch size. Given that, we see:

    $$\left(\frac{S}{S_{\min}} - 1\right)\left(\frac{E}{E_{\min}} - 1\right) = 1$$

    Here $S_{\min}$ is the fewest steps you could ever take to reach that loss. You'd get it in the limit of an infinitely large batch, where every step uses the exact gradient. $E_{\min}$ is the fewest samples you could ever see. You'd get it with very small batches, where no sample is spent confirming what the batch already knows.

    The relationship is a hyperbola. Push the number of steps toward its minimum and the number of samples you need blows up, and the same is true the other way around. You can't minimize both at once, so choosing a batch size is really choosing where on this curve you want to sit.
    """)
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ### Critical batch size

    The hyperbola has a natural knee: the point where it stops hugging one asymptote and starts hugging the other. Using $E = BS$, we can solve it for each cost as a function of batch size:

    $$S(B) = S_{\min}\left(1 + \frac{B_{\text{crit}}}{B}\right), \qquad E(B) = E_{\min}\left(1 + \frac{B}{B_{\text{crit}}}\right), \qquad B_{\text{crit}} = \frac{E_{\min}}{S_{\min}}$$

    At $B = B_{\text{crit}}$ we pay exactly twice the minimum in both currencies: $S = 2S_{\min}$ and $E = 2E_{\min}$. That's the balanced point. On either side of it, one of the two costs takes over.

    **$B \ll B_{\text{crit}}$: perfect scaling.** Here $S \approx E_{\min}/B$ and $E \approx E_{\min}$. Doubling the batch halves the number of steps, and the total number of samples barely moves. Every sample in the batch is still telling you something new, so it makes little difference whether you see them spread over many steps or bundled into a few. Bigger batches in this regime are close to free: the same data, half the sequential steps, and the work inside each step can run in parallel.

    **$B \gg B_{\text{crit}}$: diminishing returns.** Here $S \approx S_{\min}$ and $E \approx E_{\min}\, B / B_{\text{crit}}$. You're already close to the fewest steps possible, so doubling the batch saves almost no steps and doubles the data bill. This is the situation from the sampling argument above, where the extra samples mostly confirm what the batch already knew.
    """)
    return


@app.cell(hide_code=True)
def _(np, plt):
    # The S-E tradeoff in units of S_min, E_min, with batch size measured in units of B_crit
    _b = np.logspace(-2.5, 2.5, 400)            # B / B_crit
    _s, _e = 1 + 1 / _b, 1 + _b                 # S / S_min, E / E_min
    _marks = 2.0 ** np.arange(-6, 7, 2)         # batch sizes to mark on the curve
    _ink, _muted, _grid = "#2b2b2b", "#6b6b6b", "#e4e3df"
    _blue, _orange, _green = "#2a78d6", "#eb6834", "#1baf7a"

    _fig, (_ax_h, _ax_b) = plt.subplots(1, 2, figsize=(13, 4.6))

    _ax_h.plot(_e, _s, color=_ink, linewidth=2)
    _ax_h.scatter(1 + _marks, 1 + 1 / _marks, color=_ink, s=22, zorder=3)
    for _m in _marks:
        if _m != 1:
            _lab = f"{_m:g}" if _m > 1 else rf"\frac{{1}}{{{1 / _m:g}}}"
            _ax_h.annotate(rf"$B = {_lab}\,B_{{crit}}$", (1 + _m, 1 + 1 / _m),
                           textcoords="offset points", xytext=(6, 4), fontsize=8, color=_muted)
    _ax_h.scatter([2], [2], color=_orange, s=60, zorder=4)
    _ax_h.annotate(r"$B = B_{crit}$: $(2E_{\min},\, 2S_{\min})$", (2, 2),
                   textcoords="offset points", xytext=(10, 8), fontsize=9, color=_orange)
    _ax_h.axhline(1, color=_muted, linewidth=1, linestyle=(0, (4, 3)))
    _ax_h.axvline(1, color=_muted, linewidth=1, linestyle=(0, (4, 3)))
    _ax_h.set_xscale("log")
    _ax_h.set_yscale("log")
    _ax_h.set_xlim(0.9, 200)
    _ax_h.set_ylim(0.9, 200)
    _ax_h.set_xlabel(r"Samples $E / E_{\min}$")
    _ax_h.set_ylabel(r"Steps $S / S_{\min}$")
    _ax_h.set_title("Every batch size sits on the same hyperbola", loc="left", fontsize=11)

    _ax_b.plot(_b, _s, color=_blue, linewidth=2, label=r"steps $S / S_{\min}$")
    _ax_b.plot(_b, _e, color=_green, linewidth=2, label=r"samples $E / E_{\min}$")
    _ax_b.axvline(1, color=_orange, linewidth=1.2, linestyle=(0, (4, 3)))
    _ax_b.text(1.1, 6, r"$B_{crit}$", color=_orange, fontsize=9)
    _ax_b.text(0.01, 1.25, "perfect scaling:\nsteps fall as 1/B,\nsamples flat",
               fontsize=8, color=_muted, va="bottom")
    _ax_b.text(30, 1.25, "diminishing returns:\nsteps flat,\nsamples grow as B",
               fontsize=8, color=_muted, va="bottom")
    _ax_b.set_xscale("log")
    _ax_b.set_yscale("log")
    _ax_b.set_ylim(0.9, 300)
    _ax_b.set_xlabel(r"Batch size $B / B_{crit}$")
    _ax_b.set_ylabel("Cost relative to its minimum")
    _ax_b.set_title("Which cost you pay depends on which side of the knee you're on",
                    loc="left", fontsize=11)
    _ax_b.legend(fontsize=9, frameon=False, loc="upper center")

    for _ax in (_ax_h, _ax_b):
        _ax.grid(True, color=_grid, linewidth=0.8)
        _ax.set_axisbelow(True)
        for _side in ("top", "right"):
            _ax.spines[_side].set_visible(False)
        _ax.tick_params(colors=_muted, labelsize=9)
    _fig.tight_layout()
    _fig
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ### Predicting $B_{\text{crit}}$: the gradient noise scale

    $S_{\min}$ and $E_{\min}$ can only be read off after the fact, by training at many batch sizes and fitting the hyperbola. The more useful result in McCandlish et al. is that you can predict $B_{\text{crit}}$ from a single point in training by measuring how noisy the gradient is.

    Write the per-example gradients as $g_i$, with mean $G$ (the true, full-batch gradient) and covariance $\Sigma$. A batch gradient $g_B$ averages $B$ of them, so it points the right way on average and its error shrinks like $1/B$:

    $$\mathbb{E}\,\lVert g_B - G \rVert^2 = \frac{\operatorname{tr}(\Sigma)}{B}$$

    The batch gradient is mostly signal when this error is small compared with $\lVert G \rVert^2$, and mostly noise when it is large. The two are equal at

    $$B_{\text{noise}} = \frac{\operatorname{tr}(\Sigma)}{\lVert G \rVert^2}$$

    Below $B_{\text{noise}}$ each step is dominated by noise, so adding samples really does make the step better, and you get perfect scaling. Above it, the batch gradient is already close to $G$, and extra samples only refine an estimate that is already good enough. McCandlish et al. make this exact on a locally quadratic loss: with the best step size for each batch size, the loss improvement per step is $\Delta L(B) = \Delta L_{\max} / (1 + B_{\text{noise}}/B)$. That gives exactly the form of $S(B)$ above, so $B_{\text{crit}} \approx B_{\text{noise}}$. (Strictly, the quadratic analysis gives a curvature-weighted version, $\operatorname{tr}(H\Sigma) / G^\top H G$. The simple ratio equals it when the Hessian is a multiple of the identity, it's much cheaper to measure, and they find it is a good predictor in practice.)
    """)
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ### $B_{\text{crit}}$ grows during training

    The noise scale is not a fixed property of the problem. As the loss falls, the full-batch gradient $\lVert G \rVert$ shrinks toward zero. The per-example gradients don't shrink nearly as fast, because individual examples keep disagreeing with each other: label noise, examples the model can't fit, and directions that cancel out only on average. So $\operatorname{tr}(\Sigma)$ stays roughly put while $\lVert G \rVert^2$ collapses, and $B_{\text{noise}}$ climbs. Early in training a small batch is enough to find the downhill direction. Later, when the downhill signal is faint, you need many more samples to hear it over the noise, so larger batches only become worth their cost later in training. This is the reasoning behind batch-size ramps, which start small and grow the batch as training goes on.
    """)
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ### Experiment: Measuring the Gradient Noise Scale

    We can measure all of this directly. We generate 1024 examples from a random linear teacher with label noise and train a two-layer linear student on them with full-batch gradient descent. We freeze the student at three points (at the start, and once 90% and 99% of the achievable loss drop is done), and at each one we compute every per-example gradient, so $G$ and $\operatorname{tr}(\Sigma)$ are known exactly. Then, for each batch size, we draw 400 random batches and measure how far $g_B$ lands from $G$. Batches are drawn without replacement from a finite dataset, so the theory line includes the correction factor $(N - B)/(N - 1)$, which matters once $B$ is a sizeable fraction of $N$.
    """)
    return


@app.cell(hide_code=True)
def _(jax, jnp, np):
    # Teacher-student linear regression: how well does a batch of size B estimate the full-batch gradient?
    bs_N, bs_d_in, bs_hidden, bs_d_out = 1024, 32, 32, 8
    bs_label_noise = 0.5          # std of noise added to the teacher's labels
    bs_eta, bs_train_steps = 0.05, 300

    _k = jax.random.split(jax.random.PRNGKey(1), 5)
    _X = jax.random.normal(_k[0], (bs_N, bs_d_in))
    _W_teacher = jax.random.normal(_k[1], (bs_d_in, bs_d_out)) / jnp.sqrt(bs_d_in)
    _Y = _X @ _W_teacher + bs_label_noise * jax.random.normal(_k[2], (bs_N, bs_d_out))

    # student: two-layer linear network, parameters kept as one flat vector
    _n1 = bs_d_in * bs_hidden

    def _forward(p, x):
        _W1 = p[:_n1].reshape(bs_d_in, bs_hidden)
        _W2 = p[_n1:].reshape(bs_hidden, bs_d_out)
        return x @ _W1 @ _W2

    def _loss_one(p, x, y):                      # loss on a single example
        return 0.5 * jnp.sum((y - _forward(p, x)) ** 2)

    def _loss_full(p):                           # full-batch loss = mean over examples
        return 0.5 * jnp.mean(jnp.sum((_Y - _forward(p, _X)) ** 2, axis=-1))

    _per_example_grads = jax.jit(jax.vmap(jax.grad(_loss_one), in_axes=(None, 0, 0)))
    _gd_step = jax.jit(lambda p: p - bs_eta * jax.grad(_loss_full)(p))
    _loss_j = jax.jit(_loss_full)

    _p = jnp.concatenate([
        jax.random.normal(_k[3], (_n1,)) / jnp.sqrt(bs_d_in),
        jax.random.normal(_k[4], (bs_hidden * bs_d_out,)) / jnp.sqrt(bs_hidden),
    ])

    # full-batch GD; keep the parameters so we can freeze the model at chosen points
    bs_train_loss, _params = [], []
    for _t in range(bs_train_steps):
        bs_train_loss.append(float(_loss_j(_p)))
        _params.append(_p)
        _p = _gd_step(_p)
    bs_train_loss = np.array(bs_train_loss)

    # snapshots: start, and where 90% / 99% of the achievable loss drop is done
    _excess = bs_train_loss - bs_train_loss[-1]
    _snap = {"start": 0}
    for _name, _frac in [("90% learned", 0.1), ("99% learned", 0.01)]:
        _snap[_name] = int(np.argmax(_excess <= _frac * _excess[0]))

    bs_batch_sizes = 2 ** np.arange(0, 10)        # 1 ... 512
    _trials = 400
    _rng = np.random.default_rng(0)

    bs_results = []
    for _name, _step in _snap.items():
        _Gi = np.asarray(_per_example_grads(_params[_step], _X, _Y))   # (N, P): one gradient per example
        _G = _Gi.mean(0)                                                # full-batch gradient (the "signal")
        _G2 = _G @ _G
        _trS = ((_Gi - _G) ** 2).sum(1).mean()                          # tr(Sigma): per-example gradient noise
        _rel_err, _rel_pred, _cos = [], [], []
        for _B in bs_batch_sizes:
            # each row picks B distinct examples and averages their gradients
            _M = np.zeros((_trials, bs_N))
            for _r in range(_trials):
                _M[_r, _rng.permutation(bs_N)[:_B]] = 1.0 / _B
            _gB = _M @ _Gi
            _rel_err.append(((_gB - _G) ** 2).sum(1).mean() / _G2)
            _rel_pred.append(_trS / _B * (bs_N - _B) / (bs_N - 1) / _G2)   # sampling without replacement
            _cos.append(np.mean(_gB @ _G / (np.linalg.norm(_gB, axis=1) * np.sqrt(_G2))))
        bs_results.append(dict(
            name=_name, step=_step, loss=bs_train_loss[_step],
            B_noise=_trS / _G2,
            rel_err=np.array(_rel_err), rel_pred=np.array(_rel_pred), cos=np.array(_cos),
        ))
    return bs_batch_sizes, bs_results, bs_train_loss


@app.cell(hide_code=True)
def _(bs_batch_sizes, bs_results, bs_train_loss, np, plt):
    _series = ["#2a78d6", "#eb6834", "#1baf7a"]
    _ink, _muted, _grid = "#2b2b2b", "#6b6b6b", "#e4e3df"

    def _style(ax):
        ax.grid(True, color=_grid, linewidth=0.8)
        ax.set_axisbelow(True)
        for _side in ("top", "right"):
            ax.spines[_side].set_visible(False)
        for _side in ("left", "bottom"):
            ax.spines[_side].set_color(_muted)
        ax.tick_params(colors=_muted, labelsize=9)

    bs_fig, (_ax_loss, _ax_err, _ax_cos) = plt.subplots(1, 3, figsize=(15, 4.5))

    # training loss, with the snapshot points marked
    _ax_loss.plot(np.arange(len(bs_train_loss)), bs_train_loss, color=_ink, linewidth=2)
    for _c, _r in zip(_series, bs_results):
        _ax_loss.plot(_r["step"], _r["loss"], "o", color=_c, markersize=8,
                      markeredgecolor="white", markeredgewidth=2, label=_r["name"])
    _ax_loss.set_yscale("log")
    _ax_loss.set_xlabel("Full-batch GD step")
    _ax_loss.set_ylabel("Training loss")
    _ax_loss.set_title("Snapshots of the student", loc="left", fontsize=11)
    _ax_loss.legend(fontsize=8, frameon=False)
    _style(_ax_loss)

    # gradient noise relative to signal: measured (dots) vs theory (lines)
    for _c, _r in zip(_series, bs_results):
        _ax_err.plot(bs_batch_sizes, _r["rel_pred"], color=_c, linewidth=2)
        _ax_err.plot(bs_batch_sizes, _r["rel_err"], "o", color=_c, markersize=7,
                     markeredgecolor="white", markeredgewidth=1.5,
                     label=rf"{_r['name']}: $B_{{noise}}$ = {_r['B_noise']:.0f}")
    _ax_err.axhline(1.0, color=_muted, linewidth=1)
    _ax_err.text(1.1, 1.15, "noise = signal", color=_muted, fontsize=8)
    _ax_err.set_xscale("log", base=2)
    _ax_err.set_yscale("log")
    _ax_err.set_xlabel("Batch size $B$")
    _ax_err.set_ylabel(r"$\mathbb{E}\|g_B - G\|^2 \,/\, \|G\|^2$")
    _ax_err.set_title("Gradient noise vs. signal (dots measured, lines theory)", loc="left", fontsize=11)
    _ax_err.legend(fontsize=8, frameon=False, loc="lower left")
    _style(_ax_err)

    # how well the batch gradient points in the full-batch direction
    for _c, _r in zip(_series, bs_results):
        _ax_cos.plot(bs_batch_sizes, _r["cos"], "o-", color=_c, linewidth=2, markersize=7,
                     markeredgecolor="white", markeredgewidth=1.5, label=_r["name"])
    _ax_cos.set_xscale("log", base=2)
    _ax_cos.set_ylim(0, 1.02)
    _ax_cos.set_xlabel("Batch size $B$")
    _ax_cos.set_ylabel(r"cosine$(g_B, G)$")
    _ax_cos.set_title("Direction agreement with the full gradient", loc="left", fontsize=11)
    _ax_cos.legend(fontsize=8, frameon=False, loc="lower right")
    _style(_ax_cos)

    bs_fig.tight_layout()
    bs_fig
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ### Experiment: Batch Size and Final Sharpness

    Is the $2/\eta$ boundary from the first chapter the only filter, or does batch size add its own? We reuse the 20-point tanh network from the Edge of Stability experiment, with the same initialization, but train it with SGD: each epoch shuffles the 20 points and steps on batches of size $B$. Every run sees the same number of samples (10,000 epochs), and we record the full-batch sharpness, averaged over the last 20% of training and over three shuffling seeds.

    We run two tests:

    1. **Batch size at a fixed step size.** $\eta = 0.1$ with $B \in \{20, 10, 5, 2, 1\}$. $B = 20$ is full-batch gradient descent, so it should sit at the Edge of Stability, $2/\eta = 20$. If smaller batches end below that, batch size is a second, stricter filter.
    2. **Fixed $\eta/B$.** If SGD noise acted like a temperature $\propto \eta/B$, only the ratio would matter, and runs with the same $\eta/B$ would end at the same sharpness. We try a weak-noise ratio ($\eta/B = 0.005$) and a strong-noise one ($0.02$). At a fixed ratio, equal samples also means equal gradient-flow time ($t = \eta k = (\eta/B) \times \text{samples}$), so these runs are directly comparable.
    """)
    return


@app.cell(hide_code=True)
def _(eos_loss_on, eos_sharpness, eos_w0, eos_x, eos_y, jax, jnp, np):
    # SGD on the Edge of Stability setup: shuffle the 20 points every epoch, step on batches of size B
    sgd_n_epochs, _n_snap = 10_000, 50

    def _sgd_snapshots(eta, B, seed):
        """Weights at the start and after every n_epochs / n_snap epochs (sampling without replacement)."""
        _rng = np.random.default_rng(seed)
        _idx = np.stack([_rng.permutation(len(eos_x)) for _ in range(sgd_n_epochs)])
        _idx = _idx.reshape(_n_snap, -1, B)                     # (snapshot, steps per snapshot, batch)

        @jax.jit
        def _advance(w, batches):
            def _step(w, i):
                return w - eta * jax.grad(eos_loss_on)(w, eos_x[i], eos_y[i]), None
            return jax.lax.scan(_step, w, batches)[0]

        _ws = [eos_w0]
        for _chunk in _idx:
            _ws.append(_advance(_ws[-1], jnp.asarray(_chunk)))
        return _ws

    _cache, _final_w = {}, {}

    def _sharpness_curve(eta, B, seed):
        if (eta, B, seed) not in _cache:
            _ws = _sgd_snapshots(eta, B, seed)
            _final_w[eta, B, seed] = _ws[-1]
            _cache[eta, B, seed] = np.array([float(eos_sharpness(_w)) for _w in _ws])
        return _cache[eta, B, seed]

    _seeds = (0, 1, 2)

    # test 1: sharpness over training for each batch size at a fixed step size (mean over seeds)
    sgd_eta = 0.1
    sgd_curves = {_B: np.mean([_sharpness_curve(sgd_eta, _B, _s) for _s in _seeds], axis=0)
                  for _B in (20, 10, 5, 2, 1)}
    sgd_epochs = np.linspace(0, sgd_n_epochs, _n_snap + 1)

    # test 2: final sharpness (mean over the last 20% of training) at a fixed eta / B
    def _final(eta, B):
        _v = [_sharpness_curve(eta, B, _s)[-_n_snap // 5:].mean() for _s in _seeds]
        return eta, B, np.mean(_v), np.std(_v)

    sgd_ratio_results = {
        0.005: np.array([_final(_e, _B) for _e, _B in [(0.005, 1), (0.01, 2), (0.025, 5), (0.05, 10), (0.1, 20)]]),
        0.02: np.array([_final(_e, _B) for _e, _B in [(0.02, 1), (0.04, 2), (0.1, 5), (0.2, 10)]]),
    }
    sgd_final_w = {_B: _final_w[sgd_eta, _B, 0] for _B in sgd_curves}   # test-1 endpoints, seed 0
    return sgd_curves, sgd_epochs, sgd_eta, sgd_final_w, sgd_ratio_results


@app.cell(hide_code=True)
def _(np, plt, sgd_curves, sgd_epochs, sgd_eta, sgd_ratio_results):
    _batch_colors = {20: "#2b2b2b", 10: "#2a78d6", 5: "#1baf7a", 2: "#eda100", 1: "#eb6834"}
    _ratio_colors = {0.005: "#2a78d6", 0.02: "#eb6834"}
    _ink, _muted, _grid = "#2b2b2b", "#6b6b6b", "#e4e3df"
    _fig, (_ax_t, _ax_r) = plt.subplots(1, 2, figsize=(13, 4.6))

    # test 1: sharpness during training
    for _B, _S in sgd_curves.items():
        _ax_t.plot(sgd_epochs, _S, color=_batch_colors[_B], linewidth=2,
                   label=f"B = {_B}" + (" (full batch)" if _B == 20 else ""))
    _ax_t.axhline(2 / sgd_eta, color=_ink, linewidth=1.2, linestyle=(0, (4, 3)))
    _ax_t.text(0.5 * sgd_epochs[-1], 2 / sgd_eta + 0.4, rf"$2/\eta = {2 / sgd_eta:g}$", color=_ink, va="bottom", fontsize=9)
    _ax_t.set_ylim(0, 1.4 * 2 / sgd_eta)
    _ax_t.set_xlabel("Epoch")
    _ax_t.set_ylabel("Full-batch sharpness")
    _ax_t.set_title(rf"$\eta = {sgd_eta}$: smaller batches settle in flatter minima", loc="left", fontsize=11)
    _ax_t.legend(fontsize=8, frameon=False, ncol=3, loc="upper right")

    # test 2: final sharpness at fixed eta / B, against the full-batch boundary 2 / eta
    _eta_grid = np.logspace(np.log10(0.004), np.log10(0.25), 200)
    _ax_r.plot(_eta_grid, 2 / _eta_grid, color=_muted, linewidth=1.2, linestyle=(0, (4, 3)),
               label=r"full-batch boundary $2/\eta$")
    for _ratio, _res in sgd_ratio_results.items():
        _c = _ratio_colors[_ratio]
        _ax_r.errorbar(_res[:, 0], _res[:, 2], yerr=_res[:, 3], fmt="o-", color=_c, linewidth=2,
                       markersize=6, capsize=3, label=rf"$\eta/B = {_ratio}$")
        for _e, _B, _S, _ in _res:
            _left = _ratio == 0.02 or _B == 10                 # keep labels off the dashed boundary curve
            _ax_r.annotate(f"B={_B:g}", (_e, _S), textcoords="offset points", fontsize=8, color=_c,
                           xytext=(-6 if _left else 5, -12 if _ratio == 0.02 else 6),
                           ha="right" if _left else "left")
    _ax_r.set_xscale("log")
    _ax_r.set_ylim(0, 45)
    _ax_r.set_xlabel(r"Step size $\eta$")
    _ax_r.set_ylabel("Final full-batch sharpness")
    _ax_r.set_title(r"At a fixed $\eta/B$, the sharpness still depends on $\eta$", loc="left", fontsize=11)
    _ax_r.legend(fontsize=8, frameon=False, loc="lower left")

    for _ax in (_ax_t, _ax_r):
        _ax.grid(True, color=_grid, linewidth=0.8)
        _ax.set_axisbelow(True)
        for _side in ("top", "right"):
            _ax.spines[_side].set_visible(False)
        _ax.tick_params(colors=_muted, labelsize=9)
    _fig.tight_layout()
    _fig
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    The first panel answers the main question: smaller batches end in flatter minima. The full batch is pinned at $2/\eta = 20$, while $B = 1$ ends around 8, well below the boundary the step size alone sets. This isn't from undertraining either: the small-batch runs take more steps per epoch and reach a lower loss than the full-batch run.

    The second panel shows that $\eta/B$ isn't the whole story. With weak noise the runs agree, ending around 32, close to where full-batch training with a small step size ends, except $\eta = 0.1$, which is capped at its $2/\eta$. With strong noise the temperature picture fails outright: at the same ratio, the sharpness falls from about 28 to about 10 as $\eta$ grows. Only the largest step size ends near its own $2/\eta$; the $\eta = 0.04$ run, for example, ends around 26 while its boundary is 50.

    Why? A temperature describes noise accumulated over many steps, and that does scale with $\eta/B$. But whether the model can stay in a minimum is decided step by step, and each step's kick has variance $\propto \eta^2/B$, so at a fixed ratio a larger step size still kicks harder. At a minimum that fits all 20 points the gradient noise vanishes anyway. What's left is the per-example curvatures disagreeing, so a small batch sees a sharper landscape than the full batch does, and the model can only stay where even the batches are stable (Wu, Ma & E 2018). So step size and batch size both decide which minima are reachable, but not only through their ratio.
    """)
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ## Physics Analogies

    #### SGD as learning at a temperature

    Minibatch noise makes SGD look like a particle in a heat bath. Over many small steps the update behaves like Langevin dynamics, $dw \approx -\nabla L\, dt + \sqrt{2T}\, dW_t$, with a temperature that increases with the step size and decreases with batch size. Roughly $T \propto \eta/B$ (Mandt, Hoffman & Blei 2017; Smith & Le 2018; Jastrzębski et al. 2017). Langevin dynamics eventually samples the Boltzmann distribution, $p(w) \propto e^{-L(w)/T}$.

    Why would that favour flat minima? A basin's probability depends on its width as well as its depth. Near a minimum with curvature $\lambda$ the Boltzmann weight is a Gaussian of width $\sqrt{T/\lambda}$, so a flat basin holds more probability than a sharp one of the same depth. This is the free energy $F = E - TS$, with the basin's width playing the role of entropy: at low temperature the deepest basin wins, and at high temperature the widest one does. Below is a 1-D loss with a deep, sharp well and a shallower, flat one.
    """)
    return


@app.cell(hide_code=True)
def _(np, plt):
    # Boltzmann distribution p(w) ∝ exp(-L(w)/T) on a 1-D loss with a deep sharp well and a shallower flat one
    _k_sharp, _k_flat, _dE = 40.0, 1.0, 0.5               # well curvatures, and how much higher the flat well sits
    _w = np.linspace(-3, 6.5, 4000)
    _L = -np.logaddexp(-0.5 * _k_sharp * (_w + 1) ** 2,    # sharp well at w = -1, depth 0
                       -(0.5 * _k_flat * (_w - 1.5) ** 2 + _dE))   # flat well at w = 1.5, depth dE
    _between = (_w > -1) & (_w < 1.5)
    _flat_side = _w > _w[_between][np.argmax(_L[_between])]  # everything past the barrier

    def _boltzmann(T):
        _p = np.exp(-(_L - _L.min()) / T)
        return _p / np.trapezoid(_p, _w)

    _Ts = np.logspace(-2, np.log10(2), 200)
    _p_flat = np.array([np.trapezoid(_boltzmann(_T)[_flat_side], _w[_flat_side]) for _T in _Ts])
    _ratio = np.sqrt(_k_sharp / _k_flat) * np.exp(-_dE / _Ts)  # Laplace approximation: width ratio x depth penalty
    _T_cross = _dE / np.log(np.sqrt(_k_sharp / _k_flat))

    _blue, _orange = "#2a78d6", "#eb6834"
    _ink, _muted, _grid = "#2b2b2b", "#6b6b6b", "#e4e3df"
    _fig, (_ax_l, _ax_p) = plt.subplots(1, 2, figsize=(13, 4.3))

    _ax_l.plot(_w, _L, color=_ink, linewidth=2)
    _ax_l.set_ylim(-0.2, 4)
    _ax_l.set_xlim(-2.5, 5)
    _ax_l.set_xlabel("$w$")
    _ax_l.set_ylabel("$L(w)$")
    _ax_l.set_title("Boltzmann distribution on a sharp, deep well and a flat, shallow one", loc="left", fontsize=11)
    _ax_d = _ax_l.twinx()
    for _T, _c in [(0.1, _blue), (1.0, _orange)]:
        _ax_d.fill_between(_w, _boltzmann(_T), color=_c, alpha=0.25, linewidth=0)
        _ax_d.plot(_w, _boltzmann(_T), color=_c, linewidth=1.5, label=f"$T = {_T:g}$")
    _ax_d.set_ylim(0, None)
    _ax_d.set_yticks([])
    _ax_d.spines[["top", "right"]].set_visible(False)
    _ax_d.legend(fontsize=9, frameon=False, loc="upper center", title=r"$p(w) \propto e^{-L/T}$", title_fontsize=9)

    _ax_p.plot(_Ts, _p_flat, color=_ink, linewidth=2, label="exact")
    _ax_p.plot(_Ts, _ratio / (1 + _ratio), color=_muted, linewidth=1.2, linestyle=(0, (4, 3)),
               label="Laplace approximation")
    _ax_p.axvline(_T_cross, color=_muted, linewidth=1)
    _ax_p.text(_T_cross * 1.1, 0.05, "width beats depth", color=_muted, fontsize=8)
    _ax_p.set_xscale("log")
    _ax_p.set_ylim(0, 1)
    _ax_p.set_xlabel("Temperature $T$")
    _ax_p.set_ylabel("Probability of the flat basin")
    _ax_p.set_title("Higher temperature favours the wider basin", loc="left", fontsize=11)
    _ax_p.legend(fontsize=9, frameon=False, loc="upper left")

    for _ax in (_ax_l, _ax_p):
        _ax.grid(True, color=_grid, linewidth=0.8)
        _ax.set_axisbelow(True)
        for _side in ("top", "right"):
            _ax.spines[_side].set_visible(False)
        _ax.tick_params(colors=_muted, labelsize=9)
    _fig.tight_layout()
    _fig
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    That is the analogy's prediction, and the first batch-size test agrees with it: more noise, flatter minima.

    The analogy has it's limitations though. Notably, much of the "temperature" here comes from the fact that the numbers of samples that we have is insufficient to average out the noise, per step. Overtime the model will converge to a minima with high probability, which decreases our "temperature" to zero. As well, each minibatch has its own Hessian, and on average a batch is sharper than the full batch, more so the smaller the batch. SGD can only stay in a minimum that is stable for the batches it actually uses (Wu, Ma & E 2018).

    This is why the fixed-$\eta/B$ test failed: a temperature can't see the step-by-step stability that decides which minima SGD can stay in.
    """)
    return


@app.cell(hide_code=True)
def _(
    eos_loss_on,
    eos_trajectory,
    eos_x,
    eos_y,
    jax,
    np,
    plt,
    sgd_eta,
    sgd_final_w,
):
    # Where the temperature analogy stops: measure the minibatch noise in the 20-point network
    _per_example = jax.jit(jax.vmap(jax.grad(eos_loss_on), in_axes=(None, 0, 0)))
    _hess_on = jax.jit(jax.hessian(eos_loss_on))
    _full_loss = jax.jit(lambda w: eos_loss_on(w, eos_x, eos_y))

    def _noise(w):
        """Per-example gradients minus their mean (one row per example)."""
        _G = np.asarray(_per_example(w, eos_x[:, None], eos_y[:, None]))
        return _G - _G.mean(0)

    def _top_eig(w, idx):
        return np.linalg.eigvalsh(np.asarray(_hess_on(w, eos_x[idx], eos_y[idx])))[-1]

    # 1. noise size tr(Sigma) along a full-batch run below the Edge of Stability (eta = 0.05)
    _ws = eos_trajectory(0.05, 3000)[::30]
    _loss = np.array([float(_full_loss(_w)) for _w in _ws])
    _trS = np.array([(_noise(_w) ** 2).sum(1).mean() for _w in _ws])

    # 2. share of the noise along the top-k Hessian eigenvectors, at step 300 of that run
    _D = _noise(_ws[10])
    _evecs = np.linalg.eigh(np.asarray(_hess_on(_ws[10], eos_x, eos_y)))[1][:, ::-1]   # sharpest first
    _share = np.cumsum(((_D @ _evecs) ** 2).sum(0)) / (_D ** 2).sum()
    _k = np.arange(1, len(_share) + 1)

    # 3. full-batch vs average batch sharpness at the SGD endpoints (eta = 0.1)
    _rng = np.random.default_rng(0)
    _Bs = sorted(sgd_final_w, reverse=True)
    _full_S = [_top_eig(sgd_final_w[_B], np.arange(len(eos_x))) for _B in _Bs]
    _batch_S = [np.mean([_top_eig(sgd_final_w[_B], _rng.choice(len(eos_x), _B, replace=False))
                         for _ in range(60)]) for _B in _Bs]

    _blue, _orange, _green = "#2a78d6", "#eb6834", "#1baf7a"
    _ink, _muted, _grid = "#2b2b2b", "#6b6b6b", "#e4e3df"
    _fig, (_ax_n, _ax_a, _ax_b) = plt.subplots(1, 3, figsize=(15, 4.3))

    _ax_n.plot(_loss, _trS, "o-", color=_blue, linewidth=1.5, markersize=3)
    _ax_n.set_xscale("log")
    _ax_n.set_yscale("log")
    _ax_n.invert_xaxis()
    _ax_n.set_xlabel("Training loss (training goes left to right)")
    _ax_n.set_ylabel(r"Gradient noise $\operatorname{tr}(\Sigma)$")
    _ax_n.set_title("The noise vanishes with the loss", loc="left", fontsize=11)

    _ax_a.plot(_k, _share, color=_blue, linewidth=2, label="measured")
    _ax_a.plot(_k, _k / len(_k), color=_muted, linewidth=1.2, linestyle=(0, (4, 3)), label="same size in every direction")
    _ax_a.set_xscale("log")
    _ax_a.set_ylim(0, 1.02)
    _ax_a.set_xlabel("Top-$k$ Hessian eigenvectors")
    _ax_a.set_ylabel("Share of the noise")
    _ax_a.set_title("The noise points along the sharpest directions", loc="left", fontsize=11)
    _ax_a.legend(fontsize=8, frameon=False, loc="center")

    _x = np.arange(len(_Bs))
    _ax_b.plot(_x, _batch_S, "o-", color=_orange, linewidth=2, label="average batch sharpness")
    _ax_b.plot(_x, _full_S, "o-", color=_ink, linewidth=2, label="full-batch sharpness")
    _ax_b.axhline(2 / sgd_eta, color=_muted, linewidth=1.2, linestyle=(0, (4, 3)))
    _ax_b.text(len(_Bs) - 1, 2 / sgd_eta + 0.4, rf"$2/\eta = {2 / sgd_eta:g}$", color=_muted, fontsize=8,
               va="bottom", ha="right")
    _ax_b.set_xticks(_x, [f"B = {_B}" for _B in _Bs])
    _ax_b.set_ylim(0, 1.25 * 2 / sgd_eta)
    _ax_b.set_ylabel("Sharpness at the SGD endpoint")
    _ax_b.set_title(rf"$\eta = {sgd_eta}$: small batches see sharper curvature", loc="left", fontsize=11)
    _ax_b.legend(fontsize=8, frameon=False, loc="lower left")

    for _ax in (_ax_n, _ax_a, _ax_b):
        _ax.grid(True, color=_grid, linewidth=0.8)
        _ax.set_axisbelow(True)
        for _side in ("top", "right"):
            _ax.spines[_side].set_visible(False)
        _ax.tick_params(colors=_muted, labelsize=9)
    _fig.tight_layout()
    _fig
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ### Disputes:

    Whether flatter minima generalize better is contested. One problem is that sharpness depends on how the network is parametrized, not just on the function it computes (Dinh et al. 2017). Take the two-layer scalar network $f(x) = abx$ fitting a target of strength $s$. Every point on the valley $ab = s$ computes the same function, but rescaling $(a, b) \to (\alpha a, b/\alpha)$ changes the sharpness at that minimum to $s(\alpha^2 + 1/\alpha^2)$. It is smallest, $2s$, when the two layers are balanced, and grows without bound otherwise.

    So "flat" only means something relative to a parametrization. Gradient descent from a small initialization keeps the layers nearly balanced (the conserved imbalance from `Solution_Biases.py`), so in practice it lands near the flattest point of the valley. But a claim that flatness *causes* generalization needs a measure of flatness that doesn't change under rescalings like this one.
    """)
    return


@app.cell(hide_code=True)
def _(np, plt):
    # Dinh et al. (2017) on f(x) = a b x: every point on the valley ab = s computes the same function
    _s = 1.0
    _A, _Bm = np.meshgrid(np.linspace(-0.2, 3.2, 400), np.linspace(-0.2, 3.2, 400))
    _a_valley = np.linspace(_s / 3.2, 3.2, 300)
    _alphas = np.logspace(np.log10(0.25), np.log10(4), 300)
    _marks = {0.5: "#2a78d6", 1.0: "#1baf7a", 2.0: "#eb6834"}
    _sharp = lambda alpha: _s * (alpha ** 2 + 1 / alpha ** 2)     # top Hessian eigenvalue at (alpha sqrt(s), sqrt(s)/alpha)
    _ink, _muted, _grid = "#2b2b2b", "#6b6b6b", "#e4e3df"
    _fig, (_ax_v, _ax_s) = plt.subplots(1, 2, figsize=(12, 4.6))

    _ax_v.contour(_A, _Bm, 0.5 * (_s - _A * _Bm) ** 2, levels=[0.02, 0.1, 0.3, 0.8, 2, 4],
                  colors=_muted, linewidths=0.8)
    _ax_v.plot(_a_valley, _s / _a_valley, color=_ink, linewidth=2, label=r"minima $ab = s$ (same function)")
    for _al, _c in _marks.items():
        _a, _b = _al * np.sqrt(_s), np.sqrt(_s) / _al
        _ax_v.plot(_a, _b, "o", color=_c, markersize=9, markeredgecolor="white", markeredgewidth=1.5)
        _ax_v.annotate(f"sharpness {_sharp(_al):.2f}", (_a, _b), textcoords="offset points",
                       xytext=(10, 8), fontsize=8, color=_c)
    _ax_v.set_aspect("equal")
    _ax_v.set_xlabel("$a$")
    _ax_v.set_ylabel("$b$")
    _ax_v.set_title(r"Loss landscape of $f(x) = abx$", loc="left", fontsize=11)
    _ax_v.legend(fontsize=8, frameon=False, loc="upper right")

    _ax_s.plot(_alphas, _sharp(_alphas), color=_ink, linewidth=2)
    for _al, _c in _marks.items():
        _ax_s.plot(_al, _sharp(_al), "o", color=_c, markersize=9, markeredgecolor="white", markeredgewidth=1.5)
    _ax_s.annotate("balanced layers: $2s$", (1, 2 * _s), textcoords="offset points", xytext=(0, -18),
                   ha="center", fontsize=8, color=_muted)
    _ax_s.set_xscale("log")
    _ax_s.set_xticks([0.25, 0.5, 1, 2, 4], ["1/4", "1/2", "1", "2", "4"])
    _ax_s.minorticks_off()
    _ax_s.set_ylim(0, None)
    _ax_s.set_xlabel(r"Rescaling $\alpha$ in $(a, b) \to (\alpha a,\, b/\alpha)$")
    _ax_s.set_ylabel("Sharpness at the minimum")
    _ax_s.set_title("Same function, any sharpness above $2s$", loc="left", fontsize=11)

    for _ax in (_ax_v, _ax_s):
        _ax.grid(True, color=_grid, linewidth=0.8)
        _ax.set_axisbelow(True)
        for _side in ("top", "right"):
            _ax.spines[_side].set_visible(False)
        _ax.tick_params(colors=_muted, labelsize=9)
    _fig.tight_layout()
    _fig
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ## Glossary
    - **Step size (learning rate) $\eta$:** the factor multiplying the gradient in each update, $w_{t+1} = w_t - \eta \nabla L(w_t)$.
    - **Gradient flow:** the continuous-time limit of gradient descent as $\eta \to 0$, $\dot w = -\nabla L(w)$; it has no step size and never oscillates.
    - **Full-batch gradient descent:** gradient descent in which every step uses the gradient of the loss on the whole training set.
    - **Minibatch / stochastic gradient descent (SGD):** gradient descent in which each step uses the average gradient over a random subset (a batch) of the training examples.
    - **Descent lemma:** for a $\beta$-smooth loss, a gradient descent step with $0 < \eta < 2/\beta$ never increases the loss; this is the classical upper bound on the step size.
    - **$\beta$-smooth:** a loss whose gradient is $\beta$-Lipschitz, $\lVert \nabla L(a) - \nabla L(b) \rVert \le \beta \lVert a - b \rVert$, so its curvature is at most $\beta$ everywhere.
    - **Parameter space:** the space $\mathbb{R}^n$ of all weight settings of a network; each point is one model, and training traces a path through it.
    - **Function space:** the space of input–output maps a network can compute; many points in parameter space give the same function.
    - **Loss landscape:** the training loss viewed as a height over parameter space, with minima, saddles, valleys and flat directions.
    - **Hessian:** the matrix of second derivatives of the loss with respect to the parameters; its eigenvalues are the curvatures along its eigenvectors.
    - **Sharpness:** the largest eigenvalue of the Hessian, the curvature along the steepest direction of the loss.
    - **Stable regime:** the step sizes for which gradient descent on a quadratic with curvature $\lambda$ converges, $\eta < 2/\lambda$; above it the iterates oscillate with growing amplitude and diverge.
    - **Reachable minimum:** a minimum the optimizer can converge to, which requires it to be dynamically stable under that optimizer's updates; for gradient descent, its sharpness must be at most $2/\eta$.
    - **Progressive sharpening:** the steady rise in sharpness during the early part of full-batch training.
    - **Edge of Stability (EoS):** the phase of training in which the sharpness hovers near $2/\eta$ and the loss decreases non-monotonically (Cohen et al. 2021).
    - **Self-stabilization:** the mechanism by which oscillation along the top Hessian eigenvector, acting through the loss's third derivative, pushes the sharpness back down (Damian et al. 2023).
    - **Oscillation centre $\bar w_t$ and bounce amplitude $x_t$:** the midpoint of two consecutive iterates, and half their separation along the top Hessian eigenvector.
    - **Batch size $B$:** the number of training examples averaged into each gradient step.
    - **Steps $S$ and samples $E$:** the number of optimizer steps and the number of training examples processed to reach a target loss, with $E = BS$.
    - **$S_{\min}$ and $E_{\min}$:** the fewest steps (in the limit of an infinite batch) and the fewest samples (with very small batches) that can reach a given loss.
    - **Critical batch size $B_{\text{crit}}$:** $E_{\min}/S_{\min}$, the knee of the steps–samples hyperbola, where both costs are twice their minimum.
    - **Perfect scaling:** the regime $B \ll B_{\text{crit}}$, where doubling the batch halves the number of steps at almost no extra cost in samples.
    - **Diminishing returns:** the regime $B \gg B_{\text{crit}}$, where larger batches barely reduce the number of steps but increase the number of samples used.
    - **Per-example gradient $g_i$:** the gradient of the loss on a single training example; the full-batch gradient $G$ is their mean.
    - **Gradient covariance $\Sigma$ and $\operatorname{tr}(\Sigma)$:** the covariance of the per-example gradients, and its trace, the total variance of a single-example gradient around $G$.
    - **Gradient noise scale $B_{\text{noise}}$:** $\operatorname{tr}(\Sigma)/\lVert G \rVert^2$, the batch size at which a batch gradient's expected squared error equals the squared size of the true gradient; it predicts $B_{\text{crit}}$.
    - **Sampling without replacement:** drawing a batch of distinct examples; from a dataset of $N$ examples, this reduces the batch-gradient variance by the factor $(N - B)/(N - 1)$.
    - **Batch-size ramp:** a schedule that starts training with small batches and increases the batch size as training goes on.
    - **Teacher–student setup:** training a "student" network on labels produced by a fixed "teacher" function, so the target is known exactly.
    - **Label noise:** random noise added to the training targets, which no rule can fit.
    - **Learned modes $\alpha_k$:** the singular values of the network's end-to-end linear map, compared with the singular values of the target map.
    - **Langevin dynamics:** gradient flow plus random kicks, $dw = -\nabla L\, dt + \sqrt{2T}\, dW_t$; it ends up sampling the Boltzmann distribution.
    - **Boltzmann distribution:** $p(w) \propto e^{-L(w)/T}$, which weights a basin by both its depth and its width.
    - **Free energy:** $F = E - TS$; a basin's depth is its energy and its width its entropy, so high temperature favours wide basins.
    - **Batch sharpness:** the top Hessian eigenvalue of the loss on one batch; on average it is at least the full-batch sharpness.
    - **SGD temperature:** the analogy between minibatch noise and thermal noise, with an effective temperature roughly proportional to $\eta/B$.
    """)
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ## References
    - Cohen, Kaur, Li, Kolter & Talwalkar (2021). [Gradient descent on neural networks typically occurs at the edge of stability](https://arxiv.org/abs/2103.00065). *ICLR*.
    - Damian, Nichani & Lee (2023). [Self-stabilization: The implicit bias of gradient descent at the edge of stability](https://arxiv.org/abs/2209.15594). *ICLR*.
    - McCandlish, Kaplan, Amodei & OpenAI Dota Team (2018). [An empirical model of large-batch training](https://arxiv.org/abs/1812.06162). arXiv:1812.06162.
    - Saxe, McClelland & Ganguli (2019). [A mathematical theory of semantic development in deep neural networks](https://doi.org/10.1073/pnas.1820226116). *PNAS*.
    - Goyal et al. (2017). [Accurate, large minibatch SGD: Training ImageNet in 1 hour](https://arxiv.org/abs/1706.02677). arXiv:1706.02677.
    - Mandt, Hoffman & Blei (2017). [Stochastic gradient descent as approximate Bayesian inference](https://arxiv.org/abs/1704.04289). *JMLR*.
    - Smith & Le (2018). [A Bayesian perspective on generalization and stochastic gradient descent](https://arxiv.org/abs/1710.06451). *ICLR*.
    - Jastrzębski, Kenton, Arpit, Ballas, Fischer, Bengio & Storkey (2017). [Three factors influencing minima in SGD](https://arxiv.org/abs/1711.04623). arXiv:1711.04623.
    - Wu, Ma & E (2018). How SGD selects the global minima in over-parameterized learning: A dynamical stability perspective. *NeurIPS*.
    - Dinh, Pascanu, Bengio & Bengio (2017). [Sharp minima can generalize for deep nets](https://arxiv.org/abs/1703.04933). *ICML*.
    - Keskar, Mudigere, Nocedal, Smelyanskiy & Tang (2017). [On large-batch training for deep learning: Generalization gap and sharp minima](https://arxiv.org/abs/1609.04836). *ICLR*.
    - Hoffer, Hubara & Soudry (2017). [Train longer, generalize better: Closing the generalization gap in large batch training of neural networks](https://arxiv.org/abs/1705.08741). *NeurIPS*.
    - Shallue, Lee, Antognini, Sohl-Dickstein, Frostig & Dahl (2019). [Measuring the effects of data parallelism on neural network training](https://arxiv.org/abs/1811.03600). *JMLR*.
    """)
    return


if __name__ == "__main__":
    app.run()
