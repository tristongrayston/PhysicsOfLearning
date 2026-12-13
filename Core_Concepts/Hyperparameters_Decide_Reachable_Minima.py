# /// script
# requires-python = ">=3.12,<3.15"
# dependencies = [
#     "flax>=0.12.12",
#     "jax>=0.12.0.1",
#     "marimo>=0.23.3",
#     "matplotlib>=3.11.2",
#     "numpy>=2.5.5",
#     "optax>=0.2.9",
#     "pygments>=2.19",
# ]
# ///

import marimo

__generated_with = "0.25.2"
app = marimo.App()


@app.cell
def _():
    # requires-python = ">=3.12,<3.15"
    import marimo as mo
    import jax
    import jax.numpy as jnp
    import numpy as np
    import matplotlib.pyplot as plt
    from flax import nnx
    import optax
    from jax.flatten_util import ravel_pytree

    return jax, jnp, mo, nnx, np, optax, plt, ravel_pytree


@app.cell
def _(mo):
    mo.md("""
    # Hyperparameter Disentanglement

    Are optimization hyperparameters mainly a concern for the engineers who build learning systems, or for the scientists who study them? Put differently, can we roughly separate hyperparameters from the science of how these systems learn and generalize?

    Intuitively, you might assume that hyperparameters account for only a small part of the variation in performance. After all, would you choose a model that was highly sensitive to its hyperparameters?

    Choosing the right range of hyperparameters is probably best left as an engineering practice. Even so, certain hyperparameters can shed light on what happens to a model during optimization. There are two particular hyperparameters we might focus our attention on: step size and batch size.
    """)
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ## Step Size

    Generally the update regieme across neural networks is something like:

    $$w_{t+1} = w_t - \eta \triangledown L(w_t)$$

    where $\eta$ is the step size. In traditional learning this is a value between 0 and 1 and represents a scaling factor of the magnitude of our update step. Because it directly involves our updating policy, it might be reasonable to assume it plays some significant role in our learning dynamics. In fact, we see something quite interesting.

    Suppose we consider the gradient descent algorithm on something like a quadratic function.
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
    This is an illustrative example as we can see the effect that step size has on generalization. In particular if it is too large, our model overcorrects and diverges. What's interesting here is that the step size is fixed, while in the typical neural network case our step size hyperparameter is a scalar and the magnitude is conditioned on the loss landscape.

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
    ### Examples of models performing at the Edge of Stability

    ### Modellable trajectory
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


@app.cell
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

    def run_eos(eta, T=1500, every=1):
        """Per-step loss, plus (sharpness, amplitude, sharpening, correction) every `every` steps."""
        ws = [_w0]
        for _ in range(T):
            ws.append(ws[-1] - eta * _grad_j(ws[-1]))
        losses = np.array([float(_loss_j(w)) for w in ws[:-1]])
        steps = np.arange(0, T, every)
        m = np.array([np.asarray(_measure(ws[t], ws[t + 1], eta)) for t in steps])
        return dict(loss=losses, steps=steps, sharp=m[:, 0], amp=np.abs(m[:, 1]),
                    sharpening=m[:, 2], correction=m[:, 3])

    eos_etas = (0.05, 0.1, 0.15)
    eos_focus = 0.1                                           # run used for the force panels
    eos_runs = {_eta: run_eos(_eta, every=1 if _eta == eos_focus else 5)
                for _eta in eos_etas}
    return eos_etas, eos_focus, eos_runs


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
    All three runs show progressive sharpening, and for $\eta = 0.1$ the bottom two panels show why it stops. Until the sharpness reaches $2/\eta$ (around step 300) the bounce amplitude is tiny, so the self-stabilization term is zero and only sharpening acts. Once $S > 2/\eta$, the 1-D quadratic's instability takes over: the amplitude grows exponentially, by about five orders of magnitude in roughly 150 steps, and the loss spikes. Because the correction scales with $x^2$, it grows just as fast, overwhelms the sharpening term, and drives the sharpness back down. This overshoot-and-correct cycle repeats a few times with shrinking size, and then the two terms settle into balance: the amplitude stays at the level where self-stabilization exactly cancels sharpening, and the net change in sharpness is zero. The oscillation never fully dies out; it is what keeps the sharpness pinned at $2/\eta$ while the loss keeps decreasing.
    """)
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ## Experiment Idea:

    Is there a relationship between the modes learned and the sharpness?
    """)
    return


@app.cell
def _(jnp, np):
    # Data creation, identical to Mathematical Theory of Semantic Dev
    depth = 3
    n_nodes = 2**(depth + 1) - 1                 # 15
    leaves = list(range(2**depth - 1, n_nodes))  # [7, ..., 14]

    X = jnp.eye(len(leaves))                     # 8 one-hot samples

    F = np.zeros((len(leaves), n_nodes))         # each leaf's root-to-leaf path
    for i, leaf in enumerate(leaves):
        node = leaf
        while True:
            F[i, node] = 1.0
            if node == 0: break
            node = (node - 1) // 2

    Y = jnp.asarray(F)                           # 8 x 15 features
    return X, Y


@app.cell
def _(jax, jnp, nnx):
    # Jax model, identical to Math Theory of Semantic Dev

    class nn(nnx.Module):
        def __init__(self, input_dims, h_dims, out_dims, rngs: nnx.Rngs, init_std=1e-4):
            init = jax.nn.initializers.normal(init_std)
            self.layer1 = nnx.Linear(input_dims, h_dims, use_bias=False, kernel_init=init, rngs=rngs)
            self.layer2 = nnx.Linear(h_dims, out_dims, use_bias=False, kernel_init=init, rngs=rngs)

        def __call__(self, x):
            return self.layer2(self.layer1(x))


    @nnx.jit
    def train_step(model, optimizer, X, Y):
        def loss_fn(m):
            return 0.5 * jnp.mean(jnp.sum((Y - m(X)) **2, axis=-1))

        loss, grads = nnx.value_and_grad(loss_fn)(model)
        optimizer.update(model, grads)
        return loss, grads 



    return nn, train_step


@app.cell
def _(X, Y, jax, jnp, nn, nnx, optax, ravel_pytree, train_step):
    # Training, identical to Math theory of semantic dev, SGD
    losses = []
    learned_alphas = []
    delta_eigenvals = []

    def obtained_alphas(model):
        combined_layers = jnp.dot(model.layer1.kernel.get_value(), model.layer2.kernel.get_value())
        app_U, app_S, app_Vh = jnp.linalg.svd(combined_layers, full_matrices=False)
        learned_alphas.append(app_S)


    # how do we obtain the eigenvalues of the loss? 
    # loss landscape is just set of values conditioned on the set of training details
    # so we can take the gradient vectors, and apply another grad to them

    def hessian_eigs(model, X, Y):
        graphdef, params = nnx.split(model)
        flat, unravel = ravel_pytree(params)

        def loss_flat(params):
            m = nnx.merge(graphdef, unravel(params))
            return 0.5 * jnp.mean(jnp.sum((Y - m(X)) ** 2, axis = -1))

        hessian = jax.hessian(loss_flat)(flat)
        return jnp.linalg.eigvalsh(hessian)

    eta = 2
    hidden_layer = 8
    model = nn(8, hidden_layer, 15, rngs=nnx.Rngs(0))
    optimizer = nnx.Optimizer(model, optax.sgd(learning_rate = eta), wrt=nnx.Param) 

    for step in range(100):
        loss, grads = train_step(model, optimizer, X, Y)
        delta_eigenvals.append(hessian_eigs(model, X, Y))
        losses.append(loss)
        obtained_alphas(model)
    return delta_eigenvals, eta, learned_alphas, losses


@app.cell
def _(Y, delta_eigenvals, eta, jnp, learned_alphas, losses, np, plt):
    # Figures
    loss_arr = np.asarray(losses)                    # (steps,)
    alpha_arr = np.asarray(jnp.stack(learned_alphas))  # (steps, 8), descending
    eig_arr = np.asarray(jnp.stack(delta_eigenvals))   # (steps, n_params), ascending
    steps = np.arange(1, len(loss_arr) + 1)

    # target mode strengths: SVD of the input-output map Y (X is identity)
    target_alphas = np.linalg.svd(np.asarray(Y), compute_uv=False)
    stability = 2.0 / eta

    # categorical slots in fixed order; rank k uses the same colour in every panel
    series = ["#2a78d6", "#eb6834", "#1baf7a", "#eda100",
              "#e87ba4", "#008300", "#8a5cd1", "#c23b3b"]
    ink, muted, grid = "#2b2b2b", "#6b6b6b", "#e4e3df"

    def style(ax):
        ax.grid(True, color=grid, linewidth=0.8)
        ax.set_axisbelow(True)
        for side in ("top", "right"):
            ax.spines[side].set_visible(False)
        for side in ("left", "bottom"):
            ax.spines[side].set_color(muted)
        ax.tick_params(colors=muted, labelsize=9)

    # ---- Figure 1: loss vs modes | loss vs Hessian spectrum ----
    fig1, axes1 = plt.subplots(2, 2, figsize=(12, 7), sharex=True,
                               gridspec_kw=dict(height_ratios=[1, 1.6]))
    (ax_loss_a, ax_loss_h), (ax_alpha, ax_eig) = axes1

    for ax in (ax_loss_a, ax_loss_h):
        ax.plot(steps, loss_arr, color=ink, linewidth=2)
        ax.set_ylabel("Loss")
        ax.set_ylim(bottom=0)
        style(ax)
    ax_loss_a.set_title("Loss and learned modes", loc="left", fontsize=11)
    ax_loss_h.set_title("Loss and Hessian eigenvalues", loc="left", fontsize=11)

    for k in range(alpha_arr.shape[1]):
        ax_alpha.plot(steps, alpha_arr[:, k], color=series[k], linewidth=2,
                      label=rf"$\alpha_{k+1}$")
        ax_alpha.axhline(target_alphas[k], color=series[k], linewidth=1,
                         linestyle=(0, (4, 3)), alpha=0.6)
    eps_a = 0.05 * target_alphas.max()
    ax_alpha.set_ylabel(r"Singular value $\alpha$")
    ax_alpha.set_xlabel("Step")
    ax_alpha.legend(ncol=4, fontsize=8, frameon=False, loc="lower right",
                    title="dashed = target", title_fontsize=8)
    style(ax_alpha)

    # full spectrum in grey, top 3 in colour
    ax_eig.plot(steps, eig_arr[:, :-3], color="#c9c8c2", linewidth=0.6)
    for k in range(3):
        ax_eig.plot(steps, eig_arr[:, -(k + 1)], color=series[k], linewidth=2,
                    label=rf"$\lambda_{k+1}$")
    # cap at the largest eigenvalue reached; draw 2/eta only if it falls in range
    eig_max = eig_arr.max()
    eig_top = eig_max + 0.1 * eig_max
    if stability <= eig_top:
        ax_eig.axhline(stability, color=ink, linewidth=1.2, linestyle=(0, (4, 3)),
                       label=rf"$2/\eta = {stability:g}$")
    else:
        ax_eig.text(0.99, 0.98, rf"$2/\eta = {stability:g}$ (off scale)",
                    transform=ax_eig.transAxes, ha="right", va="top",
                    fontsize=8, color=muted)
    ax_eig.set_ylim(0, eig_top)
    ax_eig.set_ylabel(r"Hessian eigenvalue $\lambda$")
    ax_eig.set_xlabel("Step")
    ax_eig.legend(fontsize=8, frameon=False, loc="center right")
    style(ax_eig)

    fig1.tight_layout()

    # ---- Figure 2: top-3 eigenvalues and top-3 modes over the same steps ----
    fig2, (ax_top_eig, ax_top_alpha) = plt.subplots(2, 1, figsize=(10, 6), sharex=True)
    for k in range(3):
        ax_top_eig.plot(steps, eig_arr[:, -(k + 1)], color=series[k], linewidth=2,
                        label=rf"$\lambda_{k+1}$")
        ax_top_alpha.plot(steps, alpha_arr[:, k], color=series[k], linewidth=2,
                          label=rf"$\alpha_{k+1}$")
        ax_top_alpha.axhline(target_alphas[k], color=series[k], linewidth=1,
                             linestyle=(0, (4, 3)), alpha=0.6)
    ax_top_eig.set_title("Top 3 Hessian eigenvalues", loc="left", fontsize=11)
    ax_top_eig.set_ylabel(r"$\lambda$")
    ax_top_eig.set_ylim(bottom=0)
    ax_top_alpha.set_title("Top 3 learned modes (dashed = target)", loc="left", fontsize=11)
    ax_top_alpha.set_ylabel(r"$\alpha$")
    ax_top_alpha.set_ylim(0, target_alphas[0] + 0.05 * target_alphas[0])
    ax_top_alpha.set_xlabel("Step")
    for ax in (ax_top_eig, ax_top_alpha):
        ax.legend(fontsize=8, frameon=False, loc="lower right")
        style(ax)
    fig2.tight_layout()

    mo_figs = (fig1, fig2)
    return (mo_figs,)


@app.cell
def _(mo, mo_figs):
    mo.vstack([mo.as_html(mo_figs[0]), mo.as_html(mo_figs[1])])
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    # Batch Size

    The batch size of a training regime dictates how many samples are seen by a model before a gradient step is made. Why might we want to vary this? What is the difference between gradient steps at every input versus full visibility of the dataset before any gradients are backpropogated?

    To motivate the answer, consider the approximation of a distribution. You're given a set of samples and you're attempting approximate some probability law over the samples. What is the upper limit of the amount of samples you would need to see before you had perfect confidence in your approximation? You might respond with something effectively pointing towards the idea that more is better. Now flip the question. Suppose you aren't asked for perfect confidence, only enough confidence to decide which way to move next. The first few samples you see tell you a lot. By the hundredth sample, though, you're mostly being told what the ninety-ninth already told you. The uncertainty in your estimate shrinks with the square root of the number of samples you've seen, so to cut it in half you need four times as many. If every sample costs you something, there comes a point where you're paying full price for samples that barely change your mind. You'd be better off taking a step with what you have and letting the next handful of samples correct you if you were wrong.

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

    ### $B_{\text{crit}}$ grows during training

    The noise scale is not a fixed property of the problem. As the loss falls, the full-batch gradient $\lVert G \rVert$ shrinks toward zero. The per-example gradients don't shrink nearly as fast, because individual examples keep disagreeing with each other: label noise, examples the model can't fit, and directions that cancel out only on average. So $\operatorname{tr}(\Sigma)$ stays roughly put while $\lVert G \rVert^2$ collapses, and $B_{\text{noise}}$ climbs. Early in training a small batch is enough to find the downhill direction. Later, when the downhill signal is faint, you need many more samples to hear it over the noise, so larger batches only become worth their cost later in training. This is the reasoning behind batch-size ramps, which start small and grow the batch as training goes on.

    We can measure all of this directly. We generate 1024 examples from a random linear teacher with label noise and train a two-layer linear student on them with full-batch gradient descent. We freeze the student at three points (at the start, and once 90% and 99% of the achievable loss drop is done), and at each one we compute every per-example gradient, so $G$ and $\operatorname{tr}(\Sigma)$ are known exactly. Then, for each batch size, we draw 400 random batches and measure how far $g_B$ lands from $G$. Batches are drawn without replacement from a finite dataset, so the theory line includes the correction factor $(N - B)/(N - 1)$, which matters once $B$ is a sizeable fraction of $N$.
    """)
    return


@app.cell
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


@app.cell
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


if __name__ == "__main__":
    app.run()
