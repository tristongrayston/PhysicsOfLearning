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

    $$w_{t+1} = w_t + \eta \triangledown L(w_t)$$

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
def _():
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
    ## Batch Size

    [What does batch size actually control? Two budgets you can spend: optimizer steps $S$ and training samples $E = B \cdot S$]

    [Small batch: minimize samples seen. Every example pulls its weight, but you take many noisy steps]

    [Large batch: minimize steps taken. Each step is a cleaner gradient estimate, but you burn through more data per unit of progress]

    [You can't minimize both at once, so batch size picks a point on a tradeoff curve]

    ### The steps / samples tradeoff

    [McCandlish et al. (2018), *An Empirical Model of Large-Batch Training*: to reach a fixed loss,]

    $$\left(\frac{S}{S_{\min}} - 1\right)\left(\frac{E}{E_{\min}} - 1\right) = 1$$

    [$S_{\min}$: fewest steps possible (infinite batch limit). $E_{\min}$: fewest samples possible (batch size → 1 limit)]

    [Hyperbola: pushing one toward its minimum blows up the other]

    ### Critical batch size

    [The knee of the curve: $B_{\text{crit}} \approx E_{\min} / S_{\min}$]

    [$B \ll B_{\text{crit}}$: perfect scaling regime. Doubling $B$ halves steps at ~no extra data cost]

    [$B \gg B_{\text{crit}}$: diminishing returns. Doubling $B$ ~doubles data cost, barely reduces steps]

    [Predicted by the gradient noise scale: $B_{\text{noise}} = \frac{\operatorname{tr}(\Sigma)}{|G|^2}$ (noise in per-example gradients vs. signal in the true gradient)]

    [$B_{\text{crit}}$ grows during training: as loss falls, signal $|G|$ shrinks relative to noise, so larger batches become useful later]

    ### Batch size and learning rate are entangled

    [SGD as noisy gradient descent: noise "temperature" scales like $\eta / B$]

    [Linear scaling rule (Goyal et al., 2017): scale $\eta$ with $B$ to keep the dynamics roughly fixed... until it breaks above $B_{\text{crit}}$]

    [Connection back to Edge of Stability: smaller batches / higher noise bias toward flatter regions; large-batch training sits closer to full-batch GD, where EoS is cleanest]

    [Question: is batch size a "science" hyperparameter or just a compute/wall-clock knob? Within the perfect scaling regime, mostly the latter]

    ### Experiment idea

    [Sweep $B$, record steps-to-target-loss and samples-to-target-loss, fit the hyperbola, read off $B_{\text{crit}}$]
    """)
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
 
    """)
    return


if __name__ == "__main__":
    app.run()
