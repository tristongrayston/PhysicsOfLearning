# /// script
# requires-python = ">=3.12"
# dependencies = [
#     "flax>=0.12.12",
#     "jax>=0.12.1",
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

    return (mo,)


@app.cell(hide_code=True)
def _():
    import jax
    jax.config.update("jax_enable_x64", True)   # immediately after importing jax
    import jax.numpy as jnp
    from flax import nnx
    import numpy as np
    import matplotlib.pyplot as plt

    return jax, jnp, nnx, np, plt


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ## Areas of the Weight Space have Particular Solution Biases

    How does a neural network find its solution? Give two networks an identical training regime (the same data, identically shaped models with identical hyperparameters, trained for the same amount of time) and change only the random seed. Why do they still end up at different solutions?

    As it turns out, the initialization determines a great deal about the final solution, including whether the model generalizes at all (Chizat, Oyallon & Bach 2019; Woodworth et al. 2020).
    """)
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ### Large initializations barely move: lazy training

    Suppose you initialize a neural network with $n$ parameters, so that it starts at a point in parameter space $\mathbb{R}^n$. We can represent that initialization as a vector $w_0$ from the origin. What can we say about this vector? Chizat, Oyallon & Bach (2019) scale the model's output by a factor $\alpha$ and prove that when $\alpha$ is large enough, the model undergoes *lazy training*. For positively homogeneous networks (for example ReLU networks without biases), scaling the output by $\alpha$ is the same as scaling the initialization vector, so a large $\alpha$ means a large-magnitude $w_0$$^1$. Lazy training implies two things:

    1. Throughout training, the model stays close to its first-order Taylor expansion around $w_0$, so gradient descent behaves like a kernel method with the tangent kernel fixed at initialization.
    2. The distance the parameters travel from $w_0$ to a minimizer of the empirical risk scales as $1/\alpha$.

    If $\alpha$ is large, training is lazy. Chizat et al. show that a small $\alpha$ breaks laziness, and Woodworth et al. (2020) show for simple models that small initializations instead give *rich* training, where the network learns features. This gives those building neural network systems a general rule for how to begin training.

    Nothing in the theorem requires $w_0$ to be random: a pre-trained model is just another starting point, and fine-tuning is often well described by the same linearization (Malladi et al. 2023). What decides laziness is the model's scale and Jacobian at $w_0$, not how $w_0$ was produced.

    This suggests a tension: small initializations are the most flexible, yet learning grows the weight norm, carrying the network toward the large-norm region where it moves least. If so, the flexibility that makes a first task learnable is spent learning it, the hypothesis taken up in the "Connection to Other Ideas" cell of `Networks_Learn_Coarse_Concepts_First.py`.

    ---
    1. Large $\alpha$ doesn't have to mean large initializations. It can also mean we scale the output by some large $\alpha$. The connection between the two comes from the idea that the neural network is p-homogenious, so we can take a constant scaling factor $\lambda$ from each networks initialization and $\alpha = \lambda^D$ where $D$ is the degree of homogeneity of the neural network. This equals the depth when the activations are positively homogeneous and there are no biases.
    """)
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    #### Experiment: how far do the weights move as $\alpha$ grows?

    We follow the teacher–student setup of Chizat et al. (Sec. 3.1). A teacher, a two-layer ReLU network with 3 hidden neurons, labels points drawn uniformly from the unit sphere in $\mathbb{R}^{100}$. A wider student is trained on those labels as $\alpha h(w)$ by gradient descent on the rescaled loss $F_\alpha(w) = \frac{1}{\alpha^2} R(\alpha h(w))$. Every student starts from the same $w_0$; only $\alpha$ changes.
    """)
    return


@app.cell(hide_code=True)
def _(jax, jnp, nnx):
    class nn(nnx.Module):
        '''
        Two-layer bias-free ReLU student: h(x) = W2 relu(W1 x), trained as alpha * h.

        Knob: alpha (output scale). init_std is held FIXED across all alpha values.

        h is 2-positively homogeneous, so scaling the init by tau equals scaling alpha by tau**2.
        To match the paper, we use alpha instead of tau, and set the
        std init to be 1.: tau-scaled init times an alpha multiplier
        compounds to an effective scale of alpha * tau**2.

        Symmetrized init makes h(x; theta_0) = 0 exactly (Chizat et al. Sec. 3.1;
        Thm 2.2 assumes h(w0) = 0).

        The training loss must be divided by alpha**2 (Chizat et al. eq. 2).
        '''
        def __init__(self, input_dims, h_dims, out_dims, alpha, rngs: nnx.Rngs, init_std=1.0, symmetrize=True):
            if symmetrize:
                assert h_dims % 2 == 0, "symmetrized init needs an even hidden width"

            self.alpha = alpha
            init = jax.nn.initializers.normal(init_std)
            self.layer1 = nnx.Linear(input_dims, h_dims, param_dtype=jnp.float64, use_bias=False, kernel_init=init, rngs=rngs)
            self.layer2 = nnx.Linear(h_dims, out_dims, param_dtype=jnp.float64, use_bias=False, kernel_init=init, rngs=rngs)

            if symmetrize:
                # Pair every hidden neuron with a copy whose output weight is negated,
                # so the two cancel and the network outputs exactly 0 at init.
                half = h_dims // 2
                W1 = self.layer1.kernel[...]  # shape (input_dims, h_dims)
                W2 = self.layer2.kernel[...]  # shape (h_dims, out_dims)
                self.layer1.kernel[...] = W1.at[:, half:].set(W1[:, :half])
                self.layer2.kernel[...] = W2.at[half:, :].set(-W2[:half, :])

        def __call__(self, x):
            return self.alpha * self.layer2(nnx.relu(self.layer1(x)))


    def loss_fn(model, x, y):
        # Chizat et al. eq. (2): F_alpha(w) = (1/alpha^2) * R(alpha * h(w)), R = square loss
        return jnp.mean((model(x) - y) ** 2) / model.alpha ** 2

    return loss_fn, nn


@app.cell(hide_code=True)
def _(jax, jnp, nn, nnx):
    # Build a dataset
    k_teacher, k_train, k_test, k_student = jax.random.split(jax.random.PRNGKey(0), 4)

    def make_teacher(input_dims, rngs, n_neurons=3):
        # 3 hidden neurons, weights normalized so ||a_j b_j|| = 1.
        # Here: unit-norm b_j (columns of W1) and a_j = +/-1 (random sign).
        t = nn(input_dims, n_neurons, 1, alpha=1.0, rngs=rngs, symmetrize=False)
        W1 = t.layer1.kernel[...]
        t.layer1.kernel[...] = W1 / jnp.linalg.norm(W1, axis=0, keepdims=True)
        t.layer2.kernel[...] = jnp.sign(t.layer2.kernel[...])
        return t


    def sample_sphere(key, n, d):
        # n points uniform on the unit sphere in R^d (Chizat et al. Sec. 3.1)
        x = jax.random.normal(key, (n, d))
        return x / jnp.linalg.norm(x, axis=1, keepdims=True)

    input_dims = 100
    n_samples = 1000

    teacher = make_teacher(input_dims, nnx.Rngs(k_teacher))

    X_train = sample_sphere(k_train, n_samples, input_dims)
    Y_train = teacher(X_train)

    X_test = sample_sphere(k_test, n_samples // 10, input_dims)
    Y_test = teacher(X_test)

    # Sanity check: the smallest train-test distance should be far from 0 (no duplicated points)
    _d = jnp.linalg.norm(X_test[:, None, :] - X_train[None, :, :], axis=-1).min(axis=1)
    print(f"train {X_train.shape}, test {X_test.shape}, min train-test distance = {float(_d.min()):.3f}")
    return X_test, X_train, Y_test, Y_train, input_dims, k_student


@app.cell(hide_code=True)
def _(input_dims, jax, jnp, k_student, loss_fn, nn, nnx):
    h_dims = 50

    def run(alpha, n_steps, lr0, X_train, Y_train, X_test, Y_test, eval_every=100):
        # Same student key for every alpha -> identical w0, only alpha differs.
        model = nn(input_dims, h_dims, 1, alpha=alpha, rngs=nnx.Rngs(params=k_student))
        graphdef, w0 = nnx.split(model, nnx.Param)
        lr = lr0 * min(1.0, alpha)  # curvature of F_alpha ~ 1/alpha for small alpha

        def F(w, x, y):
            return loss_fn(nnx.merge(graphdef, w), x, y)

        def test_loss(w):  # unscaled test MSE of alpha*h
            return jnp.mean((nnx.merge(graphdef, w)(X_test) - Y_test) ** 2)

        def block(w, _):
            def step(w, _):
                g = jax.grad(F)(w, X_train, Y_train)
                return jax.tree.map(lambda p, gp: p - lr * gp, w, g), None

            w, _ = jax.lax.scan(step, w, None, length=eval_every)
            return w, test_loss(w)

        wT, test_curve = jax.jit(lambda w: jax.lax.scan(block, w, None, length=n_steps // eval_every))(w0)

        flat = lambda w: jnp.concatenate([p.ravel() for p in jax.tree.leaves(w)])
        disp = jnp.linalg.norm(flat(wT) - flat(w0)) / jnp.linalg.norm(flat(w0))
        train_mse = F(wT, X_train, Y_train) * alpha ** 2  # undo the 1/alpha^2 scaling
        return dict(train=float(train_mse), test_end=float(test_curve[-1]),
                    test_best=float(test_curve.min()), disp=float(disp))

    return (run,)


@app.cell(hide_code=True)
def _(X_test, X_train, Y_test, Y_train, jnp, run):
    n_steps = 50000
    lr0 = 5e-3
    alphas = jnp.logspace(-2, 2, 10)  # alpha = tau^2, tau in [1e-1, 1e1] (Chizat et al. Fig. 1c)
    res = []

    for a in alphas:
        r = run(float(a), n_steps, lr0, X_train, Y_train, X_test, Y_test)
        res.append(r)
        print(f"alpha={float(a):.1e}  train={r['train']:.2e}  test_end={r['test_end']:.3f}  "
              f"test_best={r['test_best']:.3f}  rel_disp={r['disp']:.2e}", flush=True)
    return alphas, res


@app.cell(hide_code=True)
def _(alphas, plt, res):
    _fig, _ax = plt.subplots(1, 3, figsize=(10, 4))
    _ax[0].semilogx(alphas, [r["train"] for r in res], "o-", label="end of training")
    _ax[0].set(xlabel=r"$\alpha$", ylabel="train MSE"); _ax[0].legend()
    _ax[1].semilogx(alphas, [r["test_end"] for r in res], "o-", label="end of training")
    _ax[1].set(xlabel=r"$\alpha$", ylabel="test MSE"); _ax[1].legend()
    _ax[2].loglog(alphas, [r["disp"] for r in res], "o-")
    _ax[2].set(xlabel=r"$\alpha$", ylabel=r"$\|w_T-w_0\|/\|w_0\|$")
    plt.tight_layout()
    _fig
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    The right panel is the theorem's second claim. Once $\alpha \gtrsim 1$, the relative distance travelled $\|w_T - w_0\|/\|w_0\|$ falls as $1/\alpha$ (a slope of $-1$ on the log–log plot), and the training loss reaches the same floor at every large $\alpha$: the network fits the data while its weights stay where they started. Below $\alpha = 1$ the weights travel much further, which is the regime where features can change. In this small teacher–student problem the test error differs only slightly between the two ends of the sweep; the generalization gap between the rich and lazy ends is larger in the settings Chizat et al. study (Fig. 1).

    **A note on the step size.** Gradient descent on $F_\alpha$ is stable only when $\text{lr} < 2/\lambda_{\max}$, where $\lambda_{\max}$ is the largest eigenvalue of the Hessian $\nabla^2 F_\alpha$. Near initialization that Hessian has a term $\frac{1}{\alpha} R'(\alpha h)\,\nabla^2 h$, so its curvature grows like $1/\alpha$ as $\alpha \to 0$, and the step size is scaled by $\min(1, \alpha)$ to keep small-$\alpha$ runs stable. Those runs therefore cover less "time" in the same number of steps, and their higher final training loss in the left panel is an artifact of this shorter effective training, not of small $\alpha$ itself.
    """)
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ### Small initializations align with the task

    Chizat et al.'s result is a statement about large $\alpha$: the parameters only need to travel a distance proportional to $1/\alpha$, so a large enough model never leaves the region where it is effectively linear. Leaving that region is what lets the features change, but the theorem says nothing about what they become; it shows only that small $\alpha$ is not lazy. So what happens in the opposite limit, when $\alpha$ is small enough that the weights start near the origin?

    Saxe, McClelland & Ganguli's (2014, 2019) exact solutions *assume* decoupled initial conditions, in which the weights already line up with the singular modes of the input–output correlation matrix. They argue that a small random initialization quickly reaches such a state, but they do not prove it. In the basis of the data's singular vectors, each weight matrix is then diagonal, the two layers have equal diagonal entries (they are *balanced*), and every off-diagonal entry is zero. That is what decouples the modes, so each one is learned independently, as in `Networks_Learn_Coarse_Concepts_First.py`.

    Atanasov, Bordelon & Pehlevan (2022) study this alignment directly, solving it exactly for deep linear networks trained from small initialization on whitened data and testing it numerically in nonlinear networks. They call it the *silent alignment effect*: while the loss is still on its initial plateau, the network's tangent kernel rotates into alignment with the target and only then grows in scale, so the trained network behaves like kernel regression with its final kernel. With anisotropic (non-whitened) inputs the alignment overlaps with the loss decrease, and this description breaks down.
    """)
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    #### Experiment: silent alignment in a two-layer linear network

    We train $f(x) = a^\top W x$ on a linear target $y = X\beta$ from two initializations: a small one ($\sigma = 10^{-3}$) and a large one ($\sigma = 1.5$), with the same step size. Along the way we track how well two kernels on the training set line up with the target, using the *kernel–target alignment* $A(K) = \frac{y^\top K y}{\|K\|_F \|y\|^2}$, which is 1 when $K \propto y y^\top$:

    - the **feature kernel** $K_\phi = \Phi\Phi^\top$ with $\Phi = X W^\top$, the hidden layer's representation of the inputs;
    - the **tangent kernel** $K_{\text{NTK}} = J J^\top$, where $J$ is the Jacobian of the outputs with respect to all parameters.

    For this network $K_{\text{NTK}} = \|a\|^2 X X^\top + K_\phi$. The first term only changes in scale, so all of the rotation happens in $K_\phi$, and with a scalar output the tangent kernel's alignment tops out at $2/\sqrt{d+3}$ once $W$ has collapsed onto $\beta$.

    Use the switch to replace the whitened inputs with anisotropic ones, whose input directions have variances spread over two orders of magnitude.
    """)
    return


@app.cell(hide_code=True)
def _(mo):
    aniso_switch = mo.ui.switch(label="anisotropic inputs")
    aniso_switch
    return (aniso_switch,)


@app.cell(hide_code=True)
def _(jax, jnp, np):
    sa_d, sa_h, sa_n = 20, 100, 200
    _kx, _kb, _kW, _ka = jax.random.split(jax.random.PRNGKey(1), 4)

    # Whitened inputs: X^T X / n = I exactly
    _U, _, _Vt = jnp.linalg.svd(jax.random.normal(_kx, (sa_n, sa_d)), full_matrices=False)
    sa_X_white = jnp.sqrt(sa_n) * _U @ _Vt
    # Anisotropic inputs: same points, input directions rescaled (mean variance kept at 1)
    _s = jnp.geomspace(1.0, 0.1, sa_d)
    sa_X_aniso = sa_X_white * (_s / jnp.sqrt(jnp.mean(_s ** 2)))
    _beta = jax.random.normal(_kb, (sa_d,))
    sa_beta = _beta / jnp.linalg.norm(_beta)

    # Fixed init directions; sigma only sets their scale
    _W0 = jax.random.normal(_kW, (sa_h, sa_d)) / jnp.sqrt(sa_d)
    _a0 = jax.random.normal(_ka, (sa_h,)) / jnp.sqrt(sa_h)


    def sa_f(p, X):
        return X @ p["W"].T @ p["a"]


    def sa_loss(p, X, y):
        return 0.5 * jnp.mean((sa_f(p, X) - y) ** 2)


    def kernel_alignment(K, y):
        return y @ K @ y / (jnp.linalg.norm(K) * (y @ y))


    def sa_alignments(p, X, y):
        J = jax.jacrev(sa_f)(p, X)
        J = jnp.concatenate([J["W"].reshape(X.shape[0], -1), J["a"]], axis=1)
        Phi = X @ p["W"].T
        return kernel_alignment(J @ J.T, y), kernel_alignment(Phi @ Phi.T, y)


    def sa_train(sigma, X, lr=0.02, n_steps=1000, every=5):
        y = X @ sa_beta
        p0 = {"W": sigma * _W0, "a": sigma * _a0}

        def block(p, _):
            def step(p, _):
                g = jax.grad(sa_loss)(p, X, y)
                return jax.tree.map(lambda q, gq: q - lr * gq, p, g), None

            p, _ = jax.lax.scan(step, p, None, length=every)
            return p, (sa_loss(p, X, y),) + sa_alignments(p, X, y)

        _, (L, A_ntk, A_feat) = jax.jit(
            lambda p: jax.lax.scan(block, p, None, length=n_steps // every))(p0)
        l0 = sa_loss(p0, X, y)
        a0_ntk, a0_feat = sa_alignments(p0, X, y)
        return dict(step=np.arange(n_steps // every + 1) * every,
                    loss=np.asarray(jnp.concatenate([l0[None], L]) / l0),
                    ntk=np.asarray(jnp.concatenate([a0_ntk[None], A_ntk])),
                    feat=np.asarray(jnp.concatenate([a0_feat[None], A_feat])))

    return sa_X_aniso, sa_X_white, sa_train


@app.cell(hide_code=True)
def _(aniso_switch, np, plt, sa_X_aniso, sa_X_white, sa_train):
    _X = sa_X_aniso if aniso_switch.value else sa_X_white
    _runs = {r"small init ($\sigma=10^{-3}$)": sa_train(1e-3, _X),
             r"large init ($\sigma=1.5$)": sa_train(1.5, _X)}

    _small = next(iter(_runs.values()))
    _t_align = _small["step"][np.argmax(_small["feat"] > 0.9)]
    _t_loss = _small["step"][np.argmax(_small["loss"] < 0.5)]

    _fig, _ax = plt.subplots(1, 2, figsize=(10, 4))
    for (_name, _r), _c in zip(_runs.items(), ["C0", "C1"]):
        _ax[0].plot(_r["step"], _r["loss"], color=_c, label=_name)
        _ax[1].plot(_r["step"], _r["feat"], color=_c, label=f"{_name}: feature kernel")
        _ax[1].plot(_r["step"], _r["ntk"], color=_c, ls="--", label=f"{_name}: tangent kernel")
    for _a in _ax:
        _a.axvline(_t_align, color="gray", ls=":", lw=1)
    _ax[0].set(xlabel="step", ylabel="loss / initial loss",
               title=f"small init: features aligned (A>0.9) at step {_t_align}, loss halved at {_t_loss}")
    _ax[1].set(xlabel="step", ylabel="kernel–target alignment", ylim=(0, 1.05))
    _ax[0].legend(); _ax[1].legend(fontsize=8)
    _ax[0].title.set_fontsize(9)
    plt.tight_layout()
    _fig
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    With whitened inputs, the small-initialization network's feature kernel goes from its initial alignment ($\approx 1/\sqrt{d}$) to almost 1 while the loss has barely moved (dotted line). Only after that does the loss fall. The network first decides *which* direction to use and only then grows along it. The large-initialization network fits the target almost at once, but neither of its kernels moves: it solves the task with the features it started with, as in the lazy experiment above.

    With anisotropic inputs, the small-initialization network learns the high-variance directions of $\beta$ first, and much of the loss is gone before the features finish aligning. The alignment is no longer silent, and the trained network is no longer described by a single final kernel.
    """)
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ### Criticality: the variance of the initialization

    Criticality is a property of the initialization's variance: for weights with variance $\sigma_w^2/n$ and biases with variance $\sigma_b^2$, a critical line separates two phases of how signals move through a deep network (Poole et al. 2016; Schoenholz et al. 2017). In the ordered phase the network pulls distinct inputs together until deep layers cannot tell them apart; in the chaotic phase it pushes nearby inputs apart until their representations decorrelate. At criticality neither happens, and the similarity between inputs is preserved with depth.

    The phase is set by $\sigma_w^2$, $\sigma_b^2$ and the activation. But the exact bounds of what criticality is acceptable is a function of depth. Consider that in the infinite depth limit, the divergence in input covariance magnifies infinitely. This implies that criticality is required for the model to distinguish inputs in a reasonable way. That said, people rarely work with infinite depth models. The divergence of two similar inputs with two or three layers is minimal, so the exact distance to criticality is loosened.

    The older view, from Schoenholz et al. (2017), was that deep networks must start near criticality to train at all, because networks deeper than a few $\xi$ get no useful gradient signal. Recent work has given strategies that loosen this constraint. Doshi, He & Gromov (2023) show that residual connections combined with LayerNorm make a network critical for any initialization, so criticality comes from the architecture instead of from tuning $\sigma_w$.
    """)
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    #### Experiment: signal propagation in a deep tanh network at initialization

    We demonstrate this idea of criticality by drawing random 60-layer tanh network of width 1000, with weights $W_{ij} \sim \mathcal{N}(0, \sigma_w^2/n)$ and biases $b_i \sim \mathcal{N}(0, \sigma_b^2)$, $\sigma_b^2 = 0.05$, and push inputs through it. We don't train these networks, instead we're looking for the evidence of the ordered and chaotic regimes.

    Mean-field theory (Poole et al. 2016) predicts the phase from a single number. Each layer's pre-activations settle to a fixed variance $q^*$, and a small perturbation of the input is multiplied on average by

    $$\chi_1 = \sigma_w^2\, \mathbb{E}_{z\sim\mathcal{N}(0,1)}\!\left[\phi'\!\left(\sqrt{q^*}\, z\right)^2\right]$$

    per layer. $\chi_1 < 1$ is ordered, $\chi_1 > 1$ is chaotic, and $\chi_1 = 1$ is critical; perturbations scale as $\chi_1^{\ell} = e^{\mp \ell/\xi}$ with $\xi = 1/|\ln \chi_1|$. We compute $q^*$ and $\chi_1$ by Gauss–Hermite quadrature, solve $\chi_1 = 1$ for the critical $\sigma_w^2$, and compare one network from each phase.
    """)
    return


@app.cell(hide_code=True)
def _(np):
    crit_sb2 = 0.05
    _z, _wq = np.polynomial.hermite_e.hermegauss(101)  # nodes/weights for E over N(0, 1)
    _wq = _wq / _wq.sum()


    def crit_qstar(sw2, n_iter=1000):
        # fixed point of the variance map q -> sw2 * E[tanh(sqrt(q) z)^2] + sb2
        q = 1.0
        for _ in range(n_iter):
            q = sw2 * np.sum(_wq * np.tanh(np.sqrt(q) * _z) ** 2) + crit_sb2
        return q


    def crit_chi1(sw2):
        # tanh'(x)^2 = sech(x)^4
        return sw2 * np.sum(_wq / np.cosh(np.sqrt(crit_qstar(sw2)) * _z) ** 4)


    _lo, _hi = 0.5, 4.0  # chi1 increases with sw2: bisect for chi1 = 1
    for _ in range(60):
        _mid = 0.5 * (_lo + _hi)
        _lo, _hi = (_mid, _hi) if crit_chi1(_mid) < 1 else (_lo, _mid)
    crit_sw2_c = 0.5 * (_lo + _hi)
    print(f"critical sigma_w^2 at sigma_b^2 = {crit_sb2}: {crit_sw2_c:.3f}")
    return crit_chi1, crit_sb2, crit_sw2_c


@app.cell(hide_code=True)
def _(crit_chi1, crit_sb2, crit_sw2_c, jax, jnp, np, plt):
    _N, _L = 1000, 60


    def crit_forward(key, sw2, x):
        # returns the pre-activations h^1 ... h^L; the same key gives the same network
        def layer(x_in, k):
            k1, k2 = jax.random.split(k)
            W = jax.random.normal(k1, (_N, _N)) * jnp.sqrt(sw2 / _N)
            b = jax.random.normal(k2, (_N,)) * jnp.sqrt(crit_sb2)
            h = W @ x_in + b
            return jnp.tanh(h), h

        _, hs = jax.lax.scan(layer, x, jax.random.split(key, _L))
        return hs

    _fwd = jax.jit(crit_forward)
    _key = jax.random.PRNGKey(0)

    # Two orthogonal inputs with per-coordinate variance 1, mixed to set the starting correlation c0
    _u = jax.random.normal(jax.random.PRNGKey(1), (_N,))
    _v = jax.random.normal(jax.random.PRNGKey(2), (_N,))
    _v = _v - (_v @ _u) / (_u @ _u) * _u
    _u = _u / jnp.linalg.norm(_u) * jnp.sqrt(_N)
    _v = _v / jnp.linalg.norm(_v) * jnp.sqrt(_N)

    _phases = {"ordered": 1.0, "critical": crit_sw2_c, "chaotic": 3.0}
    _layers = np.arange(1, _L + 1)
    _fig, _ax = plt.subplots(1, 2, figsize=(11, 4))
    for (_name, _sw2), _col in zip(_phases.items(), ["C0", "C2", "C3"]):
        _chi = crit_chi1(_sw2)
        _xi = np.inf if np.isclose(_chi, 1) else 1 / abs(np.log(_chi))
        _label = rf"{_name}: $\sigma_w^2$={_sw2:.2f}, $\chi_1$={_chi:.2f}, $\xi$={_xi:.1f}"
        _hu = _fwd(_key, _sw2, _u)
        for _c0, _alpha in zip([0.2, 0.6, 0.9], [0.4, 0.7, 1.0]):
            _hx = _fwd(_key, _sw2, _c0 * _u + np.sqrt(1 - _c0 ** 2) * _v)
            _corr = jnp.sum(_hu * _hx, 1) / (jnp.linalg.norm(_hu, axis=1) * jnp.linalg.norm(_hx, axis=1))
            _ax[0].plot(_layers, _corr, color=_col, alpha=_alpha,
                        label=_label if _c0 == 0.9 else None)
        # Forward-mode derivative: how a small input perturbation along v grows with depth
        _, _dh = jax.jvp(lambda x: _fwd(_key, _sw2, x), (_u,), (_v,))
        _ax[1].semilogy(_layers, jnp.sum(_dh ** 2, 1) / jnp.sum(_v ** 2), color=_col, label=_label)

    _ax[0].set(xlabel="layer", ylabel="correlation between the two inputs",
               title="three starting correlations per phase (0.2, 0.6, 0.9)")
    _ax[1].set(xlabel="layer", ylabel=r"$\|\delta h^\ell\|^2 / \|\delta x\|^2$",
               title="growth of a small input perturbation")
    _ax[0].title.set_fontsize(10); _ax[1].title.set_fontsize(10)
    _ax[0].legend(fontsize=8); _ax[1].legend(fontsize=8)
    plt.tight_layout()
    _fig
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    In the ordered network every pair of inputs is driven to correlation 1 within about twenty layers, and a perturbation of the input shrinks exponentially: by layer 60 the network cannot tell the inputs apart, and the backpropagated gradient vanishes in the same way. In the chaotic network every pair is driven to the same low correlation $c^* < 1$, so inputs that started out similar end up as different as unrelated ones, and perturbations grow exponentially. At criticality the perturbation stays $O(1)$ through all 60 layers and the correlations drift toward 1 only slowly (as a power law rather than exponentially), so the network still keeps track of how the inputs relate at depth 60. The phase is set by $\sigma_w^2$ alone; depth only decides how far the exponential has run.
    """)
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ## Physics Analogies

    #### Neural networks at initialization as quantum field theory (optional: assumes graduate physics)

    *In plain terms:* a very wide random network outputs a bell-curve (Gaussian) spread of functions, which physicists call a "free" theory because nothing interacts. Finite width adds small interactions between units, and physicists already have tools for computing such corrections.

    At infinite width a randomly initialized network is a Gaussian process, which is a free field theory, and finite width adds non-Gaussian corrections that act like interactions and can be computed with Feynman diagrams ([Halverson, Maiti & Stoner 2021](https://doi.org/10.1088/2632-2153/abeca3)). This is the same free-versus-interacting picture used for the linear network in `Networks_Learn_Coarse_Concepts_First.py`.

    #### Switching between rich and lazy as a conservation law (Noether's theorem)

    Under gradient flow every continuous symmetry of the loss gives a conserved quantity, as in Noether's theorem (Kunin et al. 2021); the rescaling symmetry of a two-layer network conserves the imbalance $W_1 W_1^\top - W_2^\top W_2$. Kunin et al. (2024) show that this conserved imbalance, fixed at initialization, decides how quickly a network enters the rich regime, so the choice between rich and lazy is set by a conservation law.

    #### Criticality and ferromagnets

    The ordered-to-chaotic transition behaves like a magnetic phase transition, with the weight variance playing the role of temperature and the correlation length $\xi$ diverging at the critical point. Roberts, Yaida & Hanin (2022) make this precise, introducing criticality for deep linear networks in Ch. 3 and sorting activations into universality classes with shared critical exponents in Ch. 5.
    """)
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ## Glossary
    - **Lazy training:** training in which the parameters barely move from initialization, so the network behaves like its linearization around $w_0$, a kernel method with a fixed kernel.
    - **Rich training:** training from small initial weights in which the network substantially changes its internal features, rather than acting like a fixed-feature kernel method.
    - **Generalization:** how well a model performs on new data from the same distribution, rather than on the examples it was trained on.
    - **Parameter space (weight space):** the space of all possible weight settings of a network, where each point is one model and training traces a path through it.
    - **Empirical Risk Minimization (ERM):** training a model by minimizing its average loss on the training set, used as a stand-in for the true loss over the whole data distribution.
    - **Population loss:** the expected loss over the whole data distribution, which ERM approximates using a finite training set.
    - **Feature learning:** a change, during training, in the internal representation a network computes from its inputs, as opposed to only reweighting fixed features.
    - **Kernel / neural tangent kernel (NTK):** a kernel measures the similarity between pairs of inputs; the NTK $\Theta(x, x') = \nabla_w f(x) \cdot \nabla_w f(x')$ measures how a gradient step on one input changes the output on another.
    - **Balanced weights:** layer weights with $W_1 W_1^\top = W_2^\top W_2$, so each mode is shared equally between the two layers.
    - **Kernel–target alignment:** $A(K) = y^\top K y / (\|K\|_F \|y\|^2)$, the cosine similarity between a kernel matrix and the ideal kernel $y y^\top$; it equals 1 when the kernel only sees the direction of the target.
    - **Silent alignment:** the rotation of the tangent kernel toward the task during the initial loss plateau, before the kernel grows and the loss drops.
    - **Whitened inputs:** inputs that vary by the same amount in every direction, with no correlation between directions ($X^\top X / n = I$), so the data cloud is a round ball. Gradient descent then learns every direction of the target at the same speed.
    - **Anisotropic inputs:** inputs that vary much more along some directions than others, so the data cloud is a stretched ellipsoid rather than a ball. Gradient descent learns the high-variance directions first, so the loss starts falling while the network is still aligning with the low-variance ones.
    - **Criticality (edge of chaos):** the initialization variance at the boundary between the ordered and chaotic phases, where signals neither collapse nor blow up with depth.
    - **Ordered and chaotic phases:** in the ordered phase, deep layers map distinct inputs to nearly the same representation; in the chaotic phase, nearby inputs end up decorrelated.
    - **Depth scale $\xi$:** the number of layers over which a signal about input differences survives off criticality; it diverges at criticality.
    """)
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ## References
    - Chizat, Oyallon & Bach (2019). On lazy training in differentiable programming. *NeurIPS*.
    - Woodworth et al. (2020). Kernel and rich regimes in overparametrized models. *COLT*.
    - Malladi, Wettig, Yu, Chen & Arora (2023). A kernel-based view of language model fine-tuning. *ICML*.
    - Saxe, McClelland & Ganguli (2014). Exact solutions to the nonlinear dynamics of learning in deep linear neural networks. *ICLR*.
    - Saxe, McClelland & Ganguli (2019). A mathematical theory of semantic development in deep neural networks. *PNAS*.
    - Atanasov, Bordelon & Pehlevan (2022). Neural networks as kernel learners: The silent alignment effect. *ICLR*.
    - Poole, Lahiri, Raghu, Sohl-Dickstein & Ganguli (2016). Exponential expressivity in deep neural networks through transient chaos. *NeurIPS*.
    - Schoenholz, Gilmer, Ganguli & Sohl-Dickstein (2017). Deep information propagation. *ICLR*.
    - Doshi, He & Gromov (2023). Critical initialization of wide and deep neural networks using partial Jacobians: General theory and applications. *NeurIPS*.
    - Halverson, Maiti & Stoner (2021). [Neural networks and quantum field theory](https://doi.org/10.1088/2632-2153/abeca3). *Machine Learning: Science and Technology*.
    - Kunin, Sagastuy-Brena, Ganguli, Yamins & Tanaka (2021). Neural mechanics: Symmetry and broken conservation laws in deep learning dynamics. *ICLR*.
    - Kunin, Raventós, Dominé, Chen, Klindt, Saxe & Ganguli (2024). Get rich quick: exact solutions reveal how unbalanced initializations promote rapid feature learning. *NeurIPS*.
    - Roberts, Yaida & Hanin (2022). *The Principles of Deep Learning Theory*. Cambridge University Press.
    """)
    return


if __name__ == "__main__":
    app.run()
