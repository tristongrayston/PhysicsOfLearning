import marimo

__generated_with = "0.24.2"
app = marimo.App(width="medium")


@app.cell
def _():
    import marimo as mo

    return (mo,)


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    # Introduction / Reading Guide

    It's often a useful tool in quantitative sciences to consider what happens when we push things towards their natural limit. Physicists use this all the time, for example, to derive useful insights about pressure
    . How might we apply that analytical tool to learning with neural networks? As in, if can we analyze the behaviour of neural networks if we consider some of its attributes at scale?

    In this blog post, we cover the basic ideas of lazy learning, rich/feature learning and the mean field perspectives on learning. This is by no means an exahustive list on learning limits.

    # Core Ideas
    """)
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ## Rich / Lazy Training Dynamics

    [What is lazy training]

    How different are a models weights from the point that is starts learning to the point that it stops, given that you have some guarentee that the model is atleast performing well on the training set? You might have some intuition that if the model is learning anything at all, it would have to be considerably different from these two points in time. It turns out, this is not nessessarily the case.

    Lazy training is the term used for when a model...
    1. has weights that do not move far from initialization.
    2. has weights that update in a similar fashion to its linearized model.

    Here, we define linearized model to be the first order taylor series expansion around the initialization.

    [How does it compare to Rich training?]


    In other words, it is the phenomena that occurs when your model's weights stay confined within some small region. This occurs despite training loss decreasing.



    [When does it come about (i.e. what limit)]
    """)
    return


app._unparsable_cell(
    r"""
    import jax
    import jax.numpy as jnp
    from flax import nnx
    import optax
    jax.config.update("jax_enable_x64", True)   # immediately after importing jax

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
        def __init__(self, input_dims, h_dims, out_dims, alpha, rngs: nnx.Rngs, init_std=1.0, symmetrize = True):
            if symmetrize == True:
                assert h_dims % 2 == 0, "symmetrized init needs an even hidden width"
            
            self.alpha = alpha
            init = jax.nn.initializers.normal(init_std)
            self.layer1 = nnx.Linear(input_dims, h_dims, param_dtype=jnp.float64, use_bias=False, kernel_init=init, rngs=rngs)
            self.layer2 = nnx.Linear(h_dims, out_dims, param_dtype=jnp.float64, use_bias=False, kernel_init=init, rngs=rngs)
 
            if symmetrize == True:
                half = h_dims // 2
                W1 = self.layer1.kernel[...]  # shape (input_dims, h_dims)
                W2 = self.layer2.kernel[...]  # shape (h_dims, out_dims)
                self.layer1.kernel[...] = W1.at[:, half:].set(W1[:, :half]) # Symmetrized Kernel, why is this nessessary?
                self.layer2.kernel[...] = W2.at[half:, :].set(-W2[:half, :])
 
        def __call__(self, x):
            return self.alpha * self.layer2(nnx.relu(self.layer1(x)))
 
 
    def loss_fn(model, x, y):
        # Chizat et al. eq. (2): F_alpha(w) = (1/alpha^2) * R(alpha * h(w)), R = square loss
        return jnp.mean((model(x) - y) ** 2) / model.alpha ** 2

     def F(w, x, y):
            return loss_fn(nnx.merge(graphdef, w), x, y)

    def test_loss(w, X_test, Y_test):  # unscaled test MSE of alpha*h
            return jnp.mean((nnx.merge(graphdef, w)(X_test) - Y_test) ** 2)
    """,
    name="_"
)


@app.cell
def _(jnp, nnx):
    @nnx.jit 
    def train_step(model, optimizer, X, Y):
        def loss_fn(m):
            return 0.5 * jnp.mean(jnp.sum((Y - m(X)) ** 2, axis=-1))
        loss, grads = nnx.value_and_grad(loss_fn)(model)
        optimizer.update(model, grads)
        return loss 

    return


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    We note that gradient descent is known to be unstable when $lr > \frac{2}{\sigma_{max}}$ where $\sigma_{max}$ is the largest eigenvalue of the hessian of the loss, where the hessian $H$ is defined as
    $$H = J(\nabla F_W(x))^T$$

    So the jacobian of the gradient can be decomposed via SVD, the largest singular value must be larger than the step size in order to see descent (Ref 3).

    You'll see later that it seems like larger alphas correspond to higher training loss. This doesn't seem to be the case in general, and instead is an artifact of alpha < 1.
    """)
    return


@app.cell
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

    X_test = sample_sphere(k_test, n_samples//10, input_dims)
    Y_test = teacher(X_test)


    # We test if the train and test sets are unique 
    _n = min(X_train.shape[0], X_test.shape[0])
    print(X_train.shape, X_test.shape)
    print(jnp.allclose(X_test[:_n], X_train[:_n]))   # True means the test rows duplicate the first train rows
    _d = jnp.linalg.norm(X_test[:, None, :] - X_train[None, :, :], axis=-1).min(axis=1)
    print(float(_d.min()), float(_d.mean()))        # near 0 means test points duplicate train points
    return X_test, X_train, Y_test, Y_train, input_dims, k_student


@app.cell
def _(F, input_dims, jax, jnp, k_student, nn, nnx, test_loss):
    h_dims = 50

    def run(alpha, n_steps, lr0, X_train, Y_train, X_test, Y_test, eval_every=100):
        # Same student key for every alpha -> identical w0, only alpha differs.
        model = nn(input_dims, h_dims, 1, alpha=alpha, rngs=nnx.Rngs(params=k_student))
        graphdef, w0 = nnx.split(model, nnx.Param)
        lr = lr0 * min(1.0, alpha)  # Flag 3: curvature of F_alpha ~ 1/alpha for small alpha
 
        def block(w, _):
            def step(w, _):
                g = jax.grad(F)(w, X_train, Y_train)
                return jax.tree.map(lambda p, gp: p - lr * gp, w, g), None
            
            w, _ = jax.lax.scan(step, w, None, length=eval_every)
            return w, test_loss(w, X_test, Y_test)
 
        wT, test_curve = jax.jit(lambda w: jax.lax.scan(block, w, None, length=n_steps // eval_every))(w0)
 
        flat = lambda w: jnp.concatenate([p.ravel() for p in jax.tree.leaves(w)])
        disp = jnp.linalg.norm(flat(wT) - flat(w0)) / jnp.linalg.norm(flat(w0))
        train_mse = F(wT, X_train, Y_train) * alpha ** 2 # rescaling alpha loss  
        return dict(train=float(train_mse), test_end=float(test_curve[-1]),
                    test_best=float(test_curve.min()), disp=float(disp))

    return (run,)


@app.cell
def _(X_test, X_train, Y_test, Y_train, jnp, run):
    # Right so how do we test this? 
    # What would we want to see? 

    n_steps = 50000
    lr0 =  5e-3
    alphas = jnp.logspace(-2, 2, 10)  # alpha = tau^2, tau in [1e-2, 1e1] (Fig. 1c)
    res = []

    for a in alphas:
        r = run(float(a), n_steps, lr0, X_train, Y_train, X_test, Y_test)
        res.append(r)
        print(f"alpha={float(a):.1e}  train={r['train']:.2e}  test_end={r['test_end']:.3f}  "
              f"test_best={r['test_best']:.3f}  rel_disp={r['disp']:.2e}", flush=True)

    return alphas, res


@app.cell
def _(alphas, res):
    import matplotlib.pyplot as plt
    fig, ax = plt.subplots(1, 3, figsize=(10, 4))
    ax[0].semilogx(alphas, [r["train"] for r in res], "o-", label="end of training")
    ax[0].set(xlabel=r"$\alpha$", ylabel="train MSE"); ax[0].legend()
    ax[1].semilogx(alphas, [r["test_end"] for r in res], "o-", label="end of training")
    ax[1].set(xlabel=r"$\alpha$", ylabel="test MSE"); ax[1].legend()
    ax[2].loglog(alphas, [r["disp"] for r in res], "o-")
    ax[2].set(xlabel=r"$\alpha$", ylabel=r"$\|w_T-w_0\|/\|w_0\|$")
    plt.tight_layout()
    plt.show()

    return


@app.cell
def _():
    return


@app.cell
def _(mo):
    mo.md(r"""
    [What are the positives +]

    [What are the negatives -]
    """)
    return


@app.cell
def _(mo):
    mo.md(r"""
    ### Mean Field Dynamics

    The first guess of what you might do with this idea is scaling the width and the depth.

    [insert image of 2 layer neural network with arrows at it's depth pointing outwards]
    """)
    return


@app.cell(hide_code=True)
def _(jax, jnp, loss_fn, nn, nnx):
    def mf_alpha(m, scaling):
        # Chizat et al. Sec. 1.2 / Fig. 2(a): alpha(m) = 1/m (mean-field) vs 1/sqrt(m) (lazy as m grows)
        return 1.0 / m if scaling == "1/m" else 1.0 / m ** 0.5
 
 
    def mf_neurons(w):
        # theta_j = (b_j, a_j) as rows: (m, d+1)
        return jnp.concatenate([w["layer1"]["kernel"][...].T, w["layer2"]["kernel"][...]], axis=1)
 
 
    def mf_w2_ub(w, w0):
        # identity-coupling upper bound on W2(mu_t, mu_0), mu = (1/m) sum_j delta_{theta_j}
        return jnp.sqrt(jnp.mean(jnp.sum((mf_neurons(w) - mf_neurons(w0)) ** 2, axis=1)))


    def mf_run(m, scaling, key, n_steps, eta, x_tr, y_tr, x_te, y_te,
               symmetrize=False, init_std=1.0, eval_every=200, record_every=None):
        model = nn(x_tr.shape[1], m, 1, alpha=mf_alpha(m, scaling), rngs=nnx.Rngs(params=key),
                   init_std=init_std, symmetrize=symmetrize)
        graphdef, w0 = nnx.split(model, nnx.Param)
        # loss_fn carries 1/alpha^2 -> per-neuron step is O(eta/(m*alpha)); eta/m keeps it O(1) at alpha=1/m
        lr = eta / m
 
        def step(w, _):
            g = jax.grad(lambda _w: loss_fn(nnx.merge(graphdef, _w), x_tr, y_tr))(w)
            return jax.tree.map(lambda p, gp: p - lr * gp, w, g), None
 
        def block(w, _):
            w, _ = jax.lax.scan(step, w, None, length=eval_every)
            te = jnp.mean((nnx.merge(graphdef, w)(x_te) - y_te) ** 2)
            return w, (te, mf_w2_ub(w, w0), mf_neurons(w))
 
        wT, (te, w2, traj) = jax.jit(
            lambda w: jax.lax.scan(block, w, None, length=n_steps // eval_every))(w0)
        tr = float(jnp.mean((nnx.merge(graphdef, wT)(x_tr) - y_tr) ** 2))
        traj = jnp.concatenate([mf_neurons(w0)[None], traj])  # (T+1, m, d+1)
        return dict(train=tr, test_end=float(te[-1]), test_best=float(te.min()),
                    w2=float(w2[-1]), w2_curve=w2, traj=traj)


    return


@app.cell(hide_code=True)
def _(mo):
    import numpy as np
    import plotly.graph_objects as go
    from plotly.subplots import make_subplots
    from scipy.optimize import linprog
    from scipy import sparse

    N_slider = mo.ui.slider(10, 30, step=2, value=20, label="grid size N (N×N)")
    N_slider
    return N_slider, go, linprog, make_subplots, np, sparse


@app.cell(hide_code=True)
def _(N_slider, np):
    N = N_slider.value
    lim = 3.0
    xs = np.linspace(-lim, lim, N)
    X, Y = np.meshgrid(xs, xs)
    pts = np.column_stack([X.ravel(), Y.ravel()])

    def gauss2d(mx, my, sx, sy):
        return np.exp(-0.5 * (((X - mx) / sx) ** 2 + ((Y - my) / sy) ** 2))

    P0 = gauss2d(-1.5, -1.5, 0.6, 0.6)
    P0 = P0 / P0.sum()
    P1 = 0.6 * gauss2d(1.5, 1.2, 0.5, 0.5) + 0.4 * gauss2d(1.2, -1.8, 0.7, 0.4)
    P1 = P1 / P1.sum()
    return N, P0, P1, X, Y, lim, pts


@app.cell
def _(P0, P1, linprog, np, pts, sparse):
    def ot_plan(a, b, C):
        n, m = len(a), len(b)
        assert C.shape == (n, m), f"C shape {C.shape} != ({n}, {m})"
        assert abs(a.sum() - b.sum()) < 1e-9, f"mass mismatch: {a.sum()} vs {b.sum()}"
        A_eq = sparse.vstack([
            sparse.kron(sparse.eye(n), np.ones((1, m))),
            sparse.kron(np.ones((1, n)), sparse.eye(m)),
        ]).tocsr()[:-1]                          # drop one redundant constraint (rank n+m-1)
        b_eq = np.concatenate([a, b])[:-1]
        res = linprog(C.ravel(), A_eq=A_eq, b_eq=b_eq, bounds=(0, None), method="highs")
        if res.status != 0:
            raise RuntimeError(f"linprog status {res.status}: {res.message}")
        return res.x.reshape(n, m)

    _a, _b = P0.ravel(), P1.ravel()
    _ia = np.flatnonzero(_a > 1e-10 * _a.max())
    _ib = np.flatnonzero(_b > 1e-10 * _b.max())
    a_1 = _a[_ia] / _a[_ia].sum()
    b_1 = _b[_ib] / _b[_ib].sum()
    src, dst = pts[_ia], pts[_ib]
    C = ((src[:, None, :] - dst[None, :, :]) ** 2).sum(-1)
    G = ot_plan(a_1, b_1, C)
    W2 = np.sqrt((G * C).sum())
    _ii, _jj = np.nonzero(G > 1e-12)
    mass = G[_ii, _jj]
    x_from, x_to = src[_ii], dst[_jj]
    return W2, mass, x_from, x_to


@app.cell
def _(mo):
    get_t, set_t = mo.state(0.0)
    step_n = mo.ui.number(start=1, stop=20, step=1, value=2, label="step (× 0.01)")
    autoplay = mo.ui.refresh(options=[0.1, 0.2, 0.5, 1.0], label="autoplay interval (s)")
    mo.hstack([autoplay, step_n], justify="start")
    return autoplay, get_t, set_t, step_n


@app.cell
def _(get_t, mo, set_t):
    t_slider = mo.ui.slider(0, 1, step=0.01, value=get_t(), label="t",
                            full_width=True, on_change=set_t)
    t_slider

    return (t_slider,)


@app.cell
def _(autoplay, get_t, set_t, step_n):
    if autoplay.value:
        _nxt = round(get_t() + 0.01 * step_n.value, 2)
        set_t(0.0 if _nxt > 1 else _nxt)
    return


@app.cell(hide_code=True)
def _(
    N,
    P0,
    P1,
    W2,
    X,
    Y,
    go,
    lim,
    make_subplots,
    mass,
    np,
    t_slider,
    x_from,
    x_to,
):
    _t = t_slider.value
    _p = (1 - _t) * x_from + _t * x_to          # each mass packet moves on a straight line
    _h = 2 * lim / (N - 1)
    _f = (_p + lim) / _h
    _i0 = np.floor(_f).astype(int)
    _d = _f - _i0
    Pt = np.zeros((N, N))
    for _ox in (0, 1):                           # bilinear deposit back onto grid
        for _oy in (0, 1):
            _wx = _d[:, 0] if _ox else 1 - _d[:, 0]
            _wy = _d[:, 1] if _oy else 1 - _d[:, 1]
            _ix = np.clip(_i0[:, 0] + _ox, 0, N - 1)
            _iy = np.clip(_i0[:, 1] + _oy, 0, N - 1)
            np.add.at(Pt, (_iy, _ix), mass * _wx * _wy)

    _ts = np.linspace(0, 1, 101)
    fig1 = make_subplots(rows=1, cols=2, specs=[[{"type": "surface"}, {"type": "xy"}]],
                        subplot_titles=(f"P_t at t = {_t:.2f}", "W₂ along the geodesic"))
    fig1.add_trace(go.Surface(x=X, y=Y, z=Pt, colorscale="Viridis", showscale=False,
                             cmin=0, cmax=max(P0.max(), P1.max())), 1, 1)
    fig1.add_trace(go.Scatter(x=_ts, y=_ts * W2, name="W₂(P₀, P_t)"), 1, 2)
    fig1.add_trace(go.Scatter(x=_ts, y=(1 - _ts) * W2, name="W₂(P_t, P₁)"), 1, 2)
    fig1.add_trace(go.Scatter(x=[_t, _t], y=[_t * W2, (1 - _t) * W2], mode="markers",
                             marker=dict(size=10, color="red"), name="current t"), 1, 2)
    fig1.update_scenes(zaxis_range=[0, 1.1 * max(P0.max(), P1.max())],
                      xaxis_title="x", yaxis_title="y", zaxis_title="p")
    fig1.update_xaxes(title_text="t", row=1, col=2)
    fig1.update_layout(height=550, margin=dict(l=0, r=0, t=40, b=0))
    fig1
    return


@app.cell
def _(mo):
    mo.md(r"""
    ## Glossary

    ## Resources:

    - On Lazy Training in Diff Programming
    - A mean field view of the landscape of two-layer neural networks
    - Kernel and Rich Regimes in Overparametrized Models
    - [Gradient Descent on Logistic Regression: Do Large Step-Sizes
    Work with Data on the Sphere?](https://arxiv.org/pdf/2507.11228)

    ## Further Resources

    [Tensor Programs Series](https://thegregyang.com/#tensorprograms)
    A series of papers titled with roman numerals, notation and math heavy but have interesting theoretical results that connect the ideas above.
    """)
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
 
    """)
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ## Discretization Hypothesis
    """)
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    $$
    y = \int \delta(w, x) \mu(x)
    $$

    $$
    y = \frac{1}{m} \sum^m_i \delta_i(w, x)
    $$

    $$

    $$
    """)
    return


@app.cell
def _():
    return


if __name__ == "__main__":
    app.run()
