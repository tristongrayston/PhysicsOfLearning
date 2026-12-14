# /// script
# requires-python = ">=3.14"
# dependencies = [
#     "flax>=0.12.12",
#     "jax>=0.12.1",
#     "marimo>=0.23.11",
#     "matplotlib>=3.11.2",
#     "networkx>=3.7",
#     "numpy>=2.5.5",
#     "optax>=0.2.9",
#     "scipy>=1.18.1",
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

    return jax, jnp, mo


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ## Neural Networks Learn Coarse Concepts Before Fine Ones

    In our attempt to uncover a theory for learning mechanics, one particularly useful avenue might be to gather insight from solved solutions in simpler but adjacent examples. We might look at smaller networks and ask the question like: "When a simple model generalizes to perform well at a specific task, what specifically does it learn to garner insight for its solution?" Another way to ask this is, precicely how does a simple model understand the information that it's been given? And ajointly, how does that compare to the patterns we can analytically discover about a given data system?


    Neural networks are usually used to approximate functions we *can't* write down, but here we generate data from a known hierarchy on purpose, because we want to study how the network learns rather than how well it fits. Since the answer is known exactly, we can compare the network to it at every step: Saxe, McClelland & Ganguli (2014) show that a two-layer linear network, starting from small weights and trained with a small learning rate, learns the singular modes of the input–output correlation matrix one at a time, each in a time proportional to $1/s_\alpha$. Saxe et al. (2019) apply this to hierarchically structured data: broad distinctions (plant vs. animal) have the largest singular values, so the network learns coarse concepts before fine ones, and we can predict when it learns each one.
    """)
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    The statistics of an arbitrary data system isn't easy to parse, so instead we opt for a more specific structure.

    The following is a binary tree.
    """)
    return


@app.cell(hide_code=True)
def _(jnp):
    import random as rnd 
    import networkx as nx
    import numpy as np
    import matplotlib.pyplot as plt

    depth = 3
    n_nodes = 2**(depth + 1) - 1                          # 15
    leaves = list(range(2**depth - 1, n_nodes))           # [7, ..., 14]
    edges = [((c - 1) // 2, c) for c in range(1, n_nodes)]  # edge k = (parent, k+1)
    F = np.zeros((len(leaves), len(edges)), dtype=np.float32)

    adj_matrix = np.zeros((15, 15), dtype=jnp.int32)
    for x, y in edges:
        adj_matrix[x, y] = 1

    G = nx.from_numpy_array(jnp.array(adj_matrix), create_using=nx.DiGraph())
    # Heap-ordered complete binary tree: node i sits at depth floor(log2(i+1)),
    # spaced evenly within its level. No Graphviz needed.
    def _tree_pos(i):
        d = int(np.floor(np.log2(i + 1)))
        k = i - (2**d - 1)
        return ((k + 0.5) / 2**d, -d)
    pos = {i: _tree_pos(i) for i in G.nodes}

    fig, ax = plt.subplots(figsize=(8, 6))

    nx.draw(G, pos, ax=ax, with_labels=True, node_color='lightblue', font_weight='bold', arrows=True, node_size=600)

    # Return the figure object to render it in Marimo
    fig
    return leaves, n_nodes, np, plt


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    This binary tree can provide a simple structure to how we generate data. Consider the following flowchart:

    In the case of the photo, we have a distinction between the vertex's and leafs that are exactly that the leafs are categorizations, and the vertices are qualifying questions. In our case, you can imagine the population of the graph in a way that provides a similar chart. The top vertex akin to the question: "Is it an animal or a plant? Go right if yes, go left if no." We continue like that until we get to the leafs, which effectively states the feature similar to "You are an australian magpie."

    How do we get data from this? Notice that we have 15 features (one for each vertex) and 8 paths from the root node to the leafs. Each path contains a set of features, each vertex in that path. From this structure, we can effectively obtain 8 samples and 15 features per sample.
    """)
    return


@app.cell(hide_code=True)
def _(jnp, leaves, n_nodes, np, plt):
    # Obtaining our dataset
    X = jnp.eye(8) # The 8x8 identity matrix

    F_1 = np.zeros((len(leaves), n_nodes))          # one extra column: index 0 = root
    for i, leaf in enumerate(leaves):
        node = leaf
        while True:
            F_1[i, node] = 1.0            
            if node == 0: break
            node = (node - 1) // 2

    Y = jnp.asarray(F_1) 

    sample_fig, sample_ax = plt.subplots(
        1, 2,
        sharey=True,
        gridspec_kw={'wspace': 0.05, 'width_ratios': [X.shape[1], Y.shape[1]]}  # 8 : 15
    )
    sample_ax[0].imshow(X)
    sample_ax[0].set_title('Samples (Y axis)')
    sample_ax[1].imshow(Y)
    sample_ax[1].set_title('Features (X axis)')
    plt.show()
    return X, Y


@app.cell(hide_code=True)
def _(X, Y, jnp):
    sum_yx = jnp.dot(jnp.transpose(Y), X)
    U, S, Vh = jnp.linalg.svd(sum_yx, full_matrices=False)
    adj_mat_Y =jnp.dot(Y, jnp.transpose(Y))
    return S, U, Vh, adj_mat_Y


@app.cell(hide_code=True)
def _(S, Vh, adj_mat_Y, jnp, plt):
    fig1, ax1 = plt.subplots(1, 3, gridspec_kw={'wspace': 0.8})

    im = ax1[0].imshow(adj_mat_Y, cmap="PiYG")
    ax1[0].set_title('Covariance Matrix')
    fig1.colorbar(im, ax=ax1[0], fraction=0.046, pad=0.04)

    im1 = ax1[1].imshow(Vh, cmap="PiYG")
    ax1[1].set_title('Right Singular Vectors')
    fig1.colorbar(im1, ax=ax1[1], fraction=0.046, pad=0.04)

    ax1[2].bar(jnp.arange(len(S)), S)
    ax1[2].set_title('Singular Values of a SVD(cov(yx))')

    fig1.suptitle('Structure of the hierarchical dataset')

    plt.show()
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ### When the theory is exact

    Saxe et al.'s closed-form solutions assume gradient flow (an infinitesimal learning rate) from small, *decoupled* initial conditions, meaning the weights start already aligned with the data's singular modes. We instead start from small random Gaussian weights (`init_std=1e-4`) and take discrete gradient steps, which only approximates those conditions. The learning times predicted below should therefore be off by an $O(1)$ amount. That is expected, not a bug: the random initialization first has to rotate into alignment with each mode before that mode grows.
    """)
    return


@app.cell(hide_code=True)
def _(jax):
    from flax import nnx
    import optax

    class nn(nnx.Module): 
       def __init__(self, input_dims, h_dims, out_dims, rngs: nnx.Rngs, init_std=1e-4):
           init = jax.nn.initializers.normal(init_std) 
           self.layer1 = nnx.Linear(input_dims, h_dims, use_bias=False, kernel_init=init, rngs=rngs) # in the paper we don't use biases?
           self.layer2 = nnx.Linear(h_dims, out_dims, use_bias=False, kernel_init=init, rngs=rngs)   # why not? another simplification? 

       def __call__(self, x):
           return self.layer2(self.layer1(x))

    return nn, nnx, optax


@app.cell(hide_code=True)
def _(jnp, nnx):
    @nnx.jit 
    def train_step(model, optimizer, X, Y):
        def loss_fn(m):
            return 0.5 * jnp.mean(jnp.sum((Y - m(X)) ** 2, axis=-1))
        loss, grads = nnx.value_and_grad(loss_fn)(model)
        optimizer.update(model, grads)
        return loss 

    return (train_step,)


@app.cell(hide_code=True)
def _(S, Y, np):
    learning_rate = 0.2
    tau = 1/learning_rate*len(Y)
    radius = 1e-4

    # Escape time from a saddle, Saxe, McClelland & Ganguli (2014); exact only under
    # gradient flow from small, mode-aligned initial weights (see the note above).
    def time_to_learn(sv_index, radius):
        return tau/S[sv_index] * np.log((S[sv_index] - radius) / radius)

    learning_time_s_1 = time_to_learn(0, radius)

    print(f"The time it takes to learn the most prevelent singular value (within a radius of {radius}) is: ", learning_time_s_1)

    learning_times = [int(time_to_learn(i, radius)) for i in range(8)]
    learning_times
    return (learning_rate,)


@app.cell(hide_code=True)
def _(X, Y, jnp, learning_rate, nn, nnx, np, optax, plt, train_step):
    def run_training(model, optimizer, X, Y, steps=1000):
        losses, alphas, V_in, U_out = [], [], [], []
        for _ in range(steps):
            losses.append(train_step(model, optimizer, X, Y))
            K = jnp.dot(model.layer1.kernel.get_value(), model.layer2.kernel.get_value())  
            Uk, Sk, Vhk = jnp.linalg.svd(K, full_matrices=False)
            alphas.append(Sk)
            V_in.append(Uk.T)    
            U_out.append(Vhk)    
        return np.asarray(losses), np.stack(alphas), np.stack(V_in), np.stack(U_out)

    hidden_layer = 8
    model = nn(8, hidden_layer, 15, rngs=nnx.Rngs(0))
    optimizer = nnx.Optimizer(model, optax.sgd(learning_rate=learning_rate), wrt=nnx.Param)
    losses_arr, alpha_hist, Vin_hist, Uout_hist = run_training(model, optimizer, X, Y)

    plt.plot(losses_arr)
    #plt.plot(learning_times, losses_arr[learning_times], 'o', linestyle='none', label="Time to learn Singular Values (within 0.01)")
    plt.xlabel('step')
    plt.ylabel('loss')
    plt.show()
    return Uout_hist, Vin_hist, alpha_hist


@app.cell(hide_code=True)
def _(mo):
    get_alpha_step, set_alpha_step = mo.state(1)
    alpha_playing = mo.ui.switch(label="Play")
    alpha_timer = mo.ui.refresh(default_interval="0.1s")
    alpha_step = mo.ui.slider(1, 1000, value=get_alpha_step(), on_change=set_alpha_step,
                              label="Training step", full_width=True)

    #play_alpha
    return (
        alpha_playing,
        alpha_step,
        alpha_timer,
        get_alpha_step,
        set_alpha_step,
    )


@app.cell(disabled=True, hide_code=True)
def _(alpha_playing, alpha_step, alpha_timer, mo):
    mo.hstack([alpha_playing, alpha_step, alpha_timer], align="center", widths=[0, 1, 0])
    return


@app.cell(hide_code=True)
def _(
    S,
    alpha_hist,
    alpha_playing,
    alpha_timer,
    get_alpha_step,
    mo,
    plt,
    set_alpha_step,
):
    alpha_timer
    mo.stop(not alpha_playing.value)
    _STRIDE = 5
    set_alpha_step(lambda s: min(s + _STRIDE, 1000))

    _t = get_alpha_step()
    _i = _t - 1
    _fig, _ax = plt.subplots(figsize=(7, 3.5))
    _ax.bar(range(8), alpha_hist[_i], label=r"learned $a_\alpha(t)$")
    _ax.scatter(range(8), S, marker="_", s=600, color="red", label=r"target $s_\alpha$")
    _ax.set(ylim=(0, 1.1 * S.max()), xlabel=r"mode $\alpha$", ylabel="singular value",
            title=f"Step {_t}")
    _ax.legend()
    _fig
    return


@app.cell(hide_code=True)
def _(S, U, Uout_hist, Vh, Vin_hist, np):
    from scipy.linalg import subspace_angles

    def degenerate_blocks(s, rtol=1e-3):
        blocks, cur = [], [0]
        for k in range(1, len(s)):
            if abs(s[k] - s[k - 1]) < rtol * s[0]:
                cur.append(k)
            else:
                blocks.append(cur); cur = [k]
        blocks.append(cur)
        return blocks

    blocks = degenerate_blocks(np.asarray(S))           # [[0], [1], [2, 3], [4, 5, 6, 7]]
    V_data_rows = np.asarray(Vh)                         # (8, 8) item-space vectors
    U_data_rows = np.asarray(U).T[:8]                    # (8, 15) feature-space vectors

    def block_angles(learned_rows, data_rows):
        return [np.degrees(subspace_angles(learned_rows[b].T, data_rows[b].T)).max() for b in blocks]

    ang_V = np.array([block_angles(Vin_hist[t], V_data_rows) for t in range(len(Vin_hist))])
    ang_U = np.array([block_angles(Uout_hist[t], U_data_rows) for t in range(len(Uout_hist))])
    return V_data_rows, ang_V, blocks


@app.cell(hide_code=True)
def _(mo):
    get_rot_step, set_rot_step = mo.state(1)
    rot_playing = mo.ui.switch(label="Play")
    rot_timer = mo.ui.refresh(default_interval="0.1s")
    rot_step = mo.ui.slider(1, 1000, value=get_rot_step(), on_change=set_rot_step,
                            label="Training step", full_width=True)
    return get_rot_step, rot_playing, rot_step, rot_timer, set_rot_step


@app.cell(hide_code=True)
def _(mo, rot_playing, rot_step, rot_timer):
    mo.hstack([rot_playing, rot_step, rot_timer], align="center", widths=[0, 1, 0])
    return


@app.cell(hide_code=True)
def _(mo, rot_playing, rot_timer, set_rot_step):
    rot_timer
    mo.stop(not rot_playing.value)
    _STRIDE = 5
    set_rot_step(lambda s: min(s + _STRIDE, 1000))
    return


@app.cell(hide_code=True)
def _(V_data_rows, Vin_hist, ang_V, blocks, get_rot_step, np, plt):
    plt.close("all")
    _t = get_rot_step()
    _i = _t - 1
    _fig, _ax = plt.subplots(1, 2, figsize=(11, 4))

    _im = _ax[0].imshow(np.abs(Vin_hist[_i] @ V_data_rows.T), vmin=0, vmax=1, cmap="viridis")
    _ax[0].set(xlabel="dataset j", ylabel="learned i", title=rf"$|\langle v_i, v_j^*\rangle|$, step {_t}")
    _fig.colorbar(_im, ax=_ax[0])

    for _k, _b in enumerate(blocks):
        _ax[1].plot(ang_V[:, _k], label=f"modes {_b}")
    _ax[1].axvline(_i, color="white", linestyle="--")
    _ax[1].set(xlabel="step", ylabel="max principal angle (deg)", ylim=(0, 92),
               title="Item-space (v) rotation per degenerate block")
    _ax[1].legend()
    plt.tight_layout()
    _fig
    return


@app.cell(hide_code=True)
def _(alpha_hist, jnp, plt):
    x_1 = jnp.arange(len(alpha_hist[0]))

    for a in alpha_hist[105:110]:
        plt.bar(x_1, a, alpha=0.1, color="C0")

    plt.xticks(x_1)
    plt.show()
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ### This is not a finding unique to Linear Neural Networks

    Refinetti, Ingrosso & Goldt (2023) show that networks trained with SGD first use the low-order statistics of their inputs (means and covariances) and only later use higher-order cumulants. They call this a "distributional simplicity bias", and it matches our linear network learning its strongest correlations first.

    Nakkiran et al. (2019) find that early in training, a linear classifier explains most of what SGD has learned, and later SGD learns more complex functions while keeping what the linear one got right. Together these results suggest that learning broad, simple structure first is a general property of gradient-based training, not something special to linear networks.

    In physics terms, the linear network is a *free theory*: its modes do not interact, which is what makes the exact solution possible. Adding a nonlinearity couples the modes, like adding interactions, yet these results suggest the low-order-first ordering survives.
    """)
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ## Are there cases where this does not happen?

    Zhang et al. (2017) showed that standard networks can reach zero training error on randomly labelled data, so they have enough capacity to memorize every example without learning any shared structure.

    Shared, coarse structure is therefore not needed to minimize the empirical risk. Yet on real data, networks learn it first and fit noise only later (Arpit et al. 2017), which points to an implicit bias of gradient descent rather than a limit on capacity.

    Some phenomena seem to break this coarse-to-fine order, with the network learning something other than the broad structure first.

    - **Grokking:** on small algorithmic tasks, a network memorizes the training set within a few hundred steps but generalizes only after many thousands more (Power et al. 2022), so the specific solution comes before the general rule.
    - **Shortcut learning:** networks often learn whatever cue is easiest to pick up, such as a texture or background, before the concept we intended (Geirhos et al. 2020).

    Part of grokking's suddenness may come from how we measure it. [Schaeffer, Miranda & Koyejo (2023)](https://arxiv.org/abs/2304.15004) argue that "emergent" jumps in large language models mostly disappear under continuous metrics, and Nanda et al. (2023) find smooth hidden progress underneath grokking's sudden transition. The delay in test loss is still real, though, so metrics explain how sharp grokking looks but not why it is delayed.
    """)
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ### So then what's happening? A mental model of granular learning

    Saxe et al.'s result holds for full-batch gradient descent, and a large batch only brings each step's gradient closer to that expected gradient. What matters is the expected gradient itself, whose pull along each singular mode is proportional to that mode's singular value $s_\alpha$.

    The strongest modes come from features shared by the most examples (here the uniform mode, then the left/right split, then the finer splits; see the degenerate blocks above). So the network first learns the distinctions that hold across most of the data and last learns the ones that separate individual items.
    """)
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ## Physics Analogies

    We can connect these ideas to similar ones in Physics and perhaps gain further understanding.

    ### Lens 1: Symmetry breaking at saddles

    The origin is a saddle point, and the staircase of plateaus and drops in the loss is the network passing from one saddle to the next: from small initialization, gradient descent learns one mode, stalls near a new saddle, then escapes along the next direction (Jacot et al. 2021).

    **Which space the symmetry lives in.** The loss is unchanged under hidden-layer reparametrizations $W_1 \to A W_1$, $W_2 \to W_2 A^{-1}$ for any invertible $A$, because the product $W_2 W_1$ is unchanged. Even a single mode with strength $u = ab$ has a sign symmetry $(a, b) \to (-a, -b)$. Along the balanced direction $a = b$, the loss $\tfrac12(s - a^2)^2 = \text{const} - s\,a^2 + \tfrac12 a^4$ has exactly the form of a Landau free energy with a negative quadratic term: $a = 0$ is unstable, there are two minima at $a = \pm\sqrt{s}$, and leaving the origin picks one. That is a pitchfork bifurcation, the same structure as $\phi \to -\phi$ in Landau theory. So the symmetry is broken in **parameter space**, not in the learned function: both choices give the same map $W_2 W_1$.

    A continuous symmetry comes with a conserved quantity. Under gradient flow, $W_1 W_1^\top - W_2^\top W_2$ (for one mode, $a^2 - b^2$) stays fixed throughout training, and Kunin et al. (2024) show that this conserved imbalance controls how quickly a network enters the rich, feature-learning regime. The same idea, that parameter symmetries shape what a network represents, is the subject of Theiss et al. (2026), discussed in the *Similar Representations Across Networks* notebook (`Core_Concepts/Similar_Representations.py`).

    **The Goldstone picture, qualified.** Within a degenerate block of $k$ modes with shared strength $s$, the target block $s\,U_b V_b^\top$ is unchanged under $U_b \to U_b R$, $V_b \to V_b R$ for any rotation $R \in O(k)$. Once training converges, the learned map in that block does not depend on any basis. The basis picked by the initialization is visible only (i) in states where the block is partly learned, and (ii) in the SVD vectors themselves, which are not unique within the block anyway. So the accurate statement is: *while a degenerate block is partly learned, the random initialization picks which directions inside it grow first; the fully learned block is basis-free.* This is why the principal-angle plot above treats each block as a subspace rather than comparing individual vectors.

    ### Where the analogies stop

    The cell "This is not a finding unique to Linear Neural Networks" above takes the next step, from a free theory to an interacting one. Renormalization-group (coarse-graining) and replica learning-curve pictures would also be natural, but they describe how learning changes with the *amount of data*, not with training time, so they would need a different experiment from this one.
    """)
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ### Demonstration: a Landau transition driven by weight decay

    Without regularization, every mode's quadratic coefficient is $-s_\alpha < 0$: every mode is permanently in the ordered phase, so we see symmetry breaking but never a transition. Weight decay $\lambda$ changes that. With our loss (averaged over $P = 8$ items) plus $\frac{\lambda}{2}(\|W_1\|^2 + \|W_2\|^2)$, a single balanced mode $a = b$ has

    $$L(a) = \frac{1}{2P}\left(s - a^2\right)^2 + \lambda a^2 = \text{const} + \left(\lambda - \frac{s}{P}\right)a^2 + \frac{1}{2P}a^4,$$

    so the quadratic coefficient changes sign at $\lambda_c = s_\alpha / P$. The weight amplitude $a$ is the order parameter, $s_\alpha / P$ plays the role of $T_c$, and $\lambda$ plays the role of temperature. Landau theory then predicts three things, each checked below by training the network at 45 values of $\lambda$:

    1. **Landscape (left).** Below $\lambda_c$ the loss is a double well with minima at $a = \pm\sqrt{s - P\lambda}$. At $\lambda_c$ the bottom becomes flat (purely quartic), and above it the only minimum is $a = 0$.
    2. **Order parameter (middle).** The learned strength $u_\alpha = a^2$ should equal $\max(s_\alpha - P\lambda,\ 0)$, so $a \propto (\lambda_c - \lambda)^{1/2}$, the mean-field exponent $\tfrac12$. Each degenerate block switches off at its own threshold, and the finest distinctions go first. Read in reverse, lowering $\lambda$ switches the blocks on one at a time, coarsest first: a cascade of phase transitions with the same structure as *deterministic annealing*, where clusters split one at a time as a temperature is lowered (Rose 1998).
    3. **Critical slowing down (right).** The escape rate from the origin is proportional to the gap $s_\alpha - P\lambda$, so the time to learn a mode should diverge as $1/(s_\alpha - P\lambda)$ as $\lambda \to \lambda_c$. The slope $-1$ line is that prediction; the small drift away from it is the $\ln(1/a_0)$ factor.
    """)
    return


@app.cell(hide_code=True)
def _(S, X, Y, jax, jnp, learning_rate, np, plt):
    _P = X.shape[0]
    _S = np.asarray(S)

    def _wd_loss(params, lam):
        W1, W2 = params
        fit = 0.5 * jnp.mean(jnp.sum((Y - X @ W1 @ W2) ** 2, axis=-1))  # same loss as train_step
        return fit + 0.5 * lam * (jnp.sum(W1**2) + jnp.sum(W2**2))      # plus weight decay

    _grad = jax.grad(_wd_loss)

    def _train(lam, key, n_chunks=3000, chunk=10, init_std=1e-4):
        # Plain gradient descent, recording the learned map's singular values every `chunk` steps
        k1, k2 = jax.random.split(key)
        params = (init_std * jax.random.normal(k1, (8, 8)),
                  init_std * jax.random.normal(k2, (8, 15)))
        def step(_, p):
            return jax.tree.map(lambda w, g: w - learning_rate * g, p, _grad(p, lam))
        def run_chunk(p, _):
            p = jax.lax.fori_loop(0, chunk, step, p)
            return p, jnp.linalg.svd(p[0] @ p[1], compute_uv=False)
        _, hist = jax.lax.scan(run_chunk, params, None, length=n_chunks)
        return hist

    lams = np.linspace(0.0, 0.55, 45)
    wd_hist = np.asarray(jax.jit(jax.vmap(_train, in_axes=(0, None)))(jnp.asarray(lams), jax.random.key(0)))
    _steps = 10 * (np.arange(wd_hist.shape[1]) + 1)

    _fig, _ax = plt.subplots(1, 3, figsize=(15, 4))

    # 1. Landau landscape for the strongest mode
    _s0 = _S[0]
    _a = np.linspace(-2.3, 2.3, 400)
    for _lam in [0.0, 0.3, _s0 / _P, 0.65]:
        _L = (_s0 - _a**2) ** 2 / (2 * _P) + _lam * _a**2
        _ax[0].plot(_a, _L - _s0**2 / (2 * _P), label=rf"$\lambda = {_lam:.2f}$" + (r" $(=\lambda_c)$" if np.isclose(_lam, _s0 / _P) else ""))
    _ax[0].set(xlabel=r"weight amplitude $a$", ylabel=r"$L(a) - L(0)$", ylim=(-1.2, 1.0),
               title=rf"Loss for the top mode ($s = {_s0:.2f}$)")
    _ax[0].legend()

    # 2. Learned strengths vs lambda, against the prediction max(s - P*lambda, 0)
    _final = wd_hist[:, -1, :]
    for _k, _s in enumerate(np.unique(np.round(_S, 6))[::-1]):
        _ax[1].plot(lams, np.maximum(_s - _P * lams, 0), color=f"C{_k}", lw=1)
        _ax[1].axvline(_s / _P, color=f"C{_k}", ls=":", lw=1)
    for _k in range(_final.shape[1]):
        _c = list(np.unique(np.round(_S, 6))[::-1]).index(np.round(_S[_k], 6))
        _ax[1].plot(lams, _final[:, _k], "o", ms=3, color=f"C{_c}")
    _ax[1].set(xlabel=r"weight decay $\lambda$", ylabel=r"learned strength $u_\alpha$",
               title="Lines: $\\max(s_\\alpha - P\\lambda, 0)$;  dots: trained network")

    # 3. Critical slowing down of the strongest mode
    _gap = _s0 - _P * lams
    _ok = _gap > 0.05
    _t_half = np.array([_steps[np.argmax(wd_hist[i, :, 0] >= 0.5 * _gap[i])] for i in np.where(_ok)[0]])
    _ax[2].loglog(_gap[_ok], _t_half, "o", ms=4, label="trained network")
    _ax[2].loglog(_gap[_ok], _t_half[0] * _gap[_ok][0] / _gap[_ok], "k--", lw=1, label=r"$\propto 1/(s - P\lambda)$")
    _ax[2].set(xlabel=r"gap $s_1 - P\lambda$", ylabel="steps to reach half its final strength",
               title="Critical slowing down (top mode)")
    _ax[2].legend()

    plt.tight_layout()
    _fig
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ## Connection to Other Ideas

    Combined with our idea that "Areas of the Weight Space have Particular Solution Biases", coarse-to-fine learning suggests a hypothesis for why transfer and continual learning are hard: once training has carried the weights into a region that encodes one task's hierarchy, that region biases what can be learned next. Lampinen & Ganguli (2019) show analytically, in deep linear networks, that how much transfer helps depends on how well the two tasks' singular vectors line up.

    On this view, gradient descent moves the weights through a sequence of regions, each describing the task in finer detail than the last, and the weight norm grows as each mode is learned.

    This carries the network away from small weights near the origin, the "rich" regime where networks learn features most readily (Chizat et al. 2019; Woodworth et al. 2020). The origin itself is a saddle, so "primed" means flexible, not fast. Grokking fits this picture: Liu et al. (2023, Omnigrok) and Kumar et al. (2024) tie its delay to a large initial weight norm, which postpones generalization until weight decay pulls the weights back toward small norm.

    If this is right, covariate shift hurts because the new task's dominant directions have to be learned from a large-norm, less flexible region. That would be consistent with the worse generalization of warm-started networks (Ash & Adams 2020) and the loss of plasticity in continual learning (Dohare et al. 2024). We can test it here: train on one tree, switch to a relabelled tree, and compare each mode's learning time with the from-scratch prediction.
    """)
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ## Glossary
    - **Whitened inputs:** inputs transformed to have zero mean and identity covariance ($\Sigma_{xx} = I$), so no input direction is louder or correlated with another; our one-hot inputs $X = I$ are already whitened, which is why learning depends only on the input–output correlations.
    - **Parameter space (weight space):** the space of all possible weight settings of a network, where each point is one model and training traces a path through it.
    - **Empirical Risk Minimization (ERM):** training a model by minimizing its average loss on the training set, used as a stand-in for the true loss over the whole data distribution.
    - **Input–output correlation matrix ($\Sigma_{yx}$):** the matrix $\sum_i y_i x_i^\top$ recording how strongly each input co-occurs with each output feature; for a linear network it fully determines what is learned.
    - **Singular value decomposition (SVD):** the factorization $\Sigma_{yx} = U S V^\top$ into independent modes, where each right singular vector (a pattern over items) is mapped to a left singular vector (a pattern over features) with strength $s_\alpha$.
    - **Singular mode:** one triple $(u_\alpha, s_\alpha, v_\alpha)$ of the SVD; in the hierarchical data, each mode corresponds to one level of distinction in the tree.
    - **Degenerate modes:** modes with equal singular values, such as the branches at the same depth of the tree; any rotation within their subspace is an equally good solution.
    - **Principal angle:** the angle between two subspaces, used above to measure how closely the learned singular vectors line up with the data's.
    - **Saddle point:** a point where the gradient is zero but the loss decreases in some directions; the origin of a deep linear network is one, which is why learning from small weights starts with a plateau.
    - **Saddle-to-saddle dynamics:** training from small initialization that passes near a sequence of saddle points, learning one new direction at each escape; this produces the staircase of plateaus and drops in the loss.
    - **Normal modes:** independent patterns of motion of a coupled system (such as coupled oscillators), each evolving on its own; the singular modes play this role for a linear network with whitened inputs.
    - **Pitchfork bifurcation:** a change in which one stable fixed point becomes unstable and two symmetric stable ones appear; the system must pick one of the two, breaking the symmetry.
    - **Landau theory / order parameter:** a description of phase transitions through a free energy written as a polynomial in an order parameter $\phi$; a symmetric free energy with a negative $\phi^2$ term has two minima at $\pm\phi_0$, and the system picks one.
    - **Reparametrization (hidden-layer) symmetry:** a change of weights, such as $W_1 \to A W_1$, $W_2 \to W_2 A^{-1}$, that leaves the network's function and loss unchanged; the symmetry lives in parameter space, not in function space.
    - **Conserved quantity:** a quantity that stays constant along the training trajectory; under gradient flow, every continuous symmetry of the loss gives one (here $W_1W_1^\top - W_2^\top W_2$).
    - **Goldstone direction:** a flat direction along a continuous family of equally good states, created when a continuous symmetry is broken; here, rotations within a degenerate block.
    - **Deterministic annealing:** a clustering method that lowers a temperature parameter slowly, so clusters split one at a time in a cascade of phase transitions, starting along the direction of largest variance.
    - **Implicit bias:** the preference of an optimizer such as gradient descent for certain solutions among the many that fit the training data equally well.
    - **Rich vs. lazy regime:** with small initial weights, a network substantially changes its internal features while training (rich); with large initial weights, it barely moves from initialization and acts like a fixed-feature kernel method (lazy).
    - **Cumulants:** summary statistics of a distribution (mean, covariance, skewness, and so on); higher-order cumulants describe structure beyond the covariance.
    - **Grokking:** generalization that appears long after a network has already fit, or memorized, its training data.
    - **Shortcut learning:** a network solving a task using an easy cue that happens to correlate with the labels, rather than the intended concept.
    - **Covariate shift:** a change in the input distribution between training and deployment (or between tasks), while the input-to-output rule stays the same.
    - **Transfer learning:** reusing a network trained on one task as the starting point for a different task.
    - **Continual learning:** training one network on a sequence of tasks, ideally without forgetting earlier tasks or losing the ability to learn new ones.
    - **Plasticity:** a network's ability to keep learning new things; *loss of plasticity* is the decline of this ability over long training.
    """)
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ## References
    - Saxe, McClelland & Ganguli (2014). Exact solutions to the nonlinear dynamics of learning in deep linear neural networks. *ICLR*.
    - Saxe, McClelland & Ganguli (2019). A mathematical theory of semantic development in deep neural networks. *PNAS*.
    - Jacot, Ged, Şimşek, Hongler & Gabriel (2021). Saddle-to-saddle dynamics in deep linear networks: Small initialization training, symmetry, and sparsity. arXiv:2106.15933.
    - Kunin, Raventós, Dominé, Chen, Klindt, Saxe & Ganguli (2024). Get rich quick: exact solutions reveal how unbalanced initializations promote rapid feature learning. *NeurIPS*.
    - Theiss, Braun, Saxe & Grant (2026). [Parameter symmetries determine representational geometry in overparameterized nonlinear networks](https://arxiv.org/abs/2609.39078). *NeurIPS*.
    - Rose (1998). Deterministic annealing for clustering, compression, classification, regression, and related optimization problems. *Proceedings of the IEEE*.
    - Refinetti, Ingrosso & Goldt (2023). Neural networks trained with SGD learn distributions of increasing complexity. *ICML*.
    - Nakkiran et al. (2019). SGD on neural networks learns functions of increasing complexity. *NeurIPS*.
    - Zhang, Bengio, Hardt, Recht & Vinyals (2017). Understanding deep learning requires rethinking generalization. *ICLR*.
    - Arpit et al. (2017). A closer look at memorization in deep networks. *ICML*.
    - Power et al. (2022). Grokking: Generalization beyond overfitting on small algorithmic datasets. arXiv:2201.02177.
    - Geirhos et al. (2020). Shortcut learning in deep neural networks. *Nature Machine Intelligence*.
    - Schaeffer, Miranda & Koyejo (2023). Are emergent abilities of large language models a mirage? arXiv:2304.15004.
    - Nanda et al. (2023). Progress measures for grokking via mechanistic interpretability. *ICLR*.
    - Lampinen & Ganguli (2019). An analytic theory of generalization dynamics and transfer learning in deep linear networks. *ICLR*.
    - Chizat, Oyallon & Bach (2019). On lazy training in differentiable programming. *NeurIPS*.
    - Woodworth et al. (2020). Kernel and rich regimes in overparametrized models. *COLT*.
    - Liu, Michaud & Tegmark (2023). Omnigrok: Grokking beyond algorithmic data. *ICLR*.
    - Kumar, Bordelon, Gershman & Pehlevan (2024). Grokking as the transition from lazy to rich training dynamics. *ICLR*.
    - Ash & Adams (2020). On warm-starting neural network training. *NeurIPS*.
    - Dohare et al. (2024). Loss of plasticity in deep continual learning. *Nature*.
    """)
    return


if __name__ == "__main__":
    app.run()
