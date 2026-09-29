import marimo

__generated_with = "0.24.2"
app = marimo.App(width="medium")


@app.cell
def _():
    import marimo as mo
    import jax 
    import jax.numpy as jnp

    return jax, jnp, mo


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    In our attempt to uncover a theory for learning mechanics, one particularly useful avenue might be to gather insight from solved solutions in simpler but adjacent examples. We might look at smaller networks and ask the question like: "When a simple model generalizes to perform well at a specific task, what specifically does it learn to garner insight for its solution?" Another way to ask this is, precicely how does a simple model understand the information that it's been given? And ajointly, how does that compare to the patterns we can analytically discover about a given data system?

    The statistics of an arbitrary data system isn't easy to parse, so instead we opt for a more specific structure.

    The following is a perfect binary tree, and samples can be determined by enumerating each of the branches as features for the leaves, with 1's for those features if there is a path from the root to the leaf and 0 otherwise.

    You can ascribe any particular semantic structure you would like to these samples. The branches might describe something akin to species of plants. Regardless of the specific meanings you give to each datapoint, the data itself has a very particular structure.
    """)
    return


@app.cell
def _(jnp):
    import random as rnd 
    import networkx as nx
    import numpy as np
    import matplotlib.pyplot as plt
    import pydot

    depth = 3
    n_nodes = 2**(depth + 1) - 1                          # 15
    leaves = list(range(2**depth - 1, n_nodes))           # [7, ..., 14]
    edges = [((c - 1) // 2, c) for c in range(1, n_nodes)]  # edge k = (parent, k+1)
    F = np.zeros((len(leaves), len(edges)), dtype=np.float32)

    adj_matrix = np.zeros((15, 15), dtype=jnp.int32)

    # Todo: kinda gross, make this better?
    for x, y in edges:
        print(x, y)
        adj_matrix[x, y] = 1

    G = nx.from_numpy_array(jnp.array(adj_matrix), create_using=nx.DiGraph())
    pos = nx.nx_pydot.graphviz_layout(G, prog="dot")

    fig, ax = plt.subplots(figsize=(8, 6))

    nx.draw(G, pos, ax=ax, with_labels=True, node_color='lightblue', font_weight='bold', arrows=True, node_size=600)

    # Return the figure object to render it in Marimo
    fig
    return fig, leaves, n_nodes, np, plt


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    Now we know that our matrix has a specific structure, but what can we determine about the statistics of the dataset? In other words, should a function approximator successfully approximate this data, what might we expect it to learn?
    """)
    return


@app.cell
def _(jnp, plt):
    # Obtaining our dataset
    X = jnp.eye(8) # The 8x8 identity matrix
    plt.imshow(X)
    return (X,)


@app.cell
def _(jnp, leaves, n_nodes, np, plt):
    F_1 = np.zeros((len(leaves), n_nodes))          # one extra column: index 0 = root
    for i, leaf in enumerate(leaves):
        node = leaf
        while True:
            F_1[i, node] = 1.0            # node itself, including root
            if node == 0: break
            node = (node - 1) // 2

    Y = jnp.asarray(F_1)            
    plt.imshow(Y)
    return (Y,)


@app.cell
def _(X, Y, jnp, plt):
    sum_yx = jnp.dot(jnp.transpose(Y), X)
    plt.imshow(sum_yx)
    return (sum_yx,)


@app.cell
def _(Y, jnp, sum_yx):
    U, S, Vh = jnp.linalg.svd(sum_yx, full_matrices=False)

    adj_mat_Y =jnp.dot(Y, jnp.transpose(Y))
    return S, Vh, adj_mat_Y


@app.cell
def _(S, Vh, adj_mat_Y, fig, jnp, plt):
    fig1, ax1 = plt.subplots(1, 3, gridspec_kw={'wspace': 0.8})

    im = ax1[0].imshow(adj_mat_Y, cmap="PiYG")
    ax1[0].set_title('Covariance Matrix')
    fig1.colorbar(im, ax=ax1[0], fraction=0.046, pad=0.04)

    im1 = ax1[1].imshow(Vh, cmap="PiYG")
    ax1[1].set_title('Right Singular Vectors')
    fig1.colorbar(im1, ax=ax1[1], fraction=0.046, pad=0.04)

    ax1[2].bar(jnp.arange(len(S)), S)
    ax1[2].set_title('Singular Values of a SVD(cov(yx))')

    fig.suptitle('Figure Title')

    plt.show()
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
 
    """)
    return


@app.cell
def _(mo):
    mo.md(r"""
    # Model and Training
    """)
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    This is my first time using jax, so I'm going to use this file similarly to hold my newfound knowledge of jax. Developmental tricks that I otherwise will forget.

    [Jax fundamentals guide](https://cloud.google.com/blog/products/ai-machine-learning/guide-to-jax-for-pytorch-developers).

    Firstly, within this guide, they talk a bit about the *initialization of rngs*?

    I need to rehash my definition for what *functional programming* means and how it differentiates itself from oop. But the above is nessessary, the authors say, because they want to avoid global random states.
    """)
    return


@app.cell
def _(jax):
    from flax import nnx
    import optax

    class nn(nnx.Module):
        # Todo: I believe W1 needs to be orthogonal? I'm not sure. 
        def __init__(self, input_dims, h_dims, out_dims, rngs: nnx.Rngs, init_std=1e-4):
            init = jax.nn.initializers.normal(init_std) 
            self.layer1 = nnx.Linear(input_dims, h_dims, use_bias=False, kernel_init=init, rngs=rngs) # in the paper we don't use biases?
            self.layer2 = nnx.Linear(h_dims, out_dims, use_bias=False, kernel_init=init, rngs=rngs)   # why not? another simplification? 

        def __call__(self, x):
            return self.layer2(self.layer1(x))

    return nn, nnx, optax


@app.cell
def _(jnp, nnx):
    @nnx.jit 
    def train_step(model, optimizer, X, Y):
        def loss_fn(m):
            return 0.5 * jnp.mean(jnp.sum((Y - m(X)) ** 2, axis=-1))
        loss, grads = nnx.value_and_grad(loss_fn)(model)
        optimizer.update(model, grads)
        return loss 

    return (train_step,)


@app.cell
def _(X, Y, jnp, nn, nnx, optax, plt, train_step):
    losses = []
    learned_alphas = []

    def obtained_alphas(model):
        combined_layers = jnp.dot(model.layer1.kernel.get_value(), model.layer2.kernel.get_value())
        app_U, app_S, app_Vh = jnp.linalg.svd(combined_layers, full_matrices=False)
        learned_alphas.append(app_S)

    hidden_layer = 8
    model = nn(8, hidden_layer, 14, rngs=nnx.Rngs(0))
    optimizer = nnx.Optimizer(model, optax.sgd(learning_rate = 0.2), wrt=nnx.Param) 

    for step in range(500):
        loss = train_step(model, optimizer, X, Y)
        losses.append(loss)
        obtained_alphas(model)

    plt.plot(losses)
    return (learned_alphas,)


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    how would you define that error?

    Because marimo runs automatically, if you redefine the model above, the corresponding cells from below it will run automatically. Is that a bug? Or just something I'm not particularly used to... Probably the latter.
    """)
    return


@app.cell
def _(jnp, learned_alphas, plt):
    x = jnp.arange(len(learned_alphas[0]))

    for a in learned_alphas[130:140]:
        plt.bar(x, a, alpha=0.1, color="C0")

    plt.xticks(x)
    plt.show()
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    # Both matrices

    We've shown above that in this example, learning to epoch 140 with sgd gives us a partially optimized singular value for $\alpha_0$. So what happens when we freeze the weights here?
    """)
    return


@app.cell
def _():
    #experiment_model_1 = nn(8, hidden_layer, 14, rngs=nnx.Rngs(0))
    #experiment_losses = []
    #experiment_learned_alphas = []
    #
    #for step in range(20):
    #    loss = train_step(experiment_model_1, optimizer, X, Y)
    #    experiment_losses.append(loss)
    #    obtained_alphas(experiment_learned_alphas)
    #
    #plt.plot(losses)
    return


@app.cell
def _(X, Y, jax, jnp):
    def loss_fn(params, X, Y):
        W1, W2 = params
        Yhat = X @ (W2 @ W1).T                     # rows = examples
        return 0.5 * jnp.mean(jnp.sum((Y - Yhat) ** 2, axis=-1))

    grad_fn = jax.jit(jax.grad(loss_fn))
    proj = lambda alpha: jnp.eye(alpha.shape[0]) - jnp.outer(alpha, alpha)   # removes unit direction a

    N1, N2, N3 = 8, 16, 14
    k1, k2 = jax.random.split(jax.random.key(0))
    W1 = 1e-3 * jax.random.normal(k1, (N2, N1))
    W2 = 1e-3 * jax.random.normal(k2, (N3, N2))
    lr = 0.2

    # Phase 1: 10 free updates
    for _ in range(100):
        g1, g2 = grad_fn((W1, W2), X, Y)
        W1, W2 = W1 - lr * g1, W2 - lr * g2

    # Snapshot mode 1
    U_E, S_E, Vh_E = jnp.linalg.svd(W2 @ W1, full_matrices=False)
    u, v, alpha = U_E[:, 0], Vh_E[0], S_E[0]
    h = W1 @ v;   h = h / jnp.linalg.norm(h)
    g = W2.T @ u; g = g / jnp.linalg.norm(g)
    Pu, Pv, Ph, Pg = proj(u), proj(v), proj(h), proj(g)

    # Phase 2: updates with mode 1 frozen
    @jax.jit
    def frozen_step(W1, W2):
        g1, g2 = grad_fn((W1, W2), X, Y)
        return W1 - lr * (Pg @ g1 @ Pv), W2 - lr * (Pu @ g2 @ Ph)

    for _ in range(5000):
        W1, W2 = frozen_step(W1, W2)

    W = W2 @ W1
    print(jnp.allclose(W @ v, alpha * u, atol=1e-5), jnp.allclose(u @ W, alpha * v, atol=1e-5))
    return S_E, W1, W2


@app.cell
def _(S, S_E, W1, W2, jnp, plt):
    U_E_f, S_E_f, Vh_E_f = jnp.linalg.svd(W2 @ W1, full_matrices=False)

    plt.bar(jnp.arange(len(S)), S)
    plt.bar(jnp.arange(len(S_E_f)), S_E_f, alpha=0.5)
    plt.bar(jnp.arange(len(S_E_f)), S_E, alpha=0.5)
    plt.show()
    return (S_E_f,)


@app.cell
def _(S_E, S_E_f):
    #for _ in S_E_f[130:140]:
    #    plt.bar(x, S_E_f, alpha=0.1, color="C0")
    #
    #plt.xticks(x)
    #plt.show()

    print(S_E[0])
    print(S_E_f[1])
    return


@app.cell
def _():
    return


if __name__ == "__main__":
    app.run()
