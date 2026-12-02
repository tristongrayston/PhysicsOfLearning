# /// script
# requires-python = ">=3.14"
# dependencies = [
#     "flax>=0.12.12",
#     "jax>=0.12.1",
#     "marimo>=0.23.3",
#     "matplotlib>=3.11.2",
#     "networkx>=3.7",
#     "numpy>=2.5.5",
#     "optax>=0.2.9",
#     "pydot>=4.0.1",
#     "scipy>=1.18.1",
# ]
# ///

import marimo

__generated_with = "0.25.2"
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
    # Introduction

    In our attempt to uncover a theory for learning mechanics, one particularly useful avenue might be to gather insight from solved solutions in simpler but adjacent examples. We might look at smaller networks and ask the question like: "When a simple model generalizes to perform well at a specific task, what specifically does it learn to garner insight for its solution?" Another way to ask this is, precicely how does a simple model understand the information that it's been given? And ajointly, how does that compare to the patterns we can analytically discover about a given data system?


    There's something important to note, the usage of neural networks traditionally is to approximate functions that you *can't* describe in closed form. In this case, we will be specifically deriving our data from a structure that has some determined form. Why is this okay? Because our interest in this topic isn't defined by our ability to model the input output map, but rather understanding the process of that modelling. Given that we are learning something that has a distinct solution, we now have the ability to compare our approximated model directly to the answer. In this case, we formulate the interesting result that our approximate solution is exact in the limit. That the statistics of the data is learned exactly, and the time to learn those statistics can be modelled exactly as well.

    ## What does this mean for future learning?
    The paper showcases exact solutions for a simplified problem, a problem we can describe analytically.
    """)
    return


@app.cell
def _(mo):
    mo.md(r"""
    # Data Statistics

    The statistics of an arbitrary data system isn't easy to parse, so instead we opt for a more specific structure.

    The following is a binary tree.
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
    for x, y in edges:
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
    This binary tree can provide a simple structure to how we generate data. Consider the following flowchart:

     insert image here

    In the case of the photo, we have a distinction between the vertex's and leafs that are exactly that the leafs are categorizations, and the vertices are qualifying questions. In our case, you can imagine the population of the graph in a way that provides a similar chart. The top vertex akin to the question: "Is it an animal or a plant? Go right if yes, go left if no." We continue like that until we get to the leafs, which effectively states the feature similar to "You are an australian magpie."

    How do we get data from this? Notice that we have 15 features (one for each vertex) and 8 paths from the root node to the leafs. Each path contains a set of features, each vertex in that path. From this structure, we can effectively obtain 8 samples and 15 features per sample.
    """)
    return


@app.cell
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
def _(mo):
    mo.md(r"""
    Now that we've obtained our data (and optionally ascribed some semantic meaning to each sample and feature), we might consider obtaining artifacts about the data. Are there correlations between the samples or features that we can describe?

    Specifically, the input-input correlation (denoted $\sum^{xx}$) is easy to compute as the inputs are defined by an identity matrix, thus no correlation. The input-output correlation (denoted $\sum^{yx}$) is also easy to compute, again because X is the identity matrix.
    """)
    return


@app.cell
def _(X, Y, jnp, plt):
    sum_yx = jnp.dot(jnp.transpose(Y), X)
    plt.imshow(sum_yx)
    return (sum_yx,)


@app.cell
def _(Y, jnp, sum_yx):
    U, S, Vh = jnp.linalg.svd(sum_yx, full_matrices=False)
    adj_mat_Y =jnp.dot(Y, jnp.transpose(Y))
    return S, U, Vh, adj_mat_Y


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
    Given that we have various statistics on the data, what does the model learn exactly?

    We claim that the model ($y = W_2W_1x$) learns exactly the singular value decomposition of the input-output kernel we've calculated above.

    First off, we assume that the model has no bias weights, so in the traditional linear setting we let $b=0$, and $y = Wx$. We define two weight matrices, $W_1 = N_2 \times N_1$ and $W_2 = N_3 \times N_2$. We define the error of our neural network as standard L2 loss:

    $$error = \mathcal{L}(W_1, W_2) = ||y^i - \hat{y}^i||^2$$

    How do our weights change w.r.t. loss? We consider:

    $$
    \triangle W_2 = W_2 - \lambda \mathcal{L}(W_1, W_2) \quad \triangle W_1 = W_1 - \lambda \mathcal{L}(W_1, W_2)
    $$


    Each time batch $i$ is presented, gradient descent with learning rate $\lambda$ updates the weights as

    $$
    W_1^{(k+1)} = W_1^{(k)} - \lambda \frac{\partial \mathcal{L}^i}{\partial W_1}, \qquad
    W_2^{(k+1)} = W_2^{(k)} - \lambda \frac{\partial \mathcal{L}^i}{\partial W_2},
    $$

    ## Per-example updates (Eq. 1)

    $$
    \Delta W_1 = \lambda\, W_2^\top \left(y^i - \hat{y}^i\right)(x^i)^\top, \qquad
    \Delta W_2 = \lambda \left(y^i - \hat{y}^i\right)(h^i)^\top, \qquad h^i = W_1 x^i
    $$

    ## Epoch update for $W_2$ (Eq. 3)

    Define $\Delta W_2^{(t)} = W_2^{(t+1)} - W_2^{(t)}$. Assuming gradual learning ($\lambda \ll 1$), the weights are approximately constant within epoch $t$, so $W_j^{[i]} \approx W_j^{(t)}$:

    $$
    \begin{aligned}
    \Delta W_2^{(t)}
    &\approx \lambda \sum_{i=1}^{P} \left(y^i - \hat{y}^i\right)\left(W_1^{(t)} x^i\right)^\top
    = \lambda \sum_{i=1}^{P} \left(y^i - \hat{y}^i\right)(x^i)^\top W_1^{(t)\top} \\[4pt]
    &= \lambda \sum_{i=1}^{P} \left[\, y^i (x^i)^\top W_1^{(t)\top} - W_2^{(t)} W_1^{(t)} x^i (x^i)^\top W_1^{(t)\top} \right] \\[4pt]
    &= \lambda \left( P \left[\frac{1}{P}\sum_{i=1}^{P} y^i (x^i)^\top\right] - W_2^{(t)} W_1^{(t)}\, P \left[\frac{1}{P}\sum_{i=1}^{P} x^i (x^i)^\top\right] \right) W_1^{(t)\top} \\[4pt]
    &= \lambda P \left( \Sigma^{yx} - W_2^{(t)} W_1^{(t)} \Sigma^{xx} \right) W_1^{(t)\top}
    \end{aligned}
    $$

    ## Epoch update for $W_1$ (Eq. 2)

    $$
    \begin{aligned}
    \Delta W_1^{(t)}
    &\approx \lambda \sum_{i=1}^{P} W_2^{(t)\top} \left(y^i - \hat{y}^i\right)(x^i)^\top \\[4pt]
    &= \lambda\, W_2^{(t)\top} \sum_{i=1}^{P} \left[\, y^i (x^i)^\top - W_2^{(t)} W_1^{(t)} x^i (x^i)^\top \right] \\[4pt]
    &= \lambda\, W_2^{(t)\top} \left( P \left[\frac{1}{P}\sum_{i=1}^{P} y^i (x^i)^\top\right] - W_2^{(t)} W_1^{(t)}\, P \left[\frac{1}{P}\sum_{i=1}^{P} x^i (x^i)^\top\right] \right) \\[4pt]
    &= \lambda P\, W_2^{(t)\top} \left( \Sigma^{yx} - W_2^{(t)} W_1^{(t)} \Sigma^{xx} \right)
    \end{aligned}
    $$

    where

    $$
    \Sigma^{yx} = \frac{1}{P}\sum_{i=1}^{P} y^i (x^i)^\top = \mathbb{E}[yx^\top], \qquad
    \Sigma^{xx} = \frac{1}{P}\sum_{i=1}^{P} x^i (x^i)^\top = \mathbb{E}[xx^\top].
    $$

    ## Continuum limit

    Let $t$ count epochs and set $\tau = \frac{1}{P\lambda}$. For small $\lambda$, $\Delta W^{(t)} \approx \frac{d}{dt}W$, which gives

    $$
    \tau \frac{d}{dt} W_1 = W_2^\top \left( \Sigma^{yx} - W_2 W_1 \Sigma^{xx} \right), \tag{2}
    $$

    $$
    \tau \frac{d}{dt} W_2 = \left( \Sigma^{yx} - W_2 W_1 \Sigma^{xx} \right) W_1^\top. \tag{3}
    $$
    """)
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    So where does this leave us? Note that the input-input kernel $\sum^{xx}$ is just $I$. Intuitively, this is because all of our inputs are one-hot encoded, so there is no similarity between our inputs whatsoever. With $W_1, W_2$ being constant (or more specifically determined before the current update step **better way to verbalize this?** ) our loss depends entirely on our input-output kernel. Through this, we can see broadly that we reach critical points when $\sum^{yx} = W_2W_1$. But we can go one step further.

    We produce a SVD on our input-output kernel. $\Sigma^{yx} = USV^\top$

    Note that both U and V are orthogonal, so $U^\top U = I$ and $V^\top V = I$, and let $R$ be an arbitrary orthogonal matrix ($R^\top R = I$). We then reparametrize our weight matrices in the following way:

    $$
    \bar{W}_1(t) = R^\top W_1(t)\, V, \qquad \bar{W}_2(t) = U^\top W_2(t)\, R,
    $$

    so that

    $$
    W_1(t) = R\, \bar{W}_1(t)\, V^\top, \qquad W_2(t) = U\, \bar{W}_2(t)\, R^\top,
    $$

    and the input-output map is $W_2W_1 = U\bar{W}_2 R^\top R\, \bar{W}_1 V^\top = U\bar{W}_2\bar{W}_1V^\top$.

    Substituting into Eq. 2, and using $W_2^\top = R\,\bar{W}_2^\top U^\top$:

    $$
    \begin{aligned}
    \tau \frac{d}{dt}\left(R\,\bar{W}_1 V^\top\right) &= \left(R\,\bar{W}_2^\top U^\top\right)\left(\Sigma^{yx} - U\bar{W}_2\bar{W}_1V^\top \Sigma^{xx}\right) \\[4pt]
    \tau \frac{d}{dt}\bar{W}_1 &= \bar{W}_2^\top U^\top\left(USV^\top - U\bar{W}_2\bar{W}_1V^\top\right)V
    \qquad \left(\text{multiply by } R^\top \text{ on the left, } V \text{ on the right}\right) \\[4pt]
    &= \bar{W}_2^\top\left(S - \bar{W}_2\bar{W}_1\right).
    \end{aligned}
    $$

    Substituting into Eq. 3, and using $W_1^\top = V\,\bar{W}_1^\top R^\top$:

    $$
    \begin{aligned}
    \tau \frac{d}{dt}\left(U\bar{W}_2R^\top\right) &= \left(\Sigma^{yx} - U\bar{W}_2\bar{W}_1V^\top\Sigma^{xx}\right)V\,\bar{W}_1^\top R^\top \\[4pt]
    \tau \frac{d}{dt}\bar{W}_2 &= U^\top\left(USV^\top - U\bar{W}_2\bar{W}_1V^\top\right)V\,\bar{W}_1^\top
    \qquad \left(\text{multiply by } U^\top \text{ on the left, } R \text{ on the right}\right) \\[4pt]
    &= \left(S - \bar{W}_2\bar{W}_1\right)\bar{W}_1^\top.
    \end{aligned}
    $$
    """)
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    Since $S$ is diagonal, if $\bar{W}_1$ and $\bar{W}_2$ are also diagonal then the modes decouple. Let

    $$
    c_\alpha = \left(\bar{W}_1\right)_{\alpha\alpha}, \qquad d_\alpha = \left(\bar{W}_2\right)_{\alpha\alpha}, \qquad \alpha = 1, \dots, N_1 .
    $$

    Then

    $$
    \tau \frac{d}{dt}c_\alpha = d_\alpha\left(s_\alpha - d_\alpha c_\alpha\right), \qquad
    \tau \frac{d}{dt}d_\alpha = c_\alpha\left(s_\alpha - d_\alpha c_\alpha\right).
    $$

    The assumption that $\bar{W}_1$ and $\bar{W}_2$ are diagonal restricts the solution to a subset of initial conditions. It turns out this assumption is not as strong as it may sound, we'll come back here.

    For small initial weights the two layers are approximately balanced, $c_\alpha \approx d_\alpha$. Define the mode strength $a_\alpha = c_\alpha d_\alpha$. By the product rule,

    $$
    \begin{aligned}
    \tau \frac{d}{dt}a_\alpha &= c_\alpha\left(\tau\frac{d}{dt}d_\alpha\right) + \left(\tau\frac{d}{dt}c_\alpha\right)d_\alpha \\[4pt]
    &= c_\alpha\, c_\alpha\left(s_\alpha - d_\alpha c_\alpha\right) + d_\alpha\, d_\alpha\left(s_\alpha - d_\alpha c_\alpha\right) \\[4pt]
    &= \left(c_\alpha^2 + d_\alpha^2\right)\left(s_\alpha - a_\alpha\right) \\[4pt]
    &= 2a_\alpha\left(s_\alpha - a_\alpha\right) \qquad \left(c_\alpha = d_\alpha \Rightarrow c_\alpha^2 = d_\alpha^2 = a_\alpha\right).
    \end{aligned}
    $$
    """)
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    A separable differential equation has the form $\frac{dy}{dx} = g(x)\,h(y)$, which rearranges to $\frac{dy}{h(y)} = g(x)\,dx$. Dropping the index $\alpha$:

    $$
    \tau\frac{da}{dt} = 2a(s - a)
    \quad\Longrightarrow\quad
    \frac{da}{a(s - a)} = \frac{2}{\tau}\,dt
    \quad\Longrightarrow\quad
    \int_{a^0}^{a^f}\frac{da}{a(s - a)} = \frac{2}{\tau}\,t .
    $$

    A quick reminder of partial fractions:

    $$
    \frac{1}{a(s - a)} = \frac{A}{a} + \frac{B}{s - a}
    \quad\Longrightarrow\quad
    1 = A(s - a) + Ba .
    $$

    At $a = 0$: $1 = As$, so $A = \tfrac{1}{s}$. At $a = s$: $1 = Bs$, so $B = \tfrac{1}{s}$.

    $$
    \int_{a^0}^{a^f}\left(\frac{1}{s\,a} + \frac{1}{s(s - a)}\right)da
    = \frac{1}{s}\Big[\ln a - \ln(s - a)\Big]_{a^0}^{a^f}
    = \frac{1}{s}\left[\ln\frac{a}{s - a}\right]_{a^0}^{a^f}
    = \frac{1}{s}\ln\frac{a^f\left(s - a^0\right)}{a^0\left(s - a^f\right)} .
    $$

    Setting this equal to $\frac{2}{\tau}t$ gives the time to travel from $a^0$ to $a^f$:

    $$
    t = \frac{\tau}{2s}\ln\frac{a^f\left(s - a^0\right)}{a^0\left(s - a^f\right)} .
    $$

    Now we can solve for our final learned values $\alpha^f$

    Solving for $a^f$:

    $$
    \begin{aligned}
    e^{2st/\tau} &= \frac{a^f\left(s - a^0\right)}{a^0\left(s - a^f\right)} \\[4pt]
    a^0 s\, e^{2st/\tau} - a^0 a^f e^{2st/\tau} &= a^f\left(s - a^0\right) \\[4pt]
    a^0 s\, e^{2st/\tau} &= a^f\left(s - a^0 + a^0 e^{2st/\tau}\right) \\[4pt]
    a^f &= \frac{a^0 s\, e^{2st/\tau}}{s - a^0 + a^0 e^{2st/\tau}} .
    \end{aligned}
    $$

    Dividing numerator and denominator by $a^0$ and restoring the index:

    $$
    a_\alpha(t) = \frac{s_\alpha\, e^{2s_\alpha t/\tau}}{e^{2s_\alpha t/\tau} - 1 + s_\alpha/a_\alpha^0} .
    $$

    Then we note that as $t \to \infty$ the exponential terms dominate and more or less cancel, so $\lim_{t \to \inf} a_\alpha(t) = s_\alpha$.
    """)
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    We group our learned mode strengths into the diagonal matrix $A(t)$ with $A_{\alpha\alpha} = a_\alpha(t)$, so that $A(t) = \bar{W}_2\bar{W}_1$. Then

    $$
    W_2(t)W_1(t) = U\bar{W}_2R^\top R\,\bar{W}_1V^\top = U A(t)\, V^\top .
    $$

    The network shares the singular vectors of $\Sigma^{yx}$, and its effective singular values $a_\alpha(t)$ rise sigmoidally to $s_\alpha$.

    ## Assumptions

    1. $\lambda \ll 1$ .
    2. $\Sigma^{xx} = I$.
    3. $\bar{W}_1(0)$ and $\bar{W}_2(0)$ diagonal.
    4. $c_\alpha = d_\alpha$.

    Assumptions 3 and 4 are primarily for mathematical convenience, but it turns out these restrictions aren't as strong as they may seem. In practice, we can say $\bar{W}_1(0) \sim \mathcal{N}(0, \sigma^2)$ and $\bar{W}_2(0) \sim \mathcal{N}(0, \tau^2)$ where $\sigma^2, \tau^2 \ll 1$. This works because the off-diagonal elements are approximately 0 and the diagonal elements are approximately equal.

    The calculation above for $s_\alpha$ corresponds to exact values learned in the limit, but will we be able to guess we'll be close within some finite time? To make things easier, we can calculate $|a_\alpha - s_\alpha| < a_0$. Remember $a_0 = c_0b_0$, so $a_0$ should be some very small value. Then we see that:

    $$t(s) = \frac{\tau}{2s}\ln\frac{a^f\left(s - a^0\right)}{a^0\left(s - a^f\right)} = \frac{\tau}{2s}\ln\frac{\left(s - a^0\right)\left(s - a^0\right)}{a^0\left(s - \left(s - a^0\right)\right)}$$
    $$= \frac{\tau}{2s}\ln\frac{(s - a^0)^2}{(a^0)^2} = \frac{\tau}{s}\ln\frac{(s - a^0)}{a^0}$$
    """)
    return


@app.cell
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
def _(S, Y, np):
    learning_rate = 0.2
    tau = 1/learning_rate*len(Y)
    radius = 1e-4

    def time_to_learn(sv_index, radius):
        return tau/S[sv_index] * np.log((S[sv_index] - radius) / radius)

    learning_time_s_1 = time_to_learn(0, radius)

    print(f"The time it takes to learn the most prevelent singular value (within a radius of {radius}) is: ", learning_time_s_1)

    learning_times = [int(time_to_learn(i, radius)) for i in range(8)]
    learning_times
    return (learning_rate,)


@app.cell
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
    plt.legend()
    plt.show()
    return Uout_hist, Vin_hist, alpha_hist


@app.cell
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


@app.cell
def _(alpha_playing, alpha_step, alpha_timer, mo):
    mo.hstack([alpha_playing, alpha_step, alpha_timer], align="center", widths=[0, 1, 0])
    return


@app.cell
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


@app.cell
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
    return V_data_rows, ang_V, blocks, subspace_angles


@app.cell
def _(mo):
    get_rot_step, set_rot_step = mo.state(1)
    rot_playing = mo.ui.switch(label="Play")
    rot_timer = mo.ui.refresh(default_interval="0.1s")
    rot_step = mo.ui.slider(1, 1000, value=get_rot_step(), on_change=set_rot_step,
                            label="Training step", full_width=True)
    return get_rot_step, rot_playing, rot_step, rot_timer, set_rot_step


@app.cell
def _(mo, rot_playing, rot_step, rot_timer):
    mo.hstack([rot_playing, rot_step, rot_timer], align="center", widths=[0, 1, 0])
    return


@app.cell
def _(mo, rot_playing, rot_timer, set_rot_step):
    rot_timer
    mo.stop(not rot_playing.value)
    _STRIDE = 5
    set_rot_step(lambda s: min(s + _STRIDE, 1000))
    return


@app.cell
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
def _(mo):
    mo.md(r"""
    how would you define that error?

    Because marimo runs automatically, if you redefine the model above, the corresponding cells from below it will run automatically. Is that a bug? Or just something I'm not particularly used to... Probably the latter.
    """)
    return


@app.cell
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
    # Both matrices

    We've shown above that in this example, learning to epoch 140 with sgd gives us a partially optimized singular value for $\alpha_0$. So what happens when we freeze the weights here?
    """)
    return


@app.cell
def _(X, Y, jax, jnp, learning_rate, nn, nnx, optax, train_step):
    def loss_fn(params, X, Y):
        W1, W2 = params
        Yhat = X @ (W2 @ W1).T            
        return 0.5 * jnp.mean(jnp.sum((Y - Yhat) ** 2, axis=-1))

    grad_fn = jax.jit(jax.grad(loss_fn))
    proj = lambda alpha: jnp.eye(alpha.shape[0]) - jnp.outer(alpha, alpha)   # removes unit direction a

    N1, N2, N3 = 8, 8, 15
    model2 = nn(N1, N2, N3, rngs=nnx.Rngs(0))
    lr = 0.2
    loss_m2 = []

    optimizer_2 = nnx.Optimizer(model2, optax.sgd(learning_rate = learning_rate), wrt=nnx.Param) 

    # Phase 1: 200 free updates
    for _ in range(105):
        l_loss = train_step(model2, optimizer_2, X, Y)
        loss_m2.append(l_loss)

    # We obtain the singular values and left + right eigenvectors of our partially trained network
    W1 = model2.layer1.kernel.get_value().T
    W2 = model2.layer2.kernel.get_value().T
    U_E, S_E, Vh_E = jnp.linalg.svd(W2 @ W1, full_matrices=False)
    u, v, alpha = U_E[:, 0], Vh_E[0], S_E[0]

    h = W1 @ v 
    h = h / jnp.linalg.norm(h)
    g = W2.T @ u
    g = g / jnp.linalg.norm(g)
    Pu, Pv, Ph, Pg = proj(u), proj(v), proj(h), proj(g)
    return Pg, Ph, Pu, Pv, S_E, Vh_E, loss_m2, model2, optimizer_2


@app.cell
def _(Pg, Ph, Pu, Pv, X, Y, jnp, loss_m2, model2, nnx, np, optimizer_2, plt):
    # Phase 2: updates with mode 1 frozen

    @nnx.jit
    def modified_train_step(model, optimizer, X, Y, Pu, Pv, Ph, Pg):
        def loss_fn(m):
            return 0.5 * jnp.mean(jnp.sum((Y - m(X)) ** 2, axis=-1))
        loss, grads = nnx.value_and_grad(loss_fn)(model)
        # kernel = W.T, so projector order is swapped relative to the W-form
        grads.layer1.kernel.value = Pv @ grads.layer1.kernel.value @ Pg   # W1 update: Pg G1 Pv
        grads.layer2.kernel.value = Ph @ grads.layer2.kernel.value @ Pu   # W2 update: Pu G2 Ph
        optimizer.update(model, grads)
        return loss

    for _ in range(1000):
        #print(nnx.state(model2, nnx.Param))
        l_loss_m = modified_train_step(model2, optimizer_2, X, Y, Pu, Pv, Ph, Pg)
        loss_m2.append(l_loss_m)

    #W = W2 @ W1
    #print(jnp.allclose(W @ v, alpha * u, atol=1e-5), jnp.allclose(u @ W, alpha * v, atol=1e-5))
    plt.plot(loss_m2)
    losses_arr_2 = np.asarray(loss_m2)
    #plt.plot(learning_times, losses_arr_2[learning_times], 'o', linestyle='none', label="Time to learn Singular Values (within 0.01)")
    plt.legend()
    plt.show()
    return


@app.cell
def _(S, S_E, jnp, model2, np, plt):
    U_E_f, S_E_f, Vh_E_f = jnp.linalg.svd(model2.layer2.kernel.value.T @ model2.layer1.kernel.value.T, full_matrices=False)

    # Create 3 subplots stacked vertically, forcing them to share the same y-axis scale
    fig_2, axes2 = plt.subplots(nrows=1, ncols=4, sharey=True, sharex=True, figsize=(8, 4))

    # Subplot 1: S
    axes2[0].bar(jnp.arange(len(S)), S, alpha=0.8, color='blue')
    axes2[0].set_title('S')

    # Subplot 2: S_E_f
    axes2[1].bar(jnp.arange(len(S_E_f)), S_E_f, alpha=0.8, color='orange')
    axes2[1].set_title('S_E_f')

    # Subplot 3: S_E
    axes2[2].bar(jnp.arange(len(S_E_f)), S_E, alpha=0.8, color='green')
    axes2[2].set_title('S_E')

    axes2[3].bar(jnp.arange(len(S_E_f)), np.abs(S - S_E_f), alpha=0.8, color='Red')
    axes2[3].set_title('Residual between S_E_f and S')

    plt.tight_layout()
    plt.show()
    return (Vh_E_f,)


@app.cell
def _(Vh, Vh_E, Vh_E_f, Vin_hist, plt):
    fig3, ax3 = plt.subplots(1, 4, gridspec_kw={'wspace': 1}, figsize=(12, 6))

    im_1_1 = ax3[0].imshow(Vh_E, cmap="PiYG")
    ax3[0].set_title('Snapshot')
    fig3.colorbar(im_1_1, ax=ax3[0], fraction=0.046, pad=0.04)

    im_1_2 = ax3[1].imshow(Vh_E_f, cmap="PiYG")
    ax3[1].set_title('Realized (test)')
    fig3.colorbar(im_1_2, ax=ax3[1], fraction=0.046, pad=0.04)

    im_1_3 = ax3[2].imshow(Vin_hist[-1], cmap="PiYG")
    ax3[2].set_title('Realized (orig)')
    fig3.colorbar(im_1_3, ax=ax3[2], fraction=0.046, pad=0.04)

    im_1_4 = ax3[3].imshow(Vh, cmap="PiYG")
    ax3[3].set_title('(Data)')
    fig3.colorbar(im_1_3, ax=ax3[3], fraction=0.046, pad=0.04)

    fig3.suptitle("Right Singular Vectors")
    plt.show()
    return


@app.cell
def _(Vh_E, Vin_hist, np, subspace_angles):
    from scipy.optimize import linear_sum_assignment

    # numpy.linalg.svd returns Vh; ROWS of Vh are the right singular vectors
    # Vh_real, Vh_opt : (n, n)
    # Calculate angles in radians and convert to degrees
    angles = np.degrees(subspace_angles(Vh_E.T, Vin_hist[-1].T))

    print(angles)              
    return


@app.cell
def _():
    return


if __name__ == "__main__":
    app.run()
