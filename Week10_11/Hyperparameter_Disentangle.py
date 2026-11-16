import marimo

__generated_with = "0.25.2"
app = marimo.App()


@app.cell
def _():
    import marimo as mo

    return (mo,)


@app.cell
def _(mo):
    mo.md("""
    # Hyperparameter Disentanglement

    [Are optimization hyperparameters a concern primarily for engineers of learning systems or the scientists?]

    [Can you roughly divorce hyperparameters from the science of how these systems learn and generalize?]

    [Intuitively, you might assume that hyperparameters account for a small factor of performance deviations.]

    [After all, would you pick a model sensitive to hyperparameters?]

    [While the range of hyperparameters is probably more of a specific engineering practice, what happens to models during the optimization process can be illuminated by certain sources of hyperparameter tuning]
    """)
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ## Edge of Stability

    [What it is?]

    [Why is it important?]
    """)
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ### Examples of models performing at the Edge of Stability

    ### Modellable trajectory
    """)
    return


@app.cell
def _(mo):
    learning_rate = mo.ui.slider(0.001, 0.1, value=0.01, label="Learning rate")
    learning_rate
    return (learning_rate,)


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
 
    """)
    return


@app.cell
def _(learning_rate):
    # Put the experiment or visualization here.
    print(f"Learning rate: {learning_rate.value}")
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
    # Imports
    import jax
    import jax.numpy as jnp
    import numpy as np
    import matplotlib.pyplot as plt
    from flax import nnx
    import optax
    from jax.flatten_util import ravel_pytree

    return jax, jnp, nnx, optax


app._unparsable_cell(
    r"""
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
    """,
    name="_"
)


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
def _(X, Y, jax, jnp, nn, nnx, optax, train_step):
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
    # so we can take the gradient vectors. 

    def obtained_sharpnesses(grads):
        v_grads, _ = jax.flatten_util.ravel_pytree(grads)
        kernel_grads = jnp.dot(v_grads, v_grads.T)
        sha_U, sha_S, sha_Vh = jnp.linalg.svd(kernel_grads, full_matrices=False)
        delta_eigenvals.append(sha_S) 

    hidden_layer = 8
    model = nn(8, hidden_layer, 15, rngs=nnx.Rngs(0))
    optimizer = nnx.Optimizer(model, optax.sgd(learning_rate = 0.2), wrt=nnx.Param) 

    for step in range(500):
        loss, grads = train_step(model, optimizer, X, Y)
        obtained_sharpnesses(grads)
        losses.append(loss)
        obtained_alphas(model)


    return


@app.cell
def _():
    #Figures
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
