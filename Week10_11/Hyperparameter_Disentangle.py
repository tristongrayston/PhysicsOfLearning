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

    return


@app.cell
def _():
    # Data creation, identical to Mathematical Theory of Semantic Dev

    return


app._unparsable_cell(
    r"""
    Jax model, identical to Math Theory of Semantic Dev
    """,
    name="_"
)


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
