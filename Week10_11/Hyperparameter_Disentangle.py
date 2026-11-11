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


@app.cell
def _(learning_rate):
    # Put the experiment or visualization here.
    print(f"Learning rate: {learning_rate.value}")
    return


if __name__ == "__main__":
    app.run()
