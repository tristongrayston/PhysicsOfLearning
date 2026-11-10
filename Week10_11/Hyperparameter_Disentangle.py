import marimo

app = marimo.App()


@app.cell
def _():
    import marimo as mo
    return (mo,)


@app.cell
def _(mo):
    mo.md("# Hyperparameter Disentanglement")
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