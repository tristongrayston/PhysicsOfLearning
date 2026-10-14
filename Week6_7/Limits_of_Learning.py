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
    Papers:

    - On Lazy Training in Diff Programming
    - A mean field view of the landscape of two-layer neural networks
    -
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


@app.cell
def _():
    return


if __name__ == "__main__":
    app.run()
