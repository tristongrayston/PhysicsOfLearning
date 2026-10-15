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
    ## Introduction / Reading Guide

    It's often a useful tool in quantitative sciences to consider what happens when we push things towards their natural limit. Physicists use this all the time, for example, to derive useful insights about pressure, or the quantum world. How might we apply that analytical tool to learning with neural networks? As in, if can we analyze the behaviour of neural networks if we consider some of its attributes at scale?

    In this blog post, we cover the basic ideas of lazy learning, rich/feature learning and the mean field perspectives on learning.

    ## Core Ideas

    The first guess of what you might do with this idea is scaling the width and the depth.

    [insert image of 2 layer neural network with arrows at it's depth pointing outwards]


    ## Computational Examples

    ## Glossary

    ## Resources:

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


@app.cell
def _():
    return


if __name__ == "__main__":
    app.run()
