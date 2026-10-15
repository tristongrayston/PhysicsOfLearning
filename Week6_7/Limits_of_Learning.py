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

    In this blog post, we cover the basic ideas of lazy learning, rich/feature learning and the mean field perspectives on learning. This is by no means an exahustive list on learning limits.

    ## Core Ideas
    """)
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ### Lazy Training Dynamics

    [What is lazy training]

    How different are a models weights from the point that is starts learning to the point that it stops, given that you have some guarentee that the model is atleast performing well on the training set? You might have some intuition that if the model is learning anything at all, it would have to be considerably different from these two points in time. It turns out, this is not nessessarily the case.

    Lazy training is the term used for when a model...
    1. has weights that do not move far from initialization.
    2. has weights that update in a similar fashion to its linearized model.

    Here, we define linearized model to be the first order taylor series expansion around the initialization.



    In other words, it is the phenomena that occurs when your model's weights stay confined within some small region. This occurs despite training loss decreasing.



    [When does it come about (i.e. what limit)]



    [What are the positives +]

    [What are the negatives -]
    """)
    return


@app.cell
def _(mo):
    mo.image(src=mo.notebook_location() / "public" / "lazy_training.png", width=400)
    return


@app.cell
def _(mo):
    mo.md(r"""
    ### Rich Training Dynamics

    [What is rich training]

    Rich Training Dynamics are probably best thought about as 'not lazy training'. In other words, you have a model that moves far from it's initiaized weights.

    [When does it come about (i.e. what limit)]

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


    ## Computational Examples

    ## Glossary

    ## Resources:

    - On Lazy Training in Diff Programming
    - A mean field view of the landscape of two-layer neural networks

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


@app.cell
def _():
    return


@app.cell
def _():
    return


if __name__ == "__main__":
    app.run()
