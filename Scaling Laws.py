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
    # Scaling Laws

    If we're attempting to solve the dynamics of learning with neural networks,

    Training with neural networks is a funny thing. Generally speaking, we know how neural networks learn. The science of gradient descent is well documented and specified. But we don't know *why* they learn. If we define learning as the process of generalization, the process of interpolating to data some agent or model has not seen, the factors determining this process have not been fully defined. **Come back here, this is kinda gross.**

    There have been a few papers that have surfaced detailing that our training performance is almost seperable from our generalization$^{\text{1, 2}}$, where the training performance is a demonstration of knowing how we learn, and generalization is typically measured by test performance.

    In other words, generalization is at this moment an observed quantity, rather than a derived one. Through our observations, we can make various conclusions about how generalization might come into effect, for example, through large enough models and with large enough datasets. Empirical analysis of these features within learning may assist us in our search for a larger theory.
    """)
    return


@app.cell
def _(mo):
    mo.md(r"""
    ## Effects on Generalization via Scaling Model Size and Datasize
    """)
    return


@app.cell
def _(mo):
    mo.md(r"""
    ## Effects on Transformer Generalization via Scaling Model Size and Datasize

    ### Scaling N

    ### Scaling P

    ### Overfitting
    """)
    return


@app.cell
def _(mo):
    mo.md(r"""
    ## Derivations Describing the Phenomena
    """)
    return


@app.cell
def _(mo):
    mo.md(r"""
    Resources:

    1. [Understanding deep learning requires rethinking generalization](https://arxiv.org/pdf/1611.03530)
    2. [A Closer Look at Memorization in Deep Networks](https://arxiv.org/pdf/1706.05394)
    3. [Neural Mechanics, Symmetry and Broken Conservation Laws in Deep Learning Dynamics](https://arxiv.org/pdf/2012.04728)
    """)
    return


@app.cell
def _():
    return


if __name__ == "__main__":
    app.run()
