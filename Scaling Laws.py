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

    Training with neural networks is a funny thing. Generally speaking, we know how neural networks learn. The science of gradient descent is well documented and specified. But we don't know *why* they learn. If we define learning as the process of generalization, the process of interpolating to data some agent or model has not seen, the factors determining this process have not been fully defined.

    There have been a few papers that have surfaced detailing that our training performance is almost seperable from our generalization$^{\text{1, 2}}$, where the training performance is a demonstration of knowing how we learn, and generalization is typically measured by test performance.

    In other words, generalization is at this moment an observed quantity. And for an observed quantity, we can ask empirical scientists for some insights regarding when we might see it and how we might promote it. By scanning various training runs, we can set various elements of that process under investigation and hold everything else constant, we can fit a curve to whatever pattern we find (should we find a pattern at all) and then have some best practices for how best to train these models.

    For those looking to find some elegant theory on the movement of these models through parameter space, these practices give us a top-down perspective on what might be interesting to look for.
    """)
    return


@app.cell
def _(mo):
    mo.md(r"""
    Resources:

    1. [Understanding deep learning requires rethinking generalization](https://arxiv.org/pdf/1611.03530)
    2. [A Closer Look at Memorization in Deep Networks](https://arxiv.org/pdf/1706.05394)
    """)
    return


@app.cell
def _():
    return


if __name__ == "__main__":
    app.run()
