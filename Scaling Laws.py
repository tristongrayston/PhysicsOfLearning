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

    ## Why do we care about neural networks?
    Neural networks are one tool in a plethora of methods that were made to find patterns from data. People often forget that simpler methods of linear regression, random forests, and markov models are all extremely useful (and oft more robust) in the same domain that neural networks find themselves in. In fact, statisticians have and will continue to achieve novel and insightful findings whilst steering clear of neural networks entirely. Why then has this particular tool captured the attention of the world? What exactly makes it different?

    ### Generalization

    There's likely more than one reason for this focus, but for the purposes of this deck we can highlight the generalization components of neural networks. What do we mean by generalization?

    Suppose we have a set of data $D = (x, y)_{i=0}^N$ that originated from some unknown distribution $P$. We can define a function $f: X \to Y$, and some metric loss $L: (Y, Y) \to \mathbb{R}$. Then we can define two terms:

    *Empirical Risk Minimization*: Consider the set of functions $F$. The empirical risk minimizing functions are the set of functions $F^e = \{\inf_{f} L(f(x), y), \forall (x, y) \in D\}$.

    *Population Risk Minimization*: A function that minimizes population loss is the set of functions $\{ \inf_{f^*} L(f^*(x), y), \forall (x, y) \sim P \}$

    So a generalizing function is one that minimizes population risk.

    Now, many functions can do this, or approximately do this. For example, we can take

    [Empirical Findings]
    []
    []
    []
    """)
    return


@app.cell
def _(mo):
    mo.md(r"""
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
