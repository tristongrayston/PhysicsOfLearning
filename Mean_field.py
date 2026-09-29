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
    # The problem mean field theory solves

    If we have a system that interacts with one another where the system contains N seperate entities that all bounce around and engage with each other in some capacity, how could we analyze the behaviour of the system?

    If we simply care about the rough behaviours, we can split the n seperate entities up independently by considering their average interaction patterns. Something akin to $E[E[X|Y]] = E[X]$.

    We replace the interactions of each variable with each other variable with the interactions with each variable to the average of all other variables.
    """)
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    # The corresponding foundation of Mean Field Theory
    """)
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ## Boltzmann Distribution

    The boltzmann distribution gives us the probability of a particular microstate given a macrostate of the system. In other words, if the macrostate is how much energy a system has, a microstate would describe the probability of the 'energies' of each individual particle. This might not be precise, but it might be good enough for now.

    $$p(s) = \frac{\exp(-\beta H(s))}{Z}, Z= \sum_s \exp(\beta H(s)), \beta = \frac{1}{k_\beta T}$$
    """)
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ## Ising Model
    """)
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ## Weiss Molecular Field Theory
    """)
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ## Gibbs-Bogoliubov-Feynman Inequality
    """)
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ## Landau theory
    """)
    return


if __name__ == "__main__":
    app.run()
