# /// script
# requires-python = ">=3.14"
# dependencies = [
#     "flax>=0.12.12",
#     "jax>=0.12.1",
#     "marimo>=0.23.3",
#     "matplotlib>=3.11.2",
#     "numpy>=2.5.5",
#     "optax>=0.2.9",
# ]
# ///

import marimo

__generated_with = "0.25.2"
app = marimo.App()


@app.cell
def _():
    import marimo as mo
    import jax.numpy as jnp
    import numpy as np
    import matplotlib.pyplot as plt
    from flax import nnx
    import optax
    from jax.flatten_util import ravel_pytree

    return (mo,)


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    # Universal Phenomena

    [NN's as universal function approximators likely have some set of properties which detail how they train]
    [We will talk about them here.]
    """)
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ## Inductive Biases in Learning

    [Basis question: supposing a model is given a specific set of data, are there biases involved in which solutions are selected?]

    [Areas of the weight space have solution biases, lazy training regime]
    [Low init has 'alignment' properties with the task solution]
    [Shown as an assumption in Saxe 2019, also shown in Min et al 2024, "Early Neuron Alignment in Two-layer ReLU Networks with
    Small Initialization"]
    """)
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ## Universal Structure in Data

    [Basis question: Are there sets of data that are learned in similar ways across neural networks?]

    [No universal (identifiable) structure that informs how neural networks represent information.]
    [We might be able to take advantage of the idea that models learn types of data more cleanly.]
    [Perhaps in the search for a dataset which is well understood by a network, we might be informed of more general properties that help us understand how neural networks broadly process information]

    [Hierarchical Structure in Data, The Random Hierarchy Model]
    [generalized hierarchy model, each level of the hierarchy returns a class set of classes which determine unique the lower level features.]
    ^^ maybe explain this in more detail, something liek 4 sentences?

    [Introduce a metric for judging invariance to 'synonyms' at different levels of the neural network]
    [Show that neural network both generalizes and is invariant to synonyms at set dataset sizes]

    [Also saxe 2019, with the modes]
    [Mode learning is similar, given a hierarchical structure of the dataset you can analytically determine modes, corresponding to differentiating features of the dataset.]
    [The modes apply to more datastructures than hierarchical data.]
    """)
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ## Universal Representations

    [Basis question: Is the way that neural networks represent information unique or do they converge to similar representations?]

    [Platonic Representation Hypothesis basis, don't go to in detail here]

    [Theiss 2026, Representations and symmetry]

    [Convergent World Representations]
    """)
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    # Sources:

    **Inductive Biases in Learning**

    - Chizat, L., Oyallon, E., & Bach, F. (2019). [On Lazy Training in Differentiable Programming](https://arxiv.org/abs/1812.07956). *NeurIPS 2019*.
    - Saxe, A. M., McClelland, J. L., & Ganguli, S. (2019). [A mathematical theory of semantic development in deep neural networks](https://www.pnas.org/doi/10.1073/pnas.1820226116). *PNAS*, 116(23), 11537–11546.
    - Min, H., Mallada, E., & Vidal, R. (2024). [Early Neuron Alignment in Two-layer ReLU Networks with Small Initialization](https://arxiv.org/abs/2307.12851). *ICLR 2024*.

    **Universal Structure in Data**

    - Cagnetta, F., Petrini, L., Tomasini, U. M., Favero, A., & Wyart, M. (2024). [How Deep Neural Networks Learn Compositional Data: The Random Hierarchy Model](https://arxiv.org/abs/2307.02129). *Physical Review X*, 14, 031001.
    - Saxe, McClelland & Ganguli (2019), listed above.

    **Universal Representations**

    - Huh, M., Cheung, B., Wang, T., & Isola, P. (2024). [The Platonic Representation Hypothesis](https://arxiv.org/abs/2405.07987). *ICML 2024*.
    - Theiss, M., Braun, L., Saxe, A. M., & Grant, E. (2026). [Parameter Symmetries Determine Representational Geometry in Overparameterized Nonlinear Networks](https://arxiv.org/abs/2609.39078). *NeurIPS 2026*.
    - Park, C. F. (2026). [Convergent World Representations and Divergent Tasks](https://arxiv.org/abs/2602.00533). *ICML 2026*.
    """)
    return


if __name__ == "__main__":
    app.run()
