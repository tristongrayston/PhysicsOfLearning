import marimo

__generated_with = "0.25.2"
app = marimo.App(width="medium")


@app.cell
def _():
    import marimo as mo

    return (mo,)


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ## Areas of the Weight Space have Particular Solution Biases

    How does a neural network find its solution? Give two networks an identical training regime (the same data, identically shaped models with identical hyperparameters, trained for the same amount of time) and change only the random seed. Why do they still end up at different solutions?

    As it turns out, the initialization determines a great deal about the final solution, including whether the model generalizes at all (Chizat, Oyallon & Bach 2019; Woodworth et al. 2020).
    """)
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ### Large initializations barely move: lazy training

    Suppose you initialize a neural network with $n$ parameters, so that it starts at a point in parameter space $\mathbb{R}^n$. We can represent that initialization as a vector $w_0$ from the origin. What can we say about this vector? Chizat, Oyallon & Bach (2019) scale the model's output by a factor $\alpha$ and prove that when $\alpha$ is large enough, the model undergoes *lazy training*. For positively homogeneous networks (for example ReLU networks without biases), scaling the output by $\alpha$ is the same as scaling the initialization vector, so a large $\alpha$ means a large-magnitude $w_0$. Lazy training implies two things:

    1. Throughout training, the model stays close to its first-order Taylor expansion around $w_0$, so gradient descent behaves like a kernel method with the tangent kernel fixed at initialization.
    2. The distance the parameters travel from $w_0$ to a minimizer of the empirical risk scales as $1/\alpha$.

    If $\alpha$ is large, training is lazy. Chizat et al. show that a small $\alpha$ breaks laziness, and Woodworth et al. (2020) show for simple models that small initializations instead give *rich* training, where the network learns features. This gives those building neural network systems a general rule for how to begin training.

    Nothing in the theorem requires $w_0$ to be random: a pre-trained model is just another starting point, and fine-tuning is often well described by the same linearization (Malladi et al. 2023). What decides laziness is the model's scale and Jacobian at $w_0$, not how $w_0$ was produced.

    This suggests a tension: small initializations are the most flexible, yet learning grows the weight norm, carrying the network toward the large-norm region where it moves least. If so, the flexibility that makes a first task learnable is spent learning it, the hypothesis taken up in the "Connection to Other Ideas" cell of `Networks_Learn_Coarse_Concepts_First.py`.
    """)
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ### Small initializations align with the task

    Chizat et al.'s result is a statement about large $\alpha$: the parameters only need to travel a distance proportional to $1/\alpha$, so a large enough model never leaves the region where it is effectively linear. Leaving that region is what lets the features change, but the theorem says nothing about what they become; it shows only that small $\alpha$ is not lazy. So what happens in the opposite limit, when $\alpha$ is small enough that the weights start near the origin?

    Saxe, McClelland & Ganguli's (2014, 2019) exact solutions *assume* decoupled initial conditions, in which the weights already line up with the singular modes of the input–output correlation matrix. They argue that a small random initialization quickly reaches such a state, but they do not prove it. In the basis of the data's singular vectors, each weight matrix is then diagonal, the two layers have equal diagonal entries (they are *balanced*), and every off-diagonal entry is zero. That is what decouples the modes, so each one is learned independently, as in `Networks_Learn_Coarse_Concepts_First.py`.

    Atanasov, Bordelon & Pehlevan (2022) study this alignment directly, solving it exactly for deep linear networks trained from small initialization on whitened data and testing it numerically in nonlinear networks. They call it the *silent alignment effect*: while the loss is still on its initial plateau, the network's tangent kernel rotates into alignment with the target and only then grows in scale, so the trained network behaves like kernel regression with its final kernel. With anisotropic (non-whitened) inputs the alignment overlaps with the loss decrease, and this description breaks down.
    """)
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ### Criticality: the variance of the initialization

    Criticality is a property of the initialization's variance: for weights with variance $\sigma_w^2/n$ and biases with variance $\sigma_b^2$, a critical line separates two phases of how signals move through a deep network (Poole et al. 2016; Schoenholz et al. 2017). In the ordered phase the network pulls distinct inputs together until deep layers cannot tell them apart; in the chaotic phase it pushes nearby inputs apart until their representations decorrelate. At criticality neither happens, and the similarity between inputs is preserved with depth.

    The phase is set by $\sigma_w^2$, $\sigma_b^2$ and the activation, not by depth, but depth decides how much it matters: off criticality, signals and gradients grow or shrink exponentially over a depth scale $\xi$, and $\xi$ diverges at criticality.

    The older view, from Schoenholz et al. (2017), was that deep networks must start near criticality to train at all, because networks deeper than a few $\xi$ get no useful gradient signal. Modern architectures relax this rather than overturn it: Doshi, He & Gromov (2023) show that residual connections combined with LayerNorm make a network critical for any initialization, so criticality comes from the architecture instead of from tuning $\sigma_w$.
    """)
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ## Physics Analogies

    #### Neural networks at initialization as quantum field theory

    At infinite width a randomly initialized network is a Gaussian process, which is a free field theory, and finite width adds non-Gaussian corrections that act like interactions and can be computed with Feynman diagrams ([Halverson, Maiti & Stoner 2021](https://doi.org/10.1088/2632-2153/abeca3)). This is the same free-versus-interacting picture used for the linear network in `Networks_Learn_Coarse_Concepts_First.py`.

    #### Switching between rich and lazy as a conservation law (Noether's theorem)

    Under gradient flow every continuous symmetry of the loss gives a conserved quantity, as in Noether's theorem (Kunin et al. 2021); the rescaling symmetry of a two-layer network conserves the imbalance $W_1 W_1^\top - W_2^\top W_2$. Kunin et al. (2024) show that this conserved imbalance, fixed at initialization, decides how quickly a network enters the rich regime, so the choice between rich and lazy is set by a conservation law.

    #### Criticality and ferromagnets

    The ordered-to-chaotic transition behaves like a magnetic phase transition, with the weight variance playing the role of temperature and the correlation length $\xi$ diverging at the critical point. Roberts, Yaida & Hanin (2022) make this precise, introducing criticality for deep linear networks in Ch. 3 and sorting activations into universality classes with shared critical exponents in Ch. 5.
    """)
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ## Glossary
    - **Lazy training:** training in which the parameters barely move from initialization, so the network behaves like its linearization around $w_0$, a kernel method with a fixed kernel.
    - **Rich training:** training from small initial weights in which the network substantially changes its internal features, rather than acting like a fixed-feature kernel method.
    - **Generalization:** how well a model performs on new data from the same distribution, rather than on the examples it was trained on.
    - **Parameter space (weight space):** the space of all possible weight settings of a network, where each point is one model and training traces a path through it.
    - **Empirical Risk Minimization (ERM):** training a model by minimizing its average loss on the training set, used as a stand-in for the true loss over the whole data distribution.
    - **Population loss:** the expected loss over the whole data distribution, which ERM approximates using a finite training set.
    - **Feature learning:** a change, during training, in the internal representation a network computes from its inputs, as opposed to only reweighting fixed features.
    - **Kernel / neural tangent kernel (NTK):** a kernel measures the similarity between pairs of inputs; the NTK $\Theta(x, x') = \nabla_w f(x) \cdot \nabla_w f(x')$ measures how a gradient step on one input changes the output on another.
    - **Balanced weights:** layer weights with $W_1 W_1^\top = W_2^\top W_2$, so each mode is shared equally between the two layers.
    - **Silent alignment:** the rotation of the tangent kernel toward the task during the initial loss plateau, before the kernel grows and the loss drops.
    - **Criticality (edge of chaos):** the initialization variance at the boundary between the ordered and chaotic phases, where signals neither collapse nor blow up with depth.
    - **Ordered and chaotic phases:** in the ordered phase, deep layers map distinct inputs to nearly the same representation; in the chaotic phase, nearby inputs end up decorrelated.
    - **Depth scale $\xi$:** the number of layers over which a signal about input differences survives off criticality; it diverges at criticality.
    """)
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ## References
    - Chizat, Oyallon & Bach (2019). On lazy training in differentiable programming. *NeurIPS*.
    - Woodworth et al. (2020). Kernel and rich regimes in overparametrized models. *COLT*.
    - Malladi, Wettig, Yu, Chen & Arora (2023). A kernel-based view of language model fine-tuning. *ICML*.
    - Saxe, McClelland & Ganguli (2014). Exact solutions to the nonlinear dynamics of learning in deep linear neural networks. *ICLR*.
    - Saxe, McClelland & Ganguli (2019). A mathematical theory of semantic development in deep neural networks. *PNAS*.
    - Atanasov, Bordelon & Pehlevan (2022). Neural networks as kernel learners: The silent alignment effect. *ICLR*.
    - Poole, Lahiri, Raghu, Sohl-Dickstein & Ganguli (2016). Exponential expressivity in deep neural networks through transient chaos. *NeurIPS*.
    - Schoenholz, Gilmer, Ganguli & Sohl-Dickstein (2017). Deep information propagation. *ICLR*.
    - Doshi, He & Gromov (2023). Critical initialization of wide and deep neural networks using partial Jacobians: General theory and applications. *NeurIPS*.
    - Halverson, Maiti & Stoner (2021). [Neural networks and quantum field theory](https://doi.org/10.1088/2632-2153/abeca3). *Machine Learning: Science and Technology*.
    - Kunin, Sagastuy-Brena, Ganguli, Yamins & Tanaka (2021). Neural mechanics: Symmetry and broken conservation laws in deep learning dynamics. *ICLR*.
    - Kunin, Raventós, Dominé, Chen, Klindt, Saxe & Ganguli (2024). Get rich quick: exact solutions reveal how unbalanced initializations promote rapid feature learning. *NeurIPS*.
    - Roberts, Yaida & Hanin (2022). *The Principles of Deep Learning Theory*. Cambridge University Press.
    """)
    return


if __name__ == "__main__":
    app.run()
