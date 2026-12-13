# Tools for Representational Alignment (RSM, CKA, Principal Angles)

A **representation** is the vector of activations a network produces at a layer for each input. Two networks' representations can't be compared neuron by neuron, because neurons can be permuted, rotated or rescaled without changing what is encoded. Similarity measures are built to ignore those transformations.

## Representational similarity matrix (RSM)

Stack a layer's activations on $M$ inputs as $H \in \mathbb{R}^{d\times M}$ (neurons × inputs) and center each neuron across inputs to get $H_c$. Then

$$K = H_c^\top H_c \in \mathbb{R}^{M\times M}$$

records how similar the layer finds every pair of inputs. $K = \sum_j v_j v_j^\top$ is a sum of one rank-one term per neuron, and it is unchanged by rotating or permuting neurons. $K$ is the (centered) **Gram matrix** of the inputs' representations, i.e. a linear kernel.

## Linear CKA

**Centered kernel alignment** compares two RSMs on the same inputs (Kornblith et al. 2019):

$$\mathrm{CKA}(A, B) = \frac{\langle K_A, K_B\rangle_F}{\lVert K_A\rVert_F\,\lVert K_B\rVert_F}.$$

It ranges from 0 to 1 and equals 1 when the representations match up to rotation and isotropic scaling. It is *not* invariant to rescaling individual neurons, which ReLU networks allow without changing their function (see *Parameter Symmetries*), so networks computing the same function can have CKA well below 1. A stricter alternative is to fit a linear map from one layer to the other and score it ($R^2$) on held-out inputs.

## Principal angles

To compare *subspaces*, for example learned singular vectors against the data's, compute the **principal angles** between them. If $Q_A, Q_B$ have orthonormal columns, the cosines of the angles are the singular values of $Q_A^\top Q_B$. Subspaces are the right object when directions inside them are not unique, as in degenerate blocks of modes.

## Where it shows up

- *Similar Representations*: RSMs, linear CKA and linear-map $R^2$ between networks.
- *Networks Learn Coarse Concepts First*: principal angles between learned and true mode subspaces.
- *Universal Phenomena*.
