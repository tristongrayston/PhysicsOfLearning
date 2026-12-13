# Criticality at Initialization (Edge of Chaos)

Initialize weights with variance $\sigma_w^2/n$ and biases with variance $\sigma_b^2$, and push two inputs through a deep random network. How their similarity evolves with depth depends on $(\sigma_w^2, \sigma_b^2)$ and the activation (Poole et al. 2016; Schoenholz et al. 2017).

- **Ordered phase:** distinct inputs are pulled together, so deep layers cannot tell them apart. Gradients vanish.
- **Chaotic phase:** nearby inputs are pushed apart until their representations decorrelate. Gradients explode.
- **Critical line (edge of chaos):** neither happens, and input similarity is preserved with depth.

## Depth scale

Off criticality, signals and gradients grow or shrink exponentially over a **depth scale** $\xi$, which diverges at criticality. Networks much deeper than $\xi$ get no useful gradient signal. This was the original argument that deep networks must be initialized near criticality. Residual connections with LayerNorm make a network critical for any initialization (Doshi, He & Gromov 2023), so modern architectures get criticality from their design rather than from tuning $\sigma_w$.

## Physics view

- The transition behaves like a magnet's: weight variance plays the role of temperature and $\xi$ that of the correlation length. Activations fall into universality classes with shared critical exponents (Roberts, Yaida & Hanin 2022).
- At infinite width a randomly initialized network is a **Gaussian process**, a free field theory. Finite width adds non-Gaussian corrections that act like interactions (Halverson, Maiti & Stoner 2021).

## Where it shows up

- *Solution Biases*: "Criticality: the variance of the initialization" and the physics analogies.
- *Networks Learn Coarse Concepts First*: the free vs interacting picture (linear network as a free theory).
