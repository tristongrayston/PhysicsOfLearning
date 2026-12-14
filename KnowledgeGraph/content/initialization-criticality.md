# Criticality at Initialization (Edge of Chaos)

Initialize weights with variance $\sigma_w^2/n$ and biases with variance $\sigma_b^2$, and push two inputs through a deep random network. How their similarity evolves with depth depends on $(\sigma_w^2, \sigma_b^2)$ and the activation (Poole et al. 2016; Schoenholz et al. 2017).

- **Ordered phase:** distinct inputs are pulled together, so deep layers cannot tell them apart. Gradients vanish.
- **Chaotic phase:** nearby inputs are pushed apart until their representations decorrelate. Gradients explode.
- **Critical line (edge of chaos):** neither happens, and input similarity is preserved with depth.

## Why it is called mean-field theory

At large width, each pre-activation $z_i = \sum_j W_{ij}\,\phi(h_j) + b_i$ is a sum of many independent random terms, so by the central limit theorem it is Gaussian. Its variance is fixed by the layer before:

$$q^{\ell+1} = \sigma_w^2\, \mathbb{E}_{z \sim \mathcal{N}(0,1)}\!\left[\phi\big(\sqrt{q^{\ell}}\, z\big)^2\right] + \sigma_b^2 .$$

This is the same move as the Weiss molecular field in *Mean-Field Theory*. There, each spin's fluctuating neighbours are replaced by their average field. Here, each unit's fluctuating inputs are replaced by a Gaussian whose variance is set self-consistently. Deep in the network the variance settles at a fixed point $q^* = \sigma_w^2\mathbb{E}[\phi(\sqrt{q^*}z)^2] + \sigma_b^2$, the analogue of the Weiss equation. The same reasoning gives a map for the correlation between two inputs. The ordered and chaotic phases are whether its fixed point at correlation $1$ is stable, with $\chi_1 = \sigma_w^2\mathbb{E}[\phi'(\sqrt{q^*}z)^2]$ playing the role of its slope (see *ODEs & Dynamical Systems*).

## Depth scale

Off criticality, signals and gradients grow or shrink exponentially over a **depth scale** $\xi$, which diverges at criticality. Networks much deeper than $\xi$ get no useful gradient signal. This was the original argument that deep networks must be initialized near criticality. Residual connections with LayerNorm make a network critical for any initialization (Doshi, He & Gromov 2023), so modern architectures get criticality from their design rather than from tuning $\sigma_w$.

## Physics view

- The transition behaves like a magnet's: weight variance plays the role of temperature and $\xi$ that of the correlation length. Activations fall into universality classes with shared critical exponents (Roberts, Yaida & Hanin 2022).
- At infinite width a randomly initialized network is a **Gaussian process**, a free field theory. Finite width adds non-Gaussian corrections that act like interactions (Halverson, Maiti & Stoner 2021).

## Where it shows up

- *Solution Biases*: "Criticality: the variance of the initialization" and the physics analogies.
- *Networks Learn Coarse Concepts First*: the free vs interacting picture (linear network as a free theory).
