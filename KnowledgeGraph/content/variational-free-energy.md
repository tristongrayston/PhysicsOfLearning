# Variational Free Energy (Gibbs–Bogoliubov–Feynman)

## A free energy for any distribution

Take a system with energy $H(s)$ at temperature $T$, whose true equilibrium distribution is the Boltzmann distribution $p(s) = e^{-\beta H(s)}/Z$, with free energy $F = -k_B T \ln Z$. For *any* distribution $q$ over microstates, define the score

$$F[q] = \langle H \rangle_q - T\, S[q], \qquad S[q] = -k_B \sum_s q(s) \ln q(s).$$

In words: the average energy under $q$, minus the temperature times how spread out $q$ is. Expanding the KL divergence $\mathrm{KL}(q\,\|\,p) = \sum_s q(s)\ln\frac{q(s)}{p(s)}$ (see *Entropy, KL Divergence & Cross-Entropy*) gives

$$F[q] - F = k_B T \cdot \mathrm{KL}(q \,\|\, p) \;\ge\; 0.$$

So the Boltzmann distribution is the unique distribution that minimizes $F[q]$, and its minimum value is $F$. This is the **Gibbs variational principle**. Every other distribution scores higher, by an amount that measures how far it is from the truth.

## The Gibbs–Bogoliubov–Feynman inequality

Take $q = p_0$, the Boltzmann distribution of a simpler trial energy $H_0$ that we can solve. Using $F_0 = \langle H_0 \rangle_0 - T S_0$:

$$F \;\le\; F_0 + \langle H - H_0 \rangle_0 .$$

**Direct proof.** $Z = \sum_s e^{-\beta H} = Z_0 \langle e^{-\beta (H - H_0)} \rangle_0 \ge Z_0\, e^{-\beta \langle H - H_0 \rangle_0}$ by Jensen's inequality ($\mathbb{E}[f(X)] \ge f(\mathbb{E}[X])$ for convex $f$, here $f = e^{x}$). Taking $-k_B T \ln$ of both sides gives the inequality.

## The recipe

1. Pick a family of distributions you can calculate with.
2. Compute the score $F[q]$ for each member.
3. Take the member with the lowest score. It is the closest the family gets to $p$ in KL divergence, and its score is an upper bound on $F$.

**Mean-field theory** is this recipe with independent units, $q(s) = \prod_i q_i(s_i)$. For the Ising model, minimizing over $q$ gives exactly the Weiss self-consistency equation $m = \tanh\big(\beta(h + zJm)\big)$.

## In machine learning: the ELBO

For a latent-variable model, the posterior $p(z \mid x) = p(x, z)/p(x)$ is a Boltzmann distribution with energy $H(z) = -\ln p(x, z)$, $k_B T = 1$ and partition function $Z = p(x)$. Then $F = -\ln p(x)$ and

$$F[q] = -\big(\mathbb{E}_q[\ln p(x, z)] + \mathrm{H}[q]\big) = -\mathrm{ELBO}(q).$$

The inequality $F \le F[q]$ is $\ln p(x) \ge \mathrm{ELBO}(q)$. Maximizing the ELBO minimizes $\mathrm{KL}(q \,\|\, p(z \mid x))$. Choosing a fully factorized $q$ is called **mean-field variational inference** for this reason.

## Where it shows up

- *Mean-Field Theory*: the inequality justifies the Weiss approximation as the best independent-spin distribution.
