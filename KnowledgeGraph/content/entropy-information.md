# Entropy, KL Divergence & Cross-Entropy

Three quantities built from $-\log p$ connect statistical physics to machine learning: entropy measures uncertainty, KL divergence measures how wrong a model is, and cross-entropy (their sum) is the loss most networks are trained on. This page gives the core ideas only.

## Surprise

When an event of probability $p$ happens, its **surprise** (or information) is

$$I = -\log p .$$

A certain event ($p = 1$) carries no surprise, and rare events carry a lot. Surprises of independent events add, because probabilities multiply: $-\log(p\,q) = -\log p - \log q$. With $\log_2$ the unit is the **bit**: a fair coin flip carries 1 bit.

> For a more in-depth dive, see 3Blue1Brown's [*Solving Wordle using information theory*](https://www.3blue1brown.com/lessons/wordle).

## Entropy

The **entropy** of a distribution is its average surprise:

$$S[p] = -\sum_x p(x) \log p(x) .$$

It is $0$ when one outcome is certain, and it is largest, $\log n$, when all $n$ outcomes are equally likely. If a system is equally likely to be in any of $\Omega$ states, its entropy is exactly $\log \Omega$. So entropy is the log of the *number of states the system effectively occupies*.

Physicists write the same formula with a factor of Boltzmann's constant, $S = -k_B \sum_s p(s)\ln p(s)$ (the Gibbs entropy). This is the $S$ in the free energy $F = E - TS$: at high temperature, the system favours states that are numerous (high $S$) over states that are low in energy.

> For a more in-depth dive, see 3Blue1Brown's [*Solving Wordle using information theory*](https://www.3blue1brown.com/lessons/wordle), which builds entropy as expected information.

## KL divergence

Suppose the data come from $p$ but your model says $q$. The **Kullback–Leibler divergence** is the extra surprise you suffer, on average, from using the wrong distribution:

$$\mathrm{KL}(p \,\|\, q) = \sum_x p(x) \log \frac{p(x)}{q(x)} .$$

It is never negative, and it is zero only when $q = p$. **Proof:** $-\log$ is convex, so Jensen's inequality ($\mathbb{E}[f(X)] \ge f(\mathbb{E}[X])$ for convex $f$) gives

$$\mathrm{KL}(p\,\|\,q) = \mathbb{E}_p\!\left[-\log\frac{q}{p}\right] \ge -\log \mathbb{E}_p\!\left[\frac{q}{p}\right] = -\log \sum_x q(x) = -\log 1 = 0 .$$

KL is not symmetric, $\mathrm{KL}(p\|q) \ne \mathrm{KL}(q\|p)$ in general, so it is not a distance in the geometric sense.

> For a more in-depth dive, see 3Blue1Brown's [*Cross-entropy: Compression ratios as loss functions*](https://www.3blue1brown.com/lessons/cross-entropy), which covers cross-entropy and its relationship to KL divergence.

## Cross-entropy

The **cross-entropy** is the average surprise of the data measured with the model's probabilities:

$$H(p, q) = -\sum_x p(x)\log q(x) = S[p] + \mathrm{KL}(p \,\|\, q) .$$

Training a classifier or language model minimizes the cross-entropy loss, $-\frac1N\sum_i \log q(y_i \mid x_i)$, the average surprise of the true labels. The formula above says what that achieves: $S[p]$ is fixed by the data, so minimizing cross-entropy is the same as minimizing the KL divergence from the true distribution to the model.

**The entropy floor.** Since KL $\ge 0$, cross-entropy can never go below $S[p]$. Natural language is genuinely unpredictable (many next words are plausible), so its entropy is positive, and no language model, however large, can push its loss below that floor.

> For a more in-depth dive, see 3Blue1Brown's [*Cross-entropy: Compression ratios as loss functions*](https://www.3blue1brown.com/lessons/cross-entropy).

## Where it shows up

- *Statistical Mechanics Basics* and *Ising Model & Ferromagnets*: entropy in $F = E - TS$.
- *Variational Free Energy*: $F[q] - F = k_B T\,\mathrm{KL}(q\,\|\,p)$.
- *Neural Network Basics*: the cross-entropy loss.
- *Loss Is Set by Scale*: language-model loss is cross-entropy, and the entropy floor bounds the scaling law.
