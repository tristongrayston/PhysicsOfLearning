# Probability Basics

## Random variables and distributions

A **random variable** $X$ is a quantity whose value is uncertain, described by a **distribution** $P$: the probability $P(x)$ of each value (or a density $p(x)$ for continuous $X$). Two distributions appear everywhere in this course:

- **Bernoulli / coin flip:** $X = +1$ or $-1$ with probability $\frac12$ each. Hopfield patterns are built from these.
- **Gaussian (normal):** $X \sim \mathcal{N}(\mu, \sigma^2)$ with density $p(x) = \frac{1}{\sqrt{2\pi\sigma^2}} e^{-(x-\mu)^2/2\sigma^2}$, a bell curve centred on $\mu$ with width $\sigma$. Random weights at initialization are drawn from Gaussians.

## Expectation, variance, covariance

- **Expectation (mean):** $\mathbb{E}[X] = \sum_x x\,P(x)$, or $\int x\,p(x)\,dx$. It is linear: $\mathbb{E}[aX + bY] = a\,\mathbb{E}[X] + b\,\mathbb{E}[Y]$, always.
- **Variance:** $\operatorname{Var}(X) = \mathbb{E}\big[(X - \mathbb{E}X)^2\big] = \mathbb{E}[X^2] - (\mathbb{E}X)^2$, the average squared spread. The **standard deviation** $\sigma = \sqrt{\operatorname{Var} X}$ is the typical size of a fluctuation.
- **Covariance:** $\operatorname{Cov}(X, Y) = \mathbb{E}\big[(X - \mathbb{E}X)(Y - \mathbb{E}Y)\big]$, positive when $X$ and $Y$ tend to be large together. For a random vector $X \in \mathbb{R}^n$, the **covariance matrix** $\Sigma_{ij} = \operatorname{Cov}(X_i, X_j)$ collects them all. Its diagonal holds the variances, and its trace $\operatorname{tr}\Sigma = \sum_i \operatorname{Var}(X_i)$ is the total variance.

**Whitened data** has mean $0$ and covariance $\Sigma = I$: every direction has the same variance and no two are correlated.

## Independence and conditioning

- **Independence:** $P(X, Y) = P(X)\,P(Y)$. Then $\operatorname{Cov}(X, Y) = 0$, and variances add: $\operatorname{Var}(X + Y) = \operatorname{Var}X + \operatorname{Var}Y$.
- **i.i.d.:** samples that are independent and identically distributed, all drawn from the same $P$.
- **Conditional probability:** $P(X \mid Y) = P(X, Y)/P(Y)$, the distribution of $X$ once $Y$ is known.
- **Bayes' rule:** $P(Y \mid X) = \dfrac{P(X \mid Y)\,P(Y)}{P(X)}$, which turns a model of how data arise into a belief about hidden causes.
- **Law of total expectation:** $\mathbb{E}[\mathbb{E}[X \mid Y]] = \mathbb{E}[X]$. Averaging in stages gives the same answer, the idea behind replacing interactions with averages in mean-field theory.

## Averages of many samples

Given i.i.d. samples $x_1, \dots, x_N$ with mean $\mu$ and variance $\sigma^2$, the sample mean $\bar x = \frac1N \sum_i x_i$ has

$$\mathbb{E}[\bar x] = \mu, \qquad \operatorname{Var}(\bar x) = \frac{\sigma^2}{N}.$$

(The variances of the $N$ independent terms add to $N\sigma^2$, and dividing by $N$ divides the variance by $N^2$.)

- **Law of large numbers:** $\bar x \to \mu$ as $N \to \infty$.
- **Central limit theorem:** for large $N$, $\bar x$ is approximately Gaussian, $\mathcal{N}(\mu, \sigma^2/N)$, whatever the distribution of each sample. The error shrinks like $1/\sqrt N$.

**Worked example.** A minibatch gradient averages $B$ per-example gradients, so its squared error around the true gradient is $\operatorname{tr}(\Sigma)/B$: four times the batch, half the error. The gap between a sample average and the true expectation is also the root of the generalization question.

## Jensen's inequality

For a convex function $f$ (curving upward, like $x^2$ or $e^x$), $\mathbb{E}[f(X)] \ge f(\mathbb{E}[X])$. Take $f(x) = x^2$: it says $\mathbb{E}[X^2] \ge (\mathbb{E}X)^2$, which is just $\operatorname{Var} X \ge 0$. Jensen proves that KL divergence is non-negative and gives the Gibbs–Bogoliubov–Feynman bound.

## Where it shows up

- *Minibatch Gradient Noise*: variance of a batch average.
- *Generalization*: sample average vs. population expectation.
- *Criticality at Initialization*: Gaussian weights and the variance of activations.
- *Entropy, KL Divergence & Cross-Entropy* and *Variational Free Energy*: Jensen's inequality.
- *Hopfield Networks*: crosstalk as a sum of independent $\pm1$ terms.
