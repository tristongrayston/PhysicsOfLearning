# Probability Basics

- **Random variable** $X$ with distribution $P$.
- **Expectation:** $\mathbb{E}[X] = \sum_x x\, P(x)$ (or an integral for continuous $X$).
- **Law of total expectation:** $\mathbb{E}[\mathbb{E}[X \mid Y]] = \mathbb{E}[X]$ — the idea behind replacing interactions with averages in mean-field theory.
- **Sample vs population:** given samples $x_1,\dots,x_N \sim P$, the sample mean $\frac1N\sum_i x_i$ estimates $\mathbb{E}[X]$. The gap between these is the root of the generalization question.
- **Independence:** $P(X, Y) = P(X)P(Y)$.
