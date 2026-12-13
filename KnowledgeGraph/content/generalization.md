# Generalization

Data $D = \{(x_i, y_i)\}_{i=1}^N$ is drawn from an unknown distribution $P$. For a predictor $f$ and loss $\ell$:

- **Empirical risk:** $\hat R(f) = \frac1N \sum_{i=1}^N \ell(f(x_i), y_i)$
- **Population risk:** $R(f) = \mathbb{E}_{(x,y)\sim P}\,[\ell(f(x), y)]$

**Empirical risk minimization (ERM)** trains a model by minimizing $\hat R$ as a stand-in for $R$, which can't be computed because $P$ is unknown. Test loss on held-out data is the usual estimate of $R$ (the **population loss**).

The **generalization gap** is $R(f) - \hat R(f)$. A model generalizes when this gap is small, and it is optimal when $R(f)$ itself is small.

Classical theory says gaps grow with model capacity, yet very large neural networks that can fit random labels still generalize well. This is one of the puzzles motivating scaling-law research and the study of implicit bias.
