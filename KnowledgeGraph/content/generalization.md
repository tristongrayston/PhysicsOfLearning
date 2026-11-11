# Generalization

Data $D = \{(x_i, y_i)\}_{i=1}^N$ is drawn from an unknown distribution $P$. For a predictor $f$ and loss $\ell$:

- **Empirical risk:** $\hat R(f) = \frac1N \sum_{i=1}^N \ell(f(x_i), y_i)$
- **Population risk:** $R(f) = \mathbb{E}_{(x,y)\sim P}\,[\ell(f(x), y)]$

The **generalization gap** is $R(f) - \hat R(f)$. Classical theory says gaps grow with model capacity, yet very large neural networks that can fit random labels still generalize well — one of the puzzles motivating scaling-law research.
