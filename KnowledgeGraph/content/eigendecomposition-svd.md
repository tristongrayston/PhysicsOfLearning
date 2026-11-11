# Eigendecomposition & SVD

## Eigendecomposition

For a symmetric matrix $A$, there is an orthonormal basis of eigenvectors $q_i$ with real eigenvalues $\lambda_i$:

$$A = Q \Lambda Q^\top, \qquad A q_i = \lambda_i q_i.$$

In that basis the map $A$ just scales each coordinate independently.

## Singular value decomposition

Any matrix $A \in \mathbb{R}^{m\times n}$ (not necessarily square) factors as

$$A = U S V^\top = \sum_\alpha s_\alpha\, u_\alpha v_\alpha^\top,$$

with orthonormal $U, V$ and non-negative singular values $s_1 \ge s_2 \ge \dots$.
Each term is a **mode**: input direction $v_\alpha$ maps to output direction $u_\alpha$ with strength $s_\alpha$.

## Why it matters here

In Saxe et al.'s theory of semantic development, the input–output correlation matrix $\Sigma^{yx} = \mathbb{E}[y x^\top]$ is decomposed by SVD. Gradient descent learns each mode separately, and stronger modes (larger $s_\alpha$) are learned first. The Hessian's top eigenvalue likewise controls stability of gradient descent.
