# Eigendecomposition & SVD

## Eigendecomposition

For a symmetric matrix $A$, there is an orthonormal basis of eigenvectors $q_i$ with real eigenvalues $\lambda_i$:

$$A = Q \Lambda Q^\top, \qquad A q_i = \lambda_i q_i .$$

In that basis the map $A$ just scales each coordinate independently: rotate into the eigenbasis ($Q^\top$), stretch each axis by $\lambda_i$ ($\Lambda$), rotate back ($Q$).

**Worked example.** $A = \begin{pmatrix} 2 & 1 \\ 1 & 2 \end{pmatrix}$ has eigenvalues $3$ and $1$ with unit eigenvectors $q_1 = \frac{1}{\sqrt2}(1, 1)$ and $q_2 = \frac{1}{\sqrt2}(1, -1)$. So

$$A = 3\, q_1 q_1^\top + 1\, q_2 q_2^\top .$$

$A$ stretches the diagonal direction $(1,1)$ by $3$ and the anti-diagonal $(1,-1)$ by $1$. A unit circle becomes an ellipse with those axes.

The **quadratic form** $x^\top A x = \sum_i \lambda_i (q_i^\top x)^2$ is a sum of squares weighted by eigenvalues. It is positive for every $x \ne 0$ exactly when every $\lambda_i > 0$ (**positive definite**). This is how the Hessian's eigenvalues decide whether a critical point is a minimum.

## Singular value decomposition

Any matrix $A \in \mathbb{R}^{m\times n}$ (not necessarily square or symmetric) factors as

$$A = U S V^\top = \sum_\alpha s_\alpha\, u_\alpha v_\alpha^\top,$$

with orthonormal $U, V$ and non-negative singular values $s_1 \ge s_2 \ge \dots$.
Each term is a **mode**: input direction $v_\alpha$ maps to output direction $u_\alpha$ with strength $s_\alpha$. Every linear map is a rotation, a stretch along the axes, and another rotation.

**How to compute it.** $A^\top A = V S^2 V^\top$ and $AA^\top = U S^2 U^\top$. So the right singular vectors are the eigenvectors of $A^\top A$, the left ones are the eigenvectors of $AA^\top$, and the singular values are the square roots of their shared eigenvalues. For a symmetric positive semi-definite matrix, the SVD and the eigendecomposition coincide.

**Low-rank approximation.** Keeping only the top $k$ modes, $A_k = \sum_{\alpha \le k} s_\alpha u_\alpha v_\alpha^\top$, gives the best rank-$k$ approximation of $A$. The error is set by the discarded singular values. A network that has learned only the strongest $k$ modes of its target has learned exactly this.

**Degeneracy.** When several singular values are equal, the corresponding singular vectors are not unique: any rotation within their subspace is an equally valid choice. Only the subspace is well defined.

## Why it matters here

In Saxe et al.'s theory of semantic development, the input–output correlation matrix $\Sigma^{yx} = \mathbb{E}[y x^\top]$ is decomposed by SVD. Gradient descent learns each mode separately, and stronger modes (larger $s_\alpha$) are learned first. The Hessian's top eigenvalue likewise controls stability of gradient descent.

## Where it shows up

- *Deep Linear Network Dynamics*: learning mode by mode.
- *Hessian & Curvature*: eigenvalues as curvatures; the sharpness is the largest one.
- *Hierarchical & Compositional Data Models*: degenerate blocks of modes.
- *Tools for Representational Alignment*: principal angles are singular values of $Q_A^\top Q_B$.
