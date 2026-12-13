# Linear Algebra Basics

A matrix $A \in \mathbb{R}^{m \times n}$ is a linear map from $\mathbb{R}^n$ to $\mathbb{R}^m$: $x \mapsto Ax$. Composition of maps is matrix multiplication, so a stack of linear layers $W_2 W_1 x$ is itself a single linear map.

## Key objects

- **Inner product:** $\langle u, v \rangle = u^\top v = \sum_i u_i v_i$, with norm $\|u\| = \sqrt{u^\top u}$.
- **Outer product:** $u v^\top$ is a rank-one matrix. Hebbian learning in Hopfield networks builds weights as sums of outer products, $W = \sum_\mu \xi^\mu {\xi^\mu}^\top$.
- **Transpose and symmetry:** $A$ is symmetric when $A = A^\top$. Symmetric weights are what make Hopfield dynamics descend an energy.
- **Rank:** the dimension of the image of $A$.

## Two inequalities

- **Cauchy–Schwarz inequality:** for any vectors $u, v$,
  $$|\langle u, v \rangle| \le \lVert u \rVert \, \lVert v \rVert,$$
  with equality exactly when one is a multiple of the other. An inner product is at most the product of the lengths, which is what lets a bound on a vector's norm become a bound on its projections. The descent lemma uses it to turn a bound on how fast the gradient changes into a bound on the loss.
- **Rayleigh bound:** for a symmetric matrix $A$ with smallest and largest eigenvalues $\lambda_{\min}$ and $\lambda_{\max}$, and any vector $x$,
  $$\lambda_{\min} \lVert x \rVert^2 \le x^\top A x \le \lambda_{\max} \lVert x \rVert^2,$$
  with equality at the corresponding eigenvectors (eigenvalues are covered in Eigendecomposition & SVD). Applied to the Hessian, it says the loss curves no more sharply in any direction than its sharpness $\lambda_{\max}$, which is why sharpness alone sets the largest stable step size.

## Where it shows up in this course

Every notebook. Deep linear networks are the purest case: the whole model is a product of matrices.
