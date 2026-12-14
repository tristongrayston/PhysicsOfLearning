# Linear Algebra Basics

A matrix $A \in \mathbb{R}^{m \times n}$ is a linear map from $\mathbb{R}^n$ to $\mathbb{R}^m$: $x \mapsto Ax$. Composition of maps is matrix multiplication, so a stack of linear layers $W_2 W_1 x$ is itself a single linear map.

## Key objects

- **Inner product:** $\langle u, v \rangle = u^\top v = \sum_i u_i v_i$, with norm $\|u\| = \sqrt{u^\top u}$.
- **Outer product:** $u v^\top$ is a rank-one matrix. Hebbian learning in Hopfield networks builds weights as sums of outer products, $W = \sum_\mu \xi^\mu {\xi^\mu}^\top$.
- **Transpose and symmetry:** $A$ is symmetric when $A = A^\top$. Symmetric weights are what make Hopfield dynamics descend an energy.
- **Rank:** the dimension of the image of $A$, the number of independent directions it can output.

## Bases, subspaces and projections

- **Span and subspace:** the span of vectors $v_1, \dots, v_k$ is every combination $\sum_i c_i v_i$. It is a **subspace**: a line, plane, or higher-dimensional flat through the origin.
- **Basis:** a set of independent vectors that spans the space; every vector has unique coordinates in it. A basis is **orthonormal** when its vectors have length 1 and are mutually perpendicular, $q_i^\top q_j = 1$ if $i = j$ and $0$ otherwise. Stacked as the columns of $Q$, that means $Q^\top Q = I$. Then the coordinates of $x$ are just $Q^\top x$, and rotating by $Q$ preserves lengths and angles.
- **Projection:** the closest point to $x$ in the subspace spanned by orthonormal columns $Q$ is $QQ^\top x$.

## Inverse, trace and the Frobenius norm

- **Inverse:** a square $A$ is invertible if some $A^{-1}$ satisfies $A^{-1}A = AA^{-1} = I$, so the map can be undone. For $2\times 2$: $\begin{pmatrix} a & b \\ c & d\end{pmatrix}^{-1} = \frac{1}{ad - bc}\begin{pmatrix} d & -b \\ -c & a\end{pmatrix}$, which exists when the determinant $ad - bc \ne 0$.
- **Trace:** $\operatorname{tr}(A) = \sum_i A_{ii}$, the sum of the diagonal. It satisfies $\operatorname{tr}(AB) = \operatorname{tr}(BA)$, and it equals the sum of the eigenvalues.
- **Frobenius inner product and norm:** treat matrices as long vectors, $\langle A, B\rangle_F = \sum_{ij} A_{ij}B_{ij} = \operatorname{tr}(A^\top B)$ and $\lVert A\rVert_F = \sqrt{\langle A, A\rangle_F}$. CKA compares two similarity matrices with exactly this inner product.

## Eigenvalues

A nonzero vector $v$ is an **eigenvector** of a square matrix $A$, with **eigenvalue** $\lambda$, if $Av = \lambda v$: the map only stretches $v$, by the factor $\lambda$. Eigenvalues solve $\det(A - \lambda I) = 0$. For example, $A = \begin{pmatrix} 2 & 1 \\ 1 & 2 \end{pmatrix}$ has $(2-\lambda)^2 - 1 = 0$, so $\lambda = 3$ with $v = (1, 1)$ and $\lambda = 1$ with $v = (1, -1)$. Symmetric matrices always have real eigenvalues and orthonormal eigenvectors (see *Eigendecomposition & SVD*).

## Two inequalities

- **Cauchy–Schwarz inequality:** for any vectors $u, v$,
  $$|\langle u, v \rangle| \le \lVert u \rVert \, \lVert v \rVert,$$
  with equality exactly when one is a multiple of the other. An inner product is at most the product of the lengths, which is what lets a bound on a vector's norm become a bound on its projections. The descent lemma uses it to turn a bound on how fast the gradient changes into a bound on the loss.
- **Rayleigh bound:** for a symmetric matrix $A$ with smallest and largest eigenvalues $\lambda_{\min}$ and $\lambda_{\max}$, and any vector $x$,
  $$\lambda_{\min} \lVert x \rVert^2 \le x^\top A x \le \lambda_{\max} \lVert x \rVert^2,$$
  with equality at the corresponding eigenvectors. Applied to the Hessian, it says the loss curves no more sharply in any direction than its sharpness $\lambda_{\max}$, which is why sharpness alone sets the largest stable step size.

## Where it shows up in this course

Every notebook. Deep linear networks are the purest case: the whole model is a product of matrices.
