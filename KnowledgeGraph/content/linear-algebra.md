# Linear Algebra Basics

A matrix $A \in \mathbb{R}^{m \times n}$ is a linear map from $\mathbb{R}^n$ to $\mathbb{R}^m$: $x \mapsto Ax$. Composition of maps is matrix multiplication, so a stack of linear layers $W_2 W_1 x$ is itself a single linear map.

## Key objects

- **Inner product:** $\langle u, v \rangle = u^\top v = \sum_i u_i v_i$, with norm $\|u\| = \sqrt{u^\top u}$.
- **Outer product:** $u v^\top$ is a rank-one matrix. Hebbian learning in Hopfield networks builds weights as sums of outer products, $W = \sum_\mu \xi^\mu {\xi^\mu}^\top$.
- **Transpose and symmetry:** $A$ is symmetric when $A = A^\top$. Symmetric weights are what make Hopfield dynamics descend an energy.
- **Rank:** the dimension of the image of $A$.

## Where it shows up in this course

Every notebook. Deep linear networks are the purest case: the whole model is a product of matrices.
