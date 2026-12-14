# Kernel Methods

A **kernel method** is a model that is linear in a fixed set of features. It only ever uses those features through inner products between pairs of inputs, and that pairwise similarity is the kernel. Kernel methods matter here because a network that does not learn its features (the lazy regime) *is* a kernel method.

## Features and kernels

Choose a **feature map** $\phi(x)$ that turns an input into a vector of features, and fit a model that is linear in them:

$$f(x) = w \cdot \phi(x) .$$

The **kernel** is the inner product of two inputs' features:

$$k(x, x') = \phi(x) \cdot \phi(x') .$$

It measures how similar the model considers $x$ and $x'$. For $N$ training inputs, the **Gram matrix** $K_{ij} = k(x_i, x_j)$ collects all the pairwise similarities. It is symmetric, and positive semi-definite because $v^\top K v = \lVert \sum_i v_i \phi(x_i) \rVert^2 \ge 0$.

**Examples.**

- **Linear:** $\phi(x) = x$, so $k(x, x') = x \cdot x'$.
- **Affine in 1-D:** $\phi(x) = (1, x)$, so $k(x, x') = 1 + x x'$.
- **Gaussian (RBF):** $k(x, x') = e^{-\lVert x - x'\rVert^2 / 2\ell^2}$. It corresponds to infinitely many features, so it is only ever used through $k$. This is the "kernel trick": you never have to write $\phi$ down.

## Kernel regression

With squared-error loss, the best fit can be written using the kernel alone:

$$f(x) = \sum_{i=1}^N \alpha_i\, k(x_i, x), \qquad \alpha = (K + \lambda I)^{-1} y,$$

where $\lambda \ge 0$ is a ridge penalty. With $\lambda \to 0$ (and $K$ invertible) the fit passes through every training point.

**Worked example.** Fit $(x, y) = (1, 1)$ and $(2, 3)$ with $k(x, x') = 1 + x x'$:

$$K = \begin{pmatrix} 2 & 3 \\ 3 & 5 \end{pmatrix}, \quad K^{-1} = \begin{pmatrix} 5 & -3 \\ -3 & 2 \end{pmatrix}, \quad \alpha = K^{-1}\begin{pmatrix}1\\3\end{pmatrix} = \begin{pmatrix} -4 \\ 3 \end{pmatrix}.$$

So $f(x) = -4(1 + x) + 3(1 + 2x) = 2x - 1$, the line through both points: ordinary linear regression, recovered from the kernel alone.

## Gradient descent on a kernel model

Train $f(x) = w\cdot\phi(x)$ on $L = \frac12\sum_i (f(x_i) - y_i)^2$ by gradient flow. By the chain rule, the prediction at any input $x$ changes as

$$\frac{d f(x)}{dt} = -\sum_{i} k(x, x_i)\,\big(f(x_i) - y_i\big).$$

Each training error pulls on the prediction at $x$ in proportion to how similar $x$ is to that training point. The kernel decides how learning on one input spreads to every other input. Started from $w = 0$, gradient descent ends at the $\lambda \to 0$ kernel-regression solution above.

## Kernel–target alignment

How well suited is a kernel to a task with labels $y$? One score is

$$A(K) = \frac{y^\top K y}{\lVert K \rVert_F\, \lVert y \rVert^2},$$

the cosine similarity between $K$ and the "ideal" kernel $y y^\top$ (here $\lVert K\rVert_F = \sqrt{\sum_{ij}K_{ij}^2}$). It is $1$ when the kernel considers two inputs similar exactly when their labels agree.

## Where it shows up

- *Neural Tangent Kernel & Linearization*: a network linearized around its initialization is a kernel model, with $\phi(x) = \nabla_w f(x; w_0)$.
- *Rich vs Lazy Training*: lazy training is kernel regression with a fixed kernel; rich training changes the kernel.
- *Silent / Early Alignment*: the tangent kernel's alignment with the target rises before the loss falls.
- *Tools for Representational Alignment*: an RSM is the Gram matrix of a layer's linear kernel.
