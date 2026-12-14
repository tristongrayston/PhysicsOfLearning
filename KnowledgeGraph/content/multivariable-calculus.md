# Multivariable Calculus

## Gradient

For $f : \mathbb{R}^n \to \mathbb{R}$, the gradient $\nabla f(x) = \left(\frac{\partial f}{\partial x_1}, \dots, \frac{\partial f}{\partial x_n}\right)$ points in the direction of steepest increase.

## Jacobian and Hessian

- For a vector-valued $h : \mathbb{R}^n \to \mathbb{R}^m$, the **Jacobian** $J_h$ is the $m \times n$ matrix of first derivatives, $(J_h)_{ij} = \partial h_i / \partial x_j$. It is the best linear approximation of $h$ near a point: $h(x + \delta) \approx h(x) + J_h \delta$.
- For a scalar $f$, the **Hessian** $H$ is the $n\times n$ matrix of second derivatives, $H_{ij} = \partial^2 f / \partial x_i \partial x_j$. It is symmetric, and it is the Jacobian of the gradient.

**Worked example.** For $f(x_1, x_2) = x_1^2 + 3x_1x_2$:

$$\nabla f = \begin{pmatrix} 2x_1 + 3x_2 \\ 3x_1 \end{pmatrix}, \qquad H = \begin{pmatrix} 2 & 3 \\ 3 & 0 \end{pmatrix}.$$

For $h(x) = (x_1 x_2,\; x_1 + x_2)$: $J_h = \begin{pmatrix} x_2 & x_1 \\ 1 & 1 \end{pmatrix}$.

## Chain rule

If $f(x) = g(h(x))$ then $\nabla f(x) = J_h(x)^\top \nabla g(h(x))$, where $J_h$ is the Jacobian of $h$. Backpropagation is repeated application of this rule.

## Taylor expansion

Near a point $w$,

$$L(w + \delta) \approx L(w) + \nabla L(w)^\top \delta + \tfrac12 \delta^\top H(w)\, \delta,$$

where $H$ is the Hessian. The first-order term motivates gradient descent; the second-order term governs its stability.

## Lipschitz continuity and β-smoothness

A function $f$ is **$K$-Lipschitz** if its output can change no faster than $K$ times its input:

$$\lVert f(a) - f(b) \rVert \le K \lVert a - b \rVert \quad \text{for all } a, b.$$

$K$ is a global speed limit. A differentiable function is $K$-Lipschitz exactly when its derivative (for vector-valued $f$, the largest singular value of its Jacobian) is at most $K$ everywhere.

A loss $L$ is **$\beta$-smooth** (also called $L$-smooth) if its *gradient* is $\beta$-Lipschitz:

$$\lVert \nabla L(a) - \nabla L(b) \rVert \le \beta \lVert a - b \rVert.$$

The Jacobian of the gradient is the Hessian, so for a twice-differentiable loss, $\beta$-smoothness means every Hessian eigenvalue lies in $[-\beta, \beta]$ at every point. The slope cannot change faster than $\beta$, so the loss cannot curve more sharply than a quadratic with curvature $\beta$. This is the assumption behind the descent lemma's step-size bound $\eta < 2/\beta$.

