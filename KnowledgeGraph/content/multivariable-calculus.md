# Multivariable Calculus

## Gradient

For $f : \mathbb{R}^n \to \mathbb{R}$, the gradient $\nabla f(x) = \left(\frac{\partial f}{\partial x_1}, \dots, \frac{\partial f}{\partial x_n}\right)$ points in the direction of steepest increase.

## Chain rule

If $f(x) = g(h(x))$ then $\nabla f(x) = J_h(x)^\top \nabla g(h(x))$, where $J_h$ is the Jacobian of $h$. Backpropagation is repeated application of this rule.

## Taylor expansion

Near a point $\theta$,

$$L(\theta + \delta) \approx L(\theta) + \nabla L(\theta)^\top \delta + \tfrac12 \delta^\top H(\theta)\, \delta,$$

where $H$ is the Hessian. The first-order term motivates gradient descent; the second-order term governs its stability.

## Lipschitz continuity and β-smoothness

A function $f$ is **$K$-Lipschitz** if its output can change no faster than $K$ times its input:

$$\lVert f(a) - f(b) \rVert \le K \lVert a - b \rVert \quad \text{for all } a, b.$$

$K$ is a global speed limit. A differentiable function is $K$-Lipschitz exactly when its derivative (for vector-valued $f$, the largest singular value of its Jacobian) is at most $K$ everywhere.

A loss $L$ is **$\beta$-smooth** (also called $L$-smooth) if its *gradient* is $\beta$-Lipschitz:

$$\lVert \nabla L(a) - \nabla L(b) \rVert \le \beta \lVert a - b \rVert.$$

The Jacobian of the gradient is the Hessian, so for a twice-differentiable loss, $\beta$-smoothness means every Hessian eigenvalue lies in $[-\beta, \beta]$ at every point. The slope cannot change faster than $\beta$, so the loss cannot curve more sharply than a quadratic with curvature $\beta$. This is the assumption behind the descent lemma's step-size bound $\eta < 2/\beta$.

