# Multivariable Calculus

## Gradient

For $f : \mathbb{R}^n \to \mathbb{R}$, the gradient $\nabla f(x) = \left(\frac{\partial f}{\partial x_1}, \dots, \frac{\partial f}{\partial x_n}\right)$ points in the direction of steepest increase.

## Chain rule

If $f(x) = g(h(x))$ then $\nabla f(x) = J_h(x)^\top \nabla g(h(x))$, where $J_h$ is the Jacobian of $h$. Backpropagation is repeated application of this rule.

## Taylor expansion

Near a point $\theta$,

$$L(\theta + \delta) \approx L(\theta) + \nabla L(\theta)^\top \delta + \tfrac12 \delta^\top H(\theta)\, \delta,$$

where $H$ is the Hessian. The first-order term motivates gradient descent; the second-order term governs its stability.
