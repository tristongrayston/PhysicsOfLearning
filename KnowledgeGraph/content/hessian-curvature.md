# Hessian & Curvature

The Hessian $H(\theta) = \nabla^2 L(\theta)$ is the matrix of second derivatives of the loss. Its eigenvalues measure curvature along each eigen-direction; the top eigenvalue $\lambda_{\max}$ is called the **sharpness**.

## Stability of gradient descent on a quadratic

Take $L(\theta) = \tfrac12 \lambda \theta^2$. Gradient descent gives

$$\theta_{t+1} = (1 - \eta\lambda)\, \theta_t.$$

This converges iff $|1 - \eta\lambda| < 1$, i.e. $\lambda < 2/\eta$. For a general quadratic, every Hessian eigenvalue must satisfy this, so the condition is

$$\lambda_{\max} < \frac{2}{\eta}.$$

## Edge of stability

Cohen et al. observed that during full-batch training of neural networks, sharpness rises until it reaches $2/\eta$ and then hovers there while the loss still (non-monotonically) decreases.
