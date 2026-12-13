# Gradient Flow

Gradient descent takes steps $w_{k+1} = w_k - \eta\, \nabla L(w_k)$. Measure time in units of the step size, $t = k\eta$. As $\eta \to 0$ with $t$ held fixed, the iterates trace out the solution of an ordinary differential equation:

$$\frac{dw}{dt} = -\nabla L(w).$$

This is **gradient flow**: gradient descent with infinitely small steps.

## Why it is useful

- **No step size.** The trajectory depends only on $t = k\eta$. While $\eta$ is small, changing it only changes how many steps it takes to cover the same path.
- **The loss always decreases.** By the chain rule, $\frac{dL}{dt} = \nabla L \cdot \frac{dw}{dt} = -\lVert \nabla L \rVert^2 \le 0$. There are no oscillations or overshoots.
- **Exact results.** ODEs are easier to solve than discrete maps. The exact learning curves of deep linear networks (Saxe et al. 2014) are solutions of gradient flow, and continuous symmetries of the loss give quantities that are exactly conserved along it (Noether's theorem; Kunin et al. 2021).

## When gradient descent departs from gradient flow

Each step of gradient descent differs from the flow by an error of order $\eta^2$. Backward error analysis makes this precise: to that order, gradient descent follows the gradient flow of a *modified* loss, $\tilde L = L + \tfrac{\eta}{4} \lVert \nabla L \rVert^2$, which penalizes regions with large gradients (Barrett & Dherin 2021).

The approximation holds while $\eta\,\lambda_{\max} \ll 2$, where $\lambda_{\max}$ is the sharpness. At the edge of stability $\eta\,\lambda_{\max} \approx 2$: the iterates oscillate across a valley, while gradient flow would keep sharpening (Cohen et al. 2021). Conservation laws that hold exactly under gradient flow are also broken slightly by finite steps.

## Where it shows up

- *Hyperparameters Decide Which Minima Are Reachable*: small step sizes approximate gradient flow; the edge of stability is where gradient descent leaves it.
- *Networks Learn Coarse Concepts First*: Saxe et al.'s mode-by-mode solution is for gradient flow.
- *Solution Biases*: conservation laws under gradient flow set rich vs lazy training.
