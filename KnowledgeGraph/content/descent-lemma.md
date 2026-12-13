# Descent Lemma & β-Smoothness

## β-smoothness

A differentiable loss $L$ is **$\beta$-smooth** (also called $L$-smooth) if its gradient is $\beta$-Lipschitz:

$$\lVert \nabla L(a) - \nabla L(b) \rVert \le \beta \lVert a - b \rVert \quad \text{for all } a, b.$$

For a twice-differentiable loss this is the same as saying every eigenvalue of the Hessian lies in $[-\beta, \beta]$ at every point. (Lipschitz continuity and $\beta$-smoothness are introduced in Multivariable Calculus.)

## The quadratic upper bound

If $L$ is $\beta$-smooth, then for any two points $w$ and $v$,

$$L(v) \le L(w) + \nabla L(w) \cdot (v - w) + \frac{\beta}{2} \lVert v - w \rVert^2.$$

The right-hand side is the first-order Taylor expansion of $L$ around $w$ plus a quadratic penalty. So around every point, the loss lies below a bowl of curvature $\beta$ that touches it at $w$.

**Proof.** Write $\delta = v - w$ and follow the straight line from $w$ to $v$, $\phi(\tau) = L(w + \tau \delta)$ for $\tau \in [0, 1]$. By the chain rule, $\phi'(\tau) = \nabla L(w + \tau\delta) \cdot \delta$, so by the fundamental theorem of calculus

$$L(v) - L(w) = \int_0^1 \nabla L(w + \tau\delta) \cdot \delta \, d\tau.$$

Subtract $\nabla L(w) \cdot \delta = \int_0^1 \nabla L(w) \cdot \delta \, d\tau$ from both sides, then bound the integrand with the Cauchy–Schwarz inequality and the Lipschitz condition:

$$L(v) - L(w) - \nabla L(w) \cdot \delta = \int_0^1 \big(\nabla L(w + \tau\delta) - \nabla L(w)\big) \cdot \delta \, d\tau \le \int_0^1 \lVert \nabla L(w + \tau\delta) - \nabla L(w) \rVert \, \lVert \delta \rVert \, d\tau \le \int_0^1 \beta \tau \lVert \delta \rVert^2 \, d\tau = \frac{\beta}{2} \lVert \delta \rVert^2.$$

**Through the Hessian.** If $L$ is twice differentiable, Taylor's theorem with remainder gives $L(v) = L(w) + \nabla L(w) \cdot \delta + \tfrac12 \delta^\top H(\xi)\, \delta$ for some point $\xi$ on the segment from $w$ to $v$. Since $\delta^\top H \delta \le \lambda_{\max}(H) \lVert \delta \rVert^2$ and $\lambda_{\max} \le \beta$ everywhere, the same bound follows. This version shows directly that the bound is about the sharpness.

## The descent lemma

Apply the quadratic upper bound to one gradient descent step, $v = w_t - \eta\, g$ with $g = \nabla L(w_t)$, so $\delta = -\eta\, g$. Then $\nabla L(w_t) \cdot \delta = -\eta \lVert g \rVert^2$ and $\tfrac{\beta}{2} \lVert \delta \rVert^2 = \tfrac{\beta \eta^2}{2} \lVert g \rVert^2$, giving

$$L(w_{t+1}) \le L(w_t) - \eta \left(1 - \frac{\beta \eta}{2}\right) \lVert \nabla L(w_t) \rVert^2.$$

So for any $0 < \eta < 2/\beta$, every step decreases the loss unless the gradient is already zero. The guaranteed decrease is largest at $\eta = 1/\beta$, where it equals $\lVert \nabla L \rVert^2 / (2\beta)$.

## Relation to sharpness

$\beta$ is a *global* bound on curvature: the sharpness $\lambda_{\max}(w)$ is at most $\beta$ at every $w$. On a quadratic with curvature $\lambda$ the lemma's condition $\eta < 2/\beta$ is exactly the stability condition $\eta < 2/\lambda$. On a general loss it is conservative, because what matters locally is the sharpness where the iterates actually are.

Neural network losses are not $\beta$-smooth with any useful $\beta$. In practice, full-batch training raises the sharpness until it reaches $2/\eta$ (the edge of stability). There the lemma no longer guarantees descent, and the loss becomes non-monotone, yet it keeps decreasing over longer timescales (Cohen et al. 2021).

## Where it shows up

- *Hyperparameters Decide Which Minima Are Reachable*: the descent lemma gives the classical upper bound on the step size, which the edge of stability violates.
