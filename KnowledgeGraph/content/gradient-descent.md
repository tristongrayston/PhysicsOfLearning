# Gradient Descent

Given a loss $L(w)$ over parameters $w$, gradient descent repeats

$$w_{t+1} = w_t - \eta\, \nabla L(w_t),$$

where $\eta > 0$ is the **learning rate** (step size). The gradient points uphill, so each step moves a little way downhill. Near $w_t$ the loss is approximately linear, $L(w_t + \delta) \approx L(w_t) + \nabla L \cdot \delta$, and among steps of a given length, $\delta \propto -\nabla L$ lowers it the most.

## Worked example: choosing the step size

Take $L(w) = w^2$, so $\nabla L = 2w$ and the update is $w_{t+1} = (1 - 2\eta)\, w_t$. From $w_0 = 1$:

| $\eta$ | factor $1 - 2\eta$ | iterates | behaviour |
|---|---|---|---|
| $0.1$ | $0.8$ | $1, 0.8, 0.64, 0.51, \dots$ | converges slowly |
| $0.5$ | $0$ | $1, 0, 0, \dots$ | jumps to the minimum in one step |
| $0.75$ | $-0.5$ | $1, -0.5, 0.25, -0.125, \dots$ | overshoots, oscillates, converges |
| $1.1$ | $-1.2$ | $1, -1.2, 1.44, -1.73, \dots$ | diverges |

Too small is slow, and too large overshoots and blows up. The boundary, here $\eta = 1$, is $2/\lambda$ for curvature $\lambda$ (see *Hessian & Curvature*).

## Gradient flow

As $\eta \to 0$ the iterates follow the ODE $\frac{dw}{dt} = -\nabla L(w)$, called gradient flow. Most analytic results about learning dynamics are stated for it; see *Gradient Flow* for the limit, its properties, and when gradient descent departs from it.

## Variants

- **Full-batch** gradient descent uses the exact gradient of the training loss; it is the setting of the edge-of-stability phenomenon.
- **Stochastic (minibatch) gradient descent (SGD)** estimates the gradient from a random **minibatch** of $B$ examples each step. One pass through the whole training set is an **epoch**.
- **Momentum and Adam** reuse past gradients to smooth and rescale the steps.

## Where it shows up

Every notebook trains with it. *Gradient Flow*, *Hessian & Curvature*, *Descent Lemma & β-Smoothness* and *Minibatch Gradient Noise* each study one aspect of it.
