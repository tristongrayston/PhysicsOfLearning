# Gradient Descent

Given a loss $L(\theta)$, gradient descent iterates

$$\theta_{t+1} = \theta_t - \eta\, \nabla L(\theta_t),$$

where $\eta > 0$ is the learning rate.

## Gradient flow

As $\eta \to 0$ the iterates follow the ODE $\frac{d\theta}{dt} = -\nabla L(\theta)$, called gradient flow. Most analytic results about learning dynamics are stated for it; see the Gradient Flow concept for the limit, its properties, and when gradient descent departs from it.

## Variants

- **Stochastic gradient descent** uses a minibatch estimate of $\nabla L$.
- **Full-batch** gradient descent uses the exact gradient; it is the setting of the edge-of-stability phenomenon.
