# Gradient Descent

Given a loss $L(\theta)$, gradient descent iterates

$$\theta_{t+1} = \theta_t - \eta\, \nabla L(\theta_t),$$

where $\eta > 0$ is the learning rate.

## Gradient flow

As $\eta \to 0$ with time $t\eta$ held fixed, the iteration becomes an ODE:

$$\frac{d\theta}{dt} = -\nabla L(\theta).$$

Most analytic results about learning dynamics (deep linear networks, lazy training) are stated for gradient flow, because ODEs are easier to solve than discrete maps.

## Variants

- **Stochastic gradient descent** uses a minibatch estimate of $\nabla L$.
- **Full-batch** gradient descent uses the exact gradient; it is the setting of the edge-of-stability phenomenon.
