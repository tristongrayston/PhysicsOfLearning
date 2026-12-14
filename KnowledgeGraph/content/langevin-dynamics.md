# Langevin Dynamics: Gradient Descent at a Temperature

**Langevin dynamics** is gradient flow plus random kicks. It is the physicist's model of a particle in a heat bath, and the standard analogy for minibatch SGD.

## From random walk to Brownian motion

Take a step of $\pm\sqrt{\Delta t}$, with equal probability, every $\Delta t$. After time $t$ there have been $t/\Delta t$ independent steps, so by the central limit theorem the position is Gaussian with mean $0$ and variance $t$. In the limit $\Delta t \to 0$ this is **Brownian motion** $W_t$. Its increments $dW_t$ are independent Gaussians with variance $dt$. Distance travelled grows like $\sqrt t$, not $t$: the hallmark of diffusion.

## The Langevin equation

Add noise of strength set by a temperature $T$ to gradient flow:

$$dw = -\nabla L(w)\, dt + \sqrt{2T}\; dW_t .$$

The gradient pulls the particle downhill and the noise kicks it around. Discretized with step $\eta$, this reads $w_{t+1} = w_t - \eta\nabla L(w_t) + \sqrt{2T\eta}\,\xi_t$ with $\xi_t$ standard Gaussian.

## It samples the Boltzmann distribution

Run long enough, the particle's position is distributed as

$$p(w) \propto e^{-L(w)/T},$$

the Boltzmann distribution with the loss as energy. **Check in 1-D:** for $L = \frac12 \lambda w^2$, the Langevin equation is a pulled-back random walk, and its stationary distribution is a Gaussian with variance $T/\lambda$, exactly $e^{-\lambda w^2/2T}$.

That variance says a basin with low curvature $\lambda$ (flat) is wider and holds more probability than a sharp one of the same depth. At low $T$ the deepest basin wins. At high $T$ the widest basin can win: the free energy $F = E - TS$ with basin width playing the role of entropy.

## SGD as Langevin dynamics, and where it fails

A minibatch gradient is the full gradient plus noise with covariance $\approx \Sigma/B$. Over many small steps, SGD looks like Langevin dynamics with an effective temperature $T \propto \eta/B$. This is why "more noise, flatter minima" is a reasonable first guess. The analogy has limits:

- SGD noise is not isotropic or constant. Its covariance follows the per-example gradients, and it vanishes at a minimum that fits every example.
- Whether SGD can *stay* in a minimum is decided step by step, by kicks of variance $\propto \eta^2/B$, not only by the ratio $\eta/B$.
- Training is stopped long before any equilibrium is reached.

## Where it shows up

- *Hyperparameters Decide Which Minima Are Reachable*: SGD as learning at a temperature, and why the fixed-$\eta/B$ test fails.
- *Statistical Mechanics Basics*: the Boltzmann distribution it samples.
