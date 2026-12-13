# Deep Linear Network Dynamics

A **deep linear network** $f(x) = W_2 W_1 x$ computes a linear function, but its loss is non-convex in $(W_1, W_2)$, so its *learning dynamics* are nonlinear. It is the simplest model in which those dynamics can be solved exactly (Saxe, McClelland & Ganguli 2014).

## Setup

With **whitened** inputs ($\Sigma^{xx} = I$), squared-error learning depends only on the **input–output correlation matrix** and its SVD,

$$\Sigma^{yx} = \frac1P\sum_i y_i x_i^\top = U S V^\top = \sum_\alpha s_\alpha\, u_\alpha v_\alpha^\top.$$

Each **singular mode** $(u_\alpha, s_\alpha, v_\alpha)$ maps a pattern over inputs $v_\alpha$ to a pattern over outputs $u_\alpha$ with strength $s_\alpha$.

## Mode-by-mode learning

From small, **decoupled** (mode-aligned, balanced) initial conditions under gradient flow, the modes do not interact, like the normal modes of coupled oscillators. Each mode's learned strength $u_\alpha(t)$ follows a sigmoid:

$$u_\alpha(t) = \frac{s_\alpha\, e^{2 s_\alpha t/\tau}}{e^{2 s_\alpha t/\tau} - 1 + s_\alpha/u_0},$$

rising from $u_0 \approx 0$ to $s_\alpha$ in a time $t_\alpha \sim \frac{\tau}{s_\alpha}\ln\frac{s_\alpha}{u_0}$. Stronger modes are learned first and each switches on almost all-or-nothing, which gives the staircase loss curve.

## Where it shows up

- *Networks Learn Coarse Concepts First*: hierarchical data puts coarse distinctions in the largest modes, so they are learned first.
- *Scaling Laws*: the modes behave like the "quanta" of the quantization model, giving decomposability and ordering.
- *Solution Biases*: the decoupled, balanced initial conditions the exact solution assumes.
- *Hyperparameter Disentanglement*: a two-layer linear student is the test bed for measuring gradient noise.
