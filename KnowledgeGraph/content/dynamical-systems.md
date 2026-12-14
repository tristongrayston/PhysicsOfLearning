# ODEs & Dynamical Systems

A **dynamical system** is a state $x(t)$ together with a rule for how it changes, $\frac{dx}{dt} = f(x)$. Gradient flow, $\frac{dw}{dt} = -\nabla L(w)$, is one: the state is the weights and the rule is "go downhill". Almost every result about learning dynamics in this course is a statement about such an equation. This page collects the four facts they rely on.

## 1. Exponential growth and decay

The one equation to know by heart is

$$\frac{dx}{dt} = \lambda x \quad\Longrightarrow\quad x(t) = x_0\, e^{\lambda t}.$$

- $\lambda < 0$: $x$ decays to $0$ with **time constant** $1/|\lambda|$.
- $\lambda > 0$: $x$ grows. Getting from a small $x_0$ to a size $X$ takes time $t = \frac{1}{\lambda}\ln\frac{X}{x_0}$. Starting ten times closer to zero only adds $\frac{\ln 10}{\lambda}$ to the wait. This is the formula behind the length of a plateau near a saddle.

## 2. Fixed points and their stability

A **fixed point** $x^*$ is a state that does not move: $f(x^*) = 0$. To see whether nearby states fall in or fly away, write $x = x^* + \delta$ and keep the first term of the Taylor expansion:

$$\frac{d\delta}{dt} \approx f'(x^*)\,\delta .$$

This is equation 1 with $\lambda = f'(x^*)$. So $x^*$ is **stable** if $f'(x^*) < 0$ and **unstable** if $f'(x^*) > 0$.

In many dimensions $f'(x^*)$ becomes the Jacobian matrix $J_{ij} = \partial f_i / \partial x_j$, and each eigenvalue of $J$ plays the role of $\lambda$ along its eigenvector. The fixed point is stable if every eigenvalue is negative. If some are negative and some positive, it is a **saddle**: states approach along some directions and escape along others.

For gradient flow $f = -\nabla L$, so $J = -H$, minus the Hessian. A minimum of the loss (all Hessian eigenvalues positive) is a stable fixed point, and a saddle of the loss is a saddle of the flow.

**Critical slowing down.** Near a stable fixed point the distance shrinks like $e^{-|\lambda| t}$. As $\lambda \to 0$, the time to settle, $1/|\lambda|$, diverges.

## 3. Discrete maps

Gradient descent takes steps instead of flowing: $x_{t+1} = g(x_t)$. A fixed point satisfies $x^* = g(x^*)$, and the same linearization gives $\delta_{t+1} \approx g'(x^*)\,\delta_t$, so $\delta_t \approx g'(x^*)^t \delta_0$. The fixed point is stable if $|g'(x^*)| < 1$.

**Worked example.** Gradient descent on $L = \frac12 \lambda w^2$ is $w_{t+1} = (1 - \eta\lambda)\,w_t$. It converges if and only if $|1 - \eta\lambda| < 1$, that is $\eta < 2/\lambda$. This is the step-size limit of *Hessian & Curvature*. When $1 - \eta\lambda < 0$ the iterates flip sign every step, which is the oscillation seen at the edge of stability.

Iterating a map is also a way to *solve* an equation $x = g(x)$: start anywhere and apply $g$ until nothing changes. Mean-field theory solves $m = \tanh(\beta z J m)$ this way.

## 4. The logistic equation: where sigmoids come from

$$\frac{du}{dt} = r\,u\left(1 - \frac{u}{K}\right) \quad\Longrightarrow\quad u(t) = \frac{K}{1 + \left(\frac{K}{u_0} - 1\right)e^{-rt}} .$$

While $u \ll K$ it is equation 1: slow exponential growth from a small start. Near $u \approx K/2$ it rises fastest, and it then saturates at $K$. The result is an S-shaped curve (a sigmoid) whose waiting time is set by $\frac{1}{r}\ln\frac{K}{u_0}$. Each mode of a deep linear network obeys exactly this equation, with $K = s_\alpha$ and $r = 2s_\alpha/\tau$, which is why its learning curve is a staircase of sigmoids.

## 5. Bifurcations

A **bifurcation** is a change in the number or stability of fixed points as a parameter crosses a value. The standard example is

$$\frac{dx}{dt} = r x - x^3 .$$

- $r < 0$: one fixed point, $x = 0$, stable since $f'(0) = r < 0$.
- $r > 0$: $x = 0$ becomes unstable ($f'(0) = r > 0$), and two new stable fixed points appear at $x = \pm\sqrt r$ (there $f' = r - 3r = -2r < 0$).

This is a **pitchfork bifurcation**. It is gradient flow on $L(x) = -\frac r2 x^2 + \frac14 x^4$, the symmetric double well of *Symmetry, Noether & Symmetry Breaking* and the Landau free energy of *Phase Transitions & Landau Theory*.

## Where it shows up

- *Gradient Flow*: training as an ODE.
- *Saddles, Plateaus & Saddle-to-Saddle Dynamics*: escape time $\frac{1}{|\lambda|}\ln\frac{1}{\delta_0}$ from equation 1.
- *Deep Linear Network Dynamics*: each mode is a logistic equation.
- *Hessian & Curvature*: the stability condition $\eta < 2/\lambda$ for a discrete map.
- *Symmetry, Noether & Symmetry Breaking* and *Phase Transitions & Landau Theory*: the pitchfork and critical slowing down.
- *Mean-Field Theory*: solving the self-consistency equation by fixed-point iteration.
- *Criticality at Initialization*: the order-to-chaos transition is a change in the stability of a fixed point of a layer-to-layer map.
