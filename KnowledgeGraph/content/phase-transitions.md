# Phase Transitions & Landau Theory

A **phase transition** is a qualitative change in a system's equilibrium state as a control parameter (temperature, field, coupling) crosses a critical value. Examples are a magnet losing its magnetization above the Curie temperature, and water boiling.

## Landau theory

Landau describes the transition with an **order parameter** $\phi$, which is zero in the disordered phase and nonzero in the ordered one, and a free energy expanded in powers of it:

$$F(\phi) = F_0 + a\,(T - T_c)\,\phi^2 + b\,\phi^4, \qquad a, b > 0.$$

Above $T_c$ the only minimum is $\phi = 0$. Below $T_c$ the quadratic coefficient turns negative and the minima move to $\phi = \pm\phi_0$ with

$$\phi_0 \propto (T_c - T)^{1/2},$$

the **mean-field critical exponent** $\tfrac12$. At $T_c$ the bottom of the well is purely quartic and flat.

## Critical phenomena

- **Critical slowing down:** the restoring force near the minimum is set by the quadratic coefficient, so relaxation times diverge as $1/|T - T_c|$ near the transition.
- **Correlation length:** the distance over which fluctuations are correlated diverges at $T_c$.
- **Universality:** systems with the same symmetries and dimension share the same critical exponents, whatever their microscopic details.

## Where it shows up

- *Networks Learn Coarse Concepts First*: weight decay $\lambda$ acts as temperature and each mode's amplitude as the order parameter. The mode switches off at $\lambda_c = s_\alpha/P$, with exponent $\tfrac12$ and critical slowing down of learning time.
- *Solution Biases*: the ordered-to-chaotic transition at initialization behaves like a ferromagnet, with weight variance as temperature (see criticality at initialization).
- *Mean-Field Theory*: Landau theory is the mean-field description of the Ising transition.
