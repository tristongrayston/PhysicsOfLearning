# Phase Transitions & Landau Theory

A **phase transition** is a qualitative change in a system's equilibrium state as a control parameter (temperature, field, coupling) crosses a critical value. Examples are a magnet losing its magnetization above the Curie temperature, and water boiling.

## Landau theory

Landau describes the transition with an **order parameter** $\phi$, which is zero in the disordered phase and nonzero in the ordered one, and a free energy expanded in powers of it:

$$F(\phi) = F_0 + a\,(T - T_c)\,\phi^2 + b\,\phi^4, \qquad a, b > 0.$$

Above $T_c$ the only minimum is $\phi = 0$. Below $T_c$ the quadratic coefficient turns negative and the minima move to $\phi = \pm\phi_0$ with

$$\phi_0 \propto (T_c - T)^{1/2},$$

the **mean-field critical exponent** $\tfrac12$. At $T_c$ the bottom of the well is purely quartic and flat.

### What it needs (and doesn't)

Landau built the theory in 1937 for *any* transition that has an order parameter: magnets, liquid to gas, superconductors, liquid crystals. Not needing a microscopic model is the point. It needs only

- a **free energy**: at a given temperature the system settles at the minimum of $F$;
- an **order parameter**: a number that is zero in one phase and nonzero in the other;
- the **symmetry** of the problem: what it looks like if you flip or rotate things.

The Ising model is an example, not a prerequisite.

### The idea in plain words

Picture $F(\phi)$ as a landscape, with the system as a ball that rolls to the lowest point. Near $T_c$ everything interesting happens at small $\phi$, and any smooth function near $0$ is well described by the first few terms of its Taylor series. Symmetry removes the odd terms (for a magnet with no external field, flipping every spin, $\phi \to -\phi$, changes nothing). That leaves the $\phi^2$ coefficient, which decides everything:

- positive: a bowl with its minimum at $\phi = 0$ (disordered);
- negative: the centre becomes a hilltop with two valleys at $\pm\phi_0$ (ordered).

The transition is the temperature where this coefficient changes sign, which is why it is written $a(T - T_c)$. The $b\,\phi^4$ term just stops the valleys from running off to infinity. Setting $\partial F/\partial\phi = 2a(T - T_c)\,\phi + 4b\,\phi^3 = 0$ gives $\phi_0^2 = a(T_c - T)/2b$. The derivation never used the lattice, the couplings, or even the word "spin". Every system with the same symmetry therefore gets the same exponent.

Real systems differ from $\tfrac12$ (the 2D Ising magnet has $\tfrac18$, 3D about $0.33$) because Landau theory, like mean-field theory, ignores fluctuations.

## Critical phenomena

- **Critical slowing down:** the restoring force near the minimum is set by the quadratic coefficient, so relaxation times diverge as $1/|T - T_c|$ near the transition.
- **Correlation length:** the distance over which fluctuations are correlated diverges at $T_c$.
- **Universality:** systems with the same symmetries and dimension share the same critical exponents, whatever their microscopic details.

## Where it shows up

- *Networks Learn Coarse Concepts First*: weight decay $\lambda$ acts as temperature and each mode's amplitude as the order parameter. The mode switches off at $\lambda_c = s_\alpha/P$, with exponent $\tfrac12$ and critical slowing down of learning time.
- *Solution Biases*: the ordered-to-chaotic transition at initialization behaves like a ferromagnet, with weight variance as temperature (see criticality at initialization).
- *Ising Model & Ferromagnets*: the ferromagnetic transition at the Curie temperature is the standard example.
- *Mean-Field Theory*: expanding the Weiss mean-field free energy for small magnetization gives exactly a Landau free energy, with $T_c = zJ/k_B$.
