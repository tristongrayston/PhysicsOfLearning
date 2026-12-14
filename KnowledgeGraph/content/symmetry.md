# Symmetry, Noether & Symmetry Breaking

A **symmetry** of a function $L(w)$ is a transformation $w \to gw$ that leaves it unchanged, $L(gw) = L(w)$. Symmetries come in two kinds: **discrete** (a sign flip $\phi \to -\phi$, a permutation) and **continuous** (rotations, rescalings), which can be applied in arbitrarily small amounts.

## Noether's theorem

Every continuous symmetry of a system's dynamics comes with a **conserved quantity**: something that stays fixed along every trajectory. In mechanics, translation symmetry conserves momentum and time symmetry conserves energy. The same logic applies to gradient flow $\dot w = -\nabla L(w)$. If $L$ is invariant under a one-parameter family of transformations, the gradient is orthogonal to that family, and a corresponding quantity is conserved during training. For example, $L(a, b) = \ell(ab)$ is unchanged by $(a, b) \to (ca, b/c)$, and under gradient flow $a^2 - b^2$ stays constant. *Parameter Symmetries & Conserved Quantities* works this out in three lines.

## Spontaneous symmetry breaking

A symmetric function can have minima that are *not* individually symmetric. Take $L(\phi) = -\tfrac{r}{2}\phi^2 + \tfrac14\phi^4$ with $r > 0$. The function is unchanged under $\phi \to -\phi$, but the symmetric point $\phi = 0$ is unstable and the two minima sit at $\phi = \pm\sqrt{r}$. A system that starts near $0$ must fall into one of them, and so it "breaks" the symmetry.

- **Pitchfork bifurcation:** as $r$ passes through $0$, one stable fixed point becomes unstable and two symmetric stable ones appear.
- **Goldstone directions:** when a *continuous* symmetry is broken, the minima form a continuous family (a circle, a sphere, a group orbit). Moving along that family costs nothing, so the loss is exactly flat in those directions.

## Where it shows up

- *Networks Learn Coarse Concepts First*: each mode's balanced loss $\tfrac12(s - a^2)^2$ has a pitchfork at the origin, and degenerate blocks of modes have rotational (Goldstone) freedom.
- *Solution Biases*: Noether's theorem turns the rescaling symmetry of a two-layer network into the conserved imbalance that decides rich vs lazy training.
