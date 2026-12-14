# Saddles, Plateaus & Saddle-to-Saddle Dynamics

A **saddle point** is a critical point ($\nabla L = 0$) where the loss curves up in some directions and down in others, so the Hessian has eigenvalues of both signs.

## Why training stalls

Near a saddle the gradient is tiny, so gradient descent moves slowly, and the loss sits on a **plateau**. Escape happens along the Hessian's negative-curvature directions. The displacement grows exponentially, $\delta(t) \propto e^{|\lambda| t}$, so the time to escape from a distance $\delta_0$ scales as $\frac{1}{|\lambda|}\ln\frac{1}{\delta_0}$. Starting closer to the saddle means a longer plateau.

## Saddle-to-saddle dynamics

In a deep linear network the origin $W_1 = W_2 = 0$ is a saddle. From small initialization, gradient descent escapes along the strongest mode, learns it, and then stalls near a new saddle where only that mode is learned. It then escapes along the next mode, and so on (Jacot et al. 2021). Each escape is one drop in a **staircase** of plateaus and drops in the loss, and the network learns one new direction per step. Because each plateau is followed by a sharp drop, learning looks like a sequence of discrete skills.

## Where it shows up

- *Networks Learn Coarse Concepts First*: the staircase loss on hierarchical data and the "origin is a saddle" glossary entry.
- *Solution Biases*: silent alignment happens while the network sits on the first plateau.
- *Loss Is Set by Scale*: modes switching on sharply is the dynamical picture behind discrete quanta.
