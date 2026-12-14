# Hessian & Curvature

The Hessian $H(w) = \nabla^2 L(w)$ is the matrix of second derivatives of the loss, $H_{ij} = \partial^2 L / \partial w_i \partial w_j$. It is symmetric, so it has real eigenvalues and orthonormal eigenvectors. Each eigenvalue is the **curvature** of the loss along its eigenvector: how fast the slope changes as you move that way. The top eigenvalue $\lambda_{\max}$ is called the **sharpness**.

## Reading a critical point

At a critical point ($\nabla L = 0$) the Taylor expansion is $L(w + \delta) \approx L(w) + \frac12 \delta^\top H \delta$, so the eigenvalue signs decide its type:

| Hessian eigenvalues | Critical point |
|---|---|
| all positive | local minimum (a bowl) |
| all negative | local maximum |
| mixed signs | saddle point |
| some zero | flat directions; second order cannot decide |

## Worked example: a two-layer scalar network

Take $L(a, b) = \frac12 (s - ab)^2$, the loss of $f(x) = abx$ fitting a target of strength $s > 0$. Differentiating twice,

$$H(a, b) = \begin{pmatrix} b^2 & 2ab - s \\ 2ab - s & a^2 \end{pmatrix}.$$

- **At the origin**, $H = \begin{pmatrix} 0 & -s \\ -s & 0\end{pmatrix}$ with eigenvalues $\pm s$: a saddle. The loss falls along $a = b$ and rises along $a = -b$.
- **On the valley of minima** $ab = s$, $H = \begin{pmatrix} b^2 & s \\ s & a^2\end{pmatrix}$ has determinant $a^2 b^2 - s^2 = 0$ and trace $a^2 + b^2$. So its eigenvalues are $0$, along the valley, and $a^2 + b^2$. Every point on the valley fits the data equally well, but the sharpness $a^2 + b^2 \ge 2ab = 2s$ is smallest at the balanced point $a = b$.

## Stability of gradient descent on a quadratic

Take $L(w) = \tfrac12 \lambda w^2$. Gradient descent gives

$$w_{t+1} = (1 - \eta\lambda)\, w_t .$$

This converges iff $|1 - \eta\lambda| < 1$, i.e. $\lambda < 2/\eta$. For a general quadratic, every Hessian eigenvalue must satisfy this, so the condition is

$$\lambda_{\max} < \frac{2}{\eta}.$$

The sharpest direction is the first to go unstable. Near a minimum of any smooth loss the same holds, using the Hessian at the minimum: a minimum sharper than $2/\eta$ cannot hold gradient descent.

## Progressive sharpening and the edge of stability

Cohen et al. (2021) observed that during full-batch training of neural networks, sharpness rises steadily (**progressive sharpening**) until it reaches $2/\eta$, then hovers there (the **edge of stability**) while the loss keeps decreasing, non-monotonically.

## Where it shows up

- *Descent Lemma & β-Smoothness*: a global bound on the Hessian's eigenvalues.
- *Hyperparameters Decide Which Minima Are Reachable*: the edge of stability and which minima a step size can reach.
- *Saddles, Plateaus & Saddle-to-Saddle Dynamics*: escape along negative-curvature directions.
