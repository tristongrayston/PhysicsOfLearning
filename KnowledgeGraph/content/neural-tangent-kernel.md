# Neural Tangent Kernel & Linearization

Expanding a network to first order around its initial parameters $w_0$ gives

$$f(x; w) \approx f(x; w_0) + \nabla_w f(x; w_0)\cdot(w - w_0).$$

This is linear in $w$, though not in $x$. Training the linearized model by gradient descent is a **kernel method** with the **neural tangent kernel**

$$\Theta(x, x') = \nabla_w f(x)\cdot\nabla_w f(x').$$

$\Theta(x, x')$ measures how much a gradient step on input $x$ moves the output on input $x'$.

## When the kernel stays fixed

In the infinite-width limit with standard scaling, or whenever the output is scaled up by a large factor $\alpha$, the parameters reach a minimizer before $\Theta$ changes appreciably. Training is then exactly kernel regression with the initial kernel. This is the **lazy** regime: the network's features $\nabla_w f$ are fixed at initialization and only reweighted.

## When it doesn't

If the kernel changes during training, the network is **learning features**. The kernel can rotate toward the task (silent alignment) and grow in scale, so the final kernel differs from the initial one.

## Where it shows up

- *Solution Biases*: lazy training as linearization around $w_0$, and fine-tuning described by the same linearization (Malladi et al. 2023).
- *Limits of Learning*: the lazy/NTK side of rich vs lazy.
