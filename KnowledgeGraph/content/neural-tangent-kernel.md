# Neural Tangent Kernel & Linearization

Expanding a network to first order around its initial parameters $w_0$ gives

$$f(x; w) \approx f(x; w_0) + \nabla_w f(x; w_0)\cdot(w - w_0).$$

This is linear in $w$, though not in $x$. Training the linearized model by gradient descent is a **kernel method** with the **neural tangent kernel**

$$\Theta(x, x') = \nabla_w f(x)\cdot\nabla_w f(x').$$

$\Theta(x, x')$ measures how much a gradient step on input $x$ moves the output on input $x'$.

The linearized model is a kernel model with features $\phi(x) = \nabla_w f(x; w_0)$ (see *Kernel Methods*). Under gradient flow on squared error, the prediction at any input $x$ moves as

$$\frac{d f(x)}{dt} = -\sum_i \Theta(x, x_i)\,\big(f(x_i) - y_i\big).$$

## Two worked kernels

- **A linear model** $f(x) = w \cdot x$ has $\nabla_w f = x$, so $\Theta(x, x') = x \cdot x'$, the input Gram matrix. It never changes, whatever $w$ is: linear regression is always "lazy".
- **A two-layer scalar network** $f(x) = abx$ has $\nabla_{(a,b)} f = (bx, ax)$, so $\Theta(x, x') = (a^2 + b^2)\, x x'$. The kernel's *shape* is fixed, but its *scale* $a^2 + b^2$ grows as training moves $a$ and $b$ from a small initialization to the valley $ab = s$. A tiny kernel means slow learning at first, the initial plateau. In wider networks the kernel can also change shape, which is feature learning.

## When the kernel stays fixed

In the infinite-width limit with standard scaling, or whenever the output is scaled up by a large factor $\alpha$, the parameters reach a minimizer before $\Theta$ changes appreciably. Training is then exactly kernel regression with the initial kernel. This is the **lazy** regime: the network's features $\nabla_w f$ are fixed at initialization and only reweighted.

## When it doesn't

If the kernel changes during training, the network is **learning features**. The kernel can rotate toward the task (silent alignment) and grow in scale, so the final kernel differs from the initial one.

## Where it shows up

- *Solution Biases*: lazy training as linearization around $w_0$, and fine-tuning described by the same linearization (Malladi et al. 2023).
