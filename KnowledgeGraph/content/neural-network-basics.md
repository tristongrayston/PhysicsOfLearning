# Neural Network Basics

A two-layer network computes

$$f(x) = W_2\, \sigma(W_1 x),$$

where $\sigma$ is an elementwise nonlinearity (ReLU, tanh, …). With $\sigma(z) = z$ it becomes a **deep linear network** $f(x) = W_2 W_1 x$: linear as a function, but with nonlinear learning dynamics.

## Training

Pick a loss, e.g. squared error $L = \frac{1}{2N}\sum_i \|f(x_i) - y_i\|^2$, and minimise it by gradient descent. **Backpropagation** is the chain rule applied layer by layer to compute $\nabla_{W_1} L$ and $\nabla_{W_2} L$ efficiently.

## Width, depth, initialization

How wide the layers are and how the weights are scaled at initialization decide whether the network learns features (rich regime) or stays near its initial linearization (lazy regime).
