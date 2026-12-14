# Neural Network Basics

## The model

A two-layer (one-hidden-layer) network computes

$$f(x) = W_2\, \sigma(W_1 x + b_1) + b_2,$$

where $W_1, W_2$ are weight matrices, $b_1, b_2$ are bias vectors, and $\sigma$ is an elementwise nonlinearity such as ReLU, $\max(0, z)$, or $\tanh$. The intermediate vector $h = \sigma(W_1 x + b_1)$ is the **hidden layer**, or the network's **representation** of $x$. Its length is the network's **width**. Stacking more hidden layers gives a deeper network; the number of layers is its **depth**. Without biases and with $\sigma(z) = z$ the model is a **deep linear network** $f(x) = W_2 W_1 x$: linear as a function, but with nonlinear learning dynamics.

**Worked forward pass.** With $x = (1, 2)$, $W_1 = \begin{pmatrix} 1 & -1 \\ 0 & 1 \end{pmatrix}$, $b_1 = 0$, ReLU, and $W_2 = (1 \;\; 1)$, $b_2 = 0$:

$$W_1 x = (-1, 2), \quad h = \mathrm{ReLU}(-1, 2) = (0, 2), \quad f(x) = 0 + 2 = 2 .$$

The first hidden unit is "off" for this input, so its weights get no gradient from it.

## Losses

Training minimizes a **loss** averaged over the training set $\{(x_i, y_i)\}_{i=1}^N$:

- **Regression, squared error (MSE):** $L = \frac{1}{2N}\sum_i \lVert f(x_i) - y_i\rVert^2$.
- **Classification, cross-entropy:** the network outputs one score per class, the **logits** $z_1, \dots, z_C$. The **softmax** turns them into probabilities, $q_c = e^{z_c} / \sum_{c'} e^{z_{c'}}$. The loss is the average surprise of the correct class, $L = -\frac1N \sum_i \log q_{y_i}(x_i)$ (see *Entropy, KL Divergence & Cross-Entropy*). Class labels are usually written as **one-hot** vectors: all zeros except a $1$ at the correct class.

## Backpropagation

Gradient descent needs $\nabla_W L$ for every weight. **Backpropagation** computes them all with the chain rule, working backward from the loss. Take the scalar network $f(x) = w_2\,\sigma(w_1 x)$ and one example with loss $\ell = \frac12 (f(x) - y)^2$. Write $z = w_1 x$, $h = \sigma(z)$ and $e = f(x) - y$:

$$\frac{\partial \ell}{\partial w_2} = e\, h, \qquad \frac{\partial \ell}{\partial w_1} = e\, w_2\, \sigma'(z)\, x .$$

The error $e$ is computed once at the output and passed backward, multiplied by each layer's local derivative. That reuse is why backpropagation costs about as much as one forward pass, however many weights there are.

## The training loop

- **Epoch:** one pass through the whole training set.
- **Minibatch:** each gradient step averages the gradient over a random batch of $B$ examples (stochastic gradient descent). $B = N$ is full-batch gradient descent.
- **Initialization:** weights start random, typically Gaussian with variance $\propto 1/\text{width}$ so activations neither blow up nor vanish.
- **Optimizers:** plain gradient descent uses the step $-\eta\nabla L$. **Adam**, the most common alternative, rescales each parameter's step by a running estimate of its gradient's size, so all parameters move at similar speeds.
- **Train/test split:** the network is evaluated on held-out examples it never trained on (see *Generalization*).

## Parameter space

The **parameter space** (or weight space) is the space of all weight settings. Each point is one model, and training traces a path through it. Different points can compute the same function (see *Parameter Symmetries & Conserved Quantities*).

## Width, depth, initialization

How wide the layers are and how the weights are scaled at initialization decide whether the network learns features (rich regime) or stays near its initial linearization (lazy regime). Convolutional layers, residual connections, embeddings and transformers are covered in *Network Architectures*.

## Where it shows up

Every notebook trains networks of this kind. The *Networks Learn Coarse Concepts First* notebook uses the deep linear case, and *Hyperparameters Decide Which Minima Are Reachable* uses a small tanh network.
