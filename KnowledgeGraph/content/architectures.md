# Network Architectures

*Neural Network Basics* covers the fully connected network $f(x) = W_2\,\sigma(W_1 x)$. This page collects the other ingredients the notebooks use: the common activation functions, convolutional layers, residual connections and normalization, embeddings, and transformers. Each gets only enough to follow the notebooks.

## Activation functions

| Name | $\sigma(z)$ | Range | Notes |
|---|---|---|---|
| ReLU | $\max(0, z)$ | $[0, \infty)$ | Piecewise linear; the default in modern networks |
| tanh | $\frac{e^z - e^{-z}}{e^z + e^{-z}}$ | $(-1, 1)$ | Smooth and odd ($\tanh(-z) = -\tanh z$); used in signal-propagation studies |
| sigmoid | $\frac{1}{1 + e^{-z}}$ | $(0, 1)$ | Turns a score into a probability |
| identity | $z$ | $\mathbb{R}$ | Gives a deep *linear* network |

**Positive homogeneity.** ReLU satisfies $\max(0, cz) = c\max(0, z)$ for $c > 0$. So a ReLU network *without biases* satisfies $f(cx) = c^{D} f(x)$ when every weight matrix is scaled by $c$ (with $D$ the depth), and $f(cx) = c f(x)$ when the input is scaled. This is why, for such networks, scaling the initialization is the same as scaling the output, a fact used in *Rich vs Lazy Training*. It also means each ReLU unit's incoming weights can be scaled by $c$ and its outgoing weights by $1/c$ without changing the function, a parameter symmetry.

## Convolutional layers (CNNs)

A **convolutional layer** applies the same small weight pattern, a **filter**, at every position of its input. A filter of size $k$ looks at $k$ neighbouring positions at a time. The **stride** is how far it moves between applications. With filter size and stride both equal to $s$, each layer merges non-overlapping groups of $s$ neighbours into one, halving the length when $s = 2$. Stacking such layers builds features of growing spatial extent, which mirrors data made of parts within parts. Because the same filter is used everywhere, a CNN has far fewer parameters than a fully connected network of the same size.

## Residual connections and normalization

A **residual connection** adds a layer's input to its output, $h_{\ell+1} = h_\ell + F(h_\ell)$. The layer then only has to learn a correction to the identity, and signals and gradients have a direct path through the whole depth.

**LayerNorm** rescales each layer's activation vector to zero mean and unit variance, stopping activations from growing or shrinking from layer to layer. Together, residual connections and normalization keep very deep networks trainable without careful tuning of the initialization.

## One-hot inputs and embeddings

A **one-hot** vector encodes item $i$ of $n$ as the $i$-th standard basis vector: all zeros except a $1$ in position $i$. Multiplying a weight matrix by a one-hot vector just selects one column. An **embedding** is exactly that column: a learned vector $e_i \in \mathbb{R}^d$ for each item (a word, a token, an entity), looked up by its index.

## Transformers

A **transformer** processes a sequence of token embeddings. Each layer alternates **attention**, in which every position takes a weighted average of the other positions with weights computed from their similarity, and a position-wise fully connected network. Both have residual connections and normalization. A **language model** is a transformer trained to predict the next token, scored by cross-entropy. For scaling-law purposes, what matters is that it is a family of networks whose size is set by width, depth and the number of layers, all trained the same way.

## Where it shows up

- *Similar Representations Across Networks*: a CNN with filter size = stride on the Random Hierarchy Model, and learned entity embeddings.
- *Loss Is Set by Scale*: transformer language models (Kaplan et al.).
- *Criticality at Initialization*: tanh signal propagation, and residual connections with LayerNorm making networks critical by design.
- *Rich vs Lazy Training*: positive homogeneity.
