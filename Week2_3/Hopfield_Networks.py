import marimo

__generated_with = "0.24.2"
app = marimo.App(width="full")


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    This is a blog post about Hopfield networks. John Hopfield introduced the model in 1982, and in 2024 he shared the Nobel Prize in Physics with Geoffrey Hinton, whose Boltzmann machine builds on it ([Hopfield network, Wikipedia](https://en.wikipedia.org/wiki/Hopfield_network)). Hopfield's paper is widely credited with reviving interest in neural networks in the early 1980s, after the first [AI winter](https://en.wikipedia.org/wiki/AI_winter) of the 1970s. This post motivates and explains the algorithm.

    # Motivation

    Suppose I handed you this image
    """)
    return


@app.cell(hide_code=True)
def _(mo):
    from pathlib import Path as _Path
    mo.image(src=str((mo.notebook_dir() or _Path(".")) / "public" / "half_snowman.png"), width=400)
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    Given this, could you draw the rest of the image? If you have a particular lack of talent in drawing, could you at least imagine the other half? Odds are, you could both imagine the rest of the snowman and do so instantly. More than that, you could likely understand that it was about a snowman, and that snowmen are made of snow and sticks and rocks. Maybe you can remember the first time you built a snowman!

    This process is called associative memory, the recollection of a whole set of facts or features of a given artifact given some subset of those facts.

    Suppose we wanted to replicate that process with computation: to be given a subset of information and retrieve the rest. The naive approach might be something akin to search, but surely that would take substantially longer than it took you to identify and fill in this example.

    Hopfield came up with the following.
    """)
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    Take any piece of data you like. Whatever it is, we can write it as a binary string, and it will be mathematically convenient to write the two values as $-1$ and $+1$ instead of $0$ and $1$.

    Something like:

    |Index  | 0 | 1 | 2 | 3 | 4 | 5 |...| n |
    |-------|---|---|---|---|---|---|---|---|
    |Value  | -1 | 1 | -1 | 1 | -1 | 1 |...| 1 |

    So we have a string that is n digits long that we would like to memorize. Let's call this string $x^{p}$, or an idealized pattern of x, where $p \in [1, P]$.

    For the sake of example (and for reasons we'll build up to later) let $n = 30$ and let $P = 3$. We also assume every entry of every pattern is independently $+1$ or $-1$ with probability $\frac{1}{2}$ each.
    """)
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    # Learning Algorithm
    """)
    return


@app.cell(hide_code=True)
def _():
    import marimo as mo
    from wigglystuff import EdgeDraw, PlaySlider, GraphWidget
    import numpy as np
    import plotly.graph_objects as go

    rng = np.random.default_rng(seed=42)

    vertices = 30 # the length of strings we'd like to memorize or the number of vertices in our network. 
    num_state_v = int(0.1*vertices) # actual rate is a bit higher, but we'll do this for safety reasons. 
    edges = np.zeros((vertices, vertices)) 

    bits = rng.integers(0, 2, size=(num_state_v, vertices))   
    bits = 2*bits - 1
    return GraphWidget, PlaySlider, bits, edges, mo, np, rng, vertices


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    We now have the beginnings of a complete graph (though our edges are zero'd out at this second) and some states we'd like to save.

    Visualizing this quick to get an intuition:
    """)
    return


@app.cell(hide_code=True)
def _(bits, np, vertices):
    import matplotlib.pyplot as plt 
    from matplotlib.colors import Normalize

    # Will delete this later, but all of the graphs in particular were LLM generated. 

    theta = np.linspace(0, 2 * np.pi, vertices, endpoint=False)
    xy = np.column_stack([np.cos(theta), -np.sin(theta)])
    cmap = plt.get_cmap("RdYlBu_r")      # existing diverging map
    norm = Normalize(vmin=-1, vmax=1)    # 0 -> yellow (center), 1 -> red (top)

    titles = ["Uninitialized Hopfield Network", "Ideal State 1", "Ideal State 2", "Ideal State 3"]
    states = [np.zeros(vertices, dtype=int), bits[0], bits[1], bits[2]]

    fig, axes = plt.subplots(1, 4, figsize=(18, 5))
 
    for ax, state, title in zip(axes, states, titles):
        ax.scatter(xy[:, 0], xy[:, 1], c=state, cmap=cmap, norm=norm,
                   s=180, edgecolors="black", linewidths=0.8)
        ax.set_title(title, fontsize=12)
        ax.set_aspect("equal")
        ax.set_xlim(-1.2, 1.2)
        ax.set_ylim(-1.2, 1.2)
        ax.axis("off")
 
    cbar = fig.colorbar(plt.cm.ScalarMappable(norm=norm, cmap=cmap), ax=axes,
                        fraction=0.02, pad=0.02, ticks=[-1, 1])
    cbar.ax.set_ylim(-1, 1)
    cbar.set_label("Neuron state")
    fig
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    To be clear, the first photo is our hopfield network after it's just been initialized. It is a graph with 30 vertices; each vertex can take the value of -1 or 1. We want to use this graph to model associative memory, storing the three ideal states (to the right of the first image) in such a way that they would be recoverable if only part of one of them were received. Well how do we do that?

    Right now, all of the weights are zero'd out, meaning we have no information whatsoever capturing the relationship of the vertices. Ideally we'd want to embed something that tells us 'okay, these two vertices are related: when vertex i is 1, vertex j is probably 1 as well.' To use fun neuroscience phrases, "Neurons that fire together, wire together!"

    We can model this relationship very simply.

    $$W_{ij} = \sum_{x^p}x^p_ix^p_j$$

    with $W_{ii} = 0$ for all $i$.

    In english, we're modelling the weights (edges) between any two given vertices i and j to be the multiplication of the aforementioned vertices across all states. If the two vertices are mostly congruent for all p, the weight between them will be positive indicating that if one fires (i.e. value 1) the other is likely to fire as well. On the flip side, if the two vertices disagree with each other, the weight will be negative, indicating a negative relationship.

    So a fully realized hopfield network would look like this
    """)
    return


@app.cell(hide_code=True)
def _(np):
    # Graph nonsense
    BLUE, RED = (37, 99, 235), (220, 38, 38)

    def node_payload(state, focus=None, radius=230, cx=360, cy=280):
        n = len(state)
        ang = 2 * np.pi * np.arange(n) / n
        return [
            {
                "name": i,
                "fx": float(cx + radius * np.cos(a)),
                "fy": float(cy + radius * np.sin(a)),
                "size": 17 if i == focus else 11,   # focus shown by radius, not colour
                "color": "#2563eb" if state[i] > 0 else "#ffffff",
                "data": {"state": int(state[i])},
            }
            for i, a in enumerate(ang)
        ]

    def edge_payload(T):
        mx = max(1, int(np.abs(T).max()))
        rows, cols = np.triu_indices_from(T, k=1)
        out = []
        for i, j in zip(rows, cols):
            w = int(T[i, j])
            if w == 0:
                continue
            r, g, b = BLUE if w > 0 else RED
            alpha = 0.12 + 0.88 * abs(w) / mx
            out.append({
                "source": int(i), "target": int(j),
                "color": f"rgba({r},{g},{b},{alpha:.3f})",
                "width": 1.2,
            })                                      # no "name" key -> no label
        return out

    return edge_payload, node_payload


@app.cell(hide_code=True)
def _(GraphWidget, bits, edge_payload, edges, mo, node_payload, np, vertices):
    def hopfield_weights_update(edges, state_v: np.array, treshold=0):
        ''' 
        We define the state vectors as the input states we would like to memorize, 
        and the runtime as how many steps we make per weight in the graph.

        The length of the rows and columns should be equal to vertices, as should all the elements in state_v
        '''
        rows, cols = np.triu_indices_from(edges, k=1)
        for i, j in zip(rows, cols):
            vs_i, vs_j = state_v[:, i], state_v[:, j] 
            edges[i][j] = np.dot(vs_i, vs_j)

        edges = edges + edges.T
        return edges


    updated_edges = hopfield_weights_update(edges, bits)

    corrupted_1 = np.zeros(shape=(vertices))
    static_graph = mo.ui.anywidget(
        GraphWidget(nodes=node_payload(corrupted_1), edges=edge_payload(updated_edges),
                    directed=False, bounded=False, width=720, height=560)
    )
    static_graph
    return (updated_edges,)


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ### Now how does associative memory work?

    Very simply put, we have the issue of having some subset of our 30 bit string being somehow not there. Maybe it wasn't given to us in the first place, maybe it was corrupted. Regardless, we want it back. What we are going to do is update each vertex in accordance to the other weights and other vertices with the following formula:

    $$
    x_i \leftarrow
    \begin{cases}
    1 & \text{if } \sum_{j \neq i} W_{ij}x_j \geq 0 \\
    -1 & \text{otherwise}
    \end{cases}
    $$

    In words, $x_i \leftarrow \operatorname{sgn}(h_i)$, where $h_i = \sum_{j \neq i} W_{ij} x_j$ is the *local field* on neuron $i$. Each vertex follows the weighted vote of all the others: it switches on ($+1$) or off ($-1$) depending on its neighbours. So you can imagine, within some [hamming distance](https://en.wikipedia.org/wiki/Hamming_distance), the correct surrounding neurons should be able to recover these states.

    We do this update for every neuron until we've fallen to our idealized states or memories.

    The graph below starts from the first stored pattern with 8 of its 30 bits flipped and runs this update one neuron at a time (the enlarged node is the one being updated).

    ---
    * In the paper, the update equation is actually $\sum_{j \neq i} W_{ij}x_j \geq u_i$, where $u_i$ is a fixed threshold meant to model the neuron's own firing threshold. We state that it's equal to 0 for convenience.
    """)
    return


@app.cell(hide_code=True)
def _(np, rng):
    def hopfield_vertices_update(edges: np.array, corrupted_bit, runtime=10, mean_attempt_rate=1):
        history = [{"state": corrupted_bit.copy(), "neuron": None}]
        bit_string = corrupted_bit.copy()

        for _ in range(runtime):
            curr_bs = bit_string.copy()

            for i in rng.permutation(range(bit_string.size)):
                # x_i <- sgn(h_i), with ties going to +1 (W_ii = 0, so neuron i does not vote for itself)
                bit_string[i] = 1 if np.dot(bit_string, edges[i]) >= 0 else -1

                history.append({"state": bit_string.copy(), "neuron": int(i)})

            if np.array_equal(curr_bs, bit_string):
                break

        return bit_string, history

    return (hopfield_vertices_update,)


@app.cell(hide_code=True)
def _(bits, hopfield_vertices_update, rng, updated_edges, vertices):
    # Start from stored pattern 0 with 8 of its bits flipped
    corrupted = bits[0].copy()
    corrupted[rng.choice(vertices, size=8, replace=False)] *= -1
    bit, history = hopfield_vertices_update(updated_edges, corrupted)
    return corrupted, history


@app.cell(hide_code=True)
def _(PlaySlider, history, mo):
    play = mo.ui.anywidget(
        PlaySlider(min_value=0, max_value=len(history) - 1, step=1, interval_ms=350, loop=False)
    )
    play
    return (play,)


@app.cell(hide_code=True)
def _(
    GraphWidget,
    corrupted,
    edge_payload,
    edges,
    history,
    mo,
    node_payload,
    play,
):
    graph = mo.ui.anywidget(
        GraphWidget(nodes=node_payload(corrupted), edges=edge_payload(edges),
                    directed=False, bounded=False, width=720, height=560)
    )
    _idx = max(0, min(int(play.value.get("value", 0)), len(history) - 1))
    _snap = history[_idx]
    graph.nodes = node_payload(_snap["state"], _snap["neuron"])
    _idx, _snap["neuron"], "".join(str(int(b)) for b in _snap["state"])
    graph
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    # Stability

    Why does it work?

    To calculate why these models work, we want to calculate two things.

    1. **Locally:** if the network sits at a stored pattern, does each neuron stay put?
    2. **Globally:** from any starting state, does the network settle down, and does it settle into a stored pattern?
    """)
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    **Question 1: are stored patterns stable?** Suppose the network sits exactly at stored pattern $x^{\nu}$. The local field on neuron $i$ is

    $$h_i = \sum_{j \neq i} W_{ij} x^\nu_j = \sum_{j \neq i} \sum_{\mu} x^\mu_i x^\mu_j x^\nu_j = \sum_{\mu} x^\mu_i \sum_{j \neq i} x^\mu_j x^\nu_j .$$

    Split the sum over patterns into the term $\mu = \nu$ and the rest. When $\mu = \nu$, every product $x^\nu_j x^\nu_j = 1$, so the inner sum is exactly $N - 1$. When $\mu \neq \nu$, the patterns are independent, so each product $x^\mu_j x^\nu_j$ is $\pm 1$ with equal probability$^1$:

    $$h_i = \underbrace{(N-1)\, x^\nu_i}_{\text{signal}} \; + \; \underbrace{\sum_{\mu \neq \nu} x^\mu_i \sum_{j \neq i} x^\mu_j x^\nu_j}_{\text{crosstalk}} .$$

    The signal has the same sign as $x^\nu_i$ and size $N - 1$. The crosstalk is a sum of $(P-1)(N-1)$ random $\pm 1$ terms, so it has mean $0$ and typical size $\sqrt{(P-1)(N-1)}$. The update $x_i \leftarrow \operatorname{sgn}(h_i)$ therefore leaves neuron $i$ where it is unless the crosstalk happens to outweigh the signal. Here $N = 30$ and $P = 3$, so the signal is $29$ against a typical crosstalk of $\sqrt{58} \approx 7.6$: each stored pattern is, with high probability, a fixed point of the dynamics. Since the crosstalk grows like $\sqrt{PN}$ and the signal like $N$, errors only become common once $P$ is a sizeable fraction of $N$. That is the storage capacity, measured below.

    ---
    1. This independence is what makes the calculation easy. Real data has correlated patterns, which raise the crosstalk and lower the capacity.
    """)
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    **Question 2: does the network always settle?** Define the energy of a state as

    $$E(x) = -\frac{1}{2}\sum_{i}\sum_{j \neq i} W_{ij}\, x_i x_j .$$

    Update one neuron $i$ from $x_i$ to $x_i' = \operatorname{sgn}(h_i)$. Only the terms containing $x_i$ change. Because $W$ is symmetric ($W_{ij} = W_{ji}$), $x_i$ appears twice in the double sum, as $W_{ij} x_i x_j$ and as $W_{ji} x_j x_i$, so the part of $E$ that depends on $x_i$ is $-x_i \sum_{j \neq i} W_{ij} x_j = -x_i h_i$. The change in energy is therefore

    $$\Delta E = E(\text{new}) - E(\text{old}) = -(x_i' - x_i)\, h_i .$$

    There are two cases:

    - **The neuron does not flip** ($x_i' = x_i$): $\Delta E = 0$.
    - **The neuron flips:** then $x_i' = \operatorname{sgn}(h_i)$ and $x_i = -\operatorname{sgn}(h_i)$, so $x_i' - x_i = 2\operatorname{sgn}(h_i)$ and

    $$\Delta E = -2\operatorname{sgn}(h_i)\, h_i = -2\,\lvert h_i \rvert \le 0 .$$

    Every update leaves the energy unchanged or lowers it.
    """)
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    The energy is bounded below, $E \ge -\frac{1}{2}\sum_{i \neq j} \lvert W_{ij} \rvert$, and there are only $2^N$ states, so it cannot keep decreasing forever. The dynamics must stop at a state where no single flip lowers the energy: a **local minimum** of $E$, also called an **attractor**. Question 1 showed that the stored patterns are fixed points, so they are among these minima, and a corrupted pattern close enough to one of them rolls downhill into it. This is the same energy as the Ising model's, with learned couplings $W_{ij}$ in place of a uniform $J$.
    """)
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    # Limitations

    The argument above shows that the stored patterns are minima of the energy. It does not show that they are the *only* minima. Two things go wrong.

    **Spurious states.** The energy has other minima the network was never taught:

    - **Inverted patterns.** $E(-x) = E(x)$, so if $x^\mu$ is a minimum then so is $-x^\mu$. The weights $W_{ij} = \sum_\mu x^\mu_i x^\mu_j$ cannot tell a pattern from its negative.
    - **Mixture states.** The majority vote of three stored patterns, $x^{\text{mix}}_i = \operatorname{sgn}(x^1_i + x^2_i + x^3_i)$, is also a fixed point. It overlaps about $50\%$ with each of the three patterns and equals none of them, a "blend" of memories. The cell below checks both.

    **Limited capacity.** The crosstalk in Question 1 grows like $\sqrt{PN}$ while the signal grows like $N$, so storing more patterns eventually makes recall fail. Amit, Gutfreund & Sompolinsky (1985) computed exactly where, using the replica method from spin-glass physics. For random patterns and large $N$, recall breaks down abruptly at

    $$P_{\max} \approx 0.138\, N .$$

    Below this load, a network started at a stored pattern stays very close to it. Above it, the crosstalk overwhelms the signal and the network wanders off into a spin-glass state unrelated to any memory. The experiment below measures this with $N = 300$ neurons.
    """)
    return


@app.cell(hide_code=True)
def _(mo, np):
    def _settle(W, x, rng, max_sweeps=30):
        """Asynchronous updates x_i <- sgn(h_i) until no neuron changes."""
        x = x.copy()
        for _ in range(max_sweeps):
            changed = False
            for i in rng.permutation(len(x)):
                new = 1 if W[i] @ x >= 0 else -1
                if new != x[i]:
                    x[i] = new
                    changed = True
            if not changed:
                break
        return x

    _rng = np.random.default_rng(1)
    _N = 200
    _xi = _rng.choice([-1, 1], size=(3, _N))
    _W = _xi.T @ _xi.astype(float)
    np.fill_diagonal(_W, 0)

    _mix = np.sign(_xi.sum(axis=0))
    _mix_out = _settle(_W, _mix, _rng)
    _inv_out = _settle(_W, -_xi[0], _rng)
    _overlaps = ", ".join(f"{o:.2f}" for o in _mix_out @ _xi.T / _N)

    mo.md(f"""
    **Check, with $N = {_N}$ and 3 stored patterns:**

    - The inverted pattern $-x^1$ is a fixed point: **{np.array_equal(_inv_out, -_xi[0])}**.
    - The mixture state is a fixed point: **{np.array_equal(_mix_out, _mix)}**. Its overlaps $\\frac{{1}}{{N}} x^{{\\text{{mix}}}} \\cdot x^\\mu$ with the three stored patterns are {_overlaps}.
    """)
    return


@app.cell(hide_code=True)
def _(np):
    import matplotlib.pyplot as _plt

    def _settle(W, x, rng, max_sweeps=30):
        x = x.copy()
        for _ in range(max_sweeps):
            changed = False
            for i in rng.permutation(len(x)):
                new = 1 if W[i] @ x >= 0 else -1
                if new != x[i]:
                    x[i] = new
                    changed = True
            if not changed:
                break
        return x

    _rng = np.random.default_rng(0)
    _N = 300
    _loads = np.arange(3, 91, 4)
    _mean_overlap = []
    for _P in _loads:
        _ov = []
        for _trial in range(3):
            _xi = _rng.choice([-1, 1], size=(_P, _N))
            _W = _xi.T @ _xi.astype(float)
            np.fill_diagonal(_W, 0)
            for _mu in range(min(_P, 8)):
                _ov.append(_settle(_W, _xi[_mu], _rng) @ _xi[_mu] / _N)
        _mean_overlap.append(np.mean(_ov))

    _fig, _ax = _plt.subplots(figsize=(7, 4))
    _ax.plot(_loads / _N, _mean_overlap, "o-", color="#2563eb")
    _ax.axvline(0.138, color="#dc2626", ls="--", label=r"$P/N = 0.138$ (Amit et al. 1985)")
    _ax.set_xlabel("load $P/N$ (patterns stored per neuron)")
    _ax.set_ylabel("overlap with the starting pattern after settling")
    _ax.set_title(f"Recall of a stored pattern, N = {_N}")
    _ax.set_ylim(0, 1.05)
    _ax.legend()
    _fig.tight_layout()
    _fig
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    Each point starts the network exactly at a stored pattern, lets it settle, and reports the overlap $\frac{1}{N} x \cdot x^\mu$ with that pattern ($1$ = perfect recall). Up to a load of about $0.12$ the patterns are recalled almost perfectly. Around $0.14$ recall falls sharply, and beyond it the network settles about halfway to the pattern it started at. At finite $N$ the drop is smoothed out. It sharpens into a true jump as $N \to \infty$, a phase transition in the number of stored memories.

    The 30-neuron network at the top of this notebook stores $P = 3$ patterns, a load of $0.1$, which is why it sits safely below the transition.

    # Physics Analogies

    ### Lens 1: an Ising model with learned couplings

    The energy $E = -\frac12 \sum_{i \neq j} W_{ij} x_i x_j$ is the Ising energy $-J\sum_{\langle ij \rangle} s_i s_j$, with three changes. Every pair of neurons interacts, not just neighbours. The couplings $W_{ij}$ are learned from data instead of being one constant $J$. And the update rule is the Ising model at zero temperature: each spin aligns with its local field. Adding temperature, so that each neuron flips to $+1$ with probability $\frac{1}{1 + e^{-2\beta h_i}}$, turns the network into a sampler of the Boltzmann distribution $p(x) \propto e^{-\beta E(x)}$. With hidden units added, that is the Boltzmann machine.

    ### Lens 2: memories as valleys in an energy landscape

    Storing a pattern carves a valley into the energy landscape, and recall is a ball rolling downhill into the nearest valley. The set of starting states that roll into a given memory is its **basin of attraction**. Spurious states are valleys nobody dug on purpose, created where the dug valleys overlap.

    ### Lens 3: the capacity limit as a spin-glass transition

    With random patterns, the crosstalk acts like random couplings of both signs, the defining feature of a **spin glass**. As the load $P/N$ grows, the landscape fills with many shallow, disordered minima. At $P/N \approx 0.138$ the memory valleys stop being stable, and the system crosses from a "retrieval phase" into a "spin-glass phase". The load plays the role that temperature plays in a magnet.

    ### Where the analogies stop

    Real magnets have fixed couplings and are studied at finite temperature in equilibrium. A Hopfield network's couplings are designed, it is usually run at zero temperature, and what matters is which minimum it reaches from a given start, not the equilibrium average.

    # Glossary

    - **Associative (content-addressable) memory:** recalling a whole stored item from a partial or corrupted piece of it.
    - **Pattern / memory $x^\mu$:** one of the $P$ binary vectors of $\pm 1$ entries the network stores.
    - **Hebbian rule:** $W_{ij} = \sum_\mu x^\mu_i x^\mu_j$; neurons that are often equal get a positive weight ("fire together, wire together").
    - **Local field $h_i$:** $\sum_{j \neq i} W_{ij} x_j$, the weighted vote of all other neurons on neuron $i$.
    - **Asynchronous update:** updating one neuron at a time, $x_i \leftarrow \operatorname{sgn}(h_i)$; this is what guarantees the energy never increases.
    - **Energy:** $E(x) = -\frac12 \sum_{i \neq j} W_{ij} x_i x_j$; it never increases under asynchronous updates.
    - **Attractor / fixed point:** a state that the update rule leaves unchanged; here, a local minimum of the energy.
    - **Basin of attraction:** the set of starting states that settle into a given attractor.
    - **Crosstalk:** the contribution of the other stored patterns to the local field, which acts as noise when recalling one pattern.
    - **Spurious state:** an attractor that is not a stored pattern, such as an inverted pattern or a mixture of three patterns.
    - **Storage capacity:** the largest number of patterns that can be stored and recalled; about $0.138\,N$ for random patterns.
    - **Overlap:** $\frac{1}{N} x \cdot x^\mu$, which is $1$ when the state equals pattern $\mu$ and near $0$ when it is unrelated.
    - **Spin glass:** a magnetic system with random couplings of both signs, which has many competing disordered minima.
    - **Boltzmann machine:** a stochastic, finite-temperature version of the Hopfield network with hidden units, trained to model a probability distribution.

    # References

    - Hopfield, J. J. (1982). [Neural networks and physical systems with emergent collective computational abilities](https://doi.org/10.1073/pnas.79.8.2554). *PNAS*, 79(8), 2554–2558.
    - Amit, D. J., Gutfreund, H., & Sompolinsky, H. (1985). [Storing infinite numbers of patterns in a spin-glass model of neural networks](https://doi.org/10.1103/PhysRevLett.55.1530). *Physical Review Letters*, 55, 1530.
    - Ackley, D. H., Hinton, G. E., & Sejnowski, T. J. (1985). A learning algorithm for Boltzmann machines. *Cognitive Science*, 9(1), 147–169.
    - Wikipedia: [Hopfield network](https://en.wikipedia.org/wiki/Hopfield_network).
    - Wikipedia: [AI winter](https://en.wikipedia.org/wiki/AI_winter).
    """)
    return


if __name__ == "__main__":
    app.run()
