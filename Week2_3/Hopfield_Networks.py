import marimo

__generated_with = "0.24.2"
app = marimo.App(width="full")


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    This is a blogpost about hopfield networks. Created by John Hopfield, shared winner of the Physics nobel prize for the creation of this model and inspiring the subsequent Boltzmann machines. This blog post is about motivating and explaining the algorithm that is attributed to taking us out of an AI winter.

    # Motivation

    Suppose I handed you this image
    """)
    return


@app.cell(hide_code=True)
def _(mo):
    mo.image(src="Week2_3/public/half_snowman.png", width=400)
    return


@app.cell
def _(mo):
    mo.md(r"""
    Given this, could you draw the rest of the image? If you have a particular lack of talent in drawing, could you atleast imagine the other half? Odds are, you could both imagine the rest of the snowman and do so instantly. More than that, you could likely understand that it was about a snowman, and that snowmen are made of snow and sticks and rocks. Maybe you can remember the first time you built a snowman!

    This process is called associative memory, the recollection of a whole set of facts or features of a given artifact given some subset of those facts.

    Suppose we wanted to replicate that process with computation: to be given a subset of information and retrieve the rest. The naive approach might be something akin to search, but surely that would take substantially longer than it took you to identify and fill in this example.

    Hopfield came up with the following.
    """)
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    Take any piece of data you like. Noting that no matter what that data is. We can recognize that information as a binary string, but it will be mathematically convenient for us to view these states as -1 and 1.

    Something like:

    |Index  | 0 | 1 | 2 | 3 | 4 | 5 |...| n |
    |-------|---|---|---|---|---|---|---|---|
    |Value  | -1 | 1 | -1 | 1 | -1 | 1 |...| 1 |

    So we have a string that is n digits long that we would like to memorize. Let's call this string $x^{p}$, or an idealized pattern of x, where $p \in [1, P]$.

    For the sake of example (and for reasons we'll build up to later) let $n = 30$ and let $P = 3$. We also assume that the patterns of p are pulled i.i.d. from Bern($\frac{1}{2}$).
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
    To be clear, the first photo is our hopfield network after it's just been initialized. It is a graph with 30 vertices; each vertex can take the value of -1 or 1. We want to use this graph to model associative memory, storing the three ideal states (to the right of the first image) in such a way that they would be recoverable if some subset of these states were recieved. Well how do we do that?

    Right now, all of the weights are zero'd out, meaning we have no information whatsoever capturing the relationship of the vertices. Ideally we'd want to embed something that tells us 'okay, these two vertices are related: when vertex i is 1, vertex j is probably 1 as well.' To use fun neuroscience phrases, "Neurons that fire together, wire together!"

    We can model this relationship very simply.

    $$W_{ij} = \sum_{x^p}x^p_ix^p_j$$

    with $W_ii$ = 0 for all i.

    In english, we're modelling the weights (edges) between any two given vertices i and j to be the multiplication of the aforementioned vertices across all states. If the two vertices are mostly congruent for all p, the weight between them will be positive indicating that if one fires (i.e. value 1) the other is likely to fire as well. On the flip size, if the two vertices disagree with each other, the weight will be negative, indicating a negative relationship.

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
                "color": "#2563eb" if state[i] else "#ffffff",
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
    0 & \text{otherwise}
    \end{cases}
    $$

    This updates each of the vertices in accordance to all the other vertices, either activating them or deactivating them depending on the surrounding neurons. So you can imagine, within some [hamming distance](https://en.wikipedia.org/wiki/Hamming_distance), the correct surrounding neurons should be able to recover these states.

    We do this update for every neuron until we've fallen to our idealized states or memories.

    See the graph for an example

    ---
    * In the paper, the update equation is actually $\sum_{j \neq i} W_{ij}x_j \geq u_i$, where $u_i$ is a fixed threshold meant to model the neurons own output threshold. We state that it's equal to 0 for convenience.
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
                val = np.maximum(0, np.sign(np.dot(bit_string, edges[i])))
                bit_string[i] = val

                history.append({"state": bit_string.copy(), "neuron": int(i)})

            if np.array_equal(curr_bs, bit_string):
                break

        return bit_string, history

    return (hopfield_vertices_update,)


@app.cell(hide_code=True)
def _(hopfield_vertices_update, np, rng, updated_edges, vertices):
    rng_1 = np.random.default_rng(seed=4)
    corrupted = rng.integers(0, 2, size=vertices)
    corrupted = 2*corrupted - 1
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

    1. What is the predicted local movement for a given neuron i (i.e. will it return to $s^p_i$)?
    2. Does the global movement of the network, and will it return to the ideal states?
    """)
    return


@app.cell
def _(mo):
    mo.md(r"""
    To answer 1, we want to look at the local energy field around $x_i$ when we're at a particular memory. In other words, are the idealized memories that we've created stable points within our network? To check this, we look at our local field around any given neuron $h_i$. This should give us some value corresponding to the movement of $x_i$. So, supposing we're at a given pattern $x^{'}$, what is our movement of vertex i? Well it's the following:

    $$h_i = \sum_{i\neq j}W_{ij}x_j^{s'} = \sum_j(\sum_{s}x_i^sx_j^s))x_j^{s'} = \sum_{s}x_i^s\sum_jx_j^sx_j^{s'}$$

    We simplify by calculating the expected movement around $h_i$. So
    $$E[h_i] = E[\sum_{s}x_i^s\sum_jx_j^sx_j^{s'}] = \sum_{s}x_i^sE[\sum_jx_j^sx_j^{s'}]$$

    Using the independence of our patterns, we note that on average the values for the vertex $x_i$ is indistinguishable from random noise$^1$ and thereforethe expected sum between them is 0 unless $s = s^{'}$. In which case the expected sum will be $\frac{N}{2}$. This simplifies this whole term into:

    $$h_i = \sum_{s}x_i^sE[\sum_jx_j^sx_j^{s'}] \approx x_i^{s'} \frac{N}{2}$$

    So given this, we've shown that for any particular neuron i, if the rest of our states are centered around a pattern, then i will collapse to that pattern$^{2}$. This creates a situation where if all of your neurons are in a particular pattern, the neurons will no longer update.


    ---
    1. This assumption is a mathematical convenience that breaks down on significant overlap between the stored patterns. Some papers future do look into softening this assumption and thereby creating new bounds on the number of memories you could have.
    2. $h_2$ is equivalent to the update rule, in the derivation above it is given that we're at a specific pattern but that's not nessessarily the case when evaluating for $h_i$.
    """)
    return


@app.cell
def _(mo):
    mo.md(r"""
    To answer question 2, we see the following:

    We set the energy function of our hopfield network to the following:

    $$E = -\frac{1}{2}\sum_{i}\sum_{j \neq i} W_{ij}x_ix_j$$

    By symmetry of the weights (i.e. $W_{ij} = W_{ji}$, we can see that $W_{ij}v_iv_j = W_{ji}v_jv_i$, therefore we can simplify the expression above.

    $$E = -\sum_{i}\sum_{j < i} W_{ij}x_ix_j$$

    Fundamentally, we want to calculate $\triangle E$, which can be defined as the change in the energy of a state given a flip of any given neuron x, i.e. $\triangle E = E(s) - E(s')$ where $E(s) = \sum_{j \neq i} W_{ij}x_ix_j$

    Thus:

    $$\triangle E = E(s) - E(s') = \sum_{j \neq i} W_{ij}x_ix_j - - \sum_{j \neq i} W_{ij} x^{'}_i x_j$$

    $$= -(x_i^{'} - x_i)\sum_{j \neq i} W_{ij}x_j$$

    We hope that this function will always be negative if we stick to the update rule. We note that $h_i(x) = W_{ij} x^{'}_i x_j$, and that our update rule of $x_i$ is distinctly $sgn(h_i(x))$.

    It is then clear that if we are following our update rule, $s^{'} = sgn(h_i(x))$. We let $h_i(x) = |h_i(x)|sgn(h_i(x))$ and see the following:

    $$\triangle E =  -(x_i^{'} - x_i)\sum_{j \neq i} W_{ij}x_j = -(sgn(h_i(x))-x_i)|h_i(x)|sgn(h_i(x))$$

    $$= -(sgn(h_i(x))-x_i)|h_i(x)|sgn(h_i(x)) = -|h_i(x)|(sgn(h_i(x))^2 - x^isgn(h_i(x)))$$

    $$= -|h_i(x)|(1-x^isgn(h_i(x)))$$

    Which is at most 0
    """)
    return


@app.cell
def _(mo):
    mo.md(r"""
    Given this, and the fact that $|E| < \sum |W|$ we can say that the hopfield network monotonically decreases to some value, and that at each of the memorized states there is no movement according to our update rule (i.e. each of our memorized states is a critical point).
    """)
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    Possible extensions:

    Limitations of the hopfield network (i.e. the above does not nessessarily mean that we will decrease to the memorized states, there are other minima formed in the energy landscape by virtue of forming multiple critical points.
    """)
    return


if __name__ == "__main__":
    app.run()
