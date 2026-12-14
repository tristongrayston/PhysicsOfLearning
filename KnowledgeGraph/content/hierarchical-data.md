# Hierarchical & Compositional Data Models

Real data is often organized as a hierarchy: an animal is a bird, a bird is a robin. Synthetic hierarchical datasets make this structure explicit, so how a network learns it can be compared with a known answer.

## Tree-structured features

Take a binary tree of depth $D$. Each item is a leaf, and its features are the nodes on its path from the root. For depth 3 that gives 8 items and 15 features. Items that share an ancestor share features, so the input–output correlation matrix has block structure. Its largest singular modes are the broadest distinctions (all items, then left vs right), and modes at the same depth are **degenerate**, with equal singular values. A linear network trained on this data learns coarse distinctions first.

## Random Hierarchy Model (RHM)

Cagnetta et al. (2024) generate inputs from a random context-free grammar: a set of rewriting rules ("productions") that repeatedly replace each symbol by a short string of lower-level symbols, the way a sentence expands into phrases and then words. Each of $n_c$ classes is rewritten by one of $m$ synonymous productions into $s$ symbols, each of those into $s$ more, and so on for $L$ levels, until a string of $s^L$ tokens. Different synonyms give different inputs with the same class. A network that generalizes must become insensitive to synonym swaps (**synonymic insensitivity**) at the layers matching each level of the hierarchy, and the number of samples needed scales with the hierarchy's parameters.

## Where it shows up

- *Networks Learn Coarse Concepts First*: the binary-tree dataset.
- *Similar Representations*: synonym sensitivity of a CNN on the RHM, and whether two networks represent it alike.
- *Loss Is Set by Scale*: a related idea, where data made of discrete parts used at power-law frequencies gives power-law loss curves.
