# Generalization

Data $D = \{(x_i, y_i)\}_{i=1}^N$ is drawn from an unknown distribution $P$. For a predictor $f$ and loss $\ell$:

- **Empirical risk:** $\hat R(f) = \frac1N \sum_{i=1}^N \ell(f(x_i), y_i)$
- **Population risk:** $R(f) = \mathbb{E}_{(x,y)\sim P}\,[\ell(f(x), y)]$

**Empirical risk minimization (ERM)** trains a model by minimizing $\hat R$ as a stand-in for $R$, which can't be computed because $P$ is unknown. For any *fixed* $f$, $\hat R(f)$ is a sample average, so it is close to $R(f)$ when $N$ is large (law of large numbers). The trouble is that training chooses $f$ *using* the same samples, so $\hat R$ of the trained model is biased low.

## Train, validation, test

To estimate $R$ honestly, hold data out:

- **Training set:** used to fit the parameters.
- **Validation set:** used to choose hyperparameters and when to stop.
- **Test set:** touched once at the end. Its average loss estimates $R$, the **population loss**.

The **generalization gap** is $R(f) - \hat R(f)$. A model generalizes when this gap is small, and it is good when $R(f)$ itself is small.

## Underfitting and overfitting

- **Underfitting:** the model is too simple to capture the pattern, so both $\hat R$ and $R$ are high.
- **Overfitting:** the model fits the training points, noise included, so $\hat R$ is low but $R$ is high.

**Worked example.** Ten noisy points from a straight line. A straight-line fit has small training error and small test error. A degree-9 polynomial passes through all ten points exactly ($\hat R = 0$), but wiggles wildly between them, so its test error is large.

## The classical picture and the puzzle

Classical theory says the gap grows with model **capacity** (roughly, how many different functions the model can fit), so test error is U-shaped in model size: first underfitting, then overfitting. Modern networks break this picture. Networks large enough to fit random labels exactly still generalize well on real data. Making them even larger often *lowers* test error again after a peak near the point where they first fit the training set exactly, a phenomenon called **double descent**. Explaining why is one of the puzzles behind scaling-law research and the study of implicit bias.

## Where it shows up

- *Memorization & Random Labels*: capacity alone cannot explain generalization.
- *Implicit Bias of Gradient Descent* and *Regularization & Weight Decay*: what picks a generalizing solution among many.
- *Loss Is Set by Scale*: population loss as a function of scale.
