# Power Laws

A power law is $y = C\, x^{-\alpha}$. Taking logs,

$$\log y = \log C - \alpha \log x,$$

so it is a straight line of slope $-\alpha$ on a log–log plot. Multiplying $x$ by any factor $k$ multiplies $y$ by $k^{-\alpha}$, the same fraction whether $x$ is small or large. Power laws have no built-in scale. An exponential $e^{-x/x_0}$ has one, $x_0$, and on a log–log plot it bends sharply downward instead of staying straight.

## Reading an exponent

From two points on the line, $\alpha = -\dfrac{\log y_2 - \log y_1}{\log x_2 - \log x_1}$.

**Worked examples.**

- If $y$ halves every time $x$ quadruples, $\alpha = \frac{\log 2}{\log 4} = \frac12$.
- Kaplan et al. find language-model loss $L \propto N^{-0.076}$ in the parameter count $N$. Ten times more parameters multiplies the loss by $10^{-0.076} \approx 0.84$, a 16% drop. Every further factor of ten buys the same 16%.

With noisy data, fit a straight line to $(\log x, \log y)$ by least squares and read off the slope. Check that the data really are straight over at least a decade or two, because many curves look straight over a short range.

## Zipf's law

A Zipfian distribution over ranked items $k = 1, 2, \dots$ has $P(k) \propto k^{-(\alpha+1)}$: a few items are very common and a long tail is rare. Word frequencies in text follow it approximately.

## Tails of power laws

How much probability is left beyond rank $n$? Approximating the sum by an integral,

$$\sum_{k > n} k^{-(\alpha+1)} \approx \int_n^\infty k^{-(\alpha+1)}\, dk = \frac{n^{-\alpha}}{\alpha}.$$

The tail of a power law with exponent $\alpha + 1$ is itself a power law, with exponent $\alpha$.

## Connection to scaling

In the quantization model, a network learns discrete "quanta" (skills) in order of frequency. If skill frequencies are Zipfian, the loss left after learning the first $n$ comes from the unlearned tail, which by the integral above falls as $n^{-\alpha}$. If the number of quanta learned grows as a power of model size or data, so does the loss. The exponent is set by the data, not the network.

## Where it shows up

- *Loss Is Set by Scale*: loss as a power law in parameters, data and compute.
- *Critical Batch Size*: $B_{\text{crit}}$ also follows a power law in the loss.
- *Phase Transitions & Landau Theory*: critical exponents are power laws near $T_c$.
