# Power Laws

A power law is $y = C\, x^{-\alpha}$. Taking logs,

$$\log y = \log C - \alpha \log x,$$

so it is a straight line of slope $-\alpha$ on a log–log plot.

## Zipf's law

A Zipfian distribution over items $i = 1, 2, \dots$ has $P(i) \propto i^{-(\alpha+1)}$: a few items are very common and a long tail is rare.

## Connection to scaling

In the quantization model, a network learns discrete "quanta" (skills) in order of frequency. If skill frequencies are Zipfian, then the loss left over from the unlearned tail falls as a power law in the number of quanta learned — and hence in model size or data.
