# Memorization & Random Labels

**Memorization** is fitting the training set exactly without learning a rule that transfers to new inputs.

## Networks can fit anything

Zhang et al. (2017) trained standard image networks on data whose labels were replaced by random ones. The networks still reached zero training error, though test accuracy stayed at chance. So these networks have enough capacity to fit every example without learning any shared structure, and capacity alone cannot explain why they generalize on real data.

## Structure first, noise later

On real data with some noisy labels, networks fit the clean, shared patterns first and only later memorize the noisy examples (Arpit et al. 2017). Since shared structure is not needed to minimize the training loss, this ordering points to an implicit bias of training.

## Memorization and representations

When the labels are random, many different functions fit the data equally well. Two networks that both memorize the same set can disagree off the data and represent it in unrelated ways. That makes random labels a useful baseline when comparing representations.

## Where it shows up

- *Networks Learn Coarse Concepts First*: "Are there cases where this does not happen?"
- *Similar Representations*: two networks memorizing the same random labels.
- *Loss Is Set by Scale*: cited background (Arpit et al.).
