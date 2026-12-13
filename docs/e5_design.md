# E5 design · Preference-aware learning

Frozen before E5 training on 13 December 2026. This exploratory comparison uses the three E2 development windows, the same prefix graphs and saved supervision, and no original held-out ratings. [Extension protocol](../EXTENSION_PROTOCOL.md)

- Use seeds **42, 301 and 302** for each window. Within a seed, both objectives start with identical weights and use the same normalized multimodal inputs, 642 input columns, two GraphSAGE layers, and Adam settings. Train for 25 full-batch epochs and evaluate epoch 25 only. Seed 42 is also a reproduction check against the E2 interaction run.
- Preserve the E2 supervision, the train message-passing graph and the one-per-observation unobserved samples. Each sampled item is matched to the observed pair's user and was outside that user's prefix history at the cutoff. The evaluation graph contains all prefix interactions, including low ratings. All methods use the E2 candidate lists and relevance sets.
- **Interaction control:** mean binary cross entropy over equal numbers of observed and sampled pairs, with labels 1 and 0 respectively.
- **Preference objective:** mean binary cross entropy on observed pairs with label 1 for rating ≥4 and label 0 for rating <4. Add `0.25 × mean(softplus(s_unobserved − s_high))` over observed high-rating pairs and their matched unobserved samples. An unobserved pair enters only that weak ranking term. With no high-rating pairs, use the observed loss alone. Logits are scaled by the square root of the hidden width in both objectives.
- **High-rating popularity:** count prefix ratings of at least four stars for each candidate movie. Sort by descending count, then ascending movie ID. Compute it once per window. Report it alongside ordinary popularity from E2 and both trained objectives.

Report per-seed scores, signed paired differences, sample standard deviations across seeds, support, parameter counts and runtime. Show per-window results, since the windows share users. The comparison changes both supervision labels and the role of unobserved samples. It estimates the joint change under this setup.
