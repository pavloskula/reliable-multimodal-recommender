# E6 and E7 execution rules

These are exploratory extensions of the [approved designs](next_extensions.md). The original held-out evaluation is excluded from all training, model selection, and scoring.

## E6 · Cold-catalog ranking

Before opening a rolling evaluation window, use only its cutoff, the manifest and the prefix ratings to construct its catalog. Include every movie absent from all prefix interactions with a final parenthesized four-digit release year earlier than the cutoff year. Exclude missing or ambiguous trailing years and titles from the cutoff year or later. Each method ranks the same full cold catalog, including movies with missing features. Use evaluation ratings only to define support for users already seen in the prefix. Primary relevance is rating ≥4. Secondary relevance is any logged rating of a cold candidate.

Compute a separate normalized centroid for posters and plots from available vectors for movies the user rated ≥4 before or at the cutoff. Missing movie vectors, empty user profiles and zero-norm vectors contribute zero. The multimodal score is the **equal-weight mean** of the two modality scores, including the zero contributions. Sort by descending score and then ascending MovieLens ID. A user with empty profiles stays in the cohort and receives the corresponding tied ordering. The uniform baseline samples without replacement using separate run seeds **42, 301 and 302**, with users and catalog IDs processed in sorted order. Report each seed as well as mean and sample SD. Mark a window as thin below 10 primary users or 25 primary pairs. Retain all three E2 windows.

## E7 · Poster encoder and downstream controls

Use the approved five-epoch frozen and `layer4` policies, with batch size 64. Use the same ImageNet weights, deterministic transforms and seed-42 epoch-specific batch order. BatchNorm layers stay in evaluation mode in both arms. In the tuned arm, `layer4` BatchNorm affine weights remain trainable, with fixed running statistics. Train and validation poster eligibility is fixed across arms. Select the genre threshold on the original genre validation cohort after epoch 5, and keep genre F1 separate from ranking metrics.

Use the matched exported poster vectors in **poster-only GraphSAGE first**, with a poster availability indicator. In a separate follow-up, the optional multimodal comparison appends the same original plot vectors and flags to both arms. Use E2's exact graph, supervision, negatives, cases and final-epoch policy on each development window. Refit both arms on local CPU under deterministic single-thread PyTorch with seeds **42, 301, 302**. The ready-to-run downstream command requires both full exports and their run records. GPU training and downstream results remain pending until the Colab outputs are available locally.
