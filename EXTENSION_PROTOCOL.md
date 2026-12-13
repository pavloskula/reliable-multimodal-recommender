# Exploratory extension protocol

12 December 2026. The original held-out study remains anchored to `frozen-heldout-v1` at commit `096bf90443384913485281849a8f20b3d5b47e5b`. Extension artifacts go under `outputs/extensions/`. The original held-out window is reserved as historical evidence. It is excluded from window selection, training and scoring in this phase.

All extension runs record input hashes, command, settings, seeds, device, software versions and elapsed time. Training runs also save checkpoints and epoch histories. Save individual results and aggregate tables. Implement and verify one experiment group at a time.

## E1. Temporal coverage

Use the concatenation of the original train and validation files, ordered by timestamp. Define candidate rolling windows with start quantiles **50%, 55%, …, 90%** of this pre-test pool and an end quantile ten percentage points later. Compute each boundary by the nearest observed rank `ceil(p × N)`. Train on timestamps `≤ start` and evaluate on `(start, end]`. Keep ties together. Record UTC boundaries and elapsed calendar days, since equal event-quantile widths can span different calendar durations.

For each window report train and evaluation users, movies and events, distinct user/movie overlap, eligible users and interactions, and exclusion counts. Eligibility uses the prefix training catalog and removes items already rated by each user. Count supports for primary relevance (rating ≥4) and sparse relevance (primary relevance and 1–5 prefix interactions), including users, user–movie pairs and distinct movies. Include the legacy validation coverage as a reference. Use the existing audit aggregates for historical held-out coverage.

A window qualifies with at least **20 primary users, 150 primary pairs, 10 sparse users and 25 sparse pairs**. Select up to three qualifying windows with disjoint evaluation intervals. Prefer more windows, then the greatest combined primary user support, then the greatest combined sparse user support, then earliest ordered cutoffs. Combined support is a sum of cohort counts; a person can appear in more than one cohort. These are practical support floors for descriptive comparisons. Select using coverage and relevance counts only. Fewer than three qualifying disjoint windows signals limited global coverage. Report every candidate and keep the floors fixed.

## E2. Rolling temporal ranking

Pending E1. Refit popularity, item–item kNN (`k=50`), random-feature GraphSAGE and multimodal GraphSAGE on each selected prefix. Reuse the same eligible candidates, relevance definitions and metric code. Recreate one fixed supervision/negative sample and graph edge split per window with the original seed 42, then share them across its GraphSAGE variants. Use the original two-layer architecture and Adam settings, with a predetermined **25-epoch** budget. An optional smoke run uses two epochs and produces separate diagnostics. Hold out the evaluation window from model fitting and score only the final epoch for the full comparison. Report per-window scores, support and equal-window averages, with overlaps between cohorts considered in interpretation. The fixed content snapshot remains retrospective.

If global coverage remains thin, propose a supplemental, separately labelled per-user benchmark. Sort each user's ratings by time, train on the first 80% of each history, keep tied timestamps together and hold out the remaining ratings. Require a nonempty prefix and suffix. Use the prefix catalog and the same filtering and relevance rules. Report users with empty or unusable suffixes. A shared graph built from personal prefixes can include events from other users later than a target user's cutoff. The benchmark would describe personal-history ranking with a shared retrospective catalog and should be reported separately from rolling calendar-time results.

## E3. Multiple-seed matched ablation

Pending. Use seeds **101, 102, 103, 104, 105**, starting with the first three to check practicality. Record any resource constraint before dropping the final two. Use the original validation cohort, fixed graph supervision and negatives, same 1,284-column input, same random feature block and bitwise-equal initialization within each pair. The control appends 642 zeros. The content variant appends normalized poster and plot vectors plus availability flags. Keep the 25-epoch budget and the original earliest-best primary validation Recall@10 checkpoint rule. Report individual paired runs, sample standard deviations across seeds, and the mean and sample standard deviation of signed content-minus-control differences. Checkpoint selection and reporting share the validation cohort, so treat the estimates as exploratory.

## E4. Missing-modality sensitivity

Pending. Use the saved original **multimodal epoch-19 checkpoint** and the original **validation** graph and candidates. Use seeds **201, 202, 203, 204, 205**. For each seed shuffle the sorted union of validation candidates with both modalities once. Mask prefixes of length `floor(f × N)` for **0%, 10%, 25%, 50%, 75%, 100%**, which makes the fractions nested. Use the same prefix IDs for poster-only masking, plot-only masking and masking both. Apply masks to vectors and flags, recompute embeddings and retain candidates. Report Recall@10, NDCG@10, sparse-item Recall@10 and observed top-10 overlap over users with ten eligible candidates, with support and exclusions. Save mask IDs and individual curves locally. The 0% and 100% selections are shared across seeds by construction.

## E5. Preference-aware training

Proposed, pending implementation and approval to train. Compare the original interaction objective with a preference-aware objective on the same E2 windows, using only multimodal inputs and the same architecture, initialization, graph, masked-out supervised pairs, optimizer and 25-epoch budget. Keep low-rating training interactions in the known history and graph snapshot. Use the original fixed one-per-observation unobserved sample, drawn from the prefix catalog outside the user's observed pairs. The interaction control retains binary cross entropy on labels 1 for observed and 0 for sampled unobserved interactions.

For the preference run, apply binary cross entropy on supervised **observed** pairs with target 1 for rating ≥4 and 0 for rating <4. Add a weak ranking term using only each observed high-rating pair and its matched unobserved sample. With logits `s_high` and `s_unobserved`, use `L = mean(BCE_observed) + 0.25 × mean(softplus(s_unobserved − s_high))`. A sampled unobserved pair has no explicit dislike label. Use the observed loss alone when a batch has no supervised high-rating pair. Record high, low and sampled pair counts. This comparison tests the combined objective change. Keep evaluation and metric support identical to the interaction run.

## Optional work

Assess true item cold-start, ResNet18 fine-tuning, BiGRU with attention and CPU inference profiling after the priority experiments. The final executable notebook is deferred. Preserve intermediate artifacts for it.
