# Reliable Multimodal Movie Recommendation under Sparse and Incomplete Data

Working protocol, 11 December 2026. The completed Team 23 course project is the subject of the post-mortem. The independent reimplementation covers all three tasks and tests specific lessons from that work.

## Questions

1. How much do poster and plot features improve top-10 ranking of future highly rated films over interaction-only baselines, overall and for films with little training history?
2. How sensitive is the ranking to missing posters or plots?

## Core implementation

| Stage | Design | Evidence |
|---|---|---|
| Data | Read the available MovieLens and TMDB assets. Build a manifest keyed by movie ID. Validate unique IDs, join coverage, disjoint encoder splits and absolute timestamps. Preserve graph items with missing media where IDs are known. | Movie counts, media coverage, and exclusions at each stage |
| Vision | Use frozen ResNet18 features and a trained multilabel head for genre prediction. Compare with a baseline based on training genre frequencies. Export frozen backbone features by movie ID. | Macro/micro F1, per-genre support, and a failure example |
| Text | Fit TF-IDF and one-vs-rest logistic regression for genre classification. Export TF-IDF features projected by train-fitted TruncatedSVD for the graph. | Macro/micro F1, per-genre support, and a failure example |
| Ranking | Compare train-period popularity, item–item kNN, and GraphSAGE with random, poster-only, plot-only, and multimodal movie features. Standardise splits, supervision, candidate lists, hidden dimensions, maximum epochs, training rules, and validation rules across variants. Record input widths and trainable parameter counts. Fixed random features can act as item identifiers, so label this variant a random-feature control. | Overall and sparse-item top-10 ranking metrics |
| Missing inputs | For multimodal features, L2-normalise each available vector independently, zero-fill missing vectors, and concatenate both vectors and two availability indicators. Compare the same trained model before and after independently masking posters, plots, and both on a fixed set of items. | Quality deltas and top-10 overlap |
| Inference | Load saved artifacts and print a top-10 example. Use training-period popularity for an unknown user. A script or a single reproducible notebook cell is enough for the core. | One known-user and one unknown-user example |

For genre evaluation, split by movie ID and keep the recommender catalog out of encoder fitting and threshold selection. Fit all vocabulary, IDF, projection and head parameters on training movies. Choose thresholds using validation data. Report eligibility when comparing models trained or evaluated on different subsets.

## Ranking protocol

- Use two global cutoff timestamps, chosen near the 80th and 90th percentiles of interaction times. Keep all events with equal timestamps in the same partition. Record exact timestamps and counts. Count repeated user–movie interactions and exclude a held-out pair from ranking relevance if the user rated that movie in training. Use a fixed graph with all pre-cutoff training interactions for validation and test, including the supervised training positives. Keep the two edge sets disjoint during training. Neither evaluation window updates the graph or the candidate history.
- Keep observed training ratings as history in the primary experiment regardless of star count. Assert that message-passing and supervised training pairs are disjoint, including their reverse edges. Assert that held-out validation and test pairs are absent from both sets in either direction. Use identical negative training pairs across variants, sampled from pairs unobserved by the training cutoff. Treat these pairs as unobserved interactions. Select checkpoints by primary validation Recall@10.
- Define primary relevance before training. A relevant item is a candidate movie the user rates at least 4/5 in the evaluation window. Train GraphSAGE for interaction prediction and assess whether the resulting ranking surfaces highly rated films. Report ranking of any future logged interaction as a secondary metric from the same predictions. This study measures behavior in logged ratings and cannot infer preferences over unrated movies.
- Rank the same eligible training-catalog movies for all models, excluding each user’s previously rated movies. Restrict the primary benchmark to users seen in training and report excluded users, items and interactions. Compute macro-averaged Recall@10 and NDCG@10 over users with at least one relevant candidate.
- Define sparse items as movies with 1–5 training interactions. Keep the candidate catalog fixed and measure recall of relevant sparse movies in the top 10 for users with at least one relevant sparse movie. Report the number of users and relevant items in that slice.
- When the historic availability of TMDB assets cannot be verified, describe the benchmark as a retrospective split of interactions with the available content snapshot.

For item–item kNN, use cosine similarity on a binary training user–item matrix and aggregate similarities over the user’s training history. Set k before evaluation and break score ties by movie ID.

## Stress test

For validation and final test, predefine distinct seeded 25% samples of eligible movies with both modalities. Save the seeds and movie IDs. Within each partition use its fixed mask across conditions and model variants. Score the same checkpoint and candidate sets in four conditions: observed inputs, masked posters, masked plots, and both masked for the same movies. Zero-fill the relevant feature vector and update the indicator. Recompute graph embeddings with the changed inputs. Report the change in Recall@10 and NDCG@10 and mean top-10 overlap (intersection size divided by 10) over users with at least 10 candidates, using the same user set across conditions. Report any exclusions. One simulated mask documents sensitivity to that intervention. Treat naturally missing content as a separate observation.

## Validation, optional follow-up, and final test

Run the initial ranking and stress test on validation. Make any choice about mitigation, architecture, thresholds and checkpoints using validation alone. Freeze the experiment configurations and then run the predetermined final held-out evaluation once. Keep the clean and masked test cases as the final evidence.

Pick at most one extra training experiment if the core validation results and PDF draft are ready. If the stress test shows meaningful sensitivity, try modality dropout and re-evaluate clean and masked inputs on the same splits. If visual features are promising and GPU time is available, fine-tune the final ResNet block and compare its genre scores and downstream contribution with frozen features within the same protocol. A recurrent text encoder is another extension if the text branch raises a specific question. A controlled comparison of original versus new fusion needs the same encoder inputs and splits. Repeated seeds and latency measurements are useful only if time permits. True new-item cold-start is outside this submission.

## Delivery and schedule

- Friday: confirm access to posters, plots, ratings and runtime. Freeze the protocol, validate the inputs, and start the lightweight branches. Begin writing the retrospective and recording decisions with their alternatives, rationale and observed outcomes.
- Saturday: complete a traceable data-to-ranking run, the baselines and the controlled missing-input evaluation on validation. Save metrics with model, protocol, condition, seed, and sample counts.
- Sunday: choose any follow-up from validation, freeze the configs, run held-out evaluation, and finish the PDF. Inspect failure examples for the write-up.
- Monday 14 December: check the English PDF against all nine criteria and submit by 17:00 Athens time. The internal package is code, a README, configs and results. The 20-minute presentation is conditional on invitation.

If original TMDB assets are unavailable, explicitly document which stages use cached embeddings and which could not be rerun. Begin the ratings pipeline from the available MovieLens snapshot. Preserve the completed course project as the basis of the written analysis.
