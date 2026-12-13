# Technical handoff

The experimental scope is frozen. The [academic notebook](../Reliable_Multimodal_Recommender.ipynb) presents the recorded outcomes, while the [compact walkthrough](../notebooks/project_walkthrough.ipynb) covers the original experiment. The frozen held-out code is anchored to `frozen-heldout-v1` at `096bf90443384913485281849a8f20b3d5b47e5b`.

## Architecture and decisions

- MovieLens movie ID joins the catalog and both feature exports. The manifest retains movies without content. The encoder split excludes overlapping catalog movies by MovieLens and known TMDB IDs, with shared TMDB identities grouped in the genre split.
- A global chronological split keeps tied timestamps together. The ranking catalog includes prefix movies, after removing each user’s prior movies. Primary relevance is a rating of at least four stars. Secondary relevance is any rating. Sparse recall uses relevant movies with 1–5 prefix interactions while retaining the whole candidate list.
- Frozen ResNet18 produces 512-dimensional poster vectors. TF-IDF and TruncatedSVD produce 128-dimensional plot vectors. Normalize each observed modality, zero missing vectors and append availability flags. The multimodal input has 642 columns.
- GraphSAGE projects inputs to 64 dimensions and applies two directional mean-aggregation layers. The prefix is split into message-passing edges and supervised pairs during fitting. Validation and inference use the full prefix graph. The decoder scores user–movie pairs with a scaled dot product. Popularity and item–item kNN use the same candidates.
- The original experiment selected checkpoints on validation. Rolling E2, E5 and E7 used fixed final epochs; E3 selected and reported on the original validation cohort. The original held-out window remained separate from all extensions.

## What held up

| Experiment | Recorded conclusion |
|---|---|
| Original frozen test | Popularity led Recall@10 and NDCG@10 at 0.04741 and 0.10416. All sparse recalls were zero. There were 18 eligible primary users and 320 primary pairs. |
| E1 · Temporal coverage | Development-only support floors selected three windows before scoring. The windows had 68 primary memberships from 49 distinct users. |
| E2 · Rolling ranking | kNN led primary recall in the first two windows, and popularity led in the last. Popularity beat both GraphSAGE variants on primary recall in all three. Multimodal trailed random GraphSAGE on both primary metrics in every window. |
| E3 · Paired content ablation | Added content gave mean primary recall +0.00690 and NDCG +0.00235 across five seeds. The direction varied by seed and sparse recall stayed zero. |
| E4 · Missing media | The saved validation checkpoint was sensitive to nested masking. Mean NDCG fell at every nonzero fraction, with non-monotonic recall and overlap. |
| E5 · Preference supervision | The objective gave mixed primary effects and worse secondary retrieval in all three windows. High-rating popularity led both primary metrics. The partial two-thread attempt and numerical investigation remain preserved. [Investigation](e5_runtime_amendment.md) |
| E6 · Retrospective cold catalog | Poster centroids led the first two windows. The third window fell below the predefined 10-primary-user floor. Expected uniform Recall@10 was 10 divided by the cold catalog size. |
| E7 · Poster fine-tuning | Layer4 improved genre macro/micro F1 from 0.26263/0.46293 to 0.28104/0.46885. The matched poster-only downstream differences were small, varied by window, and both arms trailed popularity on primary recall. |
| E9 · Local inference | Refresh and cached paths gave identical top-10 rankings. Recorded p95 was 6.76 ms (refresh), 0.79 ms (cache), and 0.69 ms (fallback), each measured over 30 requests after three warmups. |

E8 was not started. The held-out eligible cohort is small and favors users with long prefix histories. Repeated users and expanding prefixes make the rolling windows dependent. Logged ratings provide partial relevance, and the retrospective TMDB snapshot cannot prove content availability at each cutoff. The E4 masks are synthetic, and E9 is a one-host microbenchmark. Keep encoder and ranking conclusions separate. [Audit](audit.md) · [Extension results](extension_e3_e5.md) · [E6, E7 and E9](extension_e6_e7_e9.md)

## Verified bugs and checks

- The original `check_graph` could silently accept a missing directional adjacency through truncating iteration. The current validator requires exactly two directions and checks both. The archived graph had both directions and the frozen metrics are unchanged.
- E5 exposed two-thread numerical variation in the reproduction gate. The completed run uses the documented single-thread deterministic amendment. This records a reproducibility issue and its controlled resolution.
- The notebook previously allowed stage selections that could combine regenerated and pinned inputs without making that obvious. It now guards those selections, passes fresh core outputs explicitly, and checks the archived manifest or checkpoint fingerprint when reusing the relevant originals.
- All 29 tests passed. Clean review ran all notebook code cells without private data or ML packages. Synthetic smoke exercised the unit suite. Full mode regenerated data, encoder audit and validation baselines and verified GraphSAGE edges using the regenerate-and-pass chain and existing encoder exports. No optimizer ran. The manifest, split CSVs and baseline metrics matched byte-for-byte. The data summary differed only in recorded source path spelling. The E4 checkpoint replay exactly reproduced the saved mask, rankings and metrics files. E9 checked cached versus refreshed rankings again. Resume verified and reused the completed replay outputs.
- Both E7 checkpoint SHA-256 values supplied by Drive match those recorded by the Colab export. The GPU files stayed on Drive. Full encoder/model reproduction and a live GitHub render were outside these checks. Standard notebook HTML tables and inline PNGs were verified offline.

## Interview map

| Start with | Explain |
|---|---|
| [`split_ratings`](../scripts/prepare_data.py) and [`evaluation_cases`, `evaluate`](../scripts/rank_validation.py) | Cutoffs, ties, prefix-only candidates, exclusions, macro Recall and NDCG. |
| [`encoder_split`](../scripts/content_data.py) and [`open_features`, `modality_features`](../scripts/graphsage_validation.py) | TMDB overlap, ID alignment, shapes, zero blocks and flags. |
| [`split_edges`, `mean_graph`, `check_graph`, `GraphSAGE.encode`](../scripts/graphsage_validation.py) | Supervision separation, reverse edges, normalization, aggregation and the decoder. |
| [`split_window`, `fit_final`](../scripts/rolling_evaluation.py) and [`preference_loss`](../scripts/preference_evaluation.py) | Fixed final epoch, shared controls, and the distinction between low ratings and unobserved samples. |
| [`build_catalog`, `centroid_scores`](../scripts/cold_start.py) and [`recommend`](../scripts/final_evaluation.py) | Cold catalog, analytical random recall, known-user inference and popularity fallback. |

`scripts/` holds executable implementations, `tests/` the fixtures, and `docs/` the protocols, aggregate evidence, figures and audit. The original walkthrough and GPU entry points are under `notebooks/`. Local data, features, checkpoints, request receipts and raw outputs remain ignored.
