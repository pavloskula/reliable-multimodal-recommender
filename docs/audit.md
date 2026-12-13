# Final engineering audit

12 December 2026. This audit reads saved split files, rankings and run records. It leaves the experiment protocol, checkpoints, and held-out results at their recorded versions. [Aggregate results and provenance](results.json) · [Project walkthrough](../notebooks/project_walkthrough.ipynb)

## Temporal coverage

| Window | Ratings | Distinct users | Distinct movies | Users also in train | Movies also in train | Eligible users | Eligible ratings |
|---|---:|---:|---:|---:|---:|---:|---:|
| Train | 80,669 | 522 | 7,867 | — | — | — | — |
| Validation | 10,084 | 62 | 3,261 | 21 | 2,542 | 21 | 709 (7.03%) |
| Held-out test | 10,083 | 74 | 4,428 | 20 | 3,081 | 19 | 601 (5.96%) |

Validation and test share 20 users and 2,038 movies. Seven test users first appear in validation. The fixed candidate policy uses training history, so those users remain ineligible on test. There were no repeated train pairs in either window.

| Training overlap of a rating | Validation | Held-out test |
|---|---:|---:|
| Known user, known movie | 709 | 601 |
| Known user, new movie | 281 | 329 |
| New user, known movie | 8,360 | 7,453 |
| New user, new movie | 734 | 1,700 |

User overlap accounted for most exclusions. Users absent from training contributed 9,094 validation ratings and 9,153 test ratings, even though most of those ratings were for movies seen in training. In the test window, 30 of 54 users absent from training had all their window ratings within 24 hours. The median number of ratings in the test window was 69.5 for users absent from training and 39.5 for users with training history. These timestamps show how ratings cluster within users in this snapshot.

| Group | Minimum | 25th percentile | Median | 75th percentile | Maximum |
|---|---:|---:|---:|---:|---:|
| Training movies rated per training user | 16 | 35 | 67.5 | 159.75 | 2,516 |
| Training movies rated per eligible validation user | 24 | 46 | 350 | 624 | 2,516 |
| Training movies rated per eligible test user | 16 | 26 | 350 | 709 | 2,516 |

## Retrospective error analysis

The analysis intersects saved top-10 lists with cutoff-eligible logged ratings of at least four stars. It uses no model inference. The test primary cohort has 18 users and 320 relevant pairs. The sparse slice has 12 users, 55 relevant pairs and 44 distinct movies. The median per-user primary recall was **zero for every method**.

| Saved test ranking | Primary users with a hit | Primary hits | Users with more / same / fewer hits than popularity | Sparse top-10 slots across 19 users |
|---|---:|---:|---:|---:|
| Popularity | 4 | 16 | 0 / 18 / 0 | 0 |
| Item–item kNN | 5 | 13 | 3 / 13 / 2 | 3 |
| GraphSAGE random-feature control | 5 | 12 | 2 / 13 / 3 | 0 |
| GraphSAGE poster-only | 5 | 10 | 2 / 13 / 3 | 0 |
| GraphSAGE plot-only | 4 | 5 | 0 / 15 / 3 | 0 |
| GraphSAGE multimodal | 5 | 7 | 1 / 14 / 3 | 0 |

Popularity had seven of its 16 hits for one user. Item–item kNN exposed three sparse movies, with zero matches to sparse relevance. The 55 relevant sparse test pairs break down as 14, 20, 9, 3 and 9 for movies with one through five training events. On validation, the saved GraphSAGE lists hit for four to six of 21 primary users and had zero sparse slots. Validation baseline metrics were saved without their per-user rankings, so the validation per-user comparison covers the four GraphSAGE variants.

## Limitations and possible confounders

- The eligible users have longer training histories than the typical training user. The warm-user, warm-item benchmark describes a small selected cohort. Offline results use logged ratings as relevance, and unrated titles have unknown relevance.
- The TMDB content snapshot is retrospective. Historical availability is unverified. Genre F1 uses the threshold-selection split and measures a different task from ranking future ratings.
- GraphSAGE uses one seed, and feature widths change parameter counts in the original comparison. Fixed random vectors can identify movies. The width-matched ablation ran after held-out evaluation on validation only. It showed lower primary recall and higher NDCG when content was added on that cohort.
- Each split uses one simulated mask. The results describe those particular masks. The 7 validation and 12 test pairs that later appeared among negatives sampled at the cutoff were absent from the message-passing graph. Such pairs illustrate the limitations of treating unobserved interactions as negative training labels.

## Verified bug

In the original version, the `check_graph` helper iterated over adjacencies with `zip`, so supplying a single direction could pass validation. The saved graph was checked against both held-out windows and contains both directions, with 80,669 pre-cutoff edges per direction. Phase 2 rejects a missing or extra direction, and the regression fixture now passes. Verify the historical code through the `frozen-heldout-v1` tag. [Graph validator](../scripts/graphsage_validation.py#L164) · [Regression fixture](../tests/test_invariants.py)

## Runtime and provenance

| Stage | Runtime recorded in the artifacts |
|---|---|
| Local text training | Python 3.11.15, NumPy 2.4.6, SciPy 1.17.1, scikit-learn 1.7.2, joblib 1.6.0 |
| Local GraphSAGE and held-out inference | CPU, PyTorch 2.9.1. The audit used Apple arm64 and Python 3.11.15 |
| Full poster encoder | Colab Tesla T4, Python 3.13.18, PyTorch 2.14.1+cu130, torchvision 0.29.1+cu130, scikit-learn 1.6.1, NumPy 2.4.6, Pillow 13.0.0 |

The saved Colab config records ResNet18 `IMAGENET1K_V1` and a 10-epoch linear head. The encoder split and GraphSAGE used seed 42. Validation and test masking used seeds 43 and 44. The four checkpoints were selected at epochs 22, 18, 15 and 19 for random, poster, plot and multimodal. The held-out record was frozen at 20:40:52 UTC on 11 December 2026 before scoring began at 20:41:07 UTC. The aggregate file records input, config, edge, checkpoint and freeze hashes and the local audit dependency versions.

## Reproduce the audit without model scoring

From the clone root, run the invariant tests and supply the original Colab `config.json` and `validation_metrics.json` alongside the existing local outputs. The audit command reads and validates the existing artifacts and writes a new aggregate file.

```sh
.venv/bin/python -B -m unittest discover -s tests -v
.venv/bin/python -B scripts/verify_frozen.py
.venv/bin/python -B scripts/audit_results.py \
  --poster-config outputs/content/poster/config.json \
  --poster-metrics outputs/content/poster/validation_metrics.json \
  --output /tmp/recommender-audit.json
```

The checks cover the six walkthrough tables and frozen input hashes. The reviewable summary contains aggregate results, settings and hashes. User IDs, movie lists, datasets and checkpoints remain in the local artifacts.
