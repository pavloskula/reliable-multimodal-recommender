# E6, E7 and E9 · Results and handoff

13 December 2026. E6 and E9 ran locally. E7 completed on Colab for genre classification and on the Mac for poster-only ranking. The original held-out study remains unchanged. [Execution rules](e6_e7_execution.md)

## E6 · Exploratory retrospective cold-catalog ranking

Each candidate had zero prefix interactions from any user and a title release year strictly before its E2 cutoff year. This is a different ranking task from E2, whose candidates came from the prefix training catalog. The cold catalog was frozen from the manifest and prefix interactions, then used for every method. Eligibility required a known prefix user and a logged rating for a cold candidate. Primary relevance used ≥4 stars.

| Window | Cold catalog | Both modalities available | Eligible users / events | Primary users / relevant pairs | Distinct relevant movies |
|---|---:|---:|---:|---:|---:|
| p55–p65 | 1,466 | 1,408 (96.0%) | 15 / 200 | 11 / 58 | 54 |
| p65–p75 | 1,446 | 1,387 (95.9%) | 22 / 278 | 20 / 95 | 84 |
| p90–p100 | 1,428 | 1,387 (97.1%) | 13 / 146 | 8 / 25 | 25 |

Each evaluation window had 9,075 ratings. Unknown-user exclusions were 7,022, 6,297 and 8,247, and known-user ratings outside the cold catalog accounted for another 1,853, 2,500 and 682. No eligible user had an empty centroid. All movies with missing inputs stayed in the cold catalog and received a zero contribution for that modality.

| Window | Uniform, mean Recall / NDCG | Poster Recall / NDCG | Plot Recall / NDCG | Fusion Recall / NDCG |
|---|---:|---:|---:|---:|
| p55–p65 | 0 / 0 | **0.02828 / 0.03014** | 0 / 0 | 0 / 0 |
| p65–p75 | 0.00794 / 0.00616 | **0.02500 / 0.03066** | 0.00833 / 0.00757 | 0.00833 / 0.00455 |
| p90–p100 | 0.00694 / 0.00543 | 0 / 0 | 0 / 0 | 0 / 0 |

Analytical uniform expected Recall@10 is 10 divided by the cold catalog size, or 0.00682, 0.00692 and 0.00700 across the three windows. Poster centroids led both primary metrics in the first two windows. Equal-weight fusion did not improve on posters. The latest window fell below the predefined 10-primary-user support floor, and only one of three uniform seeds found a primary hit there. These are small, repeated historical cohorts. A release year in a title approximates possible availability, while the actual TMDB poster and plot snapshot is retrospective. The results describe zero prefix interactions on a known historical catalog.

E6 took 0.45 seconds end to end on the Mac. It fits no learned ranking parameters. The median time to form both profiles and rank all three content methods for one eligible user was 0.74–0.89 ms across windows. The local `outputs/extensions/e6/` directory contains the exact cold catalogs, relevance, rankings, per-seed uniform scores, both metric slices, source and input hashes, and `cold_ranking.png`.

## E7 · Exploratory poster encoder and downstream results

1. Copy `scripts/resnet_finetune.py`, `scripts/content_data.py`, and `scripts/poster_features.py` to `REPO/scripts/` in the Drive checkout. Open the [E7 Colab notebook](../notebooks/e7_resnet18_colab.ipynb) and select a GPU runtime. Use the original manifest and ZIP, and adjust the first cell's paths if needed.
2. Run setup, the optional separate one-epoch smoke, the five-epoch comparison, then verification and plotting. The default destination is `MyDrive/Multimodal_Recommender_Packet/content-runs/e7/`. If interrupted, rerun with the same data, source, GPU type and library versions to continue at the last saved epoch. Each arm keeps its trainable parameter counts, losses, weights and optimizer checkpoint, per-genre validation scores, failure examples, timing and provenance. The two exports have 9,742 movie rows and 512 columns, with the same verified availability flag for each movie.
3. Download `content-runs/e7/e7_downstream_inputs.zip` from Drive and unpack it to `outputs/extensions/e7/import/`. The package contains both feature files, configs, metrics and the shared decode status. Keep the larger checkpoints and training histories in Drive. Run the poster-only comparison first.

```sh
.venv/bin/python -B scripts/poster_downstream.py \
  --exports outputs/extensions/e7/import \
  --output-dir outputs/extensions/e7/poster_downstream
```

The runner verifies the five-epoch full exports, both sets of fingerprints and the shared initialization record. It reuses the saved E2 graphs, supervision, candidate sets and relevance. It records individual CPU seeds 42, 301 and 302 and compares epoch 25 only. The optional multimodal comparison uses `--multimodal` and a fresh output directory. Review genre F1 and recommendation metrics separately. Both exports passed input hash, feature and config hash, ID, width and availability checks. Each has 9,742 IDs, 512 columns, 9,617 decoded vectors and 125 missing.

| Encoder | Macro F1 | Micro F1 | Trainable parameters | GPU fit |
|---|---:|---:|---:|---:|
| Frozen ResNet18 | 0.26263 | 0.46293 | 9,747 | 243.01 s |
| Trainable layer4 | 0.28104 | 0.46885 | 8,403,475 | 256.02 s |

Both arms used a Tesla T4 and the same 2,913 genre validation movies. The GPU learning histories were retrieved separately and match the training duration recorded in each export. Original encoder checkpoint files remain on Drive.

| Rolling window | Primary users / pairs | Frozen Recall / NDCG | Layer4 Recall / NDCG | Paired Recall Δ (sample SD) |
|---|---:|---:|---:|---:|
| p55–p65 | 23 / 421 | 0.00606 / 0.02610 | 0.00667 / 0.02724 | +0.00061 (0.00136) |
| p65–p75 | 25 / 618 | 0.02870 / 0.08451 | 0.02672 / 0.08323 | −0.00198 (0.00521) |
| p90–p100 | 20 / 224 | 0.00872 / 0.00824 | 0.01206 / 0.01035 | +0.00333 (0.00577) |

The 18 matched fits, ranking and output writes took 7.17 seconds on one Mac CPU thread. Popularity gave higher primary Recall@10 in all three windows. Sparse Recall@10 was zero in both arms. Effect sizes are small relative to seed variation. The local report has a separate row for each seed and cohort in `paired_runs.csv`, plus runtime, training histories and final checkpoints. The optional multimodal run was deferred.

## E9 · Exploratory CPU inference profile

The original multimodal checkpoint ran with one CPU thread. The two known-user paths returned the same top 10. After three warmups, each path was measured 30 times.

| Request path | Candidates | Median | p95 |
|---|---:|---:|---:|
| Known user, recompute graph embeddings | 7,635 | 6.51 ms | 6.76 ms |
| Known user, cached graph embeddings | 7,635 | 0.75 ms | 0.79 ms |
| Unknown user, training popularity | 7,867 | 0.63 ms | 0.69 ms |

Loading and preparing the graph, model and features took about 0.56 seconds. A separate cache build took 10.08 ms. These are local request timings for one known history size and one fallback case. They exclude network and serving infrastructure. The local output is `outputs/extensions/e9/`.

```sh
OPENBLAS_NUM_THREADS=1 .venv/bin/python -B scripts/cold_start.py --output-dir outputs/extensions/e6
MPLCONFIGDIR="$(mktemp -d)" /usr/bin/python3 -B scripts/plot_cold_start.py --run-dir outputs/extensions/e6
.venv/bin/python -B scripts/profile_cpu_inference.py --output-dir outputs/extensions/e9
.venv/bin/python -B -m unittest discover -s tests -v
```

Use fresh output directories for new executions. E8 and the English post-mortem PDF remain deferred.
