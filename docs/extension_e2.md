# E2 results · Exploratory rolling temporal ranking

13 December 2026. All percentiles are ranks within the **90,753 original training and validation ratings**. p100 is `1498029450` (2017-06-21 07:17:30 UTC), the last validation timestamp. The original held-out ratings were excluded from the E2 pool. E1's window membership and coverage floors were unchanged. [Extension protocol](../EXTENSION_PROTOCOL.md) · [E1 selection](extension_e1.md)

## Held-forward window results

| Window | Method | Primary R@10 | Primary NDCG@10 | Secondary R@10 | Secondary NDCG@10 | Sparse R@10 |
|---|---|---:|---:|---:|---:|---:|
| p55–p65 | Popularity | 0.01900 | 0.04518 | 0.01457 | 0.07837 | 0 |
| | Item–item kNN | 0.02169 | 0.07719 | 0.02366 | 0.18616 | 0 |
| | Random GraphSAGE | 0.00778 | 0.02614 | 0.00672 | 0.05992 | 0 |
| | Multimodal GraphSAGE | 0.00329 | 0.01126 | 0.00919 | 0.06333 | 0 |
| p65–p75 | Popularity | 0.04218 | 0.14507 | 0.02832 | 0.19828 | 0 |
| | Item–item kNN | 0.06304 | 0.13813 | 0.03677 | 0.19399 | 0 |
| | Random GraphSAGE | 0.03772 | 0.11455 | 0.02765 | 0.17416 | 0 |
| | Multimodal GraphSAGE | 0.03201 | 0.08590 | 0.02924 | 0.15316 | 0 |
| p90–p100 | Popularity | 0.04056 | 0.03088 | 0.02770 | 0.03282 | 0 |
| | Item–item kNN | 0.01498 | 0.02746 | 0.02599 | 0.05523 | 0 |
| | Random GraphSAGE | 0.02283 | 0.03616 | 0.02959 | 0.04077 | 0 |
| | Multimodal GraphSAGE | 0.01093 | 0.01156 | 0.02487 | 0.02656 | 0 |

| Window | Eligible ratings | Primary users / pairs | Secondary users / pairs | Sparse users / pairs |
|---|---:|---:|---:|---:|
| p55–p65 | 1,442 of 9,075 (15.9%) | 23 / 421 | 23 / 1,442 | 20 / 116 |
| p65–p75 | 1,733 of 9,075 (19.1%) | 25 / 618 | 26 / 1,733 | 23 / 168 |
| p90–p100 | 556 of 9,075 (6.1%) | 20 / 224 | 20 / 556 | 13 / 69 |

Popularity beat both GraphSAGE variants on primary recall in every window. Item–item kNN led primary recall in the first two windows, and random GraphSAGE led primary NDCG in the newest window. Multimodal trailed random GraphSAGE on both primary metrics in all three windows. It had better secondary recall in the first two windows, so the primary result does not imply a uniform effect across relevance definitions. No method retrieved a relevant sparse item in any window.

The saved equal-window means give one weight to each window. The 68 primary memberships belong to 49 distinct people. Pairwise primary overlap is 14, four and five users, and the expanding training prefixes also overlap. The means are descriptive. A single seed, the retrospective content snapshot, small cohorts and different evaluation spans limit inference about model effects.

## Checks and runtime

Each evaluation graph contains only interactions at or before its cutoff. Each GraphSAGE pair had the same initial weights, 642 input columns, rolled-prefix supervision and negatives. The two graph directions were checked against the exact prefix and its held-forward pairs. A shared candidate and relevance record served all four methods, and both its hash and the sampled edge hashes matched between smoke and full runs. Only epoch 25 was evaluated in the full model runs.

| Window | Train graph pairs / evaluation graph pairs | Supervised positives / sampled negatives | Parameters per GraphSAGE | Random / multimodal training seconds | kNN construction seconds |
|---|---:|---:|---:|---:|---:|
| p55–p65 | 39,932 / 49,915 | 9,983 / 9,983 | 95,360 | 0.255 / 0.228 | 2.665 |
| p65–p75 | 47,192 / 58,990 | 11,798 / 11,798 | 98,048 | 0.266 / 0.262 | 3.093 |
| p90–p100 | 65,343 / 81,678 | 16,335 / 16,335 | 107,776 | 0.359 / 0.366 | 4.409 |

The CPU smoke took 11.83 seconds and the full run 13.84 seconds end to end on the local Mac. The six measured optimization loops totaled 1.74 seconds. PyTorch 2.9.1 used two CPU threads with Python 3.11.15 and NumPy 2.4.6. Figures were rendered with Matplotlib 3.9.4.

```sh
.venv/bin/python -B -m unittest discover -s tests -v
.venv/bin/python -B scripts/rolling_evaluation.py --output-dir outputs/extensions/e2/smoke --smoke
.venv/bin/python -B scripts/rolling_evaluation.py --output-dir outputs/extensions/e2/full
MPLCONFIGDIR="$(mktemp -d)" /usr/bin/python3 -B scripts/plot_rolling.py --run-dir outputs/extensions/e2/full
```

The full run saves `window_metrics.csv`, `equal_window_means.csv`, `summary.json`, and both PNG figures under `figures/`. Each window retains candidates, rankings, per-user metrics, sample arrays, loss histories and final checkpoints. The run config records settings, versions, Git HEAD and input and source hashes. A source snapshot preserves the working-tree code used for this run.

## Next implementation steps

- **E3:** Add a seed argument to the matched-pair runner and check shared initial weights and random blocks within each pair. Reuse the original validation cohort and edge sample. Start with seeds 101–103, extend to 104–105 if practical, and summarize paired differences across seeds.
- **E4:** Add a validation-only runner that reloads the original multimodal epoch-19 checkpoint. Build and save the five seeded nested mask orders before evaluation. Check the unmasked case against the saved validation ranking and summarize three modality conditions across the six fractions.
- **E5:** Join ratings onto the E2 supervised pairs and test the observed high/low labels and weak unobserved ranking term on small fixtures. Confirm the settings before fitting on the selected windows. Use the same architecture, prefix graph, seeds and final-epoch policy as E2 for the interaction control.

E3–E5 and the optional architectures remain pending. The original held-out output hashes were unchanged after E2.
