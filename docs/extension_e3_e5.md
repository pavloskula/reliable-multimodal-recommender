# E3–E5 exploratory results

13 December 2026. All three groups ran locally on the Mac. E3 and E4 used the original validation cohort. E5 used the three E2 development windows. The original held-out rankings and artifacts were left intact. [Extension protocol](../EXTENSION_PROTOCOL.md)

## E3 · Five-seed matched ablation

The paired runs used the same saved edges and negatives, and each pair shared 1,284 input columns, random features and initial weights. Each variant trained 25 epochs. Checkpoints were chosen by primary validation recall, with earliest epoch breaking ties. This uses the same cohort for selection and reporting.

| Seed | R@10 zeros | R@10 content | Paired Δ R@10 | NDCG zeros | NDCG content | Paired Δ NDCG |
|---|---:|---:|---:|---:|---:|---:|
| 101 | 0.03933 | 0.03566 | −0.00366 | 0.02776 | 0.02356 | −0.00420 |
| 102 | 0.01076 | 0.03090 | +0.02015 | 0.01031 | 0.02000 | +0.00970 |
| 103 | 0.02968 | 0.03084 | +0.00116 | 0.02302 | 0.02649 | +0.00347 |
| 104 | 0.01331 | 0.02360 | +0.01029 | 0.03068 | 0.02551 | −0.00517 |
| 105 | 0.01828 | 0.02484 | +0.00656 | 0.01631 | 0.02424 | +0.00793 |
| Mean ± sample SD | 0.02227 ± 0.01199 | 0.02917 ± 0.00494 | +0.00690 ± 0.00910 | 0.02161 ± 0.00833 | 0.02396 ± 0.00248 | +0.00235 ± 0.00682 |

Primary support was 21 users and 345 relevant pairs. Sparse recall was zero for both variants across 15 users and 67 pairs. The mean paired difference was positive for both primary metrics, with mixed signs across seeds. Secondary recall changed by +0.00050 on average and secondary NDCG by −0.00188. Each model had 148,672 parameters. The run took 11.31 seconds end to end and 3.77 seconds in optimizer loops.

## E4 · Missing-modality sensitivity

The original multimodal epoch-19 model has 107,584 parameters. It reproduced the saved unmasked validation ranking. Seeds 201–205 each supplied a nested ordering of the same 7,794 movies, and every modality condition used prefixes of that ordering. The observed condition had primary recall **0.03677**, NDCG **0.04111**, and top-10 overlap 1. Primary support was 21 users and 345 pairs. Overlap used all 21 users. Sparse recall stayed at zero across 15 users and 67 pairs at every fraction.

| Mask | 25% mean R@10 / NDCG / overlap | 75% mean R@10 / NDCG / overlap | 100% R@10 / NDCG / overlap |
|---|---:|---:|---:|
| Posters | 0.03560 / 0.03952 / 0.85333 | 0.02828 / 0.02625 / 0.58095 | 0.02910 / 0.01833 / 0.54762 |
| Plots | 0.03560 / 0.03983 / 0.82667 | 0.01639 / 0.02707 / 0.58190 | 0.03648 / 0.03213 / 0.60952 |
| Both | 0.03560 / 0.04002 / 0.80095 | 0.01126 / 0.02212 / 0.31905 | 0.03061 / 0.02114 / 0.46190 |

Mean NDCG fell relative to the unmasked value for every tested nonzero fraction and modality condition. Mean recall and overlap were non-monotonic. For both modalities at 75%, recall ranged from 0.00058 to 0.02410 across seeds. The curves show the observed minimum and maximum, with no uncertainty claim beyond these five masks. The 90 rows required 64 distinct forward passes in 1.88 seconds, with shared 0% and 100% conditions reused.

## E5 · Preference-aware learning

Both objectives used the E2 prefix, samples, candidates and GraphSAGE architecture. They shared initial weights for each of seeds 42, 301 and 302. The preference loss treats low observed ratings as explicit negatives and adds a weak ranking term only for high observed ratings paired with unobserved samples. The synthetic fixtures verified the loss and gradients before training. [Frozen design](e5_design.md) · [Runtime amendment and reproducibility check](e5_runtime_amendment.md)

| Window | Primary metric | Interaction mean ± SD | Preference mean ± SD | Paired Δ mean ± SD | High-rating popularity |
|---|---|---:|---:|---:|---:|
| p55–p65 | Recall@10 | 0.00926 ± 0.00571 | 0.01090 ± 0.00427 | +0.00165 ± 0.00273 | 0.02470 |
| | NDCG@10 | 0.01476 ± 0.00417 | 0.01779 ± 0.00401 | +0.00302 ± 0.00698 | 0.05708 |
| p65–p75 | Recall@10 | 0.02801 ± 0.00403 | 0.01313 ± 0.00539 | −0.01488 ± 0.00856 | 0.04448 |
| | NDCG@10 | 0.07419 ± 0.01821 | 0.03497 ± 0.00981 | −0.03922 ± 0.02790 | 0.14583 |
| p90–p100 | Recall@10 | 0.01371 ± 0.00446 | 0.01791 ± 0.00906 | +0.00420 ± 0.00945 | 0.04746 |
| | NDCG@10 | 0.01297 ± 0.00140 | 0.01307 ± 0.00777 | +0.00010 ± 0.00682 | 0.04151 |

The preference objective had mixed primary results and lower mean secondary recall and NDCG in every window. All sparse recalls, including the popularity baselines, were zero. High-rating popularity exceeded ordinary popularity and both GraphSAGE objectives on both primary metrics in all three windows. This comparison shares users between windows and varies both supervision labels and the meaning of sampled negatives.

| Window | Primary users / pairs | Sparse users / pairs | High / low / unobserved supervision | Parameters per model |
|---|---:|---:|---:|---:|
| p55–p65 | 23 / 421 | 20 / 116 | 4,869 / 5,114 / 9,983 | 95,360 |
| p65–p75 | 25 / 618 | 23 / 168 | 5,705 / 6,093 / 11,798 | 98,048 |
| p90–p100 | 20 / 224 | 13 / 69 | 8,023 / 8,312 / 16,335 | 107,776 |

The final deterministic CPU run took 6.88 seconds, including 5.22 seconds in its 18 optimizer loops. Seed 42 matched E2's primary recall in all windows. The primary NDCG difference was +0.00038 in p65–p75 and zero in the other two. Some ranks differed from the archived two-thread E2 run. The deterministic control-only probe reproduced its own weights, losses and ranking exactly.

## Reproducibility and handoff

```sh
.venv/bin/python -B -m unittest discover -s tests -v
.venv/bin/python -B scripts/multiseed_ablation.py --output-dir outputs/extensions/e3
.venv/bin/python -B scripts/modality_sensitivity.py --output-dir outputs/extensions/e4
.venv/bin/python -B scripts/preference_evaluation.py --output-dir outputs/extensions/e5_cpu
MPLCONFIGDIR="$(mktemp -d)" /usr/bin/python3 -B scripts/plot_extensions.py --output-dir outputs/extensions/figures_e3_e5
```

Use fresh output directories for new executions. E3 retains every pair, checkpoint and loss curve. E4 retains mask orders, condition rankings and the full sensitivity table. E5 retains all 18 checkpoints and loss histories, high-rating popularity rankings, and individual and summarized paired CSVs. Configs include runtime versions, settings, input hashes and source snapshots. The first, partial E5 attempt remains in `outputs/extensions/e5/`. The [E6 and E7 designs](next_extensions.md) are proposals. The final notebook remains deferred.
