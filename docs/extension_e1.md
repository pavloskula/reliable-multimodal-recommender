# E1 results · Temporal coverage

The E1 scan used **90,753 pre-test ratings** from the original train and validation files. No ranking scores were used for selection. The original held-out cohort appears below only as a historical aggregate. [Selection protocol](../EXTENSION_PROTOCOL.md)

| Window | User overlap | Movie overlap | Eligible ratings | Primary users / pairs | Sparse users / pairs | Decision |
|---|---:|---:|---:|---:|---:|---|
| p50–p60 | 26 / 56 | 2,501 / 3,145 | 914 / 9,075 (10.1%) | 23 / 322 | 19 / 98 | Qualified |
| p55–p65 | 25 / 67 | 2,366 / 2,919 | 1,442 / 9,075 (15.9%) | 23 / 421 | 20 / 116 | Selected |
| p60–p70 | 23 / 75 | 2,368 / 3,018 | 1,613 / 9,076 (17.8%) | 21 / 455 | 21 / 124 | Qualified |
| p65–p75 | 26 / 92 | 2,234 / 3,036 | 1,733 / 9,075 (19.1%) | 25 / 618 | 23 / 168 | Selected |
| p70–p80 | 22 / 88 | 2,164 / 2,977 | 822 / 9,075 (9.1%) | 19 / 431 | 17 / 101 | Below support floor |
| p75–p85 | 19 / 78 | 2,149 / 2,908 | 1,204 / 9,076 (13.3%) | 18 / 543 | 18 / 142 | Below support floor |
| p80–p90 | 11 / 69 | 2,129 / 2,738 | 620 / 9,075 (6.8%) | 11 / 254 | 10 / 89 | Below support floor |
| p85–p95 | 15 / 63 | 2,157 / 2,802 | 287 / 9,075 (3.2%) | 15 / 117 | 13 / 53 | Below support floors |
| p90–p100 | 20 / 58 | 2,501 / 3,186 | 556 / 9,075 (6.1%) | 20 / 224 | 13 / 69 | Selected |
| Original validation | 21 / 62 | 2,542 / 3,261 | 709 / 10,084 (7.0%) | 21 / 345 | 15 / 67 | Historical reference |
| Original held-out test | 20 / 74 | 3,081 / 4,428 | 601 / 10,083 (6.0%) | 18 / 320 | 12 / 55 | Historical aggregate |

The denominators for overlap are distinct users or movies in the evaluation window. Primary means rating ≥4. Sparse means primary relevance on movies with one to five interactions in that window's training prefix.

### Proposed rolling windows

| Window | Cutoff (UTC, exclusive for evaluation) | End (UTC, inclusive) | Prefix ratings | Prefix users / movies |
|---|---|---|---:|---:|
| p55–p65 | 2007-06-10 17:15:32 | 2009-03-24 01:35:11 | 49,915 | 331 / 5,523 |
| p65–p75 | 2009-03-24 01:35:11 | 2012-09-10 22:58:09 | 58,990 | 373 / 6,076 |
| p90–p100 | 2016-04-04 16:50:00 | 2017-06-21 07:17:30 | 81,678 | 525 / 7,901 |

Five windows met the support floors, and the selection rule picked three non-overlapping evaluation intervals. Their 68 primary-user memberships represent **49 distinct users**. The first two share 14 primary users, and the newest shares four and five with the earlier windows. Prefix graphs overlap as they expand. Treat results as repeated historical comparisons rather than independent replications. Evaluation windows of similar event size span roughly 443–1,267 days among these three choices. The two earlier windows improve eligibility over the original validation window. The newest qualifies at the 20-primary-user floor with 6.1% of its ratings eligible.

### Runtime and handoff

E1 took **0.21 seconds** wall time on the local Mac with Python 3.11.15. E2 calls for two GraphSAGE fits per window, or six fits and 150 training epochs, plus the two interaction baselines per window. The largest proposed prefix has 81,678 ratings, close to the prior local run's 80,669. Start the next phase with a CPU smoke run to verify matching candidates and edges and measure runtime before the 25-epoch runs. The per-user benchmark remains a supplementary proposal if these global cohorts prove too thin for interpretation.

```sh
.venv/bin/python -B scripts/verify_frozen.py
.venv/bin/python -B scripts/temporal_coverage.py --output-dir outputs/extensions/e1
```

The E1 directory contains `config.json`, `coverage.json` and `windows.csv`. Use a fresh output directory to reproduce the scan. The coverage and window artifacts rebuilt byte-for-byte. E2–E5 remain pending, and the final notebook is deferred.
