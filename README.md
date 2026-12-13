# Reliable Multimodal Movie Recommendation

**Start here with the [academic project notebook](Reliable_Multimodal_Recommender.ipynb).** Its default review mode runs without private datasets or ML packages. The [compact walkthrough](notebooks/project_walkthrough.ipynb) summarises the original experiment. The academic notebook includes the verified E7 genre and poster-only ranking results.

The [engineering audit](docs/audit.md) explains temporal coverage, retrospective errors, provenance, and invariant tests. The [aggregate results](docs/results.json) contain no user or movie identifiers.

Phase 2 follows the [extension protocol](EXTENSION_PROTOCOL.md). See [E1 coverage](docs/extension_e1.md), [E2 rolling rankings](docs/extension_e2.md), [E3–E5 results](docs/extension_e3_e5.md), and [E6 cold-start results, E7 GPU handoff, and E9 profiling](docs/extension_e6_e7_e9.md). The original frozen experiment code is tagged `frozen-heldout-v1`.

Do posters and plots improve top-10 recommendations of movies users later rate highly? How much does the ranking change when that content is missing? This independent MovieLens follow-up compares two interaction baselines with four GraphSAGE variants on chronological splits. Popularity led the held-out comparison. The walkthrough also covers the missing-content test and a later exploratory ablation on validation. [Experiment protocol](EXPERIMENT_PROTOCOL.md)

## Review and replay

- **Review:** open the rendered notebook, or install JupyterLab in a review environment and run all with `MODE = "review"` from the clone root. The review kernel uses only the standard library and IPython. There is no dataset setup for review.
- **Smoke:** set `MODE = "smoke"` and `STAGES = ("tests",)` with the local ML environment available. The 29 synthetic checks include graph and checkpoint fixtures.
- **Core verification:** set `MODE = "full"`, choose a fresh `RUN_ID`, and select `("data", "encoder-audit", "baselines", "original-graphsage")` with `GRAPH_VERIFY_ONLY = True`. This checks the pipeline with full verified feature exports and no model fit.
- **Checkpoint replay:** run `("e4", "e9")` separately in full mode against the approved development artifacts. Use resume mode with the same run ID to check and reuse completed artifacts. New outputs go under ignored `outputs/notebook_runs/`. Keep fitted stages disabled unless explicitly reproducing the run.

See the [technical handoff](docs/technical_handoff.md) for the architecture, experiment conclusions, function map and final verification scope. The historical held-out score is read-only in the notebook.

## Code and evidence

| Stage | Code | Local result artifact |
|---|---|---|
| Catalog and temporal splits | [prepare_data.py](scripts/prepare_data.py) | `outputs/latest-small/summary.json` |
| Encoder exclusions and genre splits | [content_data.py](scripts/content_data.py) | `outputs/content/audit/audit.json` |
| Text features, local CPU | [text_features.py](scripts/text_features.py) | `outputs/content/text/validation_metrics.json` |
| Poster features, Colab GPU | [poster_features.py](scripts/poster_features.py), [Colab notebook](notebooks/poster_features_colab.ipynb) | `content-runs/poster/validation_metrics.json` on Drive |
| Validation ranking and masking, local CPU | [rank_validation.py](scripts/rank_validation.py), [graphsage_validation.py](scripts/graphsage_validation.py) | `outputs/ranking/validation_metrics.json` and `outputs/graphsage/validation/{validation_metrics,stress_test}.json` |
| Held-out ranking, masking and inference, local CPU | [final_evaluation.py](scripts/final_evaluation.py) | `outputs/graphsage/test/{frozen_run.json,test_table.csv,stress_table.csv,ranking_examples.json}` |
| Post-test exploratory validation, local CPU | [graphsage_ablation.py](scripts/graphsage_ablation.py) | `outputs/graphsage/exploratory_ablation/validation/paired_table.csv` |

## Reproduce the runs

Run from the clone root. Review mode was checked with ipykernel 6.31.0, nbclient 0.10.2 and nbformat 5.10.4. For interactive review, `python3 -m pip install jupyterlab` in a separate environment is sufficient. The local model runs used Python 3.11.15 and the versions below. Install Matplotlib separately if regenerating aggregate figures. Use the two Colab notebooks for their GPU-specific runtimes. Set `DATA` to the extracted dataset folder containing the MovieLens CSVs, content metadata and `posters/`, and set `ARCHIVE` to the original ZIP. The paths below match the project packet. The dataset, environments, features, checkpoints, and full run outputs stay local in ignored paths.

<details>
<summary>1. Prepare data, validate baselines, and train the text encoder locally</summary>

```sh
DATA=../../local_data/datasets
ARCHIVE="$HOME/Downloads/datasets.zip"
MANIFEST=outputs/latest-small/movie_manifest.csv
AUDIT=outputs/content/audit
META="$DATA/train_metadata_full.csv"

python3 scripts/inventory.py "$ARCHIVE"
python3 scripts/prepare_data.py --data-dir "$DATA" --archive "$ARCHIVE" --output-dir outputs/latest-small
python3 scripts/rank_validation.py --split-dir outputs/latest-small --output-dir outputs/ranking

python3.11 -m venv .venv
PY=.venv/bin/python
"$PY" -m pip install 'numpy==2.4.6' 'scipy==1.17.1' 'scikit-learn==1.7.2' \
  'torch==2.9.1' 'torchvision==0.24.1' 'Pillow==13.0.0'
"$PY" scripts/content_data.py --metadata "$META" --manifest "$MANIFEST" --output-dir "$AUDIT"
"$PY" scripts/text_features.py --metadata "$META" --manifest "$MANIFEST" --audit-dir "$AUDIT" --output-dir outputs/content/text-smoke --smoke --dimensions 16
"$PY" scripts/text_features.py --metadata "$META" --manifest "$MANIFEST" --audit-dir "$AUDIT" --output-dir outputs/content/text
```

</details>

<details>
<summary>2. Run the poster encoder on Colab GPU</summary>

Make the repository scripts, generated `movie_manifest.csv` and original ZIP available on Drive. Open the [Colab poster notebook](notebooks/poster_features_colab.ipynb), select a GPU runtime, set the paths and run setup, smoke, and full in order. Download the full `content-runs/poster/features.npz` to `outputs/content/poster/features.npz` in the local clone. Keep the Colab `validation_metrics.json` with the other local poster outputs for reference.

</details>

<details>
<summary>3. Archived GraphSAGE, held-out and ablation commands</summary>

These commands record the original run order. For review, use the verification and checkpoint replay above. Keep the existing held-out directory read-only.

```sh
.venv/bin/python scripts/graphsage_validation.py --smoke --output-dir outputs/graphsage/smoke
.venv/bin/python scripts/graphsage_validation.py --output-dir outputs/graphsage/validation
.venv/bin/python scripts/final_evaluation.py freeze --output-dir outputs/graphsage/test
.venv/bin/python scripts/final_evaluation.py score --output-dir outputs/graphsage/test
.venv/bin/python scripts/final_evaluation.py infer --output-dir outputs/graphsage/test --user-id 1
.venv/bin/python scripts/final_evaluation.py infer --output-dir outputs/graphsage/test --user-id 999999
.venv/bin/python scripts/graphsage_ablation.py --output-dir outputs/graphsage/exploratory_ablation/smoke --smoke
.venv/bin/python scripts/graphsage_ablation.py --output-dir outputs/graphsage/exploratory_ablation/validation
```

For an existing run, inspect its saved tables. To check inputs and graph edges without training or scoring, run `.venv/bin/python scripts/graphsage_validation.py --verify-only --output-dir "$(mktemp -d)"`.

</details>
