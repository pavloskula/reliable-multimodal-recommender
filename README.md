# Reliable Multimodal Movie Recommendation

**Start here: [Project walkthrough and results](notebooks/project_walkthrough.ipynb).** The notebook's tables are readable on GitHub with no data, dependencies, or execution.

Do posters and plots improve top-10 recommendations of movies users later rate highly? How much does the ranking change when that content is missing? This independent MovieLens follow-up compares two interaction baselines with four GraphSAGE variants on chronological splits. Popularity led the held-out comparison. The walkthrough also covers the missing-content test and a later exploratory ablation on validation. [Experiment protocol](EXPERIMENT_PROTOCOL.md)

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

Run from the clone root. Use Python 3.11 for the local model environment. Set `DATA` to the extracted dataset folder containing the MovieLens CSVs, content metadata and `posters/`, and set `ARCHIVE` to the original ZIP. The paths below match the project packet. The dataset, environments, features, checkpoints, and full run outputs stay local in ignored paths.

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
"$PY" -m pip install 'scikit-learn==1.7.2' 'torch==2.9.1' 'torchvision==0.24.1'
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
<summary>3. Train and validate GraphSAGE, freeze and score test once, then run the exploratory ablation</summary>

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
