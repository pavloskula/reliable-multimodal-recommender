# Repository conventions

## Readability

- Keep the repo small, presentable and easy to explain. Prefer a few Python modules named after their jobs, with one clear entry point per stage. A Colab notebook may call the same code.
- Prefer plain functions, descriptive names and straightforward control flow. Introduce a helper or class when it makes its callers easier to understand.
- Use short English comments only when they explain a decision, assumption or invariant. Use meaningful names for routine operations.
- Keep the README concise. Show setup, input paths, experiment order and one example command. Explain important decisions and tensor shapes in a short handoff.
- Implement and verify one stage at a time. Use focused checks for mistakes that could invalidate results, including ID alignment and leakage.

## Experiments

- Follow `EXPERIMENT_PROTOCOL.md`. Reuse temporal splits, supervision, negatives, candidate sets and training budgets across GraphSAGE variants. Validate forward and reverse edges.
- Fit preprocessing and encoders only on allowed training movies. Join by movie ID and retain missingness information.
- Select thresholds, checkpoints and optional model changes on validation. Freeze choices before final test evaluation.
- Keep generated outputs, assets, credentials, the hiring brief and private drafts out of Git. Record actual commands and reported metrics without guessing.
