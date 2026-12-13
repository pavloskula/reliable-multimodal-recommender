# E5 execution amendment

The first E5 execution stopped at the seed-42 E2 reproduction check on p65–p75. The input and initial-weight hashes matched, but an independent control-only probe changed rankings for eight or nine users and did not reproduce all stored metrics. Repeated two-thread probes also differed in their final weights. The partial attempt remains in `outputs/extensions/e5/`. No preference metrics from that attempt were used to select settings.

The completed run uses one CPU thread and PyTorch deterministic algorithms for both objectives, after verifying repeatability on a control-only probe. The loss, seeds, windows, graph, negatives, candidate sets, optimizer and 25-epoch budget remain as specified in the [E5 design](e5_design.md). Seed 42 records the difference from the original E2 ranking as a diagnostic. Both arms are fitted under the same E5 runtime configuration. The original E2 and frozen held-out artifacts remain unchanged.
