# Experiment comparison

Completed PPO training runs can be ranked using their training manifests
and deterministic evaluation histories.

Each run directory must contain the artifacts referenced by its
`training_manifest.json`, including its evaluation history.

Run a comparison with:

    python -m swerve_drive_amr.evaluation.compare_runs \
        artifacts/training/baseline \
        artifacts/training/candidate \
        --minimum-success-rate 0.60 \
        --maximum-collision-rate 0.15 \
        --maximum-truncation-rate 0.40 \
        --output artifacts/comparisons/report.json

## Ranking

Runs are ordered by:

1. Higher success rate.
2. Lower collision rate.
3. Lower final distance to goal.
4. Higher minimum obstacle clearance.
5. Higher mean reward.

The report preserves both the best and latest recorded evaluation.

## Promotion recommendation

A run is recommended only when its best evaluation meets the configured
success, collision, and truncation thresholds.

This threshold result is not an automatic deployment decision. Review
evaluation coverage, scenario behavior, and saved artifacts first.

## Report

The versioned JSON report contains the promotion criteria, recommended
experiment names, ranked run summaries, run metadata, and best and
latest evaluation metrics.
