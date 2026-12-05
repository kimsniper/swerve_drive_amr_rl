# Compare evaluation summaries

Two compatible `summary.json` files can be compared by policy and
scenario.

Run a comparison with:

    python -m swerve_drive_amr.evaluation.compare_summaries \
        artifacts/evaluation/baseline/summary.json \
        artifacts/evaluation/candidate/summary.json \
        --policy trained \
        --output artifacts/comparisons/evaluation.json

The summaries must use:

- the same format version
- the same starting seed
- the same episode count
- the selected policy in both files
- the same represented scenarios

## Comparison order

Results are compared in this order:

1. Higher success rate.
2. Lower collision rate.
3. Lower truncation rate.
4. Lower final distance to goal.
5. Lower path error.
6. Higher minimum obstacle clearance.

The JSON output contains the overall result, scenario results, original
metrics, and candidate-minus-baseline changes.

A result is reported as `candidate`, `baseline`, or `equal`.
