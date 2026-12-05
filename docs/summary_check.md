# Check an evaluation summary

The summary check command tests `summary.json` against required quality
levels and returns a nonzero exit status when any requirement fails.

Example:

    python -m swerve_drive_amr.evaluation.check_summary \
        artifacts/evaluation/candidate/summary.json \
        --policy trained \
        --minimum-episodes 20 \
        --minimum-success-rate 0.70 \
        --maximum-collision-rate 0.10 \
        --maximum-truncation-rate 0.20 \
        --required-scenarios straight,single_turn \
        --scenario-minimum-success-rate 0.60 \
        --scenario-maximum-collision-rate 0.20 \
        --scenario-maximum-truncation-rate 0.30 \
        --output artifacts/checks/candidate.json

## Overall requirements

The command can check:

- minimum episode count
- minimum success rate
- maximum collision rate
- maximum truncation rate

## Scenario requirements

`--required-scenarios` accepts comma-separated scenario names:

- `straight`
- `single_turn`
- `s_curve`
- `randomized_curve`

Optional scenario thresholds apply to every required scenario that is
present. A missing required scenario causes the check to fail.

## Result

The JSON result contains every check, all failures, the selected policy,
the source summary path, and the final pass or fail result.

The command exits with status `0` when all requirements pass and status `1`
when one or more requirements fail.
