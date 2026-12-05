# Evaluate a model package

A validated model package can be evaluated directly:

    python -m swerve_drive_amr.evaluation.baselines \
        --model-package artifacts/releases/candidate \
        --episodes 20 \
        --seed-start 1000 \
        --device cpu \
        --output-directory artifacts/evaluation/candidate

Before loading the policy, the evaluator verifies the package file list
and every checksum in `package_manifest.json`.

`--model-package` cannot be combined with `--training-run`,
`--trained-model`, or `--normalization-state`.

The evaluation output uses the same summaries and episode results as
other trained-policy evaluations.
