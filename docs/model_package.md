# Model packages

A model package contains a selected trained model and the supporting
files needed to review, verify, or transfer it.

Create a model package with:

    python -m swerve_drive_amr.evaluation.model_package \
        --comparison-report artifacts/comparisons/report.json \
        --experiment-name candidate \
        --output-directory artifacts/releases/candidate

The selected experiment must be listed in `recommended_runs` and marked
`recommended_for_promotion` in the comparison report.

## Package contents

Each model package contains:

- `model.zip`
- `normalization.pkl`
- `training_manifest.json`
- `evaluation_history.jsonl`
- `comparison_report.json`
- `package_manifest.json`

The model and normalization files come from the best deterministic
evaluation recorded by the training manifest.

The package manifest records the package version, selected experiment,
source run, source comparison report, selected rank, best metrics, and
SHA-256 checksum for every included source file.

## Validation

Validate an existing model package with:

    python -m swerve_drive_amr.evaluation.model_package \
        --validate-only artifacts/releases/candidate

Validation checks the exact file list and verifies every recorded
checksum. Modified, missing, or additional files cause validation to
fail.

A valid model package preserves its supporting evidence and file
integrity. Validation does not replace deployment-specific safety
review or field testing.
