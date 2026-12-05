# Saved evaluation requirements

Evaluation limits can be stored in a JSON file and reused by the summary
check command.

A default file is provided at:

    configs/evaluation/default_requirements.json

Run a check with saved settings:

    python -m swerve_drive_amr.evaluation.check_summary \
        artifacts/evaluation/candidate/summary.json \
        --policy trained \
        --requirements configs/evaluation/default_requirements.json \
        --output artifacts/checks/candidate.json

The settings file contains:

- minimum episode count
- minimum success rate
- maximum collision rate
- maximum truncation rate
- required scenarios
- optional per-scenario limits

Saved settings use a versioned JSON format and reject unknown, missing,
or invalid fields.

When `--requirements` is supplied, values from that file are used for
the check.
