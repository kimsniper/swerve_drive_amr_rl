# Copyright 2026 Mezael Docoy
#
# Licensed under the Apache License, Version 2.0.

from pathlib import Path
import csv
import json
import shutil
import subprocess
import sys


root = Path(
    "/tmp/swerve_complete_ppo_workflow"
)
run_root = root / "run"
log_root = root / "logs"
evaluation_root = root / "evaluation"

if root.exists():
    shutil.rmtree(root)

fresh_command = [
    sys.executable,
    "-m",
    (
        "swerve_drive_amr.training."
        "train_swerve_obstacle_curriculum_ppo"
    ),
    "--total-timesteps",
    "2048",
    "--checkpoint-frequency",
    "1024",
    "--seed",
    "100",
    "--device",
    "cpu",
    "--output-directory",
    str(run_root),
    "--log-directory",
    str(log_root),
]

fresh = subprocess.run(
    fresh_command,
    check=True,
    capture_output=True,
    text=True,
)

print(fresh.stdout)

manifest_path = (
    run_root / "training_manifest.json"
)

assert manifest_path.is_file()

fresh_manifest = json.loads(
    manifest_path.read_text(
        encoding="utf-8"
    )
)

assert (
    fresh_manifest["total_timesteps"]
    == 2048
)
assert (
    fresh_manifest[
        "latest_checkpoint_steps"
    ]
    == 2048
)

resume = subprocess.run(
    [
        *fresh_command,
        "--resume-latest",
    ],
    check=True,
    capture_output=True,
    text=True,
)

print(resume.stdout)

resumed_manifest = json.loads(
    manifest_path.read_text(
        encoding="utf-8"
    )
)

assert (
    resumed_manifest["total_timesteps"]
    == 4096
)
assert (
    resumed_manifest[
        "latest_checkpoint_steps"
    ]
    == 4096
)

evaluation = subprocess.run(
    [
        sys.executable,
        "-m",
        (
            "swerve_drive_amr.evaluation."
            "baselines"
        ),
        "--episodes",
        "1",
        "--seed-start",
        "100",
        "--device",
        "cpu",
        "--training-run",
        str(run_root),
        "--output-directory",
        str(evaluation_root),
    ],
    check=True,
    capture_output=True,
    text=True,
)

print(evaluation.stdout)

expected_files = {
    "untrained_policy.csv": "untrained",
    "random_policy.csv": "random",
    "path_preview_controller.csv": (
        "path_preview"
    ),
    "trained_policy.csv": "trained",
}

for filename, policy_type in (
    expected_files.items()
):
    path = evaluation_root / filename

    assert path.is_file(), path

    with path.open(
        "r",
        encoding="utf-8",
        newline="",
    ) as input_file:
        rows = list(
            csv.DictReader(input_file)
        )

    assert len(rows) == 1
    assert (
        rows[0]["policy_type"]
        == policy_type
    )
    assert int(rows[0]["seed"]) == 100
    assert int(rows[0]["steps"]) > 0

assert "Trained policy summary" in (
    evaluation.stdout
)
assert "trained_success=" in (
    evaluation.stdout
)

shutil.rmtree(
    root,
    ignore_errors=True,
)

print("Complete PPO workflow test passed.")
