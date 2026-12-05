# Copyright 2026 Mezael Docoy
#
# Licensed under the Apache License, Version 2.0.

from pathlib import Path
import json
import shutil
import subprocess
import sys


root = Path(
    "/tmp/swerve_training_manifest_workflow"
)
run_root = root / "run"
log_root = root / "logs"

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

fresh_result = subprocess.run(
    fresh_command,
    check=True,
    capture_output=True,
    text=True,
)

print(fresh_result.stdout)

manifest_path = (
    run_root / "training_manifest.json"
)

assert manifest_path.is_file()

fresh_manifest = json.loads(
    manifest_path.read_text(
        encoding="utf-8"
    )
)

assert fresh_manifest["seed"] == 100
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

final_model = (
    run_root
    / fresh_manifest["model_path"]
)
final_normalization = (
    run_root
    / fresh_manifest[
        "normalization_path"
    ]
)
checkpoint_model = (
    run_root
    / fresh_manifest[
        "latest_checkpoint_model"
    ]
)
checkpoint_normalization = (
    run_root
    / fresh_manifest[
        "latest_checkpoint_normalization"
    ]
)

for path in (
    final_model,
    final_normalization,
    checkpoint_model,
    checkpoint_normalization,
):
    assert path.is_file(), path

assert "resumed_training=False" in (
    fresh_result.stdout
)
assert "starting_timesteps=0" in (
    fresh_result.stdout
)

resume_command = [
    *fresh_command,
    "--resume-latest",
]

resume_result = subprocess.run(
    resume_command,
    check=True,
    capture_output=True,
    text=True,
)

print(resume_result.stdout)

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

assert "resumed_training=True" in (
    resume_result.stdout
)
assert "starting_timesteps=2048" in (
    resume_result.stdout
)

latest_checkpoint_model = (
    run_root
    / resumed_manifest[
        "latest_checkpoint_model"
    ]
)
latest_checkpoint_normalization = (
    run_root
    / resumed_manifest[
        "latest_checkpoint_normalization"
    ]
)

assert latest_checkpoint_model.is_file()
assert (
    latest_checkpoint_normalization
    .is_file()
)

shutil.rmtree(
    root,
    ignore_errors=True,
)

print(
    "Training manifest workflow test passed."
)
