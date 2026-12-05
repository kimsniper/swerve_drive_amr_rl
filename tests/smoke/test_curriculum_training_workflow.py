# Copyright 2026 Mezael Docoy
#
# Licensed under the Apache License, Version 2.0.

from pathlib import Path
import shutil
import subprocess
import sys


root = Path(
    "/tmp/swerve_curriculum_training_workflow"
)
run_root = root / "run"
log_root = root / "logs"

if root.exists():
    shutil.rmtree(root)

command = [
    sys.executable,
    "-m",
    (
        "swerve_drive_amr.training."
        "train_swerve_obstacle_curriculum_ppo"
    ),
    "--total-timesteps",
    "4096",
    "--curriculum-timesteps",
    "4096",
    "--checkpoint-frequency",
    "4096",
    "--evaluation-frequency",
    "4096",
    "--evaluation-episodes",
    "1",
    "--evaluation-seed-start",
    "100",
    "--seed",
    "100",
    "--device",
    "cpu",
    "--output-directory",
    str(run_root),
    "--log-directory",
    str(log_root),
]

completed = subprocess.run(
    command,
    check=True,
    capture_output=True,
    text=True,
)

print(completed.stdout)

expected_lines = (
    "curriculum timesteps=0 progress=0.000000 stage=path_tracking",
    "curriculum timesteps=2048 progress=0.500000 stage=curved_bypass",
)

for line in expected_lines:
    assert line in completed.stdout, line

resume = subprocess.run(
    [
        *command,
        "--resume-latest",
    ],
    check=True,
    capture_output=True,
    text=True,
)

print(resume.stdout)

assert (
    "starting_timesteps=4096"
    in resume.stdout
)
assert (
    "curriculum timesteps=4096 "
    "progress=1.000000 "
    "stage=full_randomization"
    in resume.stdout
)

shutil.rmtree(
    root,
    ignore_errors=True,
)

print(
    "Curriculum training workflow test passed."
)
