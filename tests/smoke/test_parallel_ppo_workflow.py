# Copyright 2026 Mezael Docoy
#
# Licensed under the Apache License, Version 2.0.

from pathlib import Path
import json
import shutil
import subprocess
import sys


root = Path(
    "/tmp/swerve_parallel_ppo_workflow"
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
    "--num-environments",
    "2",
    "--start-method",
    "fork",
    "--checkpoint-frequency",
    "4096",
    "--evaluation-frequency",
    "4096",
    "--evaluation-episodes",
    "1",
    "--evaluation-seed-start",
    "100",
    "--curriculum-timesteps",
    "4096",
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
    command,
    check=True,
    capture_output=True,
    text=True,
)

print(fresh.stdout)

for expected in (
    "observation_shape=(2, 51)",
    "num_environments=2",
    "start_method=fork",
    "checkpoint_callback_frequency=2048",
    "evaluation_callback_frequency=2048",
    "evaluation timesteps=4096",
):
    assert expected in fresh.stdout, expected

manifest_path = (
    run_root / "training_manifest.json"
)
manifest = json.loads(
    manifest_path.read_text(
        encoding="utf-8"
    )
)

assert manifest["total_timesteps"] == 4096
assert (
    manifest["latest_checkpoint_steps"]
    == 4096
)

assert manifest["num_environments"] == 2
assert manifest["start_method"] == "fork"

resumed = subprocess.run(
    [
        *command,
        "--resume-latest",
    ],
    check=True,
    capture_output=True,
    text=True,
)

print(resumed.stdout)

assert "starting_timesteps=4096" in (
    resumed.stdout
)
assert "num_environments=2" in (
    resumed.stdout
)

resumed_manifest = json.loads(
    manifest_path.read_text(
        encoding="utf-8"
    )
)

assert (
    resumed_manifest["total_timesteps"]
    == 8192
)

assert resumed_manifest[
    "num_environments"
] == 2
assert resumed_manifest[
    "start_method"
] == "fork"

shutil.rmtree(
    root,
    ignore_errors=True,
)

print("Parallel PPO workflow test passed.")
