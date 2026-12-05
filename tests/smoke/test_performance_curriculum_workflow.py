# Copyright 2026 Mezael Docoy
#
# Licensed under the Apache License, Version 2.0.

from pathlib import Path
import json
import shutil
import subprocess
import sys


root = Path(
    "/tmp/swerve_performance_curriculum"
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
    "2048",
    "--curriculum-mode",
    "performance",
    "--promotion-consecutive-evaluations",
    "1",
    "--checkpoint-frequency",
    "2048",
    "--evaluation-frequency",
    "2048",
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

fresh = subprocess.run(
    command,
    check=True,
    capture_output=True,
    text=True,
)

print(fresh.stdout)

assert "curriculum_mode=performance" in (
    fresh.stdout
)
assert "curriculum promotion" not in (
    fresh.stdout
)

manifest_path = (
    run_root / "training_manifest.json"
)
manifest = json.loads(
    manifest_path.read_text(
        encoding="utf-8"
    )
)

assert (
    manifest["curriculum_mode"]
    == "performance"
)
assert (
    manifest["curriculum_stage"]
    == "path_tracking"
)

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

assert "starting_timesteps=2048" in (
    resumed.stdout
)

resumed_manifest = json.loads(
    manifest_path.read_text(
        encoding="utf-8"
    )
)

assert (
    resumed_manifest["curriculum_mode"]
    == "performance"
)
assert (
    resumed_manifest["curriculum_stage"]
    == "path_tracking"
)

shutil.rmtree(
    root,
    ignore_errors=True,
)

print(
    "Performance curriculum workflow test passed."
)
