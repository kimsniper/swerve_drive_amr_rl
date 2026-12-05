# Copyright 2026 Mezael Docoy
#
# Licensed under the Apache License, Version 2.0.

from pathlib import Path
import json
import shutil
import subprocess
import sys


root = Path(
    "/tmp/swerve_training_quality_workflow"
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
    "--checkpoint-frequency",
    "1024",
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

completed = subprocess.run(
    command,
    check=True,
    capture_output=True,
    text=True,
)

print(completed.stdout)

evaluation_root = (
    run_root / "evaluation"
)
history_path = (
    evaluation_root
    / "evaluation_history.jsonl"
)
best_model_path = (
    evaluation_root / "best_model.zip"
)
best_normalization_path = (
    evaluation_root
    / "best_vecnormalize.pkl"
)

for path in (
    history_path,
    best_model_path,
    best_normalization_path,
):
    assert path.is_file(), path

lines = history_path.read_text(
    encoding="utf-8"
).splitlines()

assert len(lines) == 1

metrics = json.loads(lines[0])

assert metrics["timesteps"] == 2048
assert metrics["episodes"] == 1
assert metrics["successes"] in {
    0,
    1,
}
assert metrics["collisions"] in {
    0,
    1,
}
assert metrics["truncations"] in {
    0,
    1,
}
assert "evaluation timesteps=2048" in (
    completed.stdout
)

manifest = json.loads(
    (
        run_root
        / "training_manifest.json"
    ).read_text(
        encoding="utf-8"
    )
)

assert manifest[
    "evaluation_history_path"
] == "evaluation/evaluation_history.jsonl"
assert manifest[
    "best_model_path"
] == "evaluation/best_model.zip"
assert manifest[
    "best_normalization_path"
] == "evaluation/best_vecnormalize.pkl"

shutil.rmtree(
    root,
    ignore_errors=True,
)

print(
    "Training quality workflow test passed."
)
