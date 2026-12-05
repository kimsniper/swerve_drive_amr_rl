# Copyright 2026 Mezael Docoy
#
# Licensed under the Apache License, Version 2.0.

from dataclasses import asdict
import json
from pathlib import Path
import shutil
import subprocess
import sys

from stable_baselines3 import PPO

from swerve_drive_amr.evaluation.model_package import (
    PACKAGE_FILES,
    sha256_file,
)
from swerve_drive_amr.training.artifacts import (
    TrainingManifest,
    write_training_manifest,
)
from swerve_drive_amr.training.evaluation import (
    EvaluationMetrics,
)
from swerve_drive_amr.training.train_swerve_obstacle_curriculum_ppo import (
    create_vector_environment,
)


root = Path(
    "/tmp/swerve_model_package_evaluation"
)

if root.exists():
    shutil.rmtree(root)

package = root / "package"
results = root / "results"

package.mkdir(
    parents=True,
    exist_ok=False,
)

environment = create_vector_environment(
    seed=100
)

try:
    model = PPO(
        "MlpPolicy",
        environment,
        n_steps=32,
        batch_size=32,
        n_epochs=1,
        device="cpu",
        seed=100,
    )
    model.save(
        str(package / "model")
    )
    environment.save(
        str(package / "normalization.pkl")
    )
finally:
    environment.close()

metrics = EvaluationMetrics(
    timesteps=32,
    episodes=1,
    successes=0,
    collisions=0,
    truncations=1,
    success_rate=0.0,
    collision_rate=0.0,
    truncation_rate=1.0,
    mean_reward=0.0,
    mean_steps=1600.0,
    mean_final_distance_to_goal=2.0,
    mean_minimum_obstacle_distance=1.0,
)

(package / "evaluation_history.jsonl").write_text(
    json.dumps(
        asdict(metrics),
        sort_keys=True,
    )
    + "\n",
    encoding="utf-8",
)

(package / "comparison_report.json").write_text(
    json.dumps(
        {
            "version": 1,
            "recommended_runs": [
                "package-smoke",
            ],
            "runs": [],
        },
        sort_keys=True,
    )
    + "\n",
    encoding="utf-8",
)

write_training_manifest(
    package,
    TrainingManifest(
        seed=100,
        total_timesteps=32,
        model_path="model.zip",
        normalization_path="normalization.pkl",
        latest_checkpoint_model=None,
        latest_checkpoint_normalization=None,
        latest_checkpoint_steps=None,
        evaluation_history_path=(
            "evaluation_history.jsonl"
        ),
        experiment_name="package-smoke",
    ),
)

checksums = {
    name: sha256_file(package / name)
    for name in PACKAGE_FILES
}

(package / "package_manifest.json").write_text(
    json.dumps(
        {
            "version": 1,
            "experiment_name": "package-smoke",
            "source_run_directory": str(
                package.resolve()
            ),
            "source_comparison_report": str(
                (
                    package
                    / "comparison_report.json"
                ).resolve()
            ),
            "selected_rank": 1,
            "best_metrics": asdict(metrics),
            "checksums": checksums,
        },
        indent=2,
        sort_keys=True,
    )
    + "\n",
    encoding="utf-8",
)

completed = subprocess.run(
    [
        sys.executable,
        "-m",
        "swerve_drive_amr.evaluation.baselines",
        "--episodes",
        "1",
        "--seed-start",
        "100",
        "--device",
        "cpu",
        "--model-package",
        str(package),
        "--output-directory",
        str(results),
    ],
    check=True,
    capture_output=True,
    text=True,
)

print(completed.stdout)

assert (
    f"model_package={package.resolve()}"
    in completed.stdout
)
assert (
    "package_experiment=package-smoke"
    in completed.stdout
)
assert "Trained policy summary" in (
    completed.stdout
)
expected_result_files = (
    "untrained_policy.csv",
    "random_policy.csv",
    "path_preview_controller.csv",
    "trained_policy.csv",
)

for name in expected_result_files:
    path = results / name

    assert path.is_file(), path
    assert path.stat().st_size > 0

summary_path = results / "summary.json"

assert summary_path.is_file()

summary = json.loads(
    summary_path.read_text(
        encoding="utf-8"
    )
)

assert summary["version"] == 1
assert summary["seed_start"] == 100
assert summary["episodes"] == 1
assert summary["model_package"] == str(
    package.resolve()
)
assert (
    summary["package_experiment"]
    == "package-smoke"
)
assert "trained" in summary["policies"]

shutil.rmtree(
    root,
    ignore_errors=True,
)

print(
    "Model package evaluation smoke test passed."
)
