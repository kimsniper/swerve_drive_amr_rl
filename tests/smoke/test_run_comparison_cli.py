# Copyright 2026 Mezael Docoy
#
# Licensed under the Apache License, Version 2.0.

from dataclasses import asdict
import json
from pathlib import Path
import shutil
import subprocess
import sys

from swerve_drive_amr.training.artifacts import (
    TrainingManifest,
    write_training_manifest,
)
from swerve_drive_amr.training.evaluation import (
    EvaluationMetrics,
)


root = Path("/tmp/swerve_run_comparison_cli")

if root.exists():
    shutil.rmtree(root)


def metric(
    timesteps,
    success_rate,
    collision_rate,
    truncation_rate,
    distance,
    clearance,
    reward,
):
    episodes = 20

    return EvaluationMetrics(
        timesteps=timesteps,
        episodes=episodes,
        successes=int(success_rate * episodes),
        collisions=int(collision_rate * episodes),
        truncations=int(truncation_rate * episodes),
        success_rate=success_rate,
        collision_rate=collision_rate,
        truncation_rate=truncation_rate,
        mean_reward=reward,
        mean_steps=500.0,
        mean_final_distance_to_goal=distance,
        mean_minimum_obstacle_distance=clearance,
    )


def create_run(name, seed, history):
    directory = root / name
    evaluation = directory / "evaluation"

    evaluation.mkdir(
        parents=True,
        exist_ok=False,
    )

    files = (
        directory / "model.zip",
        directory / "normalization.pkl",
        evaluation / "best_model.zip",
        evaluation / "best_vecnormalize.pkl",
    )

    for path in files:
        path.touch()

    history_path = (
        evaluation / "evaluation_history.jsonl"
    )
    history_path.write_text(
        "".join(
            json.dumps(
                asdict(item),
                sort_keys=True,
            )
            + "\n"
            for item in history
        ),
        encoding="utf-8",
    )

    write_training_manifest(
        directory,
        TrainingManifest(
            seed=seed,
            total_timesteps=history[-1].timesteps,
            model_path="model.zip",
            normalization_path="normalization.pkl",
            latest_checkpoint_model=None,
            latest_checkpoint_normalization=None,
            latest_checkpoint_steps=None,
            evaluation_history_path=(
                "evaluation/evaluation_history.jsonl"
            ),
            best_model_path=(
                "evaluation/best_model.zip"
            ),
            best_normalization_path=(
                "evaluation/best_vecnormalize.pkl"
            ),
            curriculum_mode="timesteps",
            curriculum_stage="full_randomization",
            num_environments=2,
            start_method="fork",
            experiment_name=name,
        ),
    )

    return directory


candidate = create_run(
    "candidate",
    100,
    (
        metric(
            1000,
            0.60,
            0.10,
            0.30,
            0.40,
            0.65,
            8.0,
        ),
        metric(
            2000,
            0.75,
            0.05,
            0.20,
            0.20,
            0.75,
            12.0,
        ),
    ),
)

baseline = create_run(
    "baseline",
    200,
    (
        metric(
            1000,
            0.55,
            0.10,
            0.35,
            0.45,
            0.60,
            6.0,
        ),
        metric(
            2000,
            0.50,
            0.15,
            0.35,
            0.50,
            0.58,
            5.0,
        ),
    ),
)

report_path = (
    root / "reports" / "comparison.json"
)

completed = subprocess.run(
    [
        sys.executable,
        "-m",
        "swerve_drive_amr.evaluation.compare_runs",
        str(baseline),
        str(candidate),
        "--minimum-success-rate",
        "0.70",
        "--maximum-collision-rate",
        "0.10",
        "--maximum-truncation-rate",
        "0.25",
        "--output",
        str(report_path),
    ],
    check=True,
    capture_output=True,
    text=True,
)

print(completed.stdout)

expected_lines = (
    (
        "rank=1 experiment=candidate "
        "success_rate=0.750 "
        "collision_rate=0.050 "
        "truncation_rate=0.200 "
        "recommended=True"
    ),
    (
        "rank=2 experiment=baseline "
        "success_rate=0.550 "
        "collision_rate=0.100 "
        "truncation_rate=0.350 "
        "recommended=False"
    ),
    f"report_path={report_path.resolve()}",
)

for line in expected_lines:
    assert line in completed.stdout, line

report = json.loads(
    report_path.read_text(encoding="utf-8")
)

assert report["version"] == 1
assert report["recommended_runs"] == [
    "candidate",
]
assert [
    item["experiment_name"]
    for item in report["runs"]
] == [
    "candidate",
    "baseline",
]
assert report["runs"][0]["rank"] == 1
assert report["runs"][0][
    "recommended_for_promotion"
] is True
assert report["runs"][0][
    "best_metrics"
]["success_rate"] == 0.75
assert report["runs"][1][
    "recommended_for_promotion"
] is False

shutil.rmtree(
    root,
    ignore_errors=True,
)

print("Run comparison CLI smoke test passed.")
