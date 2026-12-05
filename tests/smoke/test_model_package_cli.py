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


root = Path(
    "/tmp/swerve_model_package_cli"
)

if root.exists():
    shutil.rmtree(root)

run = root / "candidate"
evaluation = run / "evaluation"

evaluation.mkdir(
    parents=True,
    exist_ok=False,
)

files = {
    run / "final_model.zip": b"final-model",
    run / "final_normalization.pkl": (
        b"final-normalization"
    ),
    evaluation / "best_model.zip": b"best-model",
    evaluation / "best_vecnormalize.pkl": (
        b"best-normalization"
    ),
}

for path, content in files.items():
    path.write_bytes(content)

metrics = EvaluationMetrics(
    timesteps=2000,
    episodes=20,
    successes=15,
    collisions=1,
    truncations=4,
    success_rate=0.75,
    collision_rate=0.05,
    truncation_rate=0.20,
    mean_reward=12.0,
    mean_steps=500.0,
    mean_final_distance_to_goal=0.20,
    mean_minimum_obstacle_distance=0.75,
)

history_path = (
    evaluation / "evaluation_history.jsonl"
)
history_path.write_text(
    json.dumps(
        asdict(metrics),
        sort_keys=True,
    )
    + "\n",
    encoding="utf-8",
)

write_training_manifest(
    run,
    TrainingManifest(
        seed=100,
        total_timesteps=2000,
        model_path="final_model.zip",
        normalization_path=(
            "final_normalization.pkl"
        ),
        latest_checkpoint_model=None,
        latest_checkpoint_normalization=None,
        latest_checkpoint_steps=None,
        evaluation_history_path=(
            "evaluation/"
            "evaluation_history.jsonl"
        ),
        best_model_path=(
            "evaluation/best_model.zip"
        ),
        best_normalization_path=(
            "evaluation/"
            "best_vecnormalize.pkl"
        ),
        curriculum_stage=(
            "full_randomization"
        ),
        experiment_name="candidate",
    ),
)

report_path = root / "comparison.json"
report_path.write_text(
    json.dumps(
        {
            "version": 1,
            "promotion_criteria": {
                "minimum_success_rate": 0.70,
                "maximum_collision_rate": 0.10,
                "maximum_truncation_rate": 0.25,
            },
            "recommended_runs": [
                "candidate",
            ],
            "runs": [
                {
                    "rank": 1,
                    "run_directory": str(
                        run.resolve()
                    ),
                    "experiment_name": (
                        "candidate"
                    ),
                    "recommended_for_promotion": True,
                    "best_metrics": asdict(
                        metrics
                    ),
                },
            ],
        },
        indent=2,
        sort_keys=True,
    )
    + "\n",
    encoding="utf-8",
)

package = root / "release" / "candidate"

created = subprocess.run(
    [
        sys.executable,
        "-m",
        (
            "swerve_drive_amr.evaluation."
            "model_package"
        ),
        "--comparison-report",
        str(report_path),
        "--experiment-name",
        "candidate",
        "--output-directory",
        str(package),
        "--model-source",
        "final",
    ],
    check=True,
    capture_output=True,
    text=True,
)

print(created.stdout)

assert (
    f"package_path={package.resolve()}"
    in created.stdout
)
assert (
    "package_valid=True experiment=candidate"
    in created.stdout
)

validated = subprocess.run(
    [
        sys.executable,
        "-m",
        (
            "swerve_drive_amr.evaluation."
            "model_package"
        ),
        "--validate-only",
        str(package),
    ],
    check=True,
    capture_output=True,
    text=True,
)

print(validated.stdout)

assert (
    "package_valid=True experiment=candidate"
    in validated.stdout
)

expected_files = {
    "model.zip",
    "normalization.pkl",
    "training_manifest.json",
    "evaluation_history.jsonl",
    "comparison_report.json",
    "package_manifest.json",
}

assert {
    path.name
    for path in package.iterdir()
    if path.is_file()
} == expected_files

package_metadata = json.loads(
    (
        package / "package_manifest.json"
    ).read_text(
        encoding="utf-8"
    )
)

assert package_metadata["version"] == 1
assert (
    package_metadata["experiment_name"]
    == "candidate"
)
assert package_metadata["selected_rank"] == 1
assert package_metadata["model_source"] == "final"
assert (
    package_metadata["source_model_path"]
    == "final_model.zip"
)
assert (
    package_metadata[
        "source_normalization_path"
    ]
    == "final_normalization.pkl"
)
assert (
    package / "model.zip"
).read_bytes() == b"final-model"
assert (
    package / "normalization.pkl"
).read_bytes() == b"final-normalization"
assert set(
    package_metadata["checksums"]
) == expected_files - {
    "package_manifest.json",
}

shutil.rmtree(
    root,
    ignore_errors=True,
)

print(
    "Model package CLI smoke test passed."
)
