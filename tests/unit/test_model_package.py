# Copyright 2026 Mezael Docoy
#
# Licensed under the Apache License, Version 2.0.

from dataclasses import asdict
import json
from pathlib import Path
import shutil

from swerve_drive_amr.evaluation.model_package import (
    PACKAGE_FILES,
    create_model_package,
    validate_model_package,
)
from swerve_drive_amr.training.artifacts import (
    TrainingManifest,
    write_training_manifest,
)
from swerve_drive_amr.training.evaluation import (
    EvaluationMetrics,
)


root = Path(
    "/tmp/swerve_model_package_unit"
)

if root.exists():
    shutil.rmtree(root)

run = root / "candidate"
evaluation = run / "evaluation"

evaluation.mkdir(
    parents=True,
    exist_ok=False,
)

best_model = evaluation / "best_model.zip"
best_normalization = (
    evaluation / "best_vecnormalize.pkl"
)
final_model = run / "final_model.zip"
final_normalization = (
    run / "final_normalization.pkl"
)
history_path = (
    evaluation / "evaluation_history.jsonl"
)

best_model.write_bytes(b"best-model")
best_normalization.write_bytes(
    b"best-normalization"
)
final_model.write_bytes(b"final-model")
final_normalization.write_bytes(
    b"final-normalization"
)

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
        model_path=final_model.name,
        normalization_path=(
            final_normalization.name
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
report = {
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
            "experiment_name": "candidate",
            "recommended_for_promotion": True,
            "best_metrics": asdict(metrics),
        },
    ],
}

report_path.write_text(
    json.dumps(
        report,
        indent=2,
        sort_keys=True,
    )
    + "\n",
    encoding="utf-8",
)

package = create_model_package(
    comparison_report_path=report_path,
    experiment_name="candidate",
    output_directory=(
        root / "release" / "candidate"
    ),
)

assert package.is_dir()

expected_files = set(PACKAGE_FILES) | {
    "package_manifest.json",
}

assert {
    path.name
    for path in package.iterdir()
    if path.is_file()
} == expected_files

assert (
    package / "model.zip"
).read_bytes() == b"best-model"

assert (
    package / "normalization.pkl"
).read_bytes() == b"best-normalization"

final_package = create_model_package(
    comparison_report_path=report_path,
    experiment_name="candidate",
    output_directory=(
        root / "release" / "candidate-final"
    ),
    model_source="final",
)

assert (
    final_package / "model.zip"
).read_bytes() == b"final-model"

assert (
    final_package / "normalization.pkl"
).read_bytes() == b"final-normalization"

final_manifest = validate_model_package(
    final_package
)

assert final_manifest["model_source"] == "final"
assert (
    final_manifest["source_model_path"]
    == final_model.name
)
assert (
    final_manifest[
        "source_normalization_path"
    ]
    == final_normalization.name
)

manifest = validate_model_package(
    package
)

assert manifest["version"] == 1
assert (
    manifest["experiment_name"]
    == "candidate"
)
assert manifest["selected_rank"] == 1
assert manifest["model_source"] == "best"
assert (
    manifest["source_model_path"]
    == "evaluation/best_model.zip"
)
assert (
    manifest["source_normalization_path"]
    == "evaluation/best_vecnormalize.pkl"
)
assert set(manifest["checksums"]) == set(
    PACKAGE_FILES
)

try:
    create_model_package(
        comparison_report_path=report_path,
        experiment_name="candidate",
        output_directory=(
            root / "invalid-source"
        ),
        model_source="unknown",
    )
except ValueError:
    pass
else:
    raise AssertionError(
        "Unknown model source was accepted."
    )

try:
    create_model_package(
        comparison_report_path=report_path,
        experiment_name="candidate",
        output_directory=package,
    )
except FileExistsError:
    pass
else:
    raise AssertionError(
        "Existing package output was overwritten."
    )

tampered_model = package / "model.zip"
tampered_model.write_bytes(
    b"tampered-model"
)

try:
    validate_model_package(
        package
    )
except ValueError:
    pass
else:
    raise AssertionError(
        "Tampered package was accepted."
    )

report["recommended_runs"] = []
report["runs"][0][
    "recommended_for_promotion"
] = False

rejected_report = root / "rejected.json"
rejected_report.write_text(
    json.dumps(report) + "\n",
    encoding="utf-8",
)

try:
    create_model_package(
        comparison_report_path=(
            rejected_report
        ),
        experiment_name="candidate",
        output_directory=(
            root / "rejected-package"
        ),
    )
except ValueError:
    pass
else:
    raise AssertionError(
        "Non-recommended run was packaged."
    )

shutil.rmtree(
    root,
    ignore_errors=True,
)

print("Model package unit tests passed.")
