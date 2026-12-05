# Copyright 2026 Mezael Docoy
#
# Licensed under the Apache License, Version 2.0.

from dataclasses import asdict
import json
from pathlib import Path
import shutil

from swerve_drive_amr.evaluation.compare_runs import (
    PromotionCriteria,
    compare_runs,
    comparison_report,
    read_evaluation_history,
    write_comparison_report,
)
from swerve_drive_amr.training.artifacts import (
    TrainingManifest,
    write_training_manifest,
)
from swerve_drive_amr.training.evaluation import (
    EvaluationMetrics,
)


root = Path(
    "/tmp/swerve_run_comparison_unit"
)

if root.exists():
    shutil.rmtree(root)


def create_run(
    name,
    seed,
    metrics,
):
    directory = root / name
    evaluation_directory = (
        directory / "evaluation"
    )
    evaluation_directory.mkdir(
        parents=True,
        exist_ok=False,
    )

    model_path = directory / "model.zip"
    normalization_path = (
        directory / "normalization.pkl"
    )
    best_model_path = (
        evaluation_directory
        / "best_model.zip"
    )
    best_normalization_path = (
        evaluation_directory
        / "best_vecnormalize.pkl"
    )
    history_path = (
        evaluation_directory
        / "evaluation_history.jsonl"
    )

    model_path.touch()
    normalization_path.touch()
    best_model_path.touch()
    best_normalization_path.touch()

    history_path.write_text(
        "".join(
            json.dumps(
                asdict(item),
                sort_keys=True,
            )
            + "\n"
            for item in metrics
        ),
        encoding="utf-8",
    )

    manifest = TrainingManifest(
        seed=seed,
        total_timesteps=metrics[-1].timesteps,
        model_path=model_path.name,
        normalization_path=(
            normalization_path.name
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
        experiment_name=name,
    )
    write_training_manifest(
        directory,
        manifest,
    )

    return directory


def metrics(
    timesteps,
    success_rate,
    collision_rate,
    truncation_rate,
    mean_distance,
    mean_clearance,
    mean_reward,
):
    episodes = 20

    return EvaluationMetrics(
        timesteps=timesteps,
        episodes=episodes,
        successes=int(
            success_rate * episodes
        ),
        collisions=int(
            collision_rate * episodes
        ),
        truncations=int(
            truncation_rate * episodes
        ),
        success_rate=success_rate,
        collision_rate=collision_rate,
        truncation_rate=truncation_rate,
        mean_reward=mean_reward,
        mean_steps=500.0,
        mean_final_distance_to_goal=(
            mean_distance
        ),
        mean_minimum_obstacle_distance=(
            mean_clearance
        ),
    )


alpha = create_run(
    "alpha",
    100,
    (
        metrics(
            1000,
            0.50,
            0.10,
            0.40,
            0.40,
            0.60,
            5.0,
        ),
        metrics(
            2000,
            0.70,
            0.10,
            0.20,
            0.25,
            0.70,
            10.0,
        ),
    ),
)

beta = create_run(
    "beta",
    200,
    (
        metrics(
            1000,
            0.70,
            0.05,
            0.25,
            0.30,
            0.75,
            9.0,
        ),
        metrics(
            2000,
            0.65,
            0.05,
            0.30,
            0.35,
            0.72,
            8.0,
        ),
    ),
)

gamma = create_run(
    "gamma",
    300,
    (
        metrics(
            1000,
            0.40,
            0.20,
            0.40,
            0.60,
            0.50,
            2.0,
        ),
    ),
)

criteria = PromotionCriteria(
    minimum_success_rate=0.60,
    maximum_collision_rate=0.10,
    maximum_truncation_rate=0.30,
)

comparisons = compare_runs(
    (
        gamma,
        beta,
        alpha,
    ),
    criteria=criteria,
)

assert [
    item.experiment_name
    for item in comparisons
] == [
    "beta",
    "alpha",
    "gamma",
]

assert [
    item.rank
    for item in comparisons
] == [
    1,
    2,
    3,
]

assert comparisons[0].best_metrics.success_rate == 0.70
assert comparisons[0].best_metrics.collision_rate == 0.05
assert comparisons[0].latest_metrics.success_rate == 0.65
assert comparisons[0].evaluation_count == 2

assert comparisons[0].recommended_for_promotion
assert comparisons[1].recommended_for_promotion
assert not comparisons[2].recommended_for_promotion

report = comparison_report(
    comparisons,
    criteria,
)

assert report["version"] == 1
assert report["recommended_runs"] == [
    "beta",
    "alpha",
]
assert report["runs"][0]["rank"] == 1
assert report["runs"][0][
    "best_metrics"
]["success_rate"] == 0.70

report_path = (
    root / "reports" / "comparison.json"
)
written = write_comparison_report(
    report_path,
    comparisons,
    criteria,
)

assert written == report_path.resolve()
assert report_path.is_file()
assert report_path.read_bytes().endswith(
    b"\n"
)

loaded_report = json.loads(
    report_path.read_text(
        encoding="utf-8"
    )
)

assert loaded_report == report

assert len(
    read_evaluation_history(
        alpha
        / "evaluation"
        / "evaluation_history.jsonl"
    )
) == 2

try:
    compare_runs(())
except ValueError:
    pass
else:
    raise AssertionError(
        "Empty run comparison was accepted."
    )

try:
    compare_runs((alpha, alpha))
except ValueError:
    pass
else:
    raise AssertionError(
        "Duplicate run directories were accepted."
    )

invalid_history = (
    root / "invalid_history.jsonl"
)
invalid_history.write_text(
    "{}\n",
    encoding="utf-8",
)

try:
    read_evaluation_history(
        invalid_history
    )
except ValueError:
    pass
else:
    raise AssertionError(
        "Incomplete evaluation history was accepted."
    )

nonmonotonic_history = (
    root / "nonmonotonic_history.jsonl"
)
nonmonotonic_history.write_text(
    json.dumps(
        asdict(
            metrics(
                2000,
                0.5,
                0.1,
                0.4,
                0.4,
                0.6,
                5.0,
            )
        )
    )
    + "\n"
    + json.dumps(
        asdict(
            metrics(
                1000,
                0.6,
                0.1,
                0.3,
                0.3,
                0.7,
                8.0,
            )
        )
    )
    + "\n",
    encoding="utf-8",
)

try:
    read_evaluation_history(
        nonmonotonic_history
    )
except ValueError:
    pass
else:
    raise AssertionError(
        "Nonmonotonic evaluation history was accepted."
    )

shutil.rmtree(
    root,
    ignore_errors=True,
)

print("Run comparison unit tests passed.")
