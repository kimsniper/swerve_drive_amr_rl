# Copyright 2026 Mezael Docoy
#
# Licensed under the Apache License, Version 2.0.

"""Compare completed PPO runs using deterministic evaluation history."""

import argparse
from dataclasses import asdict
from dataclasses import dataclass
import json
from pathlib import Path

from swerve_drive_amr.training.artifacts import (
    read_training_manifest,
)
from swerve_drive_amr.training.evaluation import (
    EvaluationMetrics,
    evaluation_score,
)


@dataclass(frozen=True)
class PromotionCriteria:
    """Minimum quality required to recommend a run."""

    minimum_success_rate: float = 0.60
    maximum_collision_rate: float = 0.15
    maximum_truncation_rate: float = 0.40

    def __post_init__(self):
        for name, value in (
            (
                "minimum_success_rate",
                self.minimum_success_rate,
            ),
            (
                "maximum_collision_rate",
                self.maximum_collision_rate,
            ),
            (
                "maximum_truncation_rate",
                self.maximum_truncation_rate,
            ),
        ):
            if not 0.0 <= float(value) <= 1.0:
                raise ValueError(
                    f"{name} must be in [0, 1]"
                )

    def accepts(self, metrics):
        """Return whether metrics satisfy every threshold."""

        if not isinstance(
            metrics,
            EvaluationMetrics,
        ):
            raise TypeError(
                "metrics must be EvaluationMetrics"
            )

        return (
            metrics.success_rate
            >= self.minimum_success_rate
            and metrics.collision_rate
            <= self.maximum_collision_rate
            and metrics.truncation_rate
            <= self.maximum_truncation_rate
        )


@dataclass(frozen=True)
class RunComparison:
    """Comparable summary of one completed training run."""

    rank: int
    run_directory: str
    experiment_name: str
    seed: int
    total_timesteps: int
    curriculum_mode: str
    curriculum_stage: str | None
    num_environments: int
    evaluation_count: int
    latest_metrics: EvaluationMetrics
    best_metrics: EvaluationMetrics
    recommended_for_promotion: bool

    def __post_init__(self):
        if self.rank <= 0:
            raise ValueError(
                "rank must be greater than zero"
            )

        if self.evaluation_count <= 0:
            raise ValueError(
                "evaluation_count must be greater than zero"
            )

    def json_values(self):
        """Return a stable JSON-compatible summary."""

        values = asdict(self)
        values["latest_metrics"] = asdict(
            self.latest_metrics
        )
        values["best_metrics"] = asdict(
            self.best_metrics
        )

        return values


def evaluation_metrics_from_values(values):
    """Validate one evaluation-history JSON object."""

    if not isinstance(values, dict):
        raise TypeError(
            "Evaluation history entries must be objects"
        )

    expected_fields = {
        "timesteps",
        "episodes",
        "successes",
        "collisions",
        "truncations",
        "success_rate",
        "collision_rate",
        "truncation_rate",
        "mean_reward",
        "mean_steps",
        "mean_final_distance_to_goal",
        "mean_minimum_obstacle_distance",
    }

    unknown = set(values) - expected_fields
    missing = expected_fields - set(values)

    if unknown:
        raise ValueError(
            "Unknown evaluation fields: "
            + ", ".join(sorted(unknown))
        )

    if missing:
        raise ValueError(
            "Missing evaluation fields: "
            + ", ".join(sorted(missing))
        )

    metrics = EvaluationMetrics(**values)

    for name in (
        "success_rate",
        "collision_rate",
        "truncation_rate",
    ):
        value = float(
            getattr(metrics, name)
        )

        if not 0.0 <= value <= 1.0:
            raise ValueError(
                f"{name} must be in [0, 1]"
            )

    return metrics


def read_evaluation_history(path):
    """Read a non-empty JSON Lines evaluation history."""

    history_path = Path(path).resolve()

    if not history_path.is_file():
        raise FileNotFoundError(
            "Evaluation history is missing: "
            f"{history_path}"
        )

    metrics = []

    for line_number, raw_line in enumerate(
        history_path.read_text(
            encoding="utf-8"
        ).splitlines(),
        start=1,
    ):
        if not raw_line.strip():
            continue

        try:
            values = json.loads(raw_line)
        except json.JSONDecodeError as error:
            raise ValueError(
                "Invalid evaluation JSON at "
                f"line {line_number}"
            ) from error

        metrics.append(
            evaluation_metrics_from_values(
                values
            )
        )

    if not metrics:
        raise ValueError(
            "Evaluation history must not be empty"
        )

    previous_timesteps = -1

    for item in metrics:
        if item.timesteps <= previous_timesteps:
            raise ValueError(
                "Evaluation timesteps must increase"
            )

        previous_timesteps = item.timesteps

    return tuple(metrics)


def run_summary(
    run_directory,
    criteria=PromotionCriteria(),
):
    """Load one run and return its unranked comparison data."""

    directory = Path(
        run_directory
    ).resolve()
    manifest = read_training_manifest(
        directory
    )

    if manifest.evaluation_history_path is None:
        raise ValueError(
            "Training manifest has no evaluation history"
        )

    history = read_evaluation_history(
        directory
        / manifest.evaluation_history_path
    )
    best_metrics = max(
        history,
        key=evaluation_score,
    )
    latest_metrics = history[-1]

    experiment_name = (
        manifest.experiment_name
        if manifest.experiment_name
        else directory.name
    )

    return {
        "run_directory": str(directory),
        "experiment_name": experiment_name,
        "seed": manifest.seed,
        "total_timesteps": (
            manifest.total_timesteps
        ),
        "curriculum_mode": (
            manifest.curriculum_mode
        ),
        "curriculum_stage": (
            manifest.curriculum_stage
        ),
        "num_environments": (
            manifest.num_environments
        ),
        "evaluation_count": len(history),
        "latest_metrics": latest_metrics,
        "best_metrics": best_metrics,
        "recommended_for_promotion": (
            criteria.accepts(best_metrics)
        ),
    }


def compare_runs(
    run_directories,
    criteria=PromotionCriteria(),
):
    """Rank runs by their best deterministic evaluation."""

    directories = tuple(
        Path(path).resolve()
        for path in run_directories
    )

    if not directories:
        raise ValueError(
            "At least one run directory is required"
        )

    if len(set(directories)) != len(directories):
        raise ValueError(
            "Run directories must be unique"
        )

    summaries = [
        run_summary(
            directory,
            criteria=criteria,
        )
        for directory in directories
    ]

    summaries.sort(
        key=lambda summary: (
            evaluation_score(
                summary["best_metrics"]
            ),
            summary["total_timesteps"],
            summary["experiment_name"],
            summary["run_directory"],
        ),
        reverse=True,
    )

    return tuple(
        RunComparison(
            rank=index,
            **summary,
        )
        for index, summary in enumerate(
            summaries,
            start=1,
        )
    )


def comparison_report(
    comparisons,
    criteria,
):
    """Return a versioned JSON-compatible report."""

    values = tuple(comparisons)

    if not values:
        raise ValueError(
            "At least one comparison is required"
        )

    if not isinstance(
        criteria,
        PromotionCriteria,
    ):
        raise TypeError(
            "criteria must be PromotionCriteria"
        )

    promoted = [
        item.experiment_name
        for item in values
        if item.recommended_for_promotion
    ]

    return {
        "version": 1,
        "promotion_criteria": asdict(
            criteria
        ),
        "recommended_runs": promoted,
        "runs": [
            item.json_values()
            for item in values
        ],
    }


def write_comparison_report(
    path,
    comparisons,
    criteria,
):
    """Write a comparison report atomically."""

    report_path = Path(path).resolve()
    report_path.parent.mkdir(
        parents=True,
        exist_ok=True,
    )
    temporary_path = (
        report_path.parent
        / f".{report_path.name}.tmp"
    )

    temporary_path.write_text(
        json.dumps(
            comparison_report(
                comparisons,
                criteria,
            ),
            indent=2,
            sort_keys=True,
        )
        + "\n",
        encoding="utf-8",
    )
    temporary_path.replace(
        report_path
    )

    return report_path


def parse_arguments():
    """Parse the run-comparison command line."""

    parser = argparse.ArgumentParser(
        description=(
            "Rank completed PPO training runs "
            "using deterministic evaluation history."
        )
    )
    parser.add_argument(
        "run_directories",
        nargs="+",
        type=Path,
    )
    parser.add_argument(
        "--minimum-success-rate",
        type=float,
        default=0.60,
    )
    parser.add_argument(
        "--maximum-collision-rate",
        type=float,
        default=0.15,
    )
    parser.add_argument(
        "--maximum-truncation-rate",
        type=float,
        default=0.40,
    )
    parser.add_argument(
        "--output",
        type=Path,
        required=True,
    )

    return parser.parse_args()


def main():
    """Run the comparison CLI."""

    arguments = parse_arguments()
    criteria = PromotionCriteria(
        minimum_success_rate=(
            arguments.minimum_success_rate
        ),
        maximum_collision_rate=(
            arguments.maximum_collision_rate
        ),
        maximum_truncation_rate=(
            arguments.maximum_truncation_rate
        ),
    )
    comparisons = compare_runs(
        arguments.run_directories,
        criteria=criteria,
    )
    report_path = write_comparison_report(
        arguments.output,
        comparisons,
        criteria,
    )

    for item in comparisons:
        metrics = item.best_metrics
        print(
            f"rank={item.rank} "
            f"experiment={item.experiment_name} "
            f"success_rate={metrics.success_rate:.3f} "
            f"collision_rate={metrics.collision_rate:.3f} "
            f"truncation_rate={metrics.truncation_rate:.3f} "
            f"recommended="
            f"{item.recommended_for_promotion}"
        )

    print(f"report_path={report_path}")


if __name__ == "__main__":
    main()
