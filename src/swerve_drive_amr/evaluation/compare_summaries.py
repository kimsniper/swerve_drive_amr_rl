# Copyright 2026 Mezael Docoy
#
# Licensed under the Apache License, Version 2.0.

"""Compare compatible evaluation summary files."""

import argparse
import json
from pathlib import Path

from swerve_drive_amr.evaluation.summary import (
    read_evaluation_summary,
)


COMPARISON_VERSION = 1

RANK_METRICS = (
    "success_rate",
    "collision_rate",
    "truncation_rate",
    "mean_final_distance_to_goal",
    "mean_path_error",
    "mean_minimum_obstacle_distance",
)


def summary_score(values):
    """Return a deterministic quality score."""

    return (
        values["success_rate"],
        -values["collision_rate"],
        -values["truncation_rate"],
        -values[
            "mean_final_distance_to_goal"
        ],
        -values["mean_path_error"],
        values[
            "mean_minimum_obstacle_distance"
        ],
    )


def metric_changes(
    baseline,
    candidate,
):
    """Return candidate-minus-baseline metric changes."""

    return {
        name: (
            candidate[name]
            - baseline[name]
        )
        for name in RANK_METRICS
    }


def compare_metric_groups(
    baseline,
    candidate,
):
    """Compare two compatible metric groups."""

    if baseline["episodes"] != candidate["episodes"]:
        raise ValueError(
            "Metric groups must use the same episode count"
        )

    baseline_score = summary_score(
        baseline
    )
    candidate_score = summary_score(
        candidate
    )

    if candidate_score > baseline_score:
        result = "candidate"
    elif candidate_score < baseline_score:
        result = "baseline"
    else:
        result = "equal"

    return {
        "result": result,
        "episodes": baseline["episodes"],
        "changes": metric_changes(
            baseline,
            candidate,
        ),
        "baseline": dict(baseline),
        "candidate": dict(candidate),
    }


def validate_compatibility(
    baseline,
    candidate,
    policy,
):
    """Validate two summaries before comparison."""

    if baseline["version"] != candidate["version"]:
        raise ValueError(
            "Summary versions do not match"
        )

    if baseline["seed_start"] != candidate["seed_start"]:
        raise ValueError(
            "Summary seed_start values do not match"
        )

    if baseline["episodes"] != candidate["episodes"]:
        raise ValueError(
            "Summary episode counts do not match"
        )

    if policy not in baseline["policies"]:
        raise ValueError(
            f"Baseline has no policy named {policy}"
        )

    if policy not in candidate["policies"]:
        raise ValueError(
            f"Candidate has no policy named {policy}"
        )

    baseline_scenarios = set(
        baseline["scenarios"].get(
            policy,
            {},
        )
    )
    candidate_scenarios = set(
        candidate["scenarios"].get(
            policy,
            {},
        )
    )

    if baseline_scenarios != candidate_scenarios:
        raise ValueError(
            "Represented scenarios do not match"
        )

    return tuple(
        sorted(baseline_scenarios)
    )


def compare_summaries(
    baseline_path,
    candidate_path,
    policy="trained",
):
    """Compare one policy across two summary files."""

    baseline_source = Path(
        baseline_path
    ).resolve()
    candidate_source = Path(
        candidate_path
    ).resolve()

    if baseline_source == candidate_source:
        raise ValueError(
            "Summary paths must be different"
        )

    baseline = read_evaluation_summary(
        baseline_source
    )
    candidate = read_evaluation_summary(
        candidate_source
    )

    scenario_names = validate_compatibility(
        baseline,
        candidate,
        policy,
    )

    overall = compare_metric_groups(
        baseline["policies"][policy],
        candidate["policies"][policy],
    )

    scenarios = {
        scenario: compare_metric_groups(
            baseline["scenarios"][
                policy
            ][scenario],
            candidate["scenarios"][
                policy
            ][scenario],
        )
        for scenario in scenario_names
    }

    return {
        "version": COMPARISON_VERSION,
        "policy": policy,
        "seed_start": baseline["seed_start"],
        "episodes": baseline["episodes"],
        "baseline_summary": str(
            baseline_source
        ),
        "candidate_summary": str(
            candidate_source
        ),
        "baseline_experiment": (
            baseline["package_experiment"]
        ),
        "candidate_experiment": (
            candidate["package_experiment"]
        ),
        "overall": overall,
        "scenarios": scenarios,
    }


def write_summary_comparison(
    path,
    values,
):
    """Write a summary comparison atomically."""

    destination = Path(path).resolve()
    destination.parent.mkdir(
        parents=True,
        exist_ok=True,
    )
    temporary = (
        destination.parent
        / f".{destination.name}.tmp"
    )

    temporary.write_text(
        json.dumps(
            values,
            indent=2,
            sort_keys=True,
        )
        + "\n",
        encoding="utf-8",
    )
    temporary.replace(destination)

    return destination


def parse_arguments():
    """Parse summary-comparison arguments."""

    parser = argparse.ArgumentParser(
        description=(
            "Compare compatible evaluation summaries "
            "by policy and scenario."
        )
    )
    parser.add_argument(
        "baseline_summary",
        type=Path,
    )
    parser.add_argument(
        "candidate_summary",
        type=Path,
    )
    parser.add_argument(
        "--policy",
        choices=(
            "untrained",
            "random",
            "path_preview",
            "trained",
        ),
        default="trained",
    )
    parser.add_argument(
        "--output",
        type=Path,
        required=True,
    )

    return parser.parse_args()


def main():
    """Run the summary-comparison CLI."""

    arguments = parse_arguments()
    values = compare_summaries(
        arguments.baseline_summary,
        arguments.candidate_summary,
        policy=arguments.policy,
    )
    output_path = write_summary_comparison(
        arguments.output,
        values,
    )

    print(
        f"policy={values['policy']} "
        f"overall={values['overall']['result']}"
    )

    for scenario, comparison in (
        values["scenarios"].items()
    ):
        print(
            f"scenario={scenario} "
            f"result={comparison['result']}"
        )

    print(f"comparison_path={output_path}")


if __name__ == "__main__":
    main()
