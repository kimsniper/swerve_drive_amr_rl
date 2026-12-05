# Copyright 2026 Mezael Docoy
#
# Licensed under the Apache License, Version 2.0.

"""Create and validate machine-readable evaluation summaries."""

import json
from pathlib import Path


SUMMARY_VERSION = 1

SUMMARY_FIELDS = {
    "episodes",
    "successes",
    "collisions",
    "truncations",
    "success_rate",
    "collision_rate",
    "truncation_rate",
    "mean_steps",
    "mean_final_distance_to_goal",
    "mean_path_length",
    "mean_path_error",
    "mean_minimum_obstacle_distance",
    "mean_action_change",
    "mean_lateral_action_fraction",
}


def validate_policy_summary(values):
    """Validate one policy summary mapping."""

    if not isinstance(values, dict):
        raise TypeError(
            "Policy summary must contain an object"
        )

    missing = SUMMARY_FIELDS - set(values)
    unknown = set(values) - SUMMARY_FIELDS

    if missing:
        raise ValueError(
            "Missing policy summary fields: "
            + ", ".join(sorted(missing))
        )

    if unknown:
        raise ValueError(
            "Unknown policy summary fields: "
            + ", ".join(sorted(unknown))
        )

    for name in (
        "episodes",
        "successes",
        "collisions",
        "truncations",
    ):
        value = values[name]

        if not isinstance(value, int):
            raise TypeError(
                f"{name} must be an integer"
            )

        if value < 0:
            raise ValueError(
                f"{name} must not be negative"
            )

    if values["episodes"] <= 0:
        raise ValueError(
            "episodes must be greater than zero"
        )

    for name in (
        "success_rate",
        "collision_rate",
        "truncation_rate",
    ):
        value = float(values[name])

        if not 0.0 <= value <= 1.0:
            raise ValueError(
                f"{name} must be in [0, 1]"
            )

    for name in (
        "mean_steps",
        "mean_final_distance_to_goal",
        "mean_path_length",
        "mean_path_error",
        "mean_minimum_obstacle_distance",
        "mean_action_change",
        "mean_lateral_action_fraction",
    ):
        value = float(values[name])

        if value < 0.0:
            raise ValueError(
                f"{name} must not be negative"
            )

    if (
        values["successes"]
        + values["collisions"]
        + values["truncations"]
        > values["episodes"]
    ):
        raise ValueError(
            "Evaluation outcome counts exceed episodes"
        )

    return dict(values)


def evaluation_summary(
    policy_summaries,
    seed_start,
    model_package=None,
    package_experiment=None,
    scenario_summaries=None,
):
    """Create one versioned evaluation summary."""

    if not isinstance(
        policy_summaries,
        dict,
    ):
        raise TypeError(
            "policy_summaries must contain an object"
        )

    if not policy_summaries:
        raise ValueError(
            "At least one policy summary is required"
        )

    allowed_policies = {
        "untrained",
        "random",
        "path_preview",
        "trained",
    }
    unknown_policies = (
        set(policy_summaries)
        - allowed_policies
    )

    if unknown_policies:
        raise ValueError(
            "Unknown policies: "
            + ", ".join(
                sorted(unknown_policies)
            )
        )

    normalized = {
        name: validate_policy_summary(values)
        for name, values
        in policy_summaries.items()
    }

    episode_counts = {
        values["episodes"]
        for values in normalized.values()
    }

    if len(episode_counts) != 1:
        raise ValueError(
            "Policy summaries must use the same episode count"
        )

    if not isinstance(seed_start, int):
        raise TypeError(
            "seed_start must be an integer"
        )

    if scenario_summaries is None:
        scenario_summaries = {}

    if not isinstance(
        scenario_summaries,
        dict,
    ):
        raise TypeError(
            "scenario_summaries must contain an object"
        )

    if (
        set(scenario_summaries)
        - set(normalized)
    ):
        raise ValueError(
            "Scenario summaries contain an unknown policy"
        )

    allowed_scenarios = {
        "straight",
        "single_turn",
        "s_curve",
        "randomized_curve",
    }
    normalized_scenarios = {}

    for policy, scenarios in (
        scenario_summaries.items()
    ):
        if not isinstance(scenarios, dict):
            raise TypeError(
                "Policy scenario summaries must contain an object"
            )

        unknown_scenarios = (
            set(scenarios)
            - allowed_scenarios
        )

        if unknown_scenarios:
            raise ValueError(
                "Unknown scenarios: "
                + ", ".join(
                    sorted(unknown_scenarios)
                )
            )

        normalized_scenarios[policy] = {
            scenario: validate_policy_summary(
                values
            )
            for scenario, values
            in scenarios.items()
        }

        scenario_episode_count = sum(
            values["episodes"]
            for values
            in normalized_scenarios[
                policy
            ].values()
        )

        if (
            scenario_episode_count
            != normalized[policy]["episodes"]
        ):
            raise ValueError(
                "Scenario episode counts do not match "
                "the policy summary"
            )

    if (
        package_experiment is not None
        and model_package is None
    ):
        raise ValueError(
            "package_experiment requires model_package"
        )

    return {
        "version": SUMMARY_VERSION,
        "seed_start": seed_start,
        "episodes": next(
            iter(episode_counts)
        ),
        "model_package": (
            str(Path(model_package).resolve())
            if model_package is not None
            else None
        ),
        "package_experiment": (
            package_experiment
        ),
        "policies": normalized,
        "scenarios": normalized_scenarios,
    }


def write_evaluation_summary(
    path,
    values,
):
    """Write an evaluation summary atomically."""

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


def read_evaluation_summary(path):
    """Read and validate an evaluation summary."""

    source = Path(path).resolve()

    if not source.is_file():
        raise FileNotFoundError(
            f"Evaluation summary is missing: {source}"
        )

    values = json.loads(
        source.read_text(
            encoding="utf-8"
        )
    )

    if not isinstance(values, dict):
        raise TypeError(
            "Evaluation summary must contain an object"
        )

    if values.get("version") != SUMMARY_VERSION:
        raise ValueError(
            "Unsupported evaluation summary version"
        )

    required = {
        "version",
        "seed_start",
        "episodes",
        "model_package",
        "package_experiment",
        "policies",
        "scenarios",
    }

    missing = required - set(values)
    unknown = set(values) - required

    if missing:
        raise ValueError(
            "Missing evaluation summary fields: "
            + ", ".join(sorted(missing))
        )

    if unknown:
        raise ValueError(
            "Unknown evaluation summary fields: "
            + ", ".join(sorted(unknown))
        )

    rebuilt = evaluation_summary(
        policy_summaries=values["policies"],
        seed_start=values["seed_start"],
        model_package=values["model_package"],
        package_experiment=(
            values["package_experiment"]
        ),
        scenario_summaries=(
            values["scenarios"]
        ),
    )

    if rebuilt["episodes"] != values["episodes"]:
        raise ValueError(
            "Evaluation summary episode count is inconsistent"
        )

    return rebuilt
