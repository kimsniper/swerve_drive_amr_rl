# Copyright 2026 Mezael Docoy
#
# Licensed under the Apache License, Version 2.0.

"""Create per-scenario summaries from evaluation results."""

from collections import defaultdict


SCENARIO_TYPES = (
    "straight",
    "single_turn",
    "s_curve",
    "randomized_curve",
)


def group_results_by_scenario(results):
    """Group non-empty evaluation results by scenario."""

    values = tuple(results)

    if not values:
        raise ValueError(
            "At least one result is required"
        )

    grouped = defaultdict(list)

    for result in values:
        scenario = getattr(
            result,
            "scenario_type",
            None,
        )

        if scenario not in SCENARIO_TYPES:
            raise ValueError(
                f"Unknown scenario type: {scenario}"
            )

        grouped[scenario].append(result)

    return {
        scenario: tuple(grouped[scenario])
        for scenario in SCENARIO_TYPES
        if scenario in grouped
    }


def summarize_scenarios(
    results,
    summarize,
):
    """Summarize every represented scenario."""

    if not callable(summarize):
        raise TypeError(
            "summarize must be callable"
        )

    grouped = group_results_by_scenario(
        results
    )

    return {
        scenario: summarize(
            scenario_results
        )
        for scenario, scenario_results
        in grouped.items()
    }


def policy_scenario_summaries(
    policy_results,
    summarize,
):
    """Create per-scenario summaries for each policy."""

    if not isinstance(
        policy_results,
        dict,
    ):
        raise TypeError(
            "policy_results must contain an object"
        )

    if not policy_results:
        raise ValueError(
            "At least one policy is required"
        )

    allowed_policies = {
        "untrained",
        "random",
        "path_preview",
        "trained",
    }
    unknown = (
        set(policy_results)
        - allowed_policies
    )

    if unknown:
        raise ValueError(
            "Unknown policies: "
            + ", ".join(sorted(unknown))
        )

    return {
        policy: summarize_scenarios(
            results,
            summarize,
        )
        for policy, results
        in policy_results.items()
    }
