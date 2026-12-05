# Copyright 2026 Mezael Docoy
#
# Licensed under the Apache License, Version 2.0.

from dataclasses import dataclass

from swerve_drive_amr.evaluation.scenario_summary import (
    SCENARIO_TYPES,
    group_results_by_scenario,
    policy_scenario_summaries,
    summarize_scenarios,
)


@dataclass(frozen=True)
class Result:
    scenario_type: str
    success: bool


results = (
    Result(
        scenario_type="single_turn",
        success=True,
    ),
    Result(
        scenario_type="straight",
        success=False,
    ),
    Result(
        scenario_type="single_turn",
        success=False,
    ),
    Result(
        scenario_type="s_curve",
        success=True,
    ),
)


def summarize(values):
    return {
        "episodes": len(values),
        "successes": sum(
            value.success
            for value in values
        ),
    }


assert SCENARIO_TYPES == (
    "straight",
    "single_turn",
    "s_curve",
    "randomized_curve",
)

grouped = group_results_by_scenario(
    results
)

assert tuple(grouped) == (
    "straight",
    "single_turn",
    "s_curve",
)
assert len(grouped["straight"]) == 1
assert len(grouped["single_turn"]) == 2
assert len(grouped["s_curve"]) == 1

summaries = summarize_scenarios(
    results,
    summarize,
)

assert summaries == {
    "straight": {
        "episodes": 1,
        "successes": 0,
    },
    "single_turn": {
        "episodes": 2,
        "successes": 1,
    },
    "s_curve": {
        "episodes": 1,
        "successes": 1,
    },
}

policy_summaries = (
    policy_scenario_summaries(
        {
            "untrained": results,
            "trained": results[:2],
        },
        summarize,
    )
)

assert policy_summaries[
    "untrained"
] == summaries
assert policy_summaries[
    "trained"
] == {
    "straight": {
        "episodes": 1,
        "successes": 0,
    },
    "single_turn": {
        "episodes": 1,
        "successes": 1,
    },
}

try:
    group_results_by_scenario(())
except ValueError:
    pass
else:
    raise AssertionError(
        "Empty results were accepted."
    )

try:
    group_results_by_scenario(
        (
            Result(
                scenario_type="unknown",
                success=False,
            ),
        )
    )
except ValueError:
    pass
else:
    raise AssertionError(
        "Unknown scenario was accepted."
    )

try:
    policy_scenario_summaries(
        {
            "unknown": results,
        },
        summarize,
    )
except ValueError:
    pass
else:
    raise AssertionError(
        "Unknown policy was accepted."
    )

try:
    summarize_scenarios(
        results,
        None,
    )
except TypeError:
    pass
else:
    raise AssertionError(
        "Non-callable summarizer was accepted."
    )

print("Scenario summary unit tests passed.")
