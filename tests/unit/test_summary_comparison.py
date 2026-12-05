# Copyright 2026 Mezael Docoy
#
# Licensed under the Apache License, Version 2.0.

from pathlib import Path
import shutil

from swerve_drive_amr.evaluation.compare_summaries import (
    RANK_METRICS,
    compare_metric_groups,
    compare_summaries,
    metric_changes,
    summary_score,
    write_summary_comparison,
)
from swerve_drive_amr.evaluation.summary import (
    evaluation_summary,
    write_evaluation_summary,
)


root = Path(
    "/tmp/swerve_summary_comparison_unit"
)

if root.exists():
    shutil.rmtree(root)


def metrics(
    successes,
    collisions,
    truncations,
    distance,
    path_error,
    clearance,
):
    episodes = (
        successes
        + collisions
        + truncations
    )

    return {
        "episodes": episodes,
        "successes": successes,
        "collisions": collisions,
        "truncations": truncations,
        "success_rate": (
            successes / episodes
        ),
        "collision_rate": (
            collisions / episodes
        ),
        "truncation_rate": (
            truncations / episodes
        ),
        "mean_steps": 100.0,
        "mean_final_distance_to_goal": (
            distance
        ),
        "mean_path_length": 2.0,
        "mean_path_error": path_error,
        "mean_minimum_obstacle_distance": (
            clearance
        ),
        "mean_action_change": 0.05,
        "mean_lateral_action_fraction": 0.20,
    }


baseline_overall = metrics(
    2,
    1,
    1,
    0.50,
    0.20,
    0.50,
)
candidate_overall = metrics(
    3,
    0,
    1,
    0.25,
    0.10,
    0.70,
)

baseline_straight = metrics(
    1,
    0,
    0,
    0.10,
    0.05,
    0.80,
)
candidate_straight = metrics(
    1,
    0,
    0,
    0.08,
    0.04,
    0.85,
)

baseline_turn = metrics(
    1,
    1,
    1,
    0.65,
    0.25,
    0.40,
)
candidate_turn = metrics(
    2,
    0,
    1,
    0.30,
    0.12,
    0.65,
)

assert RANK_METRICS == (
    "success_rate",
    "collision_rate",
    "truncation_rate",
    "mean_final_distance_to_goal",
    "mean_path_error",
    "mean_minimum_obstacle_distance",
)

assert summary_score(
    candidate_overall
) > summary_score(
    baseline_overall
)

changes = metric_changes(
    baseline_overall,
    candidate_overall,
)

assert changes["success_rate"] == 0.25
assert changes["collision_rate"] == -0.25
assert changes[
    "mean_final_distance_to_goal"
] == -0.25

group = compare_metric_groups(
    baseline_overall,
    candidate_overall,
)

assert group["result"] == "candidate"
assert group["episodes"] == 4

baseline_values = evaluation_summary(
    policy_summaries={
        "trained": baseline_overall,
    },
    seed_start=100,
    model_package=root / "baseline-package",
    package_experiment="baseline",
    scenario_summaries={
        "trained": {
            "straight": baseline_straight,
            "single_turn": baseline_turn,
        },
    },
)

candidate_values = evaluation_summary(
    policy_summaries={
        "trained": candidate_overall,
    },
    seed_start=100,
    model_package=root / "candidate-package",
    package_experiment="candidate",
    scenario_summaries={
        "trained": {
            "straight": candidate_straight,
            "single_turn": candidate_turn,
        },
    },
)

baseline_path = (
    root / "baseline" / "summary.json"
)
candidate_path = (
    root / "candidate" / "summary.json"
)

write_evaluation_summary(
    baseline_path,
    baseline_values,
)
write_evaluation_summary(
    candidate_path,
    candidate_values,
)

comparison = compare_summaries(
    baseline_path,
    candidate_path,
    policy="trained",
)

assert comparison["version"] == 1
assert comparison["policy"] == "trained"
assert comparison["seed_start"] == 100
assert comparison["episodes"] == 4
assert (
    comparison["baseline_experiment"]
    == "baseline"
)
assert (
    comparison["candidate_experiment"]
    == "candidate"
)
assert (
    comparison["overall"]["result"]
    == "candidate"
)
assert set(comparison["scenarios"]) == {
    "straight",
    "single_turn",
}
assert (
    comparison["scenarios"][
        "straight"
    ]["result"]
    == "candidate"
)
assert (
    comparison["scenarios"][
        "single_turn"
    ]["result"]
    == "candidate"
)

output_path = (
    root / "reports" / "comparison.json"
)
written = write_summary_comparison(
    output_path,
    comparison,
)

assert written == output_path.resolve()
assert output_path.is_file()
assert output_path.read_bytes().endswith(
    b"\n"
)

try:
    compare_summaries(
        baseline_path,
        baseline_path,
    )
except ValueError:
    pass
else:
    raise AssertionError(
        "Identical summary paths were accepted."
    )

incompatible = dict(candidate_values)
incompatible["seed_start"] = 200
incompatible_path = (
    root / "incompatible" / "summary.json"
)

write_evaluation_summary(
    incompatible_path,
    incompatible,
)

try:
    compare_summaries(
        baseline_path,
        incompatible_path,
    )
except ValueError:
    pass
else:
    raise AssertionError(
        "Incompatible seed range was accepted."
    )

missing_scenario = evaluation_summary(
    policy_summaries={
        "trained": candidate_overall,
    },
    seed_start=100,
    scenario_summaries={
        "trained": {
            "straight": candidate_straight,
            "randomized_curve": candidate_turn,
        },
    },
)
missing_scenario_path = (
    root / "missing-scenario" / "summary.json"
)

write_evaluation_summary(
    missing_scenario_path,
    missing_scenario,
)

try:
    compare_summaries(
        baseline_path,
        missing_scenario_path,
    )
except ValueError:
    pass
else:
    raise AssertionError(
        "Mismatched scenarios were accepted."
    )

shutil.rmtree(
    root,
    ignore_errors=True,
)

print("Summary comparison unit tests passed.")
