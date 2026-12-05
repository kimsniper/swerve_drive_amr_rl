# Copyright 2026 Mezael Docoy
#
# Licensed under the Apache License, Version 2.0.

import json
from pathlib import Path
import shutil
import subprocess
import sys

from swerve_drive_amr.evaluation.summary import (
    evaluation_summary,
    write_evaluation_summary,
)


root = Path(
    "/tmp/swerve_summary_comparison_cli"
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
        "success_rate": successes / episodes,
        "collision_rate": collisions / episodes,
        "truncation_rate": truncations / episodes,
        "mean_steps": 100.0,
        "mean_final_distance_to_goal": distance,
        "mean_path_length": 2.0,
        "mean_path_error": path_error,
        "mean_minimum_obstacle_distance": clearance,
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

baseline_path = (
    root / "baseline" / "summary.json"
)
candidate_path = (
    root / "candidate" / "summary.json"
)
comparison_path = (
    root / "reports" / "comparison.json"
)

write_evaluation_summary(
    baseline_path,
    evaluation_summary(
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
    ),
)

write_evaluation_summary(
    candidate_path,
    evaluation_summary(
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
    ),
)

completed = subprocess.run(
    [
        sys.executable,
        "-m",
        (
            "swerve_drive_amr.evaluation."
            "compare_summaries"
        ),
        str(baseline_path),
        str(candidate_path),
        "--policy",
        "trained",
        "--output",
        str(comparison_path),
    ],
    check=True,
    capture_output=True,
    text=True,
)

print(completed.stdout)

expected_lines = (
    "policy=trained overall=candidate",
    "scenario=single_turn result=candidate",
    "scenario=straight result=candidate",
    (
        "comparison_path="
        + str(comparison_path.resolve())
    ),
)

for line in expected_lines:
    assert line in completed.stdout, line

assert comparison_path.is_file()
assert comparison_path.read_bytes().endswith(
    b"\n"
)

comparison = json.loads(
    comparison_path.read_text(
        encoding="utf-8"
    )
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
    comparison["overall"]["changes"][
        "success_rate"
    ]
    == 0.25
)
assert (
    comparison["overall"]["changes"][
        "collision_rate"
    ]
    == -0.25
)

shutil.rmtree(
    root,
    ignore_errors=True,
)

print(
    "Summary comparison CLI smoke test passed."
)
