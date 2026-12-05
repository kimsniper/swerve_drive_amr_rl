# Copyright 2026 Mezael Docoy
#
# Licensed under the Apache License, Version 2.0.

import json
from pathlib import Path
import shutil

from swerve_drive_amr.evaluation.check_summary import (
    SummaryRequirements,
    check_summary_file,
    check_summary_values,
    parse_scenarios,
    write_check_result,
)
from swerve_drive_amr.evaluation.summary import (
    evaluation_summary,
    write_evaluation_summary,
)


root = Path(
    "/tmp/swerve_summary_check_unit"
)

if root.exists():
    shutil.rmtree(root)


def metrics(
    episodes,
    successes,
    collisions,
    truncations,
):
    return {
        "episodes": episodes,
        "successes": successes,
        "collisions": collisions,
        "truncations": truncations,
        "success_rate": successes / episodes,
        "collision_rate": collisions / episodes,
        "truncation_rate": truncations / episodes,
        "mean_steps": 300.0,
        "mean_final_distance_to_goal": 0.25,
        "mean_path_length": 2.0,
        "mean_path_error": 0.10,
        "mean_minimum_obstacle_distance": 0.70,
        "mean_action_change": 0.05,
        "mean_lateral_action_fraction": 0.20,
    }


overall = metrics(
    episodes=10,
    successes=7,
    collisions=1,
    truncations=2,
)
straight = metrics(
    episodes=5,
    successes=4,
    collisions=0,
    truncations=1,
)
single_turn = metrics(
    episodes=5,
    successes=3,
    collisions=1,
    truncations=1,
)

summary = evaluation_summary(
    policy_summaries={
        "trained": overall,
    },
    seed_start=100,
    model_package=root / "package",
    package_experiment="candidate",
    scenario_summaries={
        "trained": {
            "straight": straight,
            "single_turn": single_turn,
        },
    },
)

requirements = SummaryRequirements(
    minimum_episodes=10,
    minimum_success_rate=0.70,
    maximum_collision_rate=0.10,
    maximum_truncation_rate=0.20,
    required_scenarios=(
        "straight",
        "single_turn",
    ),
    scenario_minimum_success_rate=0.60,
    scenario_maximum_collision_rate=0.20,
    scenario_maximum_truncation_rate=0.20,
)

passed = check_summary_values(
    summary,
    "trained",
    requirements,
)

assert passed["version"] == 1
assert passed["policy"] == "trained"
assert passed["passed"] is True
assert passed["failures"] == []
assert len(passed["checks"]) == 12

failing_requirements = SummaryRequirements(
    minimum_episodes=20,
    minimum_success_rate=0.80,
    maximum_collision_rate=0.05,
    maximum_truncation_rate=0.10,
    required_scenarios=(
        "straight",
        "single_turn",
        "s_curve",
    ),
    scenario_minimum_success_rate=0.80,
    scenario_maximum_collision_rate=0.0,
    scenario_maximum_truncation_rate=0.0,
)

failed = check_summary_values(
    summary,
    "trained",
    failing_requirements,
)

assert failed["passed"] is False
assert len(failed["failures"]) > 0

failure_names = {
    item["name"]
    for item in failed["failures"]
}

assert "overall.episodes" in failure_names
assert "overall.success_rate" in failure_names
assert (
    "scenario.s_curve.present"
    in failure_names
)

summary_path = root / "summary.json"

write_evaluation_summary(
    summary_path,
    summary,
)

file_result = check_summary_file(
    summary_path,
    "trained",
    requirements,
)

assert file_result["passed"] is True
assert file_result["summary_path"] == str(
    summary_path.resolve()
)

result_path = root / "result.json"

write_check_result(
    result_path,
    file_result,
)

assert result_path.is_file()
assert result_path.read_bytes().endswith(
    b"\n"
)
assert json.loads(
    result_path.read_text(
        encoding="utf-8"
    )
) == file_result

assert parse_scenarios(
    "straight,single_turn"
) == (
    "straight",
    "single_turn",
)
assert parse_scenarios(None) == ()

try:
    SummaryRequirements(
        minimum_episodes=0
    )
except ValueError:
    pass
else:
    raise AssertionError(
        "Invalid episode requirement was accepted."
    )

try:
    SummaryRequirements(
        minimum_success_rate=1.1
    )
except ValueError:
    pass
else:
    raise AssertionError(
        "Invalid success requirement was accepted."
    )

try:
    SummaryRequirements(
        required_scenarios=(
            "unknown",
        )
    )
except ValueError:
    pass
else:
    raise AssertionError(
        "Unknown required scenario was accepted."
    )

try:
    check_summary_values(
        summary,
        "random",
        requirements,
    )
except ValueError:
    pass
else:
    raise AssertionError(
        "Missing policy was accepted."
    )

shutil.rmtree(
    root,
    ignore_errors=True,
)

print("Summary quality-check unit tests passed.")
