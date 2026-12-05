# Copyright 2026 Mezael Docoy
#
# Licensed under the Apache License, Version 2.0.

import json
from pathlib import Path
import shutil
import subprocess
import sys

from swerve_drive_amr.evaluation.check_requirements import (
    write_requirements,
)
from swerve_drive_amr.evaluation.check_summary import (
    SummaryRequirements,
)
from swerve_drive_amr.evaluation.summary import (
    evaluation_summary,
    write_evaluation_summary,
)


root = Path(
    "/tmp/swerve_check_requirements_cli"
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


summary_path = root / "summary.json"
requirements_path = root / "requirements.json"
result_path = root / "result.json"

write_evaluation_summary(
    summary_path,
    evaluation_summary(
        policy_summaries={
            "trained": metrics(
                episodes=10,
                successes=7,
                collisions=1,
                truncations=2,
            ),
        },
        seed_start=100,
        scenario_summaries={
            "trained": {
                "straight": metrics(
                    episodes=5,
                    successes=4,
                    collisions=0,
                    truncations=1,
                ),
                "single_turn": metrics(
                    episodes=5,
                    successes=3,
                    collisions=1,
                    truncations=1,
                ),
            },
        },
    ),
)

write_requirements(
    requirements_path,
    SummaryRequirements(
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
    ),
)

completed = subprocess.run(
    [
        sys.executable,
        "-m",
        "swerve_drive_amr.evaluation.check_summary",
        str(summary_path),
        "--policy",
        "trained",
        "--requirements",
        str(requirements_path),
        "--output",
        str(result_path),
    ],
    check=True,
    capture_output=True,
    text=True,
)

print(completed.stdout)

assert (
    "policy=trained passed=True failures=0"
    in completed.stdout
)
assert result_path.is_file()

result = json.loads(
    result_path.read_text(
        encoding="utf-8"
    )
)

assert result["passed"] is True
assert result["requirements"][
    "minimum_episodes"
] == 10
assert result["requirements"][
    "required_scenarios"
] == [
    "straight",
    "single_turn",
]

shutil.rmtree(
    root,
    ignore_errors=True,
)

print("Saved quality settings CLI test passed.")
