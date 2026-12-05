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
    "/tmp/swerve_summary_check_cli"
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
passed_path = root / "passed.json"
failed_path = root / "failed.json"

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
        model_package=root / "package",
        package_experiment="candidate",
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

common = [
    sys.executable,
    "-m",
    "swerve_drive_amr.evaluation.check_summary",
    str(summary_path),
    "--policy",
    "trained",
    "--required-scenarios",
    "straight,single_turn",
]

passed = subprocess.run(
    [
        *common,
        "--minimum-episodes",
        "10",
        "--minimum-success-rate",
        "0.70",
        "--maximum-collision-rate",
        "0.10",
        "--maximum-truncation-rate",
        "0.20",
        "--scenario-minimum-success-rate",
        "0.60",
        "--scenario-maximum-collision-rate",
        "0.20",
        "--scenario-maximum-truncation-rate",
        "0.20",
        "--output",
        str(passed_path),
    ],
    check=True,
    capture_output=True,
    text=True,
)

print(passed.stdout)

assert (
    "policy=trained passed=True failures=0"
    in passed.stdout
)
assert (
    f"check_path={passed_path.resolve()}"
    in passed.stdout
)

passed_result = json.loads(
    passed_path.read_text(
        encoding="utf-8"
    )
)

assert passed_result["version"] == 1
assert passed_result["passed"] is True
assert passed_result["failures"] == []
assert passed_result["policy"] == "trained"

failed = subprocess.run(
    [
        *common,
        "--minimum-episodes",
        "20",
        "--minimum-success-rate",
        "0.80",
        "--maximum-collision-rate",
        "0.05",
        "--maximum-truncation-rate",
        "0.10",
        "--scenario-minimum-success-rate",
        "0.80",
        "--scenario-maximum-collision-rate",
        "0.0",
        "--scenario-maximum-truncation-rate",
        "0.0",
        "--output",
        str(failed_path),
    ],
    check=False,
    capture_output=True,
    text=True,
)

print(failed.stdout)

assert failed.returncode == 1
assert (
    "policy=trained passed=False"
    in failed.stdout
)
assert "failed=overall.episodes" in (
    failed.stdout
)
assert "failed=overall.success_rate" in (
    failed.stdout
)

failed_result = json.loads(
    failed_path.read_text(
        encoding="utf-8"
    )
)

assert failed_result["passed"] is False
assert len(
    failed_result["failures"]
) > 0

missing_scenario = subprocess.run(
    [
        sys.executable,
        "-m",
        "swerve_drive_amr.evaluation.check_summary",
        str(summary_path),
        "--policy",
        "trained",
        "--required-scenarios",
        "straight,s_curve",
        "--output",
        str(root / "missing.json"),
    ],
    check=False,
    capture_output=True,
    text=True,
)

print(missing_scenario.stdout)

assert missing_scenario.returncode == 1
assert (
    "failed=scenario.s_curve.present"
    in missing_scenario.stdout
)

shutil.rmtree(
    root,
    ignore_errors=True,
)

print("Summary quality-check CLI smoke test passed.")
