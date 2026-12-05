# Copyright 2026 Mezael Docoy
#
# Licensed under the Apache License, Version 2.0.

import json
from pathlib import Path
import shutil

from swerve_drive_amr.evaluation.summary import (
    SUMMARY_VERSION,
    evaluation_summary,
    read_evaluation_summary,
    validate_policy_summary,
    write_evaluation_summary,
)


root = Path(
    "/tmp/swerve_evaluation_summary_unit"
)

if root.exists():
    shutil.rmtree(root)


def policy_summary(
    successes,
    collisions,
    truncations,
):
    episodes = 2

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
        "mean_steps": 90.0,
        "mean_final_distance_to_goal": 0.40,
        "mean_path_length": 1.60,
        "mean_path_error": 0.10,
        "mean_minimum_obstacle_distance": 0.50,
        "mean_action_change": 0.07,
        "mean_lateral_action_fraction": 0.30,
    }


trained = policy_summary(
    successes=1,
    collisions=1,
    truncations=0,
)
random = policy_summary(
    successes=0,
    collisions=0,
    truncations=2,
)

assert validate_policy_summary(
    trained
) == trained

values = evaluation_summary(
    policy_summaries={
        "random": random,
        "trained": trained,
    },
    seed_start=100,
    model_package=(
        root / "package"
    ),
    package_experiment="candidate",
    scenario_summaries={
        "random": {
            "straight": random,
        },
        "trained": {
            "single_turn": trained,
        },
    },
)

assert values["version"] == (
    SUMMARY_VERSION
)
assert values["episodes"] == 2
assert values["seed_start"] == 100
assert values["package_experiment"] == (
    "candidate"
)
assert values["policies"]["trained"] == (
    trained
)
assert values["scenarios"] == {
    "random": {
        "straight": random,
    },
    "trained": {
        "single_turn": trained,
    },
}

path = root / "nested" / "summary.json"

written = write_evaluation_summary(
    path,
    values,
)

assert written == path.resolve()
assert path.is_file()
assert path.read_bytes().endswith(
    b"\n"
)

loaded = read_evaluation_summary(
    path
)

assert loaded == values

try:
    validate_policy_summary(
        {"episodes": 1}
    )
except ValueError:
    pass
else:
    raise AssertionError(
        "Incomplete policy summary was accepted."
    )

invalid_rate = dict(trained)
invalid_rate["success_rate"] = 1.5

try:
    validate_policy_summary(
        invalid_rate
    )
except ValueError:
    pass
else:
    raise AssertionError(
        "Invalid success rate was accepted."
    )

invalid_counts = dict(trained)
invalid_counts["successes"] = 2
invalid_counts["collisions"] = 1

try:
    validate_policy_summary(
        invalid_counts
    )
except ValueError:
    pass
else:
    raise AssertionError(
        "Invalid outcome counts were accepted."
    )

try:
    evaluation_summary(
        policy_summaries={
            "unknown": trained,
        },
        seed_start=100,
    )
except ValueError:
    pass
else:
    raise AssertionError(
        "Unknown policy was accepted."
    )

different_episodes = dict(trained)
different_episodes["episodes"] = 3

try:
    evaluation_summary(
        policy_summaries={
            "trained": trained,
            "random": different_episodes,
        },
        seed_start=100,
    )
except ValueError:
    pass
else:
    raise AssertionError(
        "Mismatched episode counts were accepted."
    )

invalid_path = (
    root / "invalid.json"
)
invalid_path.parent.mkdir(
    parents=True,
    exist_ok=True,
)
invalid_path.write_text(
    json.dumps(
        {
            **values,
            "version": 999,
        }
    )
    + "\n",
    encoding="utf-8",
)

try:
    read_evaluation_summary(
        invalid_path
    )
except ValueError:
    pass
else:
    raise AssertionError(
        "Unsupported summary version was accepted."
    )

shutil.rmtree(
    root,
    ignore_errors=True,
)

print("Evaluation summary unit tests passed.")
