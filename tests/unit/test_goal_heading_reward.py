# Copyright 2026 Mezael Docoy
#
# Licensed under the Apache License, Version 2.0.

import numpy as np

from swerve_drive_amr.rewards.navigation import (
    NavigationReward,
)


reward_model = NavigationReward()
zero_action = np.zeros(
    3,
    dtype=np.float32,
)


def reward_at(
    distance,
    heading_error,
):
    return reward_model.compute(
        path_progress=0.0,
        path_error=0.01,
        heading_error=0.01,
        action=zero_action,
        previous_action=zero_action,
        goal_reached=(
            distance < 0.25
            and abs(heading_error) < 0.25
        ),
        goal_distance_progress=0.0,
        distance_to_goal=distance,
        goal_heading_error=heading_error,
    )


aligned_reward, aligned = reward_at(
    distance=0.01,
    heading_error=0.0,
)
misaligned_reward, misaligned = reward_at(
    distance=0.01,
    heading_error=1.43,
)

assert (
    aligned[
        "goal_heading_error_penalty"
    ]
    == 0.0
)
assert (
    misaligned[
        "goal_heading_error_penalty"
    ]
    > 0.6
)
assert misaligned_reward < -0.6
assert aligned_reward > 100.0
assert aligned_reward > misaligned_reward

far_reward, far = reward_at(
    distance=0.70,
    heading_error=1.43,
)

assert (
    far[
        "goal_heading_error_penalty"
    ]
    == 0.0
)

medium_reward, medium = reward_at(
    distance=0.35,
    heading_error=1.43,
)

assert (
    0.0
    < medium[
        "goal_heading_error_penalty"
    ]
    < misaligned[
        "goal_heading_error_penalty"
    ]
)
assert medium_reward < far_reward

for invalid_weight in (
    -0.1,
    -1.0,
):
    try:
        NavigationReward(
            goal_heading_error_weight=(
                invalid_weight
            )
        )
    except ValueError as error:
        assert str(error) == (
            "goal_heading_error_weight must be "
            "non-negative"
        )
    else:
        raise AssertionError(
            "Invalid goal heading error weight "
            f"accepted: {invalid_weight}"
        )

disabled = NavigationReward(
    goal_heading_error_weight=0.0
)

_, disabled_components = disabled.compute(
    path_progress=0.0,
    path_error=0.0,
    heading_error=0.0,
    action=zero_action,
    previous_action=zero_action,
    goal_reached=False,
    distance_to_goal=0.01,
    goal_heading_error=1.43,
)

assert (
    disabled_components[
        "goal_heading_error_penalty"
    ]
    == 0.0
)

print("Final heading reward unit tests passed.")
