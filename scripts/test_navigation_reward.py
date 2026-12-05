# Copyright 2026 Mezael Docoy
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     https://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

import sys
from pathlib import Path

import mujoco
import numpy as np

PROJECT_ROOT = Path(__file__).resolve().parent.parent

if str(PROJECT_ROOT) not in sys.path:
    sys.path.append(str(PROJECT_ROOT))

from rl_amr_sim.envs.amr_navigation_env import AMRNavigationEnv


def print_step(
    phase,
    step_index,
    reward,
    info,
):

    print(
        f"{phase} "
        f"step={step_index:03d} "
        f"path_progress={info['path_progress']:.4f} "
        f"path_error={info['path_error']:.4f} "
        f"heading_error={info['heading_error']:.4f} "
        f"progress_reward={info['path_progress_reward']:.4f} "
        f"path_penalty={info['path_error_penalty']:.4f} "
        f"heading_penalty={info['heading_error_penalty']:.4f} "
        f"action_penalty={info['action_change_penalty']:.4f} "
        f"time_penalty={info['time_penalty']:.4f} "
        f"goal_bonus={info['goal_bonus']:.4f} "
        f"total_reward={reward:.4f}"
    )


def run_phase(
    env,
    phase,
    action,
    steps,
):

    print(f"\n{phase}")
    print(f"action={action}")

    for step_index in range(steps):

        (
            observation,
            reward,
            terminated,
            truncated,
            info,
        ) = env.step(action)

        print_step(
            phase,
            step_index,
            reward,
            info,
        )

        if terminated:
            print("Goal reached")
            return True

        if truncated:
            print("Episode truncated")
            return True

    return False


def test_path_error_penalty(env):

    observation, info = env.reset()

    env.data.qpos[
        env.base_y_qpos_address
    ] = 0.10

    mujoco.mj_forward(
        env.model,
        env.data,
    )

    (
        observation,
        reward,
        terminated,
        truncated,
        info,
    ) = env.step(
        [0.0, 0.0, 0.0]
    )

    print("\nPath-error penalty test")
    print("robot_y=0.10")

    print_step(
        "Path-error penalty test",
        0,
        reward,
        info,
    )

    assert not terminated
    assert not truncated

    assert abs(
        info["path_error"]
        - 0.10
    ) < 0.001

    assert abs(
        info["path_error_penalty"]
        - 0.10
    ) < 0.001

    assert abs(
        reward
        - (
            -info["path_error_penalty"]
            - info["heading_error_penalty"]
            - info["action_change_penalty"]
            - info["time_penalty"]
            + info["path_progress_reward"]
            - info["path_regression_penalty"]
            - info["progress_shortfall_penalty"]
            + info[
                "goal_distance_progress_reward"
            ]
            + info[
                "goal_heading_alignment_reward"
            ]
        )
    ) < 0.0001

    print("Path-error penalty test passed")


def test_lateral_action_change_penalty(env):

    env.reset()

    _, _, _, _, first_info = env.step(
        [0.0, 0.0, 0.0]
    )

    _, _, _, _, second_info = env.step(
        [0.0, 0.5, 0.0]
    )

    expected_penalty = (
        env.navigation_reward.action_change_weight
        * 0.25
    )

    assert abs(
        first_info["action_change_penalty"]
    ) < 1e-9

    assert abs(
        second_info["action_change_penalty"]
        - expected_penalty
    ) < 1e-7

    assert env.previous_action.shape == (3,)

    print("\nLateral action-change penalty test")
    print(
        "expected_penalty="
        f"{expected_penalty:.6f}"
    )
    print(
        "measured_penalty="
        f"{second_info['action_change_penalty']:.6f}"
    )
    print(
        "Lateral action-change penalty test passed"
    )



def test_goal_bonus(env):

    observation, info = env.reset()

    env.data.qpos[
        env.base_x_qpos_address
    ] = 1.95

    mujoco.mj_forward(
        env.model,
        env.data,
    )

    (
        robot_x,
        robot_y,
        robot_yaw,
        _,
        _,
        _,
    ) = env._get_robot_state()

    path_state = (
        env.reference_path.get_tracking_state(
            robot_x,
            robot_y,
            robot_yaw,
        )
    )

    env.previous_distance_along_path = (
        path_state["distance_along_path"]
    )

    env.previous_distance_to_goal = (
        env._get_distance_to_goal()
    )

    (
        observation,
        reward,
        terminated,
        truncated,
        info,
    ) = env.step(
        [0.0, 0.0, 0.0]
    )

    print("\nGoal-bonus test")
    print("robot_x=1.95")

    print_step(
        "Goal-bonus test",
        0,
        reward,
        info,
    )

    assert terminated
    assert not truncated

    assert (
        info["distance_to_goal"]
        < env.goal_threshold
    )

    assert abs(
        info["goal_bonus"]
        - 100.0
    ) < 0.0001

    assert reward > 99.0

    print("Goal-bonus test passed")



def test_goal_distance_progress_reward(env):

    env.reset()

    env.previous_distance_to_goal = 1.00

    reward, components = (
        env.navigation_reward.compute(
            path_progress=0.0,
            path_error=0.0,
            heading_error=0.0,
            action=np.zeros(
                3,
                dtype=np.float32,
            ),
            previous_action=np.zeros(
                3,
                dtype=np.float32,
            ),
            goal_reached=False,
            goal_distance_progress=0.10,
            distance_to_goal=0.90,
            goal_heading_error=0.0,
        )
    )

    expected = (
        env.navigation_reward
        .goal_distance_progress_weight
        * 0.10
    )

    assert abs(
        components[
            "goal_distance_progress_reward"
        ]
        - expected
    ) < 1e-9

    assert (
        components[
            "goal_heading_alignment_reward"
        ]
        == 0.0
    )

    expected_shortfall = (
        env.navigation_reward
        .progress_shortfall_weight
        * env.navigation_reward
        .minimum_path_progress
    )

    assert abs(
        components[
            "progress_shortfall_penalty"
        ]
        - expected_shortfall
    ) < 1e-9

    assert abs(
        reward
        - (
            expected
            - expected_shortfall
            - env.navigation_reward.time_penalty
        )
    ) < 1e-9

    print(
        "Goal-distance progress reward test passed"
    )


def test_goal_distance_regression_penalty(env):

    reward, components = (
        env.navigation_reward.compute(
            path_progress=0.0,
            path_error=0.0,
            heading_error=0.0,
            action=np.zeros(
                3,
                dtype=np.float32,
            ),
            previous_action=np.zeros(
                3,
                dtype=np.float32,
            ),
            goal_reached=False,
            goal_distance_progress=-0.10,
            distance_to_goal=0.90,
            goal_heading_error=0.0,
        )
    )

    expected = (
        -env.navigation_reward
        .goal_distance_progress_weight
        * 0.10
    )

    assert abs(
        components[
            "goal_distance_progress_reward"
        ]
        - expected
    ) < 1e-9

    assert reward < 0.0

    print(
        "Goal-distance regression penalty test passed"
    )


def test_near_goal_heading_alignment_reward(env):

    reward_aligned, aligned = (
        env.navigation_reward.compute(
            path_progress=0.0,
            path_error=0.0,
            heading_error=0.0,
            action=np.zeros(
                3,
                dtype=np.float32,
            ),
            previous_action=np.zeros(
                3,
                dtype=np.float32,
            ),
            goal_reached=False,
            goal_distance_progress=0.0,
            distance_to_goal=0.35,
            goal_heading_error=0.0,
        )
    )

    reward_misaligned, misaligned = (
        env.navigation_reward.compute(
            path_progress=0.0,
            path_error=0.0,
            heading_error=0.0,
            action=np.zeros(
                3,
                dtype=np.float32,
            ),
            previous_action=np.zeros(
                3,
                dtype=np.float32,
            ),
            goal_reached=False,
            goal_distance_progress=0.0,
            distance_to_goal=0.35,
            goal_heading_error=np.pi,
        )
    )

    expected_aligned = (
        env.navigation_reward
        .goal_heading_alignment_weight
        * 0.5
    )

    assert abs(
        aligned[
            "goal_heading_alignment_reward"
        ]
        - expected_aligned
    ) < 1e-9

    assert abs(
        misaligned[
            "goal_heading_alignment_reward"
        ]
    ) < 1e-9

    assert reward_aligned > reward_misaligned

    print(
        "Near-goal heading-alignment reward "
        "test passed"
    )


def test_far_goal_alignment_is_inactive(env):

    reward, components = (
        env.navigation_reward.compute(
            path_progress=0.0,
            path_error=0.0,
            heading_error=0.0,
            action=np.zeros(
                3,
                dtype=np.float32,
            ),
            previous_action=np.zeros(
                3,
                dtype=np.float32,
            ),
            goal_reached=False,
            goal_distance_progress=0.0,
            distance_to_goal=0.70,
            goal_heading_error=0.0,
        )
    )

    assert (
        components[
            "goal_heading_alignment_reward"
        ]
        == 0.0
    )

    expected_shortfall = (
        env.navigation_reward
        .progress_shortfall_weight
        * env.navigation_reward
        .minimum_path_progress
    )

    assert abs(
        components[
            "progress_shortfall_penalty"
        ]
        - expected_shortfall
    ) < 1e-9

    assert abs(
        reward
        + env.navigation_reward.time_penalty
        + expected_shortfall
    ) < 1e-9

    print(
        "Far-goal alignment inactivity test passed"
    )


def test_goal_alignment_distance_validation():

    from rl_amr_rl.rewards.navigation_reward import (
        NavigationReward,
    )

    for invalid_distance in (
        0.0,
        -0.1,
    ):
        try:
            NavigationReward(
                goal_alignment_distance=(
                    invalid_distance
                ),
            )
        except ValueError as error:
            assert str(error) == (
                "goal_alignment_distance must be "
                "greater than zero"
            )
        else:
            raise AssertionError(
                "Invalid goal_alignment_distance "
                f"accepted: {invalid_distance}"
            )

    print(
        "Goal-alignment distance validation passed"
    )


def test_path_regression_penalty(env):

    reward, components = (
        env.navigation_reward.compute(
            path_progress=-0.01,
            path_error=0.0,
            heading_error=0.0,
            action=np.zeros(
                3,
                dtype=np.float32,
            ),
            previous_action=np.zeros(
                3,
                dtype=np.float32,
            ),
            goal_reached=False,
            goal_distance_progress=0.0,
            distance_to_goal=1.0,
            goal_heading_error=0.0,
        )
    )

    expected_regression = (
        env.navigation_reward
        .path_regression_weight
        * 0.01
    )
    expected_shortfall = (
        env.navigation_reward
        .progress_shortfall_weight
        * (
            env.navigation_reward
            .minimum_path_progress
            + 0.01
        )
    )

    assert (
        components["path_progress_reward"]
        == 0.0
    )
    assert abs(
        components["path_regression_penalty"]
        - expected_regression
    ) < 1e-9
    assert abs(
        components[
            "progress_shortfall_penalty"
        ]
        - expected_shortfall
    ) < 1e-9
    assert reward < 0.0

    print("Path-regression penalty test passed")


def test_progress_shortfall_penalty(env):

    zero_reward, zero_components = (
        env.navigation_reward.compute(
            path_progress=0.0,
            path_error=0.0,
            heading_error=0.0,
            action=np.zeros(
                3,
                dtype=np.float32,
            ),
            previous_action=np.zeros(
                3,
                dtype=np.float32,
            ),
            goal_reached=False,
            goal_distance_progress=0.0,
            distance_to_goal=1.0,
            goal_heading_error=0.0,
        )
    )

    useful_reward, useful_components = (
        env.navigation_reward.compute(
            path_progress=0.002,
            path_error=0.0,
            heading_error=0.0,
            action=np.zeros(
                3,
                dtype=np.float32,
            ),
            previous_action=np.zeros(
                3,
                dtype=np.float32,
            ),
            goal_reached=False,
            goal_distance_progress=0.002,
            distance_to_goal=1.0,
            goal_heading_error=0.0,
        )
    )

    expected_zero_shortfall = (
        env.navigation_reward
        .progress_shortfall_weight
        * env.navigation_reward
        .minimum_path_progress
    )

    assert abs(
        zero_components[
            "progress_shortfall_penalty"
        ]
        - expected_zero_shortfall
    ) < 1e-9
    assert (
        useful_components[
            "progress_shortfall_penalty"
        ]
        == 0.0
    )
    assert useful_reward > zero_reward

    print("Progress-shortfall penalty test passed")


def test_reward_candidate_defaults(env):

    reward_model = env.navigation_reward

    assert reward_model.path_progress_weight == 30.0
    assert reward_model.path_regression_weight == 30.0
    assert reward_model.minimum_path_progress == 0.001
    assert reward_model.progress_shortfall_weight == 0.1
    assert reward_model.time_penalty == 0.01
    assert (
        reward_model.goal_distance_progress_weight
        == 10.0
    )

    print("Measured reward defaults test passed")

def main():

    env = AMRNavigationEnv()

    observation, info = env.reset()

    print("Initial observation:")
    print(observation)

    episode_done = run_phase(
        env,
        "Aligned forward motion",
        [0.5, 0.0, 0.0],
        25,
    )

    if not episode_done:
        run_phase(
            env,
            "Rotation away from path",
            [0.0, 0.0, 0.5],
            25,
        )

    test_path_error_penalty(
        env
    )

    test_lateral_action_change_penalty(
        env
    )

    test_goal_bonus(
        env
    )

    test_goal_distance_progress_reward(
        env
    )

    test_goal_distance_regression_penalty(
        env
    )

    test_near_goal_heading_alignment_reward(
        env
    )

    test_far_goal_alignment_is_inactive(
        env
    )

    test_goal_alignment_distance_validation()

    test_path_regression_penalty(
        env
    )

    test_progress_shortfall_penalty(
        env
    )

    test_reward_candidate_defaults(
        env
    )

    env.close()


if __name__ == "__main__":
    main()