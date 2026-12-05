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

from pathlib import Path
import sys

from gymnasium.utils.env_checker import check_env
import mujoco
import numpy as np
from stable_baselines3.common.env_checker import (
    check_env as check_sb3_env,
)


PROJECT_ROOT = Path(__file__).resolve().parent.parent

if str(PROJECT_ROOT) not in sys.path:
    sys.path.append(str(PROJECT_ROOT))

from rl_amr_sim.envs.obstacle_amr_navigation_env import (
    ObstacleAMRNavigationEnv,
)


env = ObstacleAMRNavigationEnv()

observation, info = env.reset(seed=11)

assert env.model_path.name == "amr_obstacle.xml"
assert observation.shape == (51,)
assert env.observation_space.shape == (51,)
assert env.action_space.shape == (3,)
assert env.observation_space.contains(
    observation
)
assert not info["collision"]

distances = info["obstacle_distances"]

assert distances.shape == (36,)
assert np.all(np.isfinite(distances))
assert np.all(distances >= 0.0)
assert np.all(
    distances
    <= env.maximum_obstacle_distance
)

front_index = int(
    np.argmin(
        np.abs(env.obstacle_ray_angles)
    )
)

front_distance = distances[front_index]

assert np.isclose(
    front_distance,
    1.05,
    atol=1e-6,
)

non_front_distances = np.delete(
    distances,
    front_index,
)

assert np.all(
    non_front_distances
    >= front_distance
)

normalized_ranges = observation[15:]

assert normalized_ranges.shape == (36,)
assert np.all(normalized_ranges >= 0.0)
assert np.all(normalized_ranges <= 1.0)
assert np.isclose(
    normalized_ranges[front_index],
    front_distance
    / env.maximum_obstacle_distance,
    atol=1e-6,
)

print(
    "Initial front obstacle distance:",
    front_distance,
)
print(
    "Initial minimum obstacle distance:",
    info["minimum_obstacle_distance"],
)

env.data.qpos[
    env.base_x_qpos_address
] = 0.90
env.data.qpos[
    env.base_y_qpos_address
] = 0.0
env.data.qpos[
    env.base_yaw_qpos_address
] = 0.0

env.data.qvel.fill(0.0)
env.data.ctrl.fill(0.0)

mujoco.mj_forward(
    env.model,
    env.data,
)

assert env._has_obstacle_collision()

(
    robot_x,
    robot_y,
    robot_yaw,
    _,
    _,
    _,
) = env._get_robot_state()

path_state = env.reference_path.get_tracking_state(
    robot_x,
    robot_y,
    robot_yaw,
)

env.previous_distance_along_path = float(
    path_state["distance_along_path"]
)
env.previous_distance_to_goal = (
    env._get_distance_to_goal()
)
env.previous_action.fill(0.0)

(
    collision_observation,
    collision_reward,
    terminated,
    truncated,
    collision_info,
) = env.step(
    np.zeros(
        3,
        dtype=np.float32,
    )
)

assert collision_observation.shape == (51,)
assert collision_info["collision"]
assert terminated
assert not truncated
assert np.isclose(
    collision_info["collision_penalty"],
    -env.collision_penalty,
)
expected_collision_reward = (
    collision_info["path_progress_reward"]
    - collision_info["path_regression_penalty"]
    - collision_info["progress_shortfall_penalty"]
    - collision_info["path_error_penalty"]
    - collision_info["heading_error_penalty"]
    - collision_info["action_change_penalty"]
    - collision_info["time_penalty"]
    + collision_info[
        "goal_distance_progress_reward"
    ]
    + collision_info[
        "goal_heading_alignment_reward"
    ]
    + collision_info["goal_bonus"]
    + collision_info["collision_penalty"]
)

assert np.isclose(
    collision_reward,
    expected_collision_reward,
    atol=1e-6,
)
assert collision_reward < -90.0

print(
    "Collision reward:",
    collision_reward,
)
print(
    "Collision termination and penalty passed."
)

env.close()

check_env(
    ObstacleAMRNavigationEnv(),
    skip_render_check=True,
)

check_sb3_env(
    ObstacleAMRNavigationEnv(),
    warn=True,
)

print(
    "Gymnasium and Stable-Baselines3 "
    "obstacle checks passed."
)
print(
    "Static swerve obstacle environment "
    "validation passed."
)
