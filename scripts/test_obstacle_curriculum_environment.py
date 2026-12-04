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
import numpy as np
from stable_baselines3 import PPO
from stable_baselines3.common.env_checker import (
    check_env as check_sb3_env,
)


PROJECT_ROOT = Path(__file__).resolve().parent.parent

if str(PROJECT_ROOT) not in sys.path:
    sys.path.append(str(PROJECT_ROOT))

from rl_amr_sim.envs.obstacle_curriculum_amr_navigation_env import (
    ObstacleCurriculumAMRNavigationEnv,
)


env = ObstacleCurriculumAMRNavigationEnv()

first_observation, first_info = env.reset(
    seed=0
)
second_observation, second_info = env.reset(
    seed=0
)

np.testing.assert_allclose(
    first_observation,
    second_observation,
)
np.testing.assert_allclose(
    first_info["reference_path_points"],
    second_info["reference_path_points"],
)
np.testing.assert_allclose(
    first_info["obstacle_distances"],
    second_info["obstacle_distances"],
)

assert (
    first_info["scenario_type"]
    == second_info["scenario_type"]
)
assert np.isclose(
    first_info["initial_lateral_offset"],
    second_info["initial_lateral_offset"],
)
assert np.isclose(
    first_info["initial_heading_offset"],
    second_info["initial_heading_offset"],
)

assert first_observation.shape == (51,)
assert env.observation_space.shape == (51,)
assert env.action_space.shape == (3,)
assert env.observation_space.contains(
    first_observation
)
assert first_info["obstacle_distances"].shape == (36,)
assert not first_info["collision"]

print("Seed reproducibility passed.")
print("Bounded obstacle curriculum interface passed.")

scenario_counts = {
    scenario_type: 0
    for scenario_type in env.SCENARIO_TYPES
}

for seed in range(100):
    observation, info = env.reset(
        seed=seed
    )

    scenario_type = info["scenario_type"]
    path = info["reference_path_points"]
    distances = info["obstacle_distances"]

    scenario_counts[scenario_type] += 1

    assert observation.shape == (51,)
    assert env.observation_space.contains(
        observation
    )
    assert np.all(np.isfinite(observation))

    assert distances.shape == (36,)
    assert np.all(np.isfinite(distances))
    assert np.all(distances >= 0.0)
    assert np.all(
        distances
        <= env.maximum_obstacle_distance
    )

    assert np.all(observation[15:] >= 0.0)
    assert np.all(observation[15:] <= 1.0)

    assert (
        abs(info["initial_lateral_offset"])
        <= env.maximum_lateral_offset
    )
    assert (
        abs(info["initial_heading_offset"])
        <= env.maximum_heading_offset
    )

    np.testing.assert_allclose(
        path[0],
        [0.0, 0.0],
    )
    np.testing.assert_allclose(
        path[-1],
        [2.0, 0.0],
    )

    assert np.all(
        np.abs(path[1:-1, 1])
        <= env.maximum_path_y + 1e-12
    )

    (
        next_observation,
        reward,
        terminated,
        truncated,
        step_info,
    ) = env.step(
        np.array(
            [0.10, 0.05, 0.02],
            dtype=np.float32,
        )
    )

    assert next_observation.shape == (51,)
    assert env.observation_space.contains(
        next_observation
    )
    assert np.isfinite(reward)
    assert step_info[
        "obstacle_distances"
    ].shape == (36,)

    if terminated or truncated:
        assert step_info["collision"]

print("Scenario counts:", scenario_counts)

for scenario_type in env.SCENARIO_TYPES:
    assert scenario_counts[
        scenario_type
    ] > 0

env.close()

check_env(
    ObstacleCurriculumAMRNavigationEnv(),
    skip_render_check=True,
)

check_sb3_env(
    ObstacleCurriculumAMRNavigationEnv(),
    warn=True,
)

env = ObstacleCurriculumAMRNavigationEnv()

model = PPO(
    policy="MlpPolicy",
    env=env,
    n_steps=64,
    batch_size=32,
    learning_rate=3e-4,
    gamma=0.99,
    verbose=0,
    seed=0,
    device="cpu",
)

model.learn(
    total_timesteps=128
)

observation, info = env.reset(seed=0)

action, _ = model.predict(
    observation,
    deterministic=True,
)

assert action.shape == (3,)
assert env.action_space.contains(action)

(
    next_observation,
    reward,
    terminated,
    truncated,
    step_info,
) = env.step(action)

assert next_observation.shape == (51,)
assert env.observation_space.contains(
    next_observation
)
assert np.isfinite(reward)

env.close()

print(
    "Obstacle curriculum Gymnasium, SB3, "
    "and PPO validation passed."
)


horizon_environment = (
    ObstacleCurriculumAMRNavigationEnv()
)

try:
    assert (
        horizon_environment.max_episode_steps
        == 1600
    )

    horizon_environment.reset(seed=7)

    terminated = False
    truncated = False

    for step_index in range(1599):
        (
            observation,
            reward,
            terminated,
            truncated,
            info,
        ) = horizon_environment.step(
            np.zeros(3, dtype=np.float32)
        )

        assert not terminated
        assert not truncated

    (
        observation,
        reward,
        terminated,
        truncated,
        info,
    ) = horizon_environment.step(
        np.zeros(3, dtype=np.float32)
    )

    assert not terminated
    assert truncated

    print(
        "Default 1600-step curriculum horizon passed."
    )
finally:
    horizon_environment.close()


custom_horizon_environment = (
    ObstacleCurriculumAMRNavigationEnv(
        max_episode_steps=12,
    )
)

try:
    custom_horizon_environment.reset(seed=7)

    terminated = False
    truncated = False

    for step_index in range(11):
        (
            observation,
            reward,
            terminated,
            truncated,
            info,
        ) = custom_horizon_environment.step(
            np.zeros(3, dtype=np.float32)
        )

        assert not terminated
        assert not truncated

    (
        observation,
        reward,
        terminated,
        truncated,
        info,
    ) = custom_horizon_environment.step(
        np.zeros(3, dtype=np.float32)
    )

    assert not terminated
    assert truncated

    print("Custom curriculum horizon passed.")
finally:
    custom_horizon_environment.close()


for invalid_horizon in (
    0,
    -1,
):
    try:
        ObstacleCurriculumAMRNavigationEnv(
            max_episode_steps=invalid_horizon,
        )
    except ValueError as error:
        assert str(error) == (
            "max_episode_steps must be greater "
            "than zero"
        )
    else:
        raise AssertionError(
            "Invalid max_episode_steps accepted: "
            f"{invalid_horizon}"
        )

print("Invalid curriculum horizon validation passed.")
