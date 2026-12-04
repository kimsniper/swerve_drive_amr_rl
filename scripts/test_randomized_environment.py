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
from stable_baselines3.common.env_checker import (
    check_env as check_sb3_env,
)


PROJECT_ROOT = Path(__file__).resolve().parent.parent

if str(PROJECT_ROOT) not in sys.path:
    sys.path.append(str(PROJECT_ROOT))

from rl_amr_sim.envs.randomized_amr_navigation_env import (
    RandomizedAMRNavigationEnv,
)


env = RandomizedAMRNavigationEnv()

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

assert np.isclose(
    first_info["initial_lateral_offset"],
    second_info["initial_lateral_offset"],
)
assert np.isclose(
    first_info["initial_heading_offset"],
    second_info["initial_heading_offset"],
)

assert first_observation.shape == (15,)
assert env.observation_space.shape == (15,)
assert env.action_space.shape == (3,)
assert env.observation_space.contains(
    first_observation
)

print("Seed reproducibility passed.")

paths = []

for episode_index in range(10):
    observation, info = env.reset()

    path = info[
        "reference_path_points"
    ]

    paths.append(path.copy())

    lateral_offset = info[
        "initial_lateral_offset"
    ]
    heading_offset = info[
        "initial_heading_offset"
    ]

    print(
        f"episode={episode_index:02d} "
        f"lateral_offset={lateral_offset:.4f} "
        f"heading_offset={heading_offset:.4f} "
        f"path_length="
        f"{env.reference_path.total_length:.4f} "
        f"signed_path_error="
        f"{info['signed_path_error']:.4f} "
        f"heading_error="
        f"{info['heading_error']:.4f}"
    )

    print(path)

    assert observation.shape == (15,)
    assert env.observation_space.contains(
        observation
    )
    assert np.all(
        np.isfinite(observation)
    )

    assert abs(lateral_offset) <= 0.10
    assert abs(heading_offset) <= 0.25

    assert np.all(
        np.abs(path[1:-1, 1]) <= 0.35
    )
    np.testing.assert_allclose(
        path[0],
        [0.0, 0.0],
    )
    np.testing.assert_allclose(
        path[-1],
        [2.0, 0.0],
    )

    (
        next_observation,
        reward,
        terminated,
        truncated,
        step_info,
    ) = env.step(
        np.array(
            [0.0, 0.0, 0.0],
            dtype=np.float32,
        )
    )

    assert next_observation.shape == (15,)
    assert env.observation_space.contains(
        next_observation
    )
    assert np.isfinite(reward)
    assert not terminated
    assert not truncated

path_variation_detected = any(
    not np.allclose(
        paths[0],
        path,
    )
    for path in paths[1:]
)

assert path_variation_detected

print("Path variation passed.")

env.close()

check_env(
    RandomizedAMRNavigationEnv(),
    skip_render_check=True,
)

check_sb3_env(
    RandomizedAMRNavigationEnv(),
    warn=True,
)

print(
    "Gymnasium and Stable-Baselines3 "
    "randomized checks passed."
)
print(
    "Randomized swerve environment test passed."
)
