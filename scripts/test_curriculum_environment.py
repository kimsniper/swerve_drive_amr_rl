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

import numpy as np


PROJECT_ROOT = Path(__file__).resolve().parent.parent

if str(PROJECT_ROOT) not in sys.path:
    sys.path.append(str(PROJECT_ROOT))

from rl_amr_sim.envs.curriculum_amr_navigation_env import (
    CurriculumAMRNavigationEnv,
)


env = CurriculumAMRNavigationEnv()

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

assert env.observation_space.shape == (15,)
assert env.action_space.shape == (3,)
assert first_observation.shape == (15,)
assert env.observation_space.contains(
    first_observation
)

print("Seed reproducibility passed.")
print("Bounded swerve interface passed.")

scenario_counts = {
    scenario_type: 0
    for scenario_type in env.SCENARIO_TYPES
}

for seed in range(100):
    observation, info = env.reset(
        seed=seed
    )

    scenario_type = info[
        "scenario_type"
    ]
    path = info[
        "reference_path_points"
    ]

    scenario_counts[
        scenario_type
    ] += 1

    initial_lateral_offset = info[
        "initial_lateral_offset"
    ]
    initial_heading_offset = info[
        "initial_heading_offset"
    ]

    print(
        f"seed={seed:03d} "
        f"scenario={scenario_type} "
        f"lateral_offset="
        f"{initial_lateral_offset:.4f} "
        f"heading_offset="
        f"{initial_heading_offset:.4f} "
        f"signed_path_error="
        f"{info['signed_path_error']:.4f} "
        f"heading_error="
        f"{info['heading_error']:.4f} "
        f"path_length="
        f"{env.reference_path.total_length:.4f}"
    )

    assert scenario_type in scenario_counts
    assert observation.shape == (15,)
    assert env.observation_space.contains(
        observation
    )
    assert np.all(
        np.isfinite(observation)
    )

    assert (
        abs(initial_lateral_offset)
        <= env.maximum_lateral_offset
    )
    assert (
        abs(initial_heading_offset)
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

    if scenario_type == "straight":
        np.testing.assert_allclose(
            path[:, 1],
            0.0,
        )

    elif scenario_type == "single_turn":
        interior_y = path[1:-1, 1]

        assert np.all(
            interior_y >= 0.0
        ) or np.all(
            interior_y <= 0.0
        )

    elif scenario_type == "s_curve":
        interior_y = path[1:-1, 1]

        assert np.any(
            interior_y > 0.0
        )
        assert np.any(
            interior_y < 0.0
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

    assert next_observation.shape == (15,)
    assert env.observation_space.contains(
        next_observation
    )
    assert np.isfinite(reward)
    assert not terminated
    assert not truncated

print("\nScenario counts")

for (
    scenario_type,
    scenario_count,
) in scenario_counts.items():
    print(
        f"{scenario_type}={scenario_count}"
    )

    assert scenario_count > 0

env.close()

print("Scenario coverage passed.")
print(
    "Curriculum swerve environment test passed."
)
