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

import numpy as np

from swerve_drive_amr.training.train_swerve_obstacle_curriculum_ppo import (
    create_vector_environment,
)


def reset_with_seed(seed):
    environment = (
        create_vector_environment(
            seed=seed
        )
    )

    try:
        observation = (
            environment.reset().copy()
        )
        raw_environment = (
            environment.envs[0]
            .unwrapped
        )

        contract = {
            "observation": observation,
            "scenario_type": (
                raw_environment.scenario_type
            ),
            "reference_path": (
                raw_environment
                .reference_path
                .points.copy()
            ),
            "wheel_friction_scales": (
                raw_environment
                .wheel_friction_scales
                .copy()
            ),
            "robot_y": float(
                raw_environment.data.qpos[
                    raw_environment
                    .base_y_qpos_address
                ]
            ),
            "robot_yaw": float(
                raw_environment.data.qpos[
                    raw_environment
                    .base_yaw_qpos_address
                ]
            ),
        }

        return contract
    finally:
        environment.close()


first = reset_with_seed(100)
second = reset_with_seed(100)
different = reset_with_seed(101)

np.testing.assert_array_equal(
    first["observation"],
    second["observation"],
)
np.testing.assert_array_equal(
    first["reference_path"],
    second["reference_path"],
)
np.testing.assert_array_equal(
    first["wheel_friction_scales"],
    second["wheel_friction_scales"],
)

assert (
    first["scenario_type"]
    == second["scenario_type"]
)
assert first["robot_y"] == second["robot_y"]
assert (
    first["robot_yaw"]
    == second["robot_yaw"]
)

same_different_seed_contract = (
    np.array_equal(
        first["observation"],
        different["observation"],
    )
    and np.array_equal(
        first["reference_path"],
        different["reference_path"],
    )
    and np.array_equal(
        first["wheel_friction_scales"],
        different[
            "wheel_friction_scales"
        ],
    )
    and first["scenario_type"]
    == different["scenario_type"]
    and first["robot_y"]
    == different["robot_y"]
    and first["robot_yaw"]
    == different["robot_yaw"]
)

if same_different_seed_contract:
    raise AssertionError(
        "Different seeds produced identical "
        "environment contracts."
    )

unseeded_environment = (
    create_vector_environment()
)

try:
    unseeded_observation = (
        unseeded_environment.reset()
    )

    assert (
        unseeded_observation.shape
        == (1, 51)
    )
finally:
    unseeded_environment.close()

print(
    f"seed_100_scenario="
    f"{first['scenario_type']}"
)
print(
    f"seed_101_scenario="
    f"{different['scenario_type']}"
)
print(
    "Obstacle training seed test passed."
)
