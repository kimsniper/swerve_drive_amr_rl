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

from rl_amr_sim.envs.mapping_world_amr_navigation_env import (
    MappingWorldAMRNavigationEnv,
)


environment = MappingWorldAMRNavigationEnv()
observation, info = environment.reset(seed=42)

assert environment.model_path.name == "mapping_world.xml"
assert observation.shape == (51,)
assert environment.observation_space.shape == (51,)
assert environment.action_space.shape == (3,)
assert environment.observation_space.contains(
    observation
)
assert info["obstacle_distances"].shape == (36,)
assert not info["collision"]

distances = info[
    "obstacle_distances"
]

assert np.all(np.isfinite(distances))
assert np.all(distances >= 0.0)
assert np.all(
    distances
    <= environment.maximum_obstacle_distance
)

angles = (
    environment.obstacle_ray_angles
)


def sector_index(angle):
    wrapped_error = np.arctan2(
        np.sin(angles - angle),
        np.cos(angles - angle),
    )

    return int(
        np.argmin(
            np.abs(wrapped_error)
        )
    )


east_index = sector_index(0.0)
north_index = sector_index(
    np.pi * 0.5
)
west_index = sector_index(
    np.pi
)
south_index = sector_index(
    -np.pi * 0.5
)

assert np.isclose(
    distances[east_index],
    3.95,
    atol=1e-6,
)
assert np.isclose(
    distances[north_index],
    2.95,
    atol=1e-6,
)
assert np.isclose(
    distances[west_index],
    3.95,
    atol=1e-6,
)
assert np.isclose(
    distances[south_index],
    1.35,
    atol=1e-6,
)

print(
    "Cardinal ranges:",
    {
        "east": distances[east_index],
        "north": distances[north_index],
        "west": distances[west_index],
        "south": distances[south_index],
    },
)

cylinder_angle = np.arctan2(
    1.2,
    -1.4,
)
cylinder_index = sector_index(
    cylinder_angle
)

expected_cylinder_distance = (
    np.hypot(1.4, 1.2) - 0.35
)

assert np.isclose(
    distances[cylinder_index],
    expected_cylinder_distance,
    atol=0.08,
)

print(
    "Cylinder-sector distance:",
    distances[cylinder_index],
)

collision_cases = (
    (
        "north_wall",
        0.0,
        2.80,
    ),
    (
        "south_wall",
        0.0,
        -2.80,
    ),
    (
        "east_wall",
        3.75,
        0.0,
    ),
    (
        "west_wall",
        -3.75,
        0.0,
    ),
    (
        "box_obstacle",
        1.5,
        0.8,
    ),
    (
        "cylinder_obstacle",
        -1.4,
        1.2,
    ),
    (
        "rectangular_obstacle",
        0.0,
        -1.5,
    ),
)

for name, robot_x, robot_y in (
    collision_cases
):
    environment.reset(seed=42)

    environment.data.qpos[
        environment.base_x_qpos_address
    ] = robot_x
    environment.data.qpos[
        environment.base_y_qpos_address
    ] = robot_y
    environment.data.qpos[
        environment.base_yaw_qpos_address
    ] = 0.0

    environment.data.qvel.fill(0.0)
    environment.data.ctrl.fill(0.0)

    mujoco.mj_forward(
        environment.model,
        environment.data,
    )

    assert environment._has_collision(), (
        name
    )

    print(
        "Collision detected:",
        name,
    )

environment.close()

check_env(
    MappingWorldAMRNavigationEnv(),
    skip_render_check=True,
)

check_sb3_env(
    MappingWorldAMRNavigationEnv(),
    warn=True,
)

print(
    "Mapping-world sensing, collision, "
    "Gymnasium, and SB3 validation passed."
)
