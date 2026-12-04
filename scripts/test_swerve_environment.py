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

import mujoco
import numpy as np


PROJECT_ROOT = Path(__file__).resolve().parent.parent

if str(PROJECT_ROOT) not in sys.path:
    sys.path.append(str(PROJECT_ROOT))

from rl_amr_sim.envs.amr_navigation_env import (
    AMRNavigationEnv,
)


env = AMRNavigationEnv()

normalized, vx, vy, wz = (
    env._action_to_velocity_command(
        np.array(
            [1.0, -1.0, 0.5],
            dtype=np.float32,
        )
    )
)

np.testing.assert_allclose(
    normalized,
    [1.0, -1.0, 0.5],
)
assert np.isclose(vx, 0.35, atol=1e-7)
assert np.isclose(vy, -0.35, atol=1e-7)
assert np.isclose(wz, 0.4, atol=1e-7)

env.reset(seed=3)

for _ in range(40):
    _, _, _, _, info = env.step(
        np.array(
            [0.0, 0.8, 0.0],
            dtype=np.float32,
        )
    )

assert info["robot_y"] > 0.20
assert abs(info["robot_x"]) < 0.10

env.reset(seed=5)

env.data.qpos[
    env.base_x_qpos_address
] = env.goal_x
env.data.qpos[
    env.base_y_qpos_address
] = env.goal_y
env.data.qpos[
    env.base_yaw_qpos_address
] = env.goal_heading

mujoco.mj_forward(
    env.model,
    env.data,
)

path_state = env.reference_path.get_tracking_state(
    env.goal_x,
    env.goal_y,
    env.goal_heading,
)

env.previous_distance_along_path = float(
    path_state["distance_along_path"]
)

_, reward, terminated, truncated, info = env.step(
    np.zeros(
        3,
        dtype=np.float32,
    )
)

assert terminated
assert not truncated
assert info["goal_reached"]
assert info["goal_bonus"] == 100.0
assert reward > 99.0

env.close()

print("Swerve action, lateral motion, and goal tests passed.")
