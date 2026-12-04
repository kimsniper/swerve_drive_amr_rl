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

from rl_amr_sim.envs.amr_navigation_env import (
    AMRNavigationEnv,
)


env = AMRNavigationEnv()

observation, info = env.reset(seed=7)

assert observation.shape == (15,)
assert env.observation_space.contains(observation)
assert env.action_space.shape == (3,)
assert np.all(np.isfinite(observation))

initial_distance = info["distance_to_goal"]

for _ in range(80):
    (
        observation,
        reward,
        terminated,
        truncated,
        info,
    ) = env.step(
        np.array(
            [0.6, 0.0, 0.0],
            dtype=np.float32,
        )
    )

    assert env.observation_space.contains(
        observation
    )
    assert np.isfinite(reward)

    if terminated or truncated:
        break

assert info["robot_x"] > 0.20
assert abs(info["robot_y"]) < 0.10
assert info["distance_to_goal"] < initial_distance

env.close()

print("Nominal swerve environment test passed.")
