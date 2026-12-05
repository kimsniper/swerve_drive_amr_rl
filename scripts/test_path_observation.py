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

from swerve_drive_amr.environments.base import (
    AMRNavigationEnv,
)


env = AMRNavigationEnv(
    reference_path=[
        [0.0, 0.0],
        [1.0, 0.0],
        [1.0, 1.0],
    ],
)

observation, info = env.reset(seed=11)

assert observation.shape == (15,)
assert env.observation_space.contains(observation)

assert 0.20 < observation[0] < 0.30
assert abs(observation[1]) < 1e-6
assert observation[4] == 0.0
assert observation[5] == 1.0
assert observation[6] == 0.0
assert observation[7] == 0.0
assert observation[8] == 0.0
assert observation[9] == 0.0
assert observation[10] == 0.0
assert observation[11] == 0.0
assert observation[12] == 0.0
assert observation[13] > 0.0
assert observation[14] == 0.0

for _ in range(20):
    observation, _, _, _, info = env.step(
        np.array(
            [0.4, 0.2, 0.0],
            dtype=np.float32,
        )
    )

assert env.observation_space.contains(observation)
assert info["body_velocity_x"] > 0.0
assert info["body_velocity_y"] > 0.0
assert observation[9] == np.float32(0.4)
assert observation[10] == np.float32(0.2)
assert observation[11] == np.float32(0.0)

env.close()

print("Bounded swerve path observation test passed.")
