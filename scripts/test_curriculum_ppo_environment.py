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
from stable_baselines3 import PPO
from stable_baselines3.common.env_checker import (
    check_env as check_sb3_env,
)


PROJECT_ROOT = Path(__file__).resolve().parent.parent

if str(PROJECT_ROOT) not in sys.path:
    sys.path.append(str(PROJECT_ROOT))

from rl_amr_sim.envs.curriculum_amr_navigation_env import (
    CurriculumAMRNavigationEnv,
)


env = CurriculumAMRNavigationEnv()

observation, info = env.reset(
    seed=0
)

assert observation.shape == (15,)
assert env.observation_space.shape == (15,)
assert env.action_space.shape == (3,)
assert env.observation_space.contains(
    observation
)

check_env(
    env,
    skip_render_check=True,
)

env.close()

env = CurriculumAMRNavigationEnv()

check_sb3_env(
    env,
    warn=True,
)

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

observation, info = env.reset(
    seed=0
)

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

assert next_observation.shape == (15,)
assert env.observation_space.contains(
    next_observation
)

env.close()

print(
    "Curriculum swerve PPO validation passed."
)
