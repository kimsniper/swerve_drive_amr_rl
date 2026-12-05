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
import shutil
import sys

import numpy as np
from stable_baselines3 import PPO
from stable_baselines3.common.vec_env import (
    VecNormalize,
)


PROJECT_ROOT = Path(__file__).resolve().parent.parent

if str(PROJECT_ROOT) not in sys.path:
    sys.path.append(str(PROJECT_ROOT))

from swerve_drive_amr.training.train_swerve_obstacle_curriculum_ppo import (
    create_model,
    create_vector_environment,
)


OUTPUT_ROOT = Path(
    "/tmp/swerve_drive_amr_rl_training_unit"
)

if OUTPUT_ROOT.exists():
    shutil.rmtree(OUTPUT_ROOT)

OUTPUT_ROOT.mkdir(
    parents=True,
    exist_ok=True,
)

vector_environment = create_vector_environment()

assert vector_environment.norm_obs
assert vector_environment.norm_reward
assert vector_environment.obs_rms.mean.shape == (51,)
assert vector_environment.obs_rms.var.shape == (51,)

initial_count = float(
    vector_environment.obs_rms.count
)

np.testing.assert_allclose(
    vector_environment.obs_rms.mean,
    np.zeros(51, dtype=np.float64),
    atol=1e-12,
)
np.testing.assert_allclose(
    vector_environment.obs_rms.var,
    np.ones(51, dtype=np.float64),
    atol=1e-12,
)

observation = vector_environment.reset()

assert observation.shape == (1, 51)
assert vector_environment.action_space.shape == (3,)
assert np.all(np.isfinite(observation))

assert vector_environment.obs_rms.mean.shape == (51,)
assert vector_environment.obs_rms.var.shape == (51,)
assert np.all(
    np.isfinite(
        vector_environment.obs_rms.mean
    )
)
assert np.all(
    np.isfinite(
        vector_environment.obs_rms.var
    )
)
assert np.all(
    vector_environment.obs_rms.var > 0.0
)
assert (
    float(vector_environment.obs_rms.count)
    > initial_count
)

model = create_model(
    vector_environment=vector_environment,
    tensorboard_log=OUTPUT_ROOT / "logs",
    seed=0,
    device="cpu",
)

assert model.observation_space.shape == (51,)
assert model.action_space.shape == (3,)

model.learn(
    total_timesteps=128
)

model_path = OUTPUT_ROOT / "model"
normalization_path = (
    OUTPUT_ROOT / "vecnormalize.pkl"
)

model.save(str(model_path))
vector_environment.save(
    str(normalization_path)
)

assert (
    OUTPUT_ROOT / "model.zip"
).is_file()
assert normalization_path.is_file()

vector_environment.close()

evaluation_environment = (
    create_vector_environment()
)

evaluation_environment = VecNormalize.load(
    str(normalization_path),
    evaluation_environment.venv,
)

evaluation_environment.training = False
evaluation_environment.norm_reward = False

loaded_model = PPO.load(
    str(model_path),
    env=evaluation_environment,
    device="cpu",
)

observation = evaluation_environment.reset()

action, _ = loaded_model.predict(
    observation,
    deterministic=True,
)

assert action.shape == (1, 3)
assert np.all(np.isfinite(action))

(
    next_observation,
    reward,
    done,
    info,
) = evaluation_environment.step(action)

assert next_observation.shape == (1, 51)
assert np.all(np.isfinite(next_observation))
assert np.all(np.isfinite(reward))
assert done.shape == (1,)

evaluation_environment.close()

shutil.rmtree(OUTPUT_ROOT)

print(
    "Fresh 51-dimensional normalization passed."
)
print(
    "Three-dimensional PPO action passed."
)
print(
    "Model and normalization save/load passed."
)
print(
    "Swerve training pipeline validation passed."
)
