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

import sys
from pathlib import Path

from stable_baselines3 import PPO
from stable_baselines3.common.callbacks import CheckpointCallback
from stable_baselines3.common.monitor import Monitor
from stable_baselines3.common.vec_env import DummyVecEnv
from stable_baselines3.common.vec_env import VecNormalize

PROJECT_ROOT = Path(__file__).resolve().parents[2]

if str(PROJECT_ROOT) not in sys.path:
    sys.path.append(str(PROJECT_ROOT))

from rl_amr_sim.envs.curriculum_amr_navigation_env import CurriculumAMRNavigationEnv


def make_environment():

    return Monitor(
        CurriculumAMRNavigationEnv()
    )


def main():

    model_directory = (
        PROJECT_ROOT
        / "models"
        / "nominal_ppo_single_caster_smooth_curriculum"
    )

    log_directory = (
        PROJECT_ROOT
        / "logs"
        / "nominal_ppo_single_caster_smooth_curriculum"
    )

    checkpoint_directory = (
        model_directory
        / "checkpoints"
    )

    model_directory.mkdir(
        parents=True,
        exist_ok=True,
    )

    log_directory.mkdir(
        parents=True,
        exist_ok=True,
    )

    checkpoint_directory.mkdir(
        parents=True,
        exist_ok=True,
    )

    vector_environment = DummyVecEnv(
        [
            make_environment,
        ]
    )

    vector_environment = VecNormalize(
        vector_environment,
        norm_obs=True,
        norm_reward=False,
        clip_obs=10.0,
        gamma=0.99,
    )

    checkpoint_callback = CheckpointCallback(
        save_freq=10000,
        save_path=str(
            checkpoint_directory
        ),
        name_prefix="nominal_ppo_single_caster_smooth_curriculum",
        save_replay_buffer=False,
        save_vecnormalize=True,
    )

    model = PPO(
        policy="MlpPolicy",
        env=vector_environment,
        learning_rate=2e-4,
        n_steps=2048,
        batch_size=64,
        n_epochs=10,
        gamma=0.99,
        gae_lambda=0.95,
        clip_range=0.2,
        ent_coef=0.0,
        vf_coef=0.5,
        max_grad_norm=0.5,
        policy_kwargs={
            "net_arch": [
                64,
                64,
            ],
        },
        tensorboard_log=str(
            log_directory
        ),
        verbose=1,
        seed=0,
        device="cpu",
    )

    print(
        "Starting smooth curriculum nominal PPO training"
    )

    model.learn(
        total_timesteps=200000,
        callback=checkpoint_callback,
        tb_log_name="training",
        reset_num_timesteps=True,
    )

    model_path = (
        model_directory
        / "nominal_ppo_single_caster_smooth_curriculum_final"
    )

    normalization_path = (
        model_directory
        / "nominal_ppo_single_caster_smooth_curriculum_vecnormalize.pkl"
    )

    model.save(
        str(model_path)
    )

    vector_environment.save(
        str(normalization_path)
    )

    print(
        "Smooth curriculum nominal PPO training complete"
    )

    print(
        f"model_path={model_path}.zip"
    )

    print(
        f"normalization_path="
        f"{normalization_path}"
    )

    vector_environment.close()


if __name__ == "__main__":
    main()