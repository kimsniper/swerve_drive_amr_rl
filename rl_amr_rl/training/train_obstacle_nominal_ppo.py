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

import torch

from stable_baselines3 import PPO
from stable_baselines3.common.callbacks import CheckpointCallback
from stable_baselines3.common.monitor import Monitor
from stable_baselines3.common.vec_env import DummyVecEnv
from stable_baselines3.common.vec_env import VecNormalize

PROJECT_ROOT = Path(__file__).resolve().parents[2]

if str(PROJECT_ROOT) not in sys.path:
    sys.path.append(str(PROJECT_ROOT))

from rl_amr_sim.envs.curriculum_amr_navigation_env import CurriculumAMRNavigationEnv
from rl_amr_sim.envs.obstacle_amr_navigation_env import ObstacleAMRNavigationEnv


def make_environment():

    return Monitor(
        ObstacleAMRNavigationEnv()
    )


def make_nominal_environment():

    return Monitor(
        CurriculumAMRNavigationEnv()
    )


def initialize_observation_normalization(
    vector_environment,
    normalization_path,
):

    nominal_environment = DummyVecEnv(
        [
            make_nominal_environment,
        ]
    )

    nominal_vector_environment = VecNormalize.load(
        str(normalization_path),
        nominal_environment,
    )

    vector_environment.obs_rms.mean[:7] = (
        nominal_vector_environment.obs_rms.mean[:7]
    )

    vector_environment.obs_rms.var[:7] = (
        nominal_vector_environment.obs_rms.var[:7]
    )

    vector_environment.obs_rms.mean[12:] = (
        nominal_vector_environment.obs_rms.mean[7:]
    )

    vector_environment.obs_rms.var[12:] = (
        nominal_vector_environment.obs_rms.var[7:]
    )

    vector_environment.obs_rms.count = (
        nominal_vector_environment.obs_rms.count
    )

    nominal_vector_environment.close()


def initialize_policy(
    model,
    source_model_path,
):

    source_model = PPO.load(
        str(source_model_path),
        device="cpu",
    )

    source_state = (
        source_model.policy.state_dict()
    )

    target_state = (
        model.policy.state_dict()
    )

    copied_parameters = 0
    expanded_parameters = 0

    for parameter_name in target_state:

        source_parameter = source_state.get(
            parameter_name
        )

        target_parameter = target_state[
            parameter_name
        ]

        if source_parameter is None:
            continue

        if (
            source_parameter.shape
            == target_parameter.shape
        ):

            target_state[
                parameter_name
            ] = source_parameter.clone()

            copied_parameters += 1

        elif (
            source_parameter.ndim == 2
            and target_parameter.ndim == 2
            and source_parameter.shape[0]
            == target_parameter.shape[0]
            and source_parameter.shape[1] == 9
            and target_parameter.shape[1] == 14
        ):

            expanded_parameter = (
                torch.zeros_like(
                    target_parameter
                )
            )

            expanded_parameter[
                :,
                :7,
            ] = source_parameter[
                :,
                :7,
            ]

            expanded_parameter[
                :,
                12:,
            ] = source_parameter[
                :,
                7:,
            ]

            target_state[
                parameter_name
            ] = expanded_parameter

            expanded_parameters += 1

    model.policy.load_state_dict(
        target_state
    )

    if expanded_parameters != 2:

        raise RuntimeError(
            "Expected to expand exactly two "
            "9-to-14 input layers, "
            f"expanded={expanded_parameters}"
        )

    print(
        f"copied_parameters="
        f"{copied_parameters}"
    )

    print(
        f"expanded_input_layers="
        f"{expanded_parameters}"
    )


def main():

    model_directory = (
        PROJECT_ROOT
        / "models"
        / "nominal_ppo_obstacle"
    )

    source_model_path = (
        PROJECT_ROOT
        / "models"
        / "nominal_ppo_single_caster_smooth_curriculum"
        / "nominal_ppo_single_caster_smooth_curriculum_best.zip"
    )

    source_normalization_path = (
        PROJECT_ROOT
        / "models"
        / "nominal_ppo_single_caster_smooth_curriculum"
        / "nominal_ppo_single_caster_smooth_curriculum_best_vecnormalize.pkl"
    )

    if not source_model_path.exists():

        raise FileNotFoundError(
            f"Source model not found: "
            f"{source_model_path}"
        )

    if not source_normalization_path.exists():

        raise FileNotFoundError(
            f"Source normalization not found: "
            f"{source_normalization_path}"
        )

    log_directory = (
        PROJECT_ROOT
        / "logs"
        / "nominal_ppo_obstacle"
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

    initialize_observation_normalization(
        vector_environment,
        source_normalization_path,
    )

    checkpoint_callback = CheckpointCallback(
        save_freq=10000,
        save_path=str(
            checkpoint_directory
        ),
        name_prefix="nominal_ppo_obstacle",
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

    initialize_policy(
        model,
        source_model_path,
    )

    print(
        "Starting obstacle-aware nominal PPO training"
    )

    model.learn(
        total_timesteps=200000,
        callback=checkpoint_callback,
        tb_log_name="training",
        reset_num_timesteps=True,
    )

    model_path = (
        model_directory
        / "nominal_ppo_obstacle_final"
    )

    normalization_path = (
        model_directory
        / "nominal_ppo_obstacle_vecnormalize.pkl"
    )

    model.save(
        str(model_path)
    )

    vector_environment.save(
        str(normalization_path)
    )

    print(
        "Obstacle-aware nominal PPO training complete"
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