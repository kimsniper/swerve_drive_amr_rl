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

"""Shared execution path for named PPO training profiles."""

from pathlib import Path

from stable_baselines3 import PPO
from stable_baselines3.common.callbacks import (
    CheckpointCallback,
)
from stable_baselines3.common.monitor import Monitor
from stable_baselines3.common.vec_env import (
    DummyVecEnv,
    VecNormalize,
)

from swerve_drive_amr.training.profiles import (
    TrainingProfile,
    get_training_profile,
)


PROJECT_ROOT = Path(
    __file__
).resolve().parents[3]


def make_environment(profile):
    """Create one monitored profile environment."""

    if not isinstance(
        profile,
        TrainingProfile,
    ):
        raise TypeError(
            "profile must be a TrainingProfile."
        )

    return Monitor(
        profile.environment_class()
    )


def create_vector_environment(profile):
    """Create the normalized vector environment."""

    vector_environment = DummyVecEnv(
        [
            lambda: make_environment(
                profile
            ),
        ]
    )

    return VecNormalize(
        vector_environment,
        norm_obs=profile.norm_observation,
        norm_reward=profile.norm_reward,
        clip_obs=profile.clip_observation,
        gamma=profile.gamma,
    )


def create_model(
    profile,
    vector_environment,
    tensorboard_log,
):
    """Create the PPO model for one profile."""

    return PPO(
        policy="MlpPolicy",
        env=vector_environment,
        learning_rate=(
            profile.learning_rate
        ),
        n_steps=2048,
        batch_size=64,
        n_epochs=10,
        gamma=profile.gamma,
        gae_lambda=0.95,
        clip_range=0.2,
        ent_coef=0.0,
        vf_coef=0.5,
        max_grad_norm=0.5,
        policy_kwargs={
            "net_arch": list(
                profile.network_architecture
            ),
        },
        tensorboard_log=str(
            tensorboard_log
        ),
        verbose=1,
        seed=profile.seed,
        device=profile.device,
    )


def run_training_profile(
    profile_name,
    project_root=PROJECT_ROOT,
):
    """Train and save one named profile."""

    profile = get_training_profile(
        profile_name
    )
    project_root = Path(
        project_root
    ).resolve()

    model_directory = (
        project_root
        / "models"
        / profile.name
    )
    log_directory = (
        project_root
        / "logs"
        / profile.name
    )
    checkpoint_directory = (
        model_directory
        / "checkpoints"
    )

    for directory in (
        model_directory,
        log_directory,
        checkpoint_directory,
    ):
        directory.mkdir(
            parents=True,
            exist_ok=True,
        )

    vector_environment = (
        create_vector_environment(
            profile
        )
    )

    try:
        checkpoint_callback = (
            CheckpointCallback(
                save_freq=(
                    profile
                    .checkpoint_frequency
                ),
                save_path=str(
                    checkpoint_directory
                ),
                name_prefix=profile.name,
                save_replay_buffer=False,
                save_vecnormalize=True,
            )
        )

        model = create_model(
            profile=profile,
            vector_environment=(
                vector_environment
            ),
            tensorboard_log=(
                log_directory
            ),
        )

        print(
            f"Starting {profile.name} "
            "PPO training"
        )

        model.learn(
            total_timesteps=(
                profile.total_timesteps
            ),
            callback=checkpoint_callback,
            tb_log_name="training",
            reset_num_timesteps=True,
        )

        model_path = (
            model_directory
            / f"{profile.name}_final"
        )
        normalization_path = (
            model_directory
            / (
                f"{profile.name}_"
                "vecnormalize.pkl"
            )
        )

        model.save(str(model_path))
        vector_environment.save(
            str(normalization_path)
        )

        print(
            f"{profile.name} PPO training "
            "complete"
        )
        print(
            f"model_path={model_path}.zip"
        )
        print(
            "normalization_path="
            f"{normalization_path}"
        )

        return (
            model_path,
            normalization_path,
        )
    finally:
        vector_environment.close()
