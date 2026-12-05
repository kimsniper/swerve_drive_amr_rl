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

import argparse
from pathlib import Path

from stable_baselines3 import PPO
from stable_baselines3.common.callbacks import (
    CallbackList,
    CheckpointCallback,
)
from stable_baselines3.common.monitor import Monitor
from stable_baselines3.common.vec_env import (
    VecNormalize,
)


PROJECT_ROOT = Path(__file__).resolve().parents[3]

from swerve_drive_amr.environments.obstacle_curriculum import (
    ObstacleCurriculumAMRNavigationEnv,
)

from swerve_drive_amr.training.artifacts import (
    TrainingManifest,
    latest_checkpoint_pair,
    read_training_manifest,
    write_training_manifest,
)

from swerve_drive_amr.training.curriculum import (
    CurriculumProgressCallback,
)
from swerve_drive_amr.training.evaluation import (
    TrainingEvaluationCallback,
)
from swerve_drive_amr.training.experiment_config import (
    ExperimentConfiguration,
    read_experiment_configuration,
    write_experiment_configuration,
)
from swerve_drive_amr.training.promotion import (
    PerformanceCurriculumCallback,
)
from swerve_drive_amr.training.ppo_config import (
    PPOConfiguration,
    parse_hidden_sizes,
)
from swerve_drive_amr.training.vectorization import (
    callback_frequency,
    create_raw_vector_environment,
    validate_num_environments,
)


DEFAULT_TOTAL_TIMESTEPS = 1_000_000
DEFAULT_CHECKPOINT_FREQUENCY = 100_000
DEFAULT_SEED = 0


def make_environment():
    return Monitor(
        ObstacleCurriculumAMRNavigationEnv()
    )


def create_vector_environment(
    seed=None,
    num_environments=1,
    start_method="forkserver",
):
    raw_environment = (
        create_raw_vector_environment(
            num_environments=num_environments,
            seed=seed,
            start_method=start_method,
        )
    )

    return VecNormalize(
        raw_environment,
        norm_obs=True,
        norm_reward=True,
        clip_obs=10.0,
        clip_reward=10.0,
        gamma=0.99,
    )


def create_model(
    vector_environment,
    tensorboard_log,
    seed,
    device,
    configuration=None,
):
    if configuration is None:
        configuration = PPOConfiguration()

    configuration.validate_rollout(
        vector_environment.num_envs
    )

    return PPO(
        policy="MlpPolicy",
        env=vector_environment,
        **configuration.model_arguments(),
        tensorboard_log=(
            str(tensorboard_log)
            if tensorboard_log is not None
            else None
        ),
        verbose=1,
        seed=seed,
        device=device,
    )


def load_training_state(
    model_path,
    normalization_path,
    seed,
    device,
    num_environments=1,
    start_method="forkserver",
):
    """Load model and normalization state for resumed training."""

    model_path = Path(
        model_path
    ).resolve()
    normalization_path = Path(
        normalization_path
    ).resolve()

    if not model_path.is_file():
        raise FileNotFoundError(
            f"Resume model is missing: {model_path}"
        )

    if not normalization_path.is_file():
        raise FileNotFoundError(
            "Resume normalization state is missing: "
            f"{normalization_path}"
        )

    raw_wrapper = create_vector_environment(
        seed=seed,
        num_environments=num_environments,
        start_method=start_method,
    )
    raw_environment = raw_wrapper.venv

    try:
        environment = VecNormalize.load(
            str(normalization_path),
            raw_environment,
        )
    except Exception:
        raw_wrapper.close()
        raise

    environment.training = True
    environment.norm_reward = True

    try:
        model = PPO.load(
            str(model_path),
            env=environment,
            device=device,
        )
    except Exception:
        environment.close()
        raw_wrapper.close()
        raise

    return model, environment, raw_wrapper


def parse_arguments():
    parser = argparse.ArgumentParser(
        description=(
            "Train a PPO local-navigation policy "
            "for the swerve-drive AMR."
        )
    )

    parser.add_argument(
        "--config",
        type=Path,
        default=None,
    )
    parser.add_argument(
        "--experiment-name",
        default=None,
    )
    parser.add_argument(
        "--write-config",
        type=Path,
        default=None,
    )
    parser.add_argument(
        "--total-timesteps",
        type=int,
        default=DEFAULT_TOTAL_TIMESTEPS,
    )
    parser.add_argument(
        "--checkpoint-frequency",
        type=int,
        default=DEFAULT_CHECKPOINT_FREQUENCY,
    )
    parser.add_argument(
        "--seed",
        type=int,
        default=DEFAULT_SEED,
    )
    parser.add_argument(
        "--num-environments",
        type=int,
        default=1,
    )
    parser.add_argument(
        "--start-method",
        choices=(
            "forkserver",
            "spawn",
            "fork",
        ),
        default="forkserver",
    )
    parser.add_argument(
        "--learning-rate",
        type=float,
        default=3e-4,
    )
    parser.add_argument(
        "--n-steps",
        type=int,
        default=2048,
    )
    parser.add_argument(
        "--batch-size",
        type=int,
        default=64,
    )
    parser.add_argument(
        "--n-epochs",
        type=int,
        default=10,
    )
    parser.add_argument(
        "--gamma",
        type=float,
        default=0.99,
    )
    parser.add_argument(
        "--gae-lambda",
        type=float,
        default=0.95,
    )
    parser.add_argument(
        "--clip-range",
        type=float,
        default=0.2,
    )
    parser.add_argument(
        "--ent-coef",
        type=float,
        default=0.0,
    )
    parser.add_argument(
        "--vf-coef",
        type=float,
        default=0.5,
    )
    parser.add_argument(
        "--max-grad-norm",
        type=float,
        default=0.5,
    )
    parser.add_argument(
        "--policy-hidden-sizes",
        type=parse_hidden_sizes,
        default=(
            256,
            256,
        ),
    )
    parser.add_argument(
        "--device",
        default="auto",
    )
    parser.add_argument(
        "--output-directory",
        type=Path,
        default=(
            PROJECT_ROOT
            / "models"
            / "swerve_obstacle_curriculum_ppo"
        ),
    )
    parser.add_argument(
        "--resume-latest",
        action="store_true",
    )
    parser.add_argument(
        "--resume-model",
        type=Path,
        default=None,
    )
    parser.add_argument(
        "--resume-normalization",
        type=Path,
        default=None,
    )
    parser.add_argument(
        "--curriculum-mode",
        choices=(
            "timesteps",
            "performance",
        ),
        default="timesteps",
    )
    parser.add_argument(
        "--promotion-consecutive-evaluations",
        type=int,
        default=2,
    )
    parser.add_argument(
        "--curriculum-timesteps",
        type=int,
        default=750_000,
    )
    parser.add_argument(
        "--evaluation-frequency",
        type=int,
        default=100_000,
    )
    parser.add_argument(
        "--evaluation-episodes",
        type=int,
        default=10,
    )
    parser.add_argument(
        "--evaluation-seed-start",
        type=int,
        default=10_000,
    )
    parser.add_argument(
        "--log-directory",
        type=Path,
        default=(
            PROJECT_ROOT
            / "logs"
            / "swerve_obstacle_curriculum_ppo"
        ),
    )

    return parser.parse_args()


def apply_experiment_configuration(
    arguments,
):
    """Apply a JSON experiment configuration to parsed arguments."""

    arguments.experiment_configuration = None
    arguments.experiment_configuration_path = None

    if arguments.config is None:
        return arguments

    configuration_path = (
        arguments.config.resolve()
    )
    configuration = (
        read_experiment_configuration(
            configuration_path
        )
    )

    for name, value in (
        configuration.trainer_values().items()
    ):
        setattr(
            arguments,
            name,
            value,
        )

    arguments.experiment_configuration = (
        configuration
    )
    arguments.experiment_configuration_path = (
        configuration_path
    )

    if arguments.experiment_name is None:
        arguments.experiment_name = (
            configuration.experiment_name
        )

    return arguments


def create_experiment_configuration(
    arguments,
):
    """Build the effective experiment configuration."""

    experiment_name = (
        arguments.experiment_name
        if arguments.experiment_name is not None
        else "unnamed"
    )

    return ExperimentConfiguration(
        experiment_name=experiment_name,
        total_timesteps=(
            arguments.total_timesteps
        ),
        checkpoint_frequency=(
            arguments.checkpoint_frequency
        ),
        seed=arguments.seed,
        num_environments=(
            arguments.num_environments
        ),
        start_method=(
            arguments.start_method
        ),
        device=arguments.device,
        curriculum_mode=(
            arguments.curriculum_mode
        ),
        promotion_consecutive_evaluations=(
            arguments
            .promotion_consecutive_evaluations
        ),
        curriculum_timesteps=(
            arguments.curriculum_timesteps
        ),
        evaluation_frequency=(
            arguments.evaluation_frequency
        ),
        evaluation_episodes=(
            arguments.evaluation_episodes
        ),
        evaluation_seed_start=(
            arguments.evaluation_seed_start
        ),
        ppo_configuration=(
            arguments.ppo_configuration
        ),
    )


def validate_arguments(arguments):
    if arguments.experiment_name is not None:
        import re

        if re.fullmatch(
            r"[A-Za-z0-9][A-Za-z0-9_.-]*",
            arguments.experiment_name,
        ) is None:
            raise ValueError(
                "Invalid experiment name"
            )

    if arguments.total_timesteps <= 0:
        raise ValueError(
            "total_timesteps must be greater than zero"
        )

    if arguments.checkpoint_frequency <= 0:
        raise ValueError(
            "checkpoint_frequency must be greater than zero"
        )
    validate_num_environments(
        arguments.num_environments
    )

    arguments.ppo_configuration = (
        PPOConfiguration(
            learning_rate=(
                arguments.learning_rate
            ),
            n_steps=arguments.n_steps,
            batch_size=(
                arguments.batch_size
            ),
            n_epochs=arguments.n_epochs,
            gamma=arguments.gamma,
            gae_lambda=(
                arguments.gae_lambda
            ),
            clip_range=(
                arguments.clip_range
            ),
            ent_coef=arguments.ent_coef,
            vf_coef=arguments.vf_coef,
            max_grad_norm=(
                arguments.max_grad_norm
            ),
            policy_hidden_sizes=(
                arguments
                .policy_hidden_sizes
            ),
        )
    )
    arguments.ppo_configuration.validate_rollout(
        arguments.num_environments
    )

    if (
        arguments.promotion_consecutive_evaluations
        <= 0
    ):
        raise ValueError(
            "promotion_consecutive_evaluations "
            "must be greater than zero"
        )

    if arguments.curriculum_timesteps <= 0:
        raise ValueError(
            "curriculum_timesteps must be greater than zero"
        )

    if arguments.evaluation_frequency <= 0:
        raise ValueError(
            "evaluation_frequency must be greater than zero"
        )

    if arguments.evaluation_episodes <= 0:
        raise ValueError(
            "evaluation_episodes must be greater than zero"
        )
    resume_paths = (
        arguments.resume_model,
        arguments.resume_normalization,
    )

    if (
        arguments.resume_latest
        and any(
            value is not None
            for value in resume_paths
        )
    ):
        raise ValueError(
            "--resume-latest cannot be combined "
            "with explicit resume paths"
        )

    if (
        any(
            value is not None
            for value in resume_paths
        )
        and not all(
            value is not None
            for value in resume_paths
        )
    ):
        raise ValueError(
            "--resume-model and "
            "--resume-normalization must be "
            "provided together"
        )


def main():
    arguments = parse_arguments()
    apply_experiment_configuration(
        arguments
    )
    validate_arguments(arguments)

    effective_configuration = (
        create_experiment_configuration(
            arguments
        )
    )
    written_configuration_path = None

    if arguments.write_config is not None:
        written_configuration_path = (
            write_experiment_configuration(
                arguments.write_config,
                effective_configuration,
            )
        )

    output_directory = (
        arguments.output_directory.resolve()
    )
    log_directory = (
        arguments.log_directory.resolve()
    )
    checkpoint_directory = (
        output_directory / "checkpoints"
    )

    output_directory.mkdir(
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

    if arguments.resume_latest:
        manifest_path = (
            output_directory
            / "training_manifest.json"
        )

        if manifest_path.is_file():
            existing_manifest = (
                read_training_manifest(
                    output_directory
                )
            )

            if (
                existing_manifest.num_environments
                != arguments.num_environments
            ):
                raise ValueError(
                    "Resume num_environments does not "
                    "match the training manifest"
                )

            if (
                existing_manifest.start_method
                != arguments.start_method
            ):
                raise ValueError(
                    "Resume start_method does not "
                    "match the training manifest"
                )

            requested_ppo_configuration = (
                arguments
                .ppo_configuration
                .manifest_values()
            )

            if (
                existing_manifest
                .ppo_configuration
                is not None
                and existing_manifest
                .ppo_configuration
                != requested_ppo_configuration
            ):
                raise ValueError(
                    "Resume PPO configuration does not "
                    "match the training manifest"
                )

        latest_pair = latest_checkpoint_pair(
            checkpoint_directory,
            "swerve_obstacle_curriculum_ppo",
        )
        arguments.resume_model = (
            latest_pair.model_path
        )
        arguments.resume_normalization = (
            latest_pair.normalization_path
        )

    raw_wrapper = None
    resumed_training = (
        arguments.resume_model is not None
    )

    if resumed_training:
        (
            model,
            vector_environment,
            raw_wrapper,
        ) = load_training_state(
            model_path=arguments.resume_model,
            normalization_path=(
                arguments.resume_normalization
            ),
            seed=arguments.seed,
            device=arguments.device,
            num_environments=(
                arguments.num_environments
            ),
            start_method=(
                arguments.start_method
            ),
        )
    else:
        vector_environment = (
            create_vector_environment(
                seed=arguments.seed,
                num_environments=(
                    arguments.num_environments
                ),
                start_method=(
                    arguments.start_method
                ),
            )
        )
        model = None

    try:
        observation = vector_environment.reset()

        if observation.shape != (
            arguments.num_environments,
            51,
        ):
            raise RuntimeError(
                "Unexpected vector observation shape: "
                f"{observation.shape}"
            )

        action_shape = (
            vector_environment.action_space.shape
        )

        if action_shape != (3,):
            raise RuntimeError(
                "Unexpected action shape: "
                f"{action_shape}"
            )

        if model is None:
            model = create_model(
                vector_environment=vector_environment,
                tensorboard_log=log_directory,
                seed=arguments.seed,
                device=arguments.device,
                configuration=(
                    arguments
                    .ppo_configuration
                ),
            )

        checkpoint_callback_frequency = (
            callback_frequency(
                arguments.checkpoint_frequency,
                arguments.num_environments,
            )
        )
        evaluation_callback_frequency = (
            callback_frequency(
                arguments.evaluation_frequency,
                arguments.num_environments,
            )
        )

        checkpoint_callback = CheckpointCallback(
            save_freq=(
                checkpoint_callback_frequency
            ),
            save_path=str(
                checkpoint_directory
            ),
            name_prefix=(
                "swerve_obstacle_curriculum_ppo"
            ),
            save_replay_buffer=False,
            save_vecnormalize=True,
        )

        evaluation_environment = (
            create_vector_environment(
                seed=(
                    arguments
                    .evaluation_seed_start
                )
            )
        )
        evaluation_environment.training = False
        evaluation_environment.norm_reward = False

        performance_curriculum_callback = None
        initial_performance_stage = None

        if (
            resumed_training
            and arguments.curriculum_mode
            == "performance"
        ):
            try:
                existing_manifest = (
                    read_training_manifest(
                        output_directory
                    )
                )
            except FileNotFoundError:
                existing_manifest = None

            if (
                existing_manifest is not None
                and existing_manifest.curriculum_mode
                == "performance"
            ):
                initial_performance_stage = (
                    existing_manifest
                    .curriculum_stage
                )

        if (
            arguments.curriculum_mode
            == "performance"
        ):
            performance_curriculum_callback = (
                PerformanceCurriculumCallback(
                    required_consecutive_evaluations=(
                        arguments
                        .promotion_consecutive_evaluations
                    ),
                    evaluation_environment=(
                        evaluation_environment
                    ),
                    initial_stage=(
                        initial_performance_stage
                    ),
                )
            )
            curriculum_callback = (
                performance_curriculum_callback
            )
            metrics_listeners = (
                performance_curriculum_callback
                .observe_metrics,
            )
        else:
            curriculum_callback = (
                CurriculumProgressCallback(
                    curriculum_timesteps=(
                        arguments
                        .curriculum_timesteps
                    ),
                )
            )
            metrics_listeners = ()

        evaluation_callback = (
            TrainingEvaluationCallback(
                evaluation_environment=(
                    evaluation_environment
                ),
                evaluation_frequency=(
                    evaluation_callback_frequency
                ),
                evaluation_episodes=(
                    arguments
                    .evaluation_episodes
                ),
                seed_start=(
                    arguments
                    .evaluation_seed_start
                ),
                output_directory=(
                    output_directory
                    / "evaluation"
                ),
                metrics_listeners=(
                    metrics_listeners
                ),
            )
        )
        callbacks = CallbackList(
            [
                curriculum_callback,
                checkpoint_callback,
                evaluation_callback,
            ]
        )

        print(
            "Starting swerve obstacle curriculum "
            "PPO training"
        )
        print(
            f"experiment_name="
            f"{arguments.experiment_name}"
        )
        print(
            "written_configuration_path="
            f"{written_configuration_path}"
        )
        print(
            "experiment_configuration_path="
            f"{arguments.experiment_configuration_path}"
        )
        print(
            f"total_timesteps="
            f"{arguments.total_timesteps}"
        )
        print(
            f"observation_shape="
            f"{observation.shape}"
        )
        print(
            f"action_shape={action_shape}"
        )
        print(
            f"output_directory="
            f"{output_directory}"
        )
        print(
            f"log_directory={log_directory}"
        )
        print(
            f"resumed_training={resumed_training}"
        )
        print(
            f"starting_timesteps="
            f"{model.num_timesteps}"
        )
        print(
            f"num_environments="
            f"{arguments.num_environments}"
        )
        print(
            f"start_method="
            f"{arguments.start_method}"
        )
        print(
            "checkpoint_callback_frequency="
            f"{checkpoint_callback_frequency}"
        )
        print(
            "evaluation_callback_frequency="
            f"{evaluation_callback_frequency}"
        )
        print(
            "ppo_learning_rate="
            f"{model.learning_rate}"
        )
        print(
            f"ppo_n_steps={model.n_steps}"
        )
        print(
            "ppo_batch_size="
            f"{model.batch_size}"
        )
        print(
            f"ppo_n_epochs={model.n_epochs}"
        )
        print(
            f"ppo_gamma={model.gamma}"
        )
        print(
            "ppo_gae_lambda="
            f"{model.gae_lambda}"
        )
        print(
            "ppo_clip_range="
            f"{model.clip_range(1.0)}"
        )
        print(
            f"ppo_ent_coef={model.ent_coef}"
        )
        print(
            f"ppo_vf_coef={model.vf_coef}"
        )
        print(
            "ppo_max_grad_norm="
            f"{model.max_grad_norm}"
        )
        print(
            "ppo_policy_hidden_sizes="
            f"{arguments.policy_hidden_sizes}"
        )
        print(
            f"curriculum_mode="
            f"{arguments.curriculum_mode}"
        )
        print(
            "promotion_consecutive_evaluations="
            f"{arguments.promotion_consecutive_evaluations}"
        )
        print(
            f"curriculum_timesteps="
            f"{arguments.curriculum_timesteps}"
        )
        print(
            f"evaluation_frequency="
            f"{arguments.evaluation_frequency}"
        )
        print(
            f"evaluation_episodes="
            f"{arguments.evaluation_episodes}"
        )

        model.learn(
            total_timesteps=(
                arguments.total_timesteps
            ),
            callback=callbacks,
            tb_log_name="training",
            reset_num_timesteps=(
                not resumed_training
            ),
        )

        model_path = (
            output_directory
            / "swerve_obstacle_curriculum_ppo_final"
        )
        normalization_path = (
            output_directory
            / "swerve_obstacle_curriculum_ppo_vecnormalize.pkl"
        )

        model.save(
            str(model_path)
        )
        vector_environment.save(
            str(normalization_path)
        )

        try:
            latest_pair = latest_checkpoint_pair(
                checkpoint_directory,
                "swerve_obstacle_curriculum_ppo",
            )
        except FileNotFoundError:
            latest_pair = None

        manifest = TrainingManifest(
            seed=arguments.seed,
            total_timesteps=int(
                model.num_timesteps
            ),
            model_path=(
                f"{model_path.name}.zip"
            ),
            normalization_path=(
                normalization_path.name
            ),
            latest_checkpoint_model=(
                str(
                    latest_pair.model_path
                    .relative_to(
                        output_directory
                    )
                )
                if latest_pair is not None
                else None
            ),
            latest_checkpoint_normalization=(
                str(
                    latest_pair
                    .normalization_path
                    .relative_to(
                        output_directory
                    )
                )
                if latest_pair is not None
                else None
            ),
            latest_checkpoint_steps=(
                latest_pair.steps
                if latest_pair is not None
                else None
            ),
            evaluation_history_path=(
                str(
                    evaluation_callback
                    .history_path
                    .relative_to(
                        output_directory
                    )
                )
                if evaluation_callback
                .history_path.is_file()
                else None
            ),
            best_model_path=(
                str(
                    Path(
                        f"{evaluation_callback.best_model_path}.zip"
                    ).relative_to(
                        output_directory
                    )
                )
                if Path(
                    f"{evaluation_callback.best_model_path}.zip"
                ).is_file()
                else None
            ),
            best_normalization_path=(
                str(
                    evaluation_callback
                    .best_normalization_path
                    .relative_to(
                        output_directory
                    )
                )
                if evaluation_callback
                .best_normalization_path.is_file()
                else None
            ),
            curriculum_mode=(
                arguments.curriculum_mode
            ),
            curriculum_stage=(
                performance_curriculum_callback
                .current_stage.name
                if performance_curriculum_callback
                is not None
                else curriculum_callback
                .current_stage
            ),
            num_environments=(
                arguments.num_environments
            ),
            start_method=(
                arguments.start_method
            ),
            ppo_configuration=(
                arguments
                .ppo_configuration
                .manifest_values()
            ),
            experiment_name=(
                arguments.experiment_name
            ),
            experiment_configuration_path=(
                str(
                    arguments
                    .experiment_configuration_path
                )
                if arguments
                .experiment_configuration_path
                is not None
                else None
            ),
            created_from_preset=(
                arguments.config is not None
            ),
        )
        manifest_path = write_training_manifest(
            output_directory,
            manifest,
        )

        print(
            "Swerve obstacle curriculum "
            "PPO training complete"
        )
        print(
            f"model_path={model_path}.zip"
        )
        print(
            "normalization_path="
            f"{normalization_path}"
        )
        print(
            f"manifest_path={manifest_path}"
        )

    finally:
        if "evaluation_callback" in locals():
            evaluation_callback.close()

        vector_environment.close()

        if raw_wrapper is not None:
            raw_wrapper.close()


if __name__ == "__main__":
    main()
