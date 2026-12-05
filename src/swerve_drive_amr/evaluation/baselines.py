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
import csv
from dataclasses import asdict
from dataclasses import dataclass
from pathlib import Path

import numpy as np
from stable_baselines3 import PPO
from stable_baselines3.common.vec_env import (
    DummyVecEnv,
    VecNormalize,
)


PROJECT_ROOT = Path(__file__).resolve().parents[3]

from swerve_drive_amr.controllers import (
    PathPreviewController,
    RandomController,
)
from swerve_drive_amr.controllers.base import (
    Controller,
)
from swerve_drive_amr.training.train_swerve_obstacle_curriculum_ppo import (
    create_model,
    create_vector_environment,
    make_environment,
)


@dataclass
class EpisodeResult:
    policy_type: str
    seed: int
    scenario_type: str
    success: bool
    collision: bool
    truncated: bool
    steps: int
    elapsed_time: float
    final_distance_to_goal: float
    final_goal_heading_error: float
    path_length: float
    mean_path_error: float
    maximum_path_error: float
    minimum_obstacle_distance: float
    mean_action_change: float
    lateral_action_fraction: float


def create_untrained_policy(seed, device):
    environment = create_vector_environment()

    model = create_model(
        vector_environment=environment,
        tensorboard_log=(
            Path("/tmp")
            / "swerve_untrained_policy_logs"
        ),
        seed=seed,
        device=device,
    )

    environment.training = False
    environment.norm_reward = False

    return model, environment


def create_random_environment():
    environment = DummyVecEnv(
        [
            make_environment,
        ]
    )

    return environment


def evaluate_episode(
    policy_type,
    seed,
    deterministic_model=None,
    vector_environment=None,
    random_generator=None,
    controller=None,
):
    if vector_environment is None:
        raise ValueError(
            "vector_environment is required"
        )

    if (
        controller is not None
        and not isinstance(controller, Controller)
    ):
        raise TypeError(
            "controller must implement the "
            "Controller interface"
        )

    if (
        controller is not None
        and deterministic_model is not None
    ):
        raise ValueError(
            "controller and deterministic_model "
            "cannot both be provided"
        )

    if (
        controller is None
        and policy_type != "random"
        and deterministic_model is None
    ):
        raise ValueError(
            "A controller or deterministic model "
            "is required"
        )

    vector_environment.seed(seed)
    observation = vector_environment.reset()

    episode_controller = controller

    if (
        episode_controller is None
        and policy_type == "random"
    ):
        episode_controller = RandomController(
            seed=seed
        )

    if episode_controller is not None:
        episode_controller.reset()

    raw_environment = (
        vector_environment.envs[0].unwrapped
    )

    previous_position = np.array(
        [
            raw_environment.data.qpos[
                raw_environment.base_x_qpos_address
            ],
            raw_environment.data.qpos[
                raw_environment.base_y_qpos_address
            ],
        ],
        dtype=np.float64,
    )

    previous_action = np.zeros(
        3,
        dtype=np.float64,
    )

    path_length = 0.0
    path_errors = []
    obstacle_distances = []
    action_changes = []
    lateral_actions = []

    final_info = {}
    done = np.array([False])
    step_count = 0

    while not bool(done[0]):
        if episode_controller is not None:
            action = np.array(
                [
                    episode_controller.act(
                        observation[0]
                    )
                ],
                dtype=np.float32,
            )
        else:
            action, _ = deterministic_model.predict(
                observation,
                deterministic=True,
            )

        action = np.asarray(
            action,
            dtype=np.float32,
        )

        (
            observation,
            reward,
            done,
            information,
        ) = vector_environment.step(action)

        final_info = information[0]
        step_count += 1

        current_position = np.array(
            [
                final_info["robot_x"],
                final_info["robot_y"],
            ],
            dtype=np.float64,
        )

        path_length += float(
            np.linalg.norm(
                current_position
                - previous_position
            )
        )
        previous_position = current_position

        path_errors.append(
            abs(
                float(
                    final_info["signed_path_error"]
                )
            )
        )
        obstacle_distances.append(
            float(
                final_info[
                    "minimum_obstacle_distance"
                ]
            )
        )

        current_action = action[0].astype(
            np.float64
        )

        action_changes.append(
            float(
                np.linalg.norm(
                    current_action
                    - previous_action
                )
            )
        )
        previous_action = current_action

        translational_magnitude = float(
            np.hypot(
                current_action[0],
                current_action[1],
            )
        )

        if translational_magnitude > 1e-9:
            lateral_actions.append(
                abs(float(current_action[1]))
                / translational_magnitude
            )
        else:
            lateral_actions.append(0.0)

        if step_count > raw_environment.max_episode_steps:
            raise RuntimeError(
                "Episode exceeded environment limit"
            )

    success = bool(
        final_info.get(
            "goal_reached",
            False,
        )
    )
    collision = bool(
        final_info.get(
            "collision",
            False,
        )
    )
    truncated = bool(
        done[0]
        and not success
        and not collision
    )

    return EpisodeResult(
        policy_type=policy_type,
        seed=seed,
        scenario_type=str(
            final_info.get(
                "scenario_type",
                raw_environment.scenario_type,
            )
        ),
        success=success,
        collision=collision,
        truncated=truncated,
        steps=step_count,
        elapsed_time=(
            step_count
            * raw_environment.control_timestep
        ),
        final_distance_to_goal=float(
            final_info["distance_to_goal"]
        ),
        final_goal_heading_error=abs(
            float(
                final_info[
                    "goal_heading_error"
                ]
            )
        ),
        path_length=path_length,
        mean_path_error=float(
            np.mean(path_errors)
        ),
        maximum_path_error=float(
            np.max(path_errors)
        ),
        minimum_obstacle_distance=float(
            np.min(obstacle_distances)
        ),
        mean_action_change=float(
            np.mean(action_changes)
        ),
        lateral_action_fraction=float(
            np.mean(lateral_actions)
        ),
    )


def summarize_results(results):
    episode_count = len(results)

    if episode_count == 0:
        raise ValueError(
            "At least one result is required"
        )

    successes = sum(
        result.success
        for result in results
    )
    collisions = sum(
        result.collision
        for result in results
    )
    truncations = sum(
        result.truncated
        for result in results
    )

    return {
        "episodes": episode_count,
        "successes": successes,
        "collisions": collisions,
        "truncations": truncations,
        "success_rate": (
            successes / episode_count
        ),
        "collision_rate": (
            collisions / episode_count
        ),
        "truncation_rate": (
            truncations / episode_count
        ),
        "mean_steps": float(
            np.mean(
                [
                    result.steps
                    for result in results
                ]
            )
        ),
        "mean_final_distance_to_goal": float(
            np.mean(
                [
                    result.final_distance_to_goal
                    for result in results
                ]
            )
        ),
        "mean_path_length": float(
            np.mean(
                [
                    result.path_length
                    for result in results
                ]
            )
        ),
        "mean_path_error": float(
            np.mean(
                [
                    result.mean_path_error
                    for result in results
                ]
            )
        ),
        "mean_minimum_obstacle_distance": float(
            np.mean(
                [
                    result.minimum_obstacle_distance
                    for result in results
                ]
            )
        ),
        "mean_action_change": float(
            np.mean(
                [
                    result.mean_action_change
                    for result in results
                ]
            )
        ),
        "mean_lateral_action_fraction": float(
            np.mean(
                [
                    result.lateral_action_fraction
                    for result in results
                ]
            )
        ),
    }


def write_results(path, results):
    path.parent.mkdir(
        parents=True,
        exist_ok=True,
    )

    fieldnames = list(
        asdict(results[0]).keys()
    )

    with path.open(
        "w",
        newline="",
        encoding="utf-8",
    ) as output_file:
        writer = csv.DictWriter(
            output_file,
            fieldnames=fieldnames,
        )
        writer.writeheader()

        for result in results:
            writer.writerow(
                asdict(result)
            )


def parse_arguments():
    parser = argparse.ArgumentParser(
        description=(
            "Evaluate untrained, random, and "
            "path-preview swerve local-navigation "
            "policies."
        )
    )

    parser.add_argument(
        "--episodes",
        type=int,
        default=20,
    )
    parser.add_argument(
        "--seed-start",
        type=int,
        default=1000,
    )
    parser.add_argument(
        "--device",
        default="cpu",
    )
    parser.add_argument(
        "--output-directory",
        type=Path,
        default=(
            PROJECT_ROOT
            / "artifacts"
            / "evaluation"
            / "results"
            / "swerve_policy_baselines"
        ),
    )

    return parser.parse_args()


def main():
    arguments = parse_arguments()

    if arguments.episodes <= 0:
        raise ValueError(
            "episodes must be greater than zero"
        )

    untrained_model, untrained_environment = (
        create_untrained_policy(
            seed=0,
            device=arguments.device,
        )
    )
    random_environment = (
        create_random_environment()
    )
    path_preview_environment = (
        create_random_environment()
    )
    path_preview_controller = (
        PathPreviewController()
    )

    untrained_results = []
    random_results = []
    path_preview_results = []

    try:
        for episode_index in range(
            arguments.episodes
        ):
            seed = (
                arguments.seed_start
                + episode_index
            )

            untrained_result = evaluate_episode(
                policy_type="untrained",
                seed=seed,
                deterministic_model=(
                    untrained_model
                ),
                vector_environment=(
                    untrained_environment
                ),
            )
            untrained_results.append(
                untrained_result
            )

            random_environment.seed(seed)

            random_result = evaluate_episode(
                policy_type="random",
                seed=seed,
                vector_environment=(
                    random_environment
                ),
            )
            random_results.append(
                random_result
            )

            path_preview_result = (
                evaluate_episode(
                    policy_type="path_preview",
                    seed=seed,
                    vector_environment=(
                        path_preview_environment
                    ),
                    controller=(
                        path_preview_controller
                    ),
                )
            )
            path_preview_results.append(
                path_preview_result
            )

            print(
                f"episode={episode_index + 1:03d} "
                f"seed={seed} "
                f"untrained_success="
                f"{untrained_result.success} "
                f"untrained_collision="
                f"{untrained_result.collision} "
                f"random_success="
                f"{random_result.success} "
                f"random_collision="
                f"{random_result.collision} "
                f"path_preview_success="
                f"{path_preview_result.success} "
                f"path_preview_collision="
                f"{path_preview_result.collision}"
            )

    finally:
        untrained_environment.close()
        random_environment.close()
        path_preview_environment.close()

    output_directory = (
        arguments.output_directory.resolve()
    )

    write_results(
        output_directory
        / "untrained_policy.csv",
        untrained_results,
    )
    write_results(
        output_directory
        / "random_policy.csv",
        random_results,
    )
    write_results(
        output_directory
        / "path_preview_controller.csv",
        path_preview_results,
    )

    untrained_summary = summarize_results(
        untrained_results
    )
    random_summary = summarize_results(
        random_results
    )
    path_preview_summary = (
        summarize_results(
            path_preview_results
        )
    )

    print("\nUntrained policy summary")
    for key, value in untrained_summary.items():
        print(f"{key}={value}")

    print("\nRandom policy summary")
    for key, value in random_summary.items():
        print(f"{key}={value}")

    print("\nPath-preview controller summary")
    for key, value in (
        path_preview_summary.items()
    ):
        print(f"{key}={value}")

    print(
        "\nResults written to "
        f"{output_directory}"
    )


if __name__ == "__main__":
    main()
