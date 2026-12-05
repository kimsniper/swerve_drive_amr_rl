# Copyright 2026 Mezael Docoy
#
# Licensed under the Apache License, Version 2.0.

"""Periodic deterministic evaluation during PPO training."""

from dataclasses import asdict
from dataclasses import dataclass
import json
from pathlib import Path

import numpy as np
from stable_baselines3.common.callbacks import BaseCallback
from stable_baselines3.common.vec_env import (
    sync_envs_normalization,
)


@dataclass(frozen=True)
class EvaluationMetrics:
    """Aggregate metrics from deterministic evaluation episodes."""

    timesteps: int
    episodes: int
    successes: int
    collisions: int
    truncations: int
    success_rate: float
    collision_rate: float
    truncation_rate: float
    mean_reward: float
    mean_steps: float
    mean_final_distance_to_goal: float
    mean_minimum_obstacle_distance: float

    def __post_init__(self):
        if self.timesteps < 0:
            raise ValueError(
                "timesteps must not be negative"
            )

        if self.episodes <= 0:
            raise ValueError(
                "episodes must be greater than zero"
            )


def evaluation_score(metrics):
    """Return a lexicographic best-model score."""

    if not isinstance(
        metrics,
        EvaluationMetrics,
    ):
        raise TypeError(
            "metrics must be EvaluationMetrics"
        )

    return (
        metrics.success_rate,
        -metrics.collision_rate,
        -metrics.mean_final_distance_to_goal,
        metrics.mean_minimum_obstacle_distance,
        metrics.mean_reward,
    )


def evaluate_deterministic_policy(
    model,
    vector_environment,
    episodes,
    seed_start,
    timesteps,
):
    """Evaluate one policy without updating normalization statistics."""

    if episodes <= 0:
        raise ValueError(
            "episodes must be greater than zero"
        )

    previous_training = getattr(
        vector_environment,
        "training",
        None,
    )
    previous_norm_reward = getattr(
        vector_environment,
        "norm_reward",
        None,
    )

    if previous_training is not None:
        vector_environment.training = False

    if previous_norm_reward is not None:
        vector_environment.norm_reward = False

    rewards = []
    step_counts = []
    final_distances = []
    minimum_clearances = []
    successes = 0
    collisions = 0
    truncations = 0

    try:
        for episode_index in range(episodes):
            seed = seed_start + episode_index
            vector_environment.seed(seed)
            observation = vector_environment.reset()

            episode_reward = 0.0
            steps = 0
            done = np.array(
                [False],
                dtype=bool,
            )
            final_information = {}

            while not bool(done[0]):
                action, _ = model.predict(
                    observation,
                    deterministic=True,
                )
                (
                    observation,
                    reward,
                    done,
                    information,
                ) = vector_environment.step(action)

                episode_reward += float(
                    reward[0]
                )
                steps += 1
                final_information = (
                    information[0]
                )

            success = bool(
                final_information.get(
                    "goal_reached",
                    False,
                )
            )
            collision = bool(
                final_information.get(
                    "collision",
                    False,
                )
            )
            truncated = bool(
                final_information.get(
                    "TimeLimit.truncated",
                    False,
                )
            )

            successes += int(success)
            collisions += int(collision)
            truncations += int(truncated)
            rewards.append(episode_reward)
            step_counts.append(steps)
            final_distances.append(
                float(
                    final_information[
                        "distance_to_goal"
                    ]
                )
            )
            minimum_clearances.append(
                float(
                    final_information[
                        "minimum_obstacle_distance"
                    ]
                )
            )
    finally:
        if previous_training is not None:
            vector_environment.training = (
                previous_training
            )

        if previous_norm_reward is not None:
            vector_environment.norm_reward = (
                previous_norm_reward
            )

    return EvaluationMetrics(
        timesteps=int(timesteps),
        episodes=episodes,
        successes=successes,
        collisions=collisions,
        truncations=truncations,
        success_rate=successes / episodes,
        collision_rate=collisions / episodes,
        truncation_rate=truncations / episodes,
        mean_reward=float(
            np.mean(rewards)
        ),
        mean_steps=float(
            np.mean(step_counts)
        ),
        mean_final_distance_to_goal=float(
            np.mean(final_distances)
        ),
        mean_minimum_obstacle_distance=float(
            np.mean(minimum_clearances)
        ),
    )


class TrainingEvaluationCallback(BaseCallback):
    """Evaluate periodically and preserve the best policy pair."""

    def __init__(
        self,
        evaluation_environment,
        evaluation_frequency,
        evaluation_episodes,
        seed_start,
        output_directory,
        verbose=1,
        metrics_listeners=(),
    ):
        super().__init__(verbose=verbose)

        if evaluation_frequency <= 0:
            raise ValueError(
                "evaluation_frequency must be greater than zero"
            )

        if evaluation_episodes <= 0:
            raise ValueError(
                "evaluation_episodes must be greater than zero"
            )

        self.evaluation_environment = (
            evaluation_environment
        )
        self.evaluation_frequency = int(
            evaluation_frequency
        )
        self.evaluation_episodes = int(
            evaluation_episodes
        )
        self.seed_start = int(seed_start)
        self.output_directory = Path(
            output_directory
        ).resolve()
        self.output_directory.mkdir(
            parents=True,
            exist_ok=True,
        )

        self.history_path = (
            self.output_directory
            / "evaluation_history.jsonl"
        )
        self.best_model_path = (
            self.output_directory
            / "best_model"
        )
        self.best_normalization_path = (
            self.output_directory
            / "best_vecnormalize.pkl"
        )

        self.best_score = None
        self.best_metrics = None
        self.metrics_listeners = tuple(
            metrics_listeners
        )

        for listener in self.metrics_listeners:
            if not callable(listener):
                raise TypeError(
                    "Every metrics listener must be callable"
                )

    def _on_step(self):
        if (
            self.num_timesteps
            % self.evaluation_frequency
            != 0
        ):
            return True

        sync_envs_normalization(
            self.model.get_env(),
            self.evaluation_environment,
        )

        metrics = evaluate_deterministic_policy(
            model=self.model,
            vector_environment=(
                self.evaluation_environment
            ),
            episodes=self.evaluation_episodes,
            seed_start=self.seed_start,
            timesteps=self.num_timesteps,
        )
        score = evaluation_score(metrics)

        for listener in self.metrics_listeners:
            listener(metrics)

        with self.history_path.open(
            "a",
            encoding="utf-8",
        ) as output_file:
            output_file.write(
                json.dumps(
                    asdict(metrics),
                    sort_keys=True,
                )
                + "\n"
            )

        if (
            self.best_score is None
            or score > self.best_score
        ):
            self.best_score = score
            self.best_metrics = metrics
            self.model.save(
                str(self.best_model_path)
            )
            self.evaluation_environment.save(
                str(
                    self.best_normalization_path
                )
            )

        if self.verbose:
            print(
                "evaluation "
                f"timesteps={metrics.timesteps} "
                f"success_rate={metrics.success_rate:.3f} "
                f"collision_rate={metrics.collision_rate:.3f} "
                f"mean_distance="
                f"{metrics.mean_final_distance_to_goal:.6f}"
            )

        return True

    def close(self):
        """Close the dedicated evaluation environment."""

        self.evaluation_environment.close()
