# Copyright 2026 Mezael Docoy
#
# Licensed under the Apache License, Version 2.0.

"""Deterministic vector-environment construction for PPO training."""

from dataclasses import dataclass
import math

from stable_baselines3.common.monitor import Monitor
from stable_baselines3.common.vec_env import (
    DummyVecEnv,
    SubprocVecEnv,
)

from swerve_drive_amr.environments.obstacle_curriculum import (
    ObstacleCurriculumAMRNavigationEnv,
)


@dataclass(frozen=True)
class EnvironmentFactory:
    """Picklable worker factory with an explicit worker seed."""

    seed: int | None
    worker_index: int

    def __post_init__(self):
        if self.worker_index < 0:
            raise ValueError(
                "worker_index must not be negative"
            )

    @property
    def worker_seed(self):
        """Return the deterministic seed assigned to this worker."""

        if self.seed is None:
            return None

        return int(self.seed) + self.worker_index

    def __call__(self):
        environment = (
            ObstacleCurriculumAMRNavigationEnv()
        )

        if self.worker_seed is not None:
            environment.reset(
                seed=self.worker_seed
            )

        return Monitor(environment)


def validate_num_environments(
    num_environments,
):
    """Validate and normalize a worker count."""

    value = int(num_environments)

    if value <= 0:
        raise ValueError(
            "num_environments must be greater than zero"
        )

    return value


def worker_seeds(
    seed,
    num_environments,
):
    """Return deterministic, distinct worker seeds."""

    count = validate_num_environments(
        num_environments
    )

    if seed is None:
        return tuple(
            None
            for _ in range(count)
        )

    base_seed = int(seed)

    return tuple(
        base_seed + worker_index
        for worker_index in range(count)
    )


def callback_frequency(
    target_timesteps,
    num_environments,
):
    """Convert a timestep interval to vector callback calls."""

    target = int(target_timesteps)
    count = validate_num_environments(
        num_environments
    )

    if target <= 0:
        raise ValueError(
            "target_timesteps must be greater than zero"
        )

    return max(
        1,
        math.ceil(target / count),
    )


def create_raw_vector_environment(
    num_environments=1,
    seed=None,
    start_method="forkserver",
):
    """Create a deterministic serial or subprocess vector environment."""

    count = validate_num_environments(
        num_environments
    )
    factories = [
        EnvironmentFactory(
            seed=seed,
            worker_index=worker_index,
        )
        for worker_index in range(count)
    ]

    if count == 1:
        vector_environment = DummyVecEnv(
            factories
        )
    else:
        vector_environment = SubprocVecEnv(
            factories,
            start_method=start_method,
        )

    if seed is not None:
        vector_environment.seed(
            int(seed)
        )

    return vector_environment
