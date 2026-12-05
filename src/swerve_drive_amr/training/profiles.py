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

"""Named configurations for the simple PPO trainers."""

from dataclasses import dataclass

import numpy as np

from swerve_drive_amr.environments.base import (
    AMRNavigationEnv,
)
from swerve_drive_amr.environments.curriculum import (
    CurriculumAMRNavigationEnv,
)
from swerve_drive_amr.environments.randomized import (
    RandomizedAMRNavigationEnv,
)


@dataclass(frozen=True)
class TrainingProfile:
    """Configuration for one simple PPO training run."""

    name: str
    environment_class: type
    learning_rate: float = 3e-4
    total_timesteps: int = 100_000
    checkpoint_frequency: int = 10_000
    network_architecture: tuple = (64, 64)
    seed: int = 0
    device: str = "cpu"
    norm_observation: bool = True
    norm_reward: bool = False
    clip_observation: float = 10.0
    gamma: float = 0.99

    def __post_init__(self):
        if not self.name:
            raise ValueError(
                "Training profile name must not "
                "be empty."
            )

        if not callable(self.environment_class):
            raise TypeError(
                "environment_class must be callable."
            )

        positive_values = {
            "learning_rate": self.learning_rate,
            "total_timesteps": self.total_timesteps,
            "checkpoint_frequency": (
                self.checkpoint_frequency
            ),
            "clip_observation": (
                self.clip_observation
            ),
            "gamma": self.gamma,
        }

        for field_name, value in (
            positive_values.items()
        ):
            if (
                not np.isfinite(value)
                or value <= 0
            ):
                raise ValueError(
                    f"{field_name} must be finite "
                    "and greater than zero."
                )

        if not self.network_architecture:
            raise ValueError(
                "network_architecture must not "
                "be empty."
            )

        if any(
            size <= 0
            for size in self.network_architecture
        ):
            raise ValueError(
                "network_architecture values "
                "must be greater than zero."
            )


TRAINING_PROFILES = {
    "nominal": TrainingProfile(
        name="nominal_ppo",
        environment_class=AMRNavigationEnv,
    ),
    "curriculum": TrainingProfile(
        name="nominal_ppo_curriculum",
        environment_class=(
            CurriculumAMRNavigationEnv
        ),
    ),
    "randomized": TrainingProfile(
        name="nominal_ppo_randomized",
        environment_class=(
            RandomizedAMRNavigationEnv
        ),
    ),
    "signed_error": TrainingProfile(
        name="nominal_ppo_signed_error",
        environment_class=(
            RandomizedAMRNavigationEnv
        ),
    ),
    "single_caster_smooth_curriculum":
        TrainingProfile(
            name=(
                "nominal_ppo_single_caster_"
                "smooth_curriculum"
            ),
            environment_class=(
                CurriculumAMRNavigationEnv
            ),
            learning_rate=2e-4,
            total_timesteps=200_000,
        ),
    "smooth_curriculum": TrainingProfile(
        name=(
            "nominal_ppo_smooth_curriculum"
        ),
        environment_class=(
            CurriculumAMRNavigationEnv
        ),
    ),
}


def get_training_profile(profile_name):
    """Return one immutable training profile."""

    try:
        return TRAINING_PROFILES[
            profile_name
        ]
    except KeyError as error:
        available = ", ".join(
            sorted(TRAINING_PROFILES)
        )
        raise ValueError(
            f"Unknown training profile "
            f"{profile_name!r}. Available "
            f"profiles: {available}."
        ) from error
