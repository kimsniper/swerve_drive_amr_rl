# Copyright 2026 Mezael Docoy
#
# Licensed under the Apache License, Version 2.0.

"""Portable JSON configuration for reproducible PPO experiments."""

from dataclasses import asdict
from dataclasses import dataclass
import json
from pathlib import Path
import re

from swerve_drive_amr.training.ppo_config import (
    PPOConfiguration,
    parse_hidden_sizes,
)


EXPERIMENT_CONFIGURATION_VERSION = 1

EXPERIMENT_NAME_PATTERN = re.compile(
    r"[A-Za-z0-9][A-Za-z0-9_.-]*"
)


@dataclass(frozen=True)
class ExperimentConfiguration:
    """Complete reproducible obstacle-curriculum training setup."""

    experiment_name: str
    total_timesteps: int = 1_000_000
    checkpoint_frequency: int = 100_000
    seed: int = 0
    num_environments: int = 1
    start_method: str = "forkserver"
    device: str = "auto"
    curriculum_mode: str = "timesteps"
    promotion_consecutive_evaluations: int = 2
    curriculum_timesteps: int = 750_000
    evaluation_frequency: int = 100_000
    evaluation_episodes: int = 10
    evaluation_seed_start: int = 10_000
    ppo_configuration: PPOConfiguration = PPOConfiguration()
    version: int = EXPERIMENT_CONFIGURATION_VERSION

    def __post_init__(self):
        if self.version != EXPERIMENT_CONFIGURATION_VERSION:
            raise ValueError(
                "Unsupported experiment configuration version"
            )

        if not EXPERIMENT_NAME_PATTERN.fullmatch(
            self.experiment_name
        ):
            raise ValueError(
                "experiment_name must contain only letters, numbers, "
                "periods, underscores, and hyphens"
            )

        for name, value in (
            (
                "total_timesteps",
                self.total_timesteps,
            ),
            (
                "checkpoint_frequency",
                self.checkpoint_frequency,
            ),
            (
                "num_environments",
                self.num_environments,
            ),
            (
                "promotion_consecutive_evaluations",
                self.promotion_consecutive_evaluations,
            ),
            (
                "curriculum_timesteps",
                self.curriculum_timesteps,
            ),
            (
                "evaluation_frequency",
                self.evaluation_frequency,
            ),
            (
                "evaluation_episodes",
                self.evaluation_episodes,
            ),
        ):
            if int(value) <= 0:
                raise ValueError(
                    f"{name} must be greater than zero"
                )

        if self.start_method not in {
            "forkserver",
            "spawn",
            "fork",
        }:
            raise ValueError(
                "start_method must be forkserver, spawn, or fork"
            )

        if self.curriculum_mode not in {
            "timesteps",
            "performance",
        }:
            raise ValueError(
                "curriculum_mode must be timesteps or performance"
            )

        if not isinstance(
            self.ppo_configuration,
            PPOConfiguration,
        ):
            raise TypeError(
                "ppo_configuration must be PPOConfiguration"
            )

        self.ppo_configuration.validate_rollout(
            self.num_environments
        )

    def json_values(self):
        """Return a stable JSON-compatible mapping."""

        values = asdict(self)
        values["ppo_configuration"] = (
            self.ppo_configuration.manifest_values()
        )

        return values

    def trainer_values(self):
        """Return trainer argument names and normalized values."""

        values = self.json_values()
        values.pop("version")
        values.pop("experiment_name")

        hidden_sizes = values[
            "ppo_configuration"
        ]["policy_hidden_sizes"]

        values.update(
            values.pop("ppo_configuration")
        )
        values["policy_hidden_sizes"] = tuple(
            hidden_sizes
        )

        return values


def experiment_configuration_from_values(values):
    """Build and validate a configuration mapping."""

    if not isinstance(values, dict):
        raise TypeError(
            "Experiment configuration JSON must contain an object"
        )

    allowed = {
        field_name
        for field_name in (
            "version",
            "experiment_name",
            "total_timesteps",
            "checkpoint_frequency",
            "seed",
            "num_environments",
            "start_method",
            "device",
            "curriculum_mode",
            "promotion_consecutive_evaluations",
            "curriculum_timesteps",
            "evaluation_frequency",
            "evaluation_episodes",
            "evaluation_seed_start",
            "ppo_configuration",
        )
    }

    unknown = set(values) - allowed

    if unknown:
        raise ValueError(
            "Unknown experiment configuration fields: "
            + ", ".join(sorted(unknown))
        )

    normalized = dict(values)

    if "experiment_name" not in normalized:
        raise ValueError(
            "experiment_name is required"
        )

    ppo_values = normalized.get(
        "ppo_configuration",
        {},
    )

    if not isinstance(ppo_values, dict):
        raise TypeError(
            "ppo_configuration must contain an object"
        )

    ppo_values = dict(ppo_values)

    if "policy_hidden_sizes" in ppo_values:
        ppo_values["policy_hidden_sizes"] = (
            parse_hidden_sizes(
                ppo_values[
                    "policy_hidden_sizes"
                ]
            )
        )

    normalized["ppo_configuration"] = (
        PPOConfiguration(**ppo_values)
    )

    return ExperimentConfiguration(
        **normalized
    )


def read_experiment_configuration(path):
    """Read and validate one JSON experiment configuration."""

    configuration_path = Path(path).resolve()

    if not configuration_path.is_file():
        raise FileNotFoundError(
            "Experiment configuration is missing: "
            f"{configuration_path}"
        )

    values = json.loads(
        configuration_path.read_text(
            encoding="utf-8"
        )
    )

    return experiment_configuration_from_values(
        values
    )


def write_experiment_configuration(
    path,
    configuration,
):
    """Write one experiment configuration atomically."""

    if not isinstance(
        configuration,
        ExperimentConfiguration,
    ):
        raise TypeError(
            "configuration must be ExperimentConfiguration"
        )

    configuration_path = Path(path).resolve()
    configuration_path.parent.mkdir(
        parents=True,
        exist_ok=True,
    )

    temporary_path = (
        configuration_path.parent
        / f".{configuration_path.name}.tmp"
    )

    temporary_path.write_text(
        json.dumps(
            configuration.json_values(),
            indent=2,
            sort_keys=True,
        )
        + "\n",
        encoding="utf-8",
    )
    temporary_path.replace(
        configuration_path
    )

    return configuration_path
