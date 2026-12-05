# Copyright 2026 Mezael Docoy
#
# Licensed under the Apache License, Version 2.0.

"""Validated PPO hyperparameter configuration."""

from dataclasses import asdict
from dataclasses import dataclass


@dataclass(frozen=True)
class PPOConfiguration:
    """Complete configurable PPO training contract."""

    learning_rate: float = 3e-4
    n_steps: int = 2048
    batch_size: int = 64
    n_epochs: int = 10
    gamma: float = 0.99
    gae_lambda: float = 0.95
    clip_range: float = 0.2
    ent_coef: float = 0.0
    vf_coef: float = 0.5
    max_grad_norm: float = 0.5
    policy_hidden_sizes: tuple[int, ...] = (
        256,
        256,
    )

    def __post_init__(self):
        if self.learning_rate <= 0.0:
            raise ValueError(
                "learning_rate must be greater than zero"
            )

        for name, value in (
            ("n_steps", self.n_steps),
            ("batch_size", self.batch_size),
            ("n_epochs", self.n_epochs),
        ):
            if int(value) <= 0:
                raise ValueError(
                    f"{name} must be greater than zero"
                )

        for name, value in (
            ("gamma", self.gamma),
            ("gae_lambda", self.gae_lambda),
        ):
            if not 0.0 < float(value) <= 1.0:
                raise ValueError(
                    f"{name} must be in (0, 1]"
                )

        if not 0.0 < self.clip_range <= 1.0:
            raise ValueError(
                "clip_range must be in (0, 1]"
            )

        if self.ent_coef < 0.0:
            raise ValueError(
                "ent_coef must not be negative"
            )

        if self.vf_coef < 0.0:
            raise ValueError(
                "vf_coef must not be negative"
            )

        if self.max_grad_norm <= 0.0:
            raise ValueError(
                "max_grad_norm must be greater than zero"
            )

        if not self.policy_hidden_sizes:
            raise ValueError(
                "policy_hidden_sizes must not be empty"
            )

        if any(
            int(size) <= 0
            for size in self.policy_hidden_sizes
        ):
            raise ValueError(
                "Every policy hidden size must be greater than zero"
            )

    def validate_rollout(
        self,
        num_environments,
    ):
        """Validate rollout and minibatch compatibility."""

        count = int(num_environments)

        if count <= 0:
            raise ValueError(
                "num_environments must be greater than zero"
            )

        rollout_samples = (
            self.n_steps * count
        )

        if (
            rollout_samples
            % self.batch_size
            != 0
        ):
            raise ValueError(
                "n_steps * num_environments must be "
                "divisible by batch_size"
            )

        return rollout_samples

    def model_arguments(self):
        """Return Stable-Baselines3 PPO keyword arguments."""

        return {
            "learning_rate": self.learning_rate,
            "n_steps": self.n_steps,
            "batch_size": self.batch_size,
            "n_epochs": self.n_epochs,
            "gamma": self.gamma,
            "gae_lambda": self.gae_lambda,
            "clip_range": self.clip_range,
            "ent_coef": self.ent_coef,
            "vf_coef": self.vf_coef,
            "max_grad_norm": self.max_grad_norm,
            "policy_kwargs": {
                "net_arch": list(
                    self.policy_hidden_sizes
                ),
            },
        }

    def manifest_values(self):
        """Return a JSON-compatible configuration mapping."""

        values = asdict(self)
        values["policy_hidden_sizes"] = list(
            self.policy_hidden_sizes
        )

        return values


def parse_hidden_sizes(value):
    """Parse comma-separated positive hidden-layer sizes."""

    if isinstance(value, str):
        parts = [
            part.strip()
            for part in value.split(",")
        ]

        if (
            not parts
            or any(not part for part in parts)
        ):
            raise ValueError(
                "policy hidden sizes must be comma-separated integers"
            )

        try:
            sizes = tuple(
                int(part)
                for part in parts
            )
        except ValueError as error:
            raise ValueError(
                "policy hidden sizes must be comma-separated integers"
            ) from error
    else:
        sizes = tuple(
            int(part)
            for part in value
        )

    if (
        not sizes
        or any(size <= 0 for size in sizes)
    ):
        raise ValueError(
            "policy hidden sizes must be positive"
        )

    return sizes
