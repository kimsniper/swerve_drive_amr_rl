# Copyright 2026 Mezael Docoy
#
# Licensed under the Apache License, Version 2.0.

"""Staged difficulty schedule for obstacle-aware PPO training."""

from dataclasses import dataclass

from stable_baselines3.common.callbacks import BaseCallback


@dataclass(frozen=True)
class CurriculumStage:
    """One stage in the obstacle-training curriculum."""

    name: str
    minimum_progress: float
    scenario_types: tuple[str, ...]
    offset_scale: float
    path_scale: float
    friction_scale: float

    def __post_init__(self):
        if not self.name:
            raise ValueError(
                "name must not be empty"
            )

        if not (
            0.0
            <= self.minimum_progress
            <= 1.0
        ):
            raise ValueError(
                "minimum_progress must be in [0, 1]"
            )

        if not self.scenario_types:
            raise ValueError(
                "scenario_types must not be empty"
            )

        for value_name, value in (
            (
                "offset_scale",
                self.offset_scale,
            ),
            (
                "path_scale",
                self.path_scale,
            ),
            (
                "friction_scale",
                self.friction_scale,
            ),
        ):
            if not 0.0 <= value <= 1.0:
                raise ValueError(
                    f"{value_name} must be in [0, 1]"
                )


DEFAULT_CURRICULUM_STAGES = (
    CurriculumStage(
        name="path_tracking",
        minimum_progress=0.0,
        scenario_types=(
            "straight",
        ),
        offset_scale=0.25,
        path_scale=0.90,
        friction_scale=0.0,
    ),
    CurriculumStage(
        name="simple_bypass",
        minimum_progress=0.25,
        scenario_types=(
            "straight",
            "single_turn",
        ),
        offset_scale=0.50,
        path_scale=0.93,
        friction_scale=0.35,
    ),
    CurriculumStage(
        name="curved_bypass",
        minimum_progress=0.50,
        scenario_types=(
            "straight",
            "single_turn",
            "s_curve",
        ),
        offset_scale=0.75,
        path_scale=0.97,
        friction_scale=0.70,
    ),
    CurriculumStage(
        name="full_randomization",
        minimum_progress=0.75,
        scenario_types=(
            "straight",
            "single_turn",
            "s_curve",
            "randomized_curve",
        ),
        offset_scale=1.0,
        path_scale=1.0,
        friction_scale=1.0,
    ),
)


def validate_curriculum_stages(stages):
    """Validate and return an immutable stage tuple."""

    values = tuple(stages)

    if not values:
        raise ValueError(
            "At least one curriculum stage is required"
        )

    if values[0].minimum_progress != 0.0:
        raise ValueError(
            "The first stage must start at progress 0"
        )

    previous_progress = -1.0
    names = set()

    for stage in values:
        if not isinstance(
            stage,
            CurriculumStage,
        ):
            raise TypeError(
                "Every stage must be a CurriculumStage"
            )

        if stage.name in names:
            raise ValueError(
                f"Duplicate curriculum stage: {stage.name}"
            )

        if (
            stage.minimum_progress
            <= previous_progress
        ):
            raise ValueError(
                "Stage progress values must increase"
            )

        names.add(stage.name)
        previous_progress = (
            stage.minimum_progress
        )

    return values


def curriculum_stage_for_progress(
    progress,
    stages=DEFAULT_CURRICULUM_STAGES,
):
    """Return the active stage for normalized progress."""

    progress = float(progress)

    if not 0.0 <= progress <= 1.0:
        raise ValueError(
            "progress must be in [0, 1]"
        )

    values = validate_curriculum_stages(
        stages
    )
    selected = values[0]

    for stage in values:
        if progress < stage.minimum_progress:
            break

        selected = stage

    return selected

class CurriculumProgressCallback(BaseCallback):
    """Advance staged environments from cumulative timesteps."""

    def __init__(
        self,
        curriculum_timesteps,
        verbose=1,
    ):
        super().__init__(verbose=verbose)

        if curriculum_timesteps <= 0:
            raise ValueError(
                "curriculum_timesteps must be greater than zero"
            )

        self.curriculum_timesteps = int(
            curriculum_timesteps
        )
        self.current_progress = None
        self.current_stage = None

    def _set_progress(self):
        progress = min(
            max(
                self.num_timesteps
                / self.curriculum_timesteps,
                0.0,
            ),
            1.0,
        )

        self.training_env.env_method(
            "set_training_progress",
            progress,
        )

        stage_names = self.training_env.get_attr(
            "curriculum_stage"
        )
        stage_name = stage_names[0].name

        stage_changed = (
            stage_name != self.current_stage
        )

        self.current_progress = progress
        self.current_stage = stage_name

        if self.verbose and stage_changed:
            print(
                "curriculum "
                f"timesteps={self.num_timesteps} "
                f"progress={progress:.6f} "
                f"stage={stage_name}"
            )

    def _on_training_start(self):
        self._set_progress()

    def _on_rollout_start(self):
        self._set_progress()

    def _on_step(self):
        return True

