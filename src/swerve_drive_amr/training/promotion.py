# Copyright 2026 Mezael Docoy
#
# Licensed under the Apache License, Version 2.0.

"""Performance-based promotion for staged curriculum training."""

from dataclasses import dataclass

from stable_baselines3.common.callbacks import BaseCallback

from swerve_drive_amr.training.curriculum import (
    DEFAULT_CURRICULUM_STAGES,
    validate_curriculum_stages,
)
from swerve_drive_amr.training.evaluation import (
    EvaluationMetrics,
)


@dataclass(frozen=True)
class PromotionThreshold:
    """Required evaluation quality for one stage promotion."""

    minimum_success_rate: float
    maximum_collision_rate: float
    maximum_truncation_rate: float

    def __post_init__(self):
        for name, value in (
            (
                "minimum_success_rate",
                self.minimum_success_rate,
            ),
            (
                "maximum_collision_rate",
                self.maximum_collision_rate,
            ),
            (
                "maximum_truncation_rate",
                self.maximum_truncation_rate,
            ),
        ):
            if not 0.0 <= value <= 1.0:
                raise ValueError(
                    f"{name} must be in [0, 1]"
                )


DEFAULT_PROMOTION_THRESHOLDS = (
    PromotionThreshold(
        minimum_success_rate=0.70,
        maximum_collision_rate=0.10,
        maximum_truncation_rate=0.30,
    ),
    PromotionThreshold(
        minimum_success_rate=0.65,
        maximum_collision_rate=0.10,
        maximum_truncation_rate=0.35,
    ),
    PromotionThreshold(
        minimum_success_rate=0.60,
        maximum_collision_rate=0.15,
        maximum_truncation_rate=0.40,
    ),
)


def validate_promotion_thresholds(
    thresholds,
    stages=DEFAULT_CURRICULUM_STAGES,
):
    """Validate one threshold for every promotable stage."""

    stage_values = validate_curriculum_stages(
        stages
    )
    threshold_values = tuple(
        thresholds
    )

    expected_count = (
        len(stage_values) - 1
    )

    if len(threshold_values) != expected_count:
        raise ValueError(
            "Promotion threshold count must equal "
            "the number of promotable stages"
        )

    for threshold in threshold_values:
        if not isinstance(
            threshold,
            PromotionThreshold,
        ):
            raise TypeError(
                "Every threshold must be a "
                "PromotionThreshold"
            )

    return threshold_values


def metrics_meet_threshold(
    metrics,
    threshold,
):
    """Return whether evaluation metrics meet one threshold."""

    if not isinstance(
        metrics,
        EvaluationMetrics,
    ):
        raise TypeError(
            "metrics must be EvaluationMetrics"
        )

    if not isinstance(
        threshold,
        PromotionThreshold,
    ):
        raise TypeError(
            "threshold must be a PromotionThreshold"
        )

    return (
        metrics.success_rate
        >= threshold.minimum_success_rate
        and metrics.collision_rate
        <= threshold.maximum_collision_rate
        and metrics.truncation_rate
        <= threshold.maximum_truncation_rate
    )


class CurriculumPromotionPolicy:
    """Promote after consecutive qualifying evaluations."""

    def __init__(
        self,
        required_consecutive_evaluations=2,
        thresholds=DEFAULT_PROMOTION_THRESHOLDS,
        stages=DEFAULT_CURRICULUM_STAGES,
    ):
        if required_consecutive_evaluations <= 0:
            raise ValueError(
                "required_consecutive_evaluations "
                "must be greater than zero"
            )

        self.stages = validate_curriculum_stages(
            stages
        )
        self.thresholds = (
            validate_promotion_thresholds(
                thresholds,
                self.stages,
            )
        )
        self.required_consecutive_evaluations = int(
            required_consecutive_evaluations
        )

        self.stage_index = 0
        self.consecutive_qualifying_evaluations = 0

    @property
    def current_stage(self):
        """Return the active stage definition."""

        return self.stages[
            self.stage_index
        ]

    @property
    def is_final_stage(self):
        """Return whether no later stage exists."""

        return (
            self.stage_index
            == len(self.stages) - 1
        )

    def restore_stage(self, stage_name):
        """Restore a known stage without recording an evaluation."""

        matches = [
            index
            for index, stage in enumerate(
                self.stages
            )
            if stage.name == stage_name
        ]

        if not matches:
            raise ValueError(
                f"Unknown curriculum stage: {stage_name}"
            )

        self.stage_index = matches[0]
        self.consecutive_qualifying_evaluations = 0

    def observe(self, metrics):
        """Record metrics and return whether promotion occurred."""

        if self.is_final_stage:
            self.consecutive_qualifying_evaluations = 0
            return False

        threshold = self.thresholds[
            self.stage_index
        ]

        if metrics_meet_threshold(
            metrics,
            threshold,
        ):
            self.consecutive_qualifying_evaluations += 1
        else:
            self.consecutive_qualifying_evaluations = 0

        if (
            self.consecutive_qualifying_evaluations
            < self.required_consecutive_evaluations
        ):
            return False

        self.stage_index += 1
        self.consecutive_qualifying_evaluations = 0

        return True

class PerformanceCurriculumCallback(BaseCallback):
    """Apply evaluation-driven promotions to training environments."""

    def __init__(
        self,
        required_consecutive_evaluations=2,
        thresholds=DEFAULT_PROMOTION_THRESHOLDS,
        stages=DEFAULT_CURRICULUM_STAGES,
        evaluation_environment=None,
        initial_stage=None,
        verbose=1,
    ):
        super().__init__(verbose=verbose)

        self.policy = CurriculumPromotionPolicy(
            required_consecutive_evaluations=(
                required_consecutive_evaluations
            ),
            thresholds=thresholds,
            stages=stages,
        )
        self.latest_metrics = None
        self.evaluation_environment = (
            evaluation_environment
        )

        if initial_stage is not None:
            self.policy.restore_stage(
                initial_stage
            )

    @property
    def current_stage(self):
        """Return the active stage definition."""

        return self.policy.current_stage

    def _apply_stage(self):
        self.training_env.env_method(
            "set_curriculum_stage",
            self.current_stage.name,
        )

        if (
            self.evaluation_environment
            is not None
        ):
            self.evaluation_environment.env_method(
                "set_curriculum_stage",
                self.current_stage.name,
            )

    def _on_training_start(self):
        self._apply_stage()

    def _on_step(self):
        return True

    def observe_metrics(self, metrics):
        """Record evaluation metrics and apply any promotion."""

        self.latest_metrics = metrics
        promoted = self.policy.observe(
            metrics
        )

        if not promoted:
            return False

        self._apply_stage()

        if self.verbose:
            print(
                "curriculum promotion "
                f"timesteps={metrics.timesteps} "
                f"stage={self.current_stage.name} "
                f"success_rate={metrics.success_rate:.3f} "
                f"collision_rate={metrics.collision_rate:.3f} "
                f"truncation_rate={metrics.truncation_rate:.3f}"
            )

        return True

