# Copyright 2026 Mezael Docoy
#
# Licensed under the Apache License, Version 2.0.

from dataclasses import replace

from swerve_drive_amr.training.evaluation import (
    EvaluationMetrics,
)
from swerve_drive_amr.training.promotion import (
    CurriculumPromotionPolicy,
    DEFAULT_PROMOTION_THRESHOLDS,
    PerformanceCurriculumCallback,
    PromotionThreshold,
    metrics_meet_threshold,
    validate_promotion_thresholds,
)


passing = EvaluationMetrics(
    timesteps=10000,
    episodes=20,
    successes=16,
    collisions=1,
    truncations=3,
    success_rate=0.80,
    collision_rate=0.05,
    truncation_rate=0.15,
    mean_reward=10.0,
    mean_steps=500.0,
    mean_final_distance_to_goal=0.2,
    mean_minimum_obstacle_distance=0.7,
)

assert metrics_meet_threshold(
    passing,
    DEFAULT_PROMOTION_THRESHOLDS[0],
)

assert not metrics_meet_threshold(
    replace(
        passing,
        successes=12,
        success_rate=0.60,
    ),
    DEFAULT_PROMOTION_THRESHOLDS[0],
)

assert not metrics_meet_threshold(
    replace(
        passing,
        collisions=3,
        collision_rate=0.15,
    ),
    DEFAULT_PROMOTION_THRESHOLDS[0],
)

assert not metrics_meet_threshold(
    replace(
        passing,
        truncations=7,
        truncation_rate=0.35,
    ),
    DEFAULT_PROMOTION_THRESHOLDS[0],
)

policy = CurriculumPromotionPolicy(
    required_consecutive_evaluations=2,
)

assert (
    policy.current_stage.name
    == "path_tracking"
)
assert not policy.is_final_stage

assert not policy.observe(passing)
assert (
    policy.consecutive_qualifying_evaluations
    == 1
)

failed = replace(
    passing,
    successes=0,
    success_rate=0.0,
    truncations=20,
    truncation_rate=1.0,
)

assert not policy.observe(failed)
assert (
    policy.consecutive_qualifying_evaluations
    == 0
)

assert not policy.observe(passing)
assert policy.observe(passing)
assert (
    policy.current_stage.name
    == "simple_bypass"
)

policy.restore_stage(
    "curved_bypass"
)

assert (
    policy.current_stage.name
    == "curved_bypass"
)
assert not policy.observe(passing)
assert policy.observe(passing)
assert (
    policy.current_stage.name
    == "full_randomization"
)
assert policy.is_final_stage
assert not policy.observe(passing)

try:
    policy.restore_stage("missing")
except ValueError:
    pass
else:
    raise AssertionError(
        "Unknown promotion stage was accepted."
    )

for values in (
    (
        -0.01,
        0.1,
        0.1,
    ),
    (
        0.7,
        1.01,
        0.1,
    ),
    (
        0.7,
        0.1,
        1.01,
    ),
):
    try:
        PromotionThreshold(
            minimum_success_rate=values[0],
            maximum_collision_rate=values[1],
            maximum_truncation_rate=values[2],
        )
    except ValueError:
        pass
    else:
        raise AssertionError(
            "Invalid threshold was accepted."
        )

try:
    validate_promotion_thresholds(
        DEFAULT_PROMOTION_THRESHOLDS[:2]
    )
except ValueError:
    pass
else:
    raise AssertionError(
        "Invalid threshold count was accepted."
    )

try:
    CurriculumPromotionPolicy(
        required_consecutive_evaluations=0
    )
except ValueError:
    pass
else:
    raise AssertionError(
        "Invalid consecutive count was accepted."
    )



class FakeVectorEnvironment:
    def __init__(self):
        self.stage_names = []

    def env_method(
        self,
        method_name,
        stage_name,
    ):
        assert (
            method_name
            == "set_curriculum_stage"
        )
        self.stage_names.append(
            stage_name
        )


training_environment = (
    FakeVectorEnvironment()
)
evaluation_environment = (
    FakeVectorEnvironment()
)

class FakeModel:
    def __init__(self, environment):
        self.environment = environment

    def get_env(self):
        return self.environment


callback = PerformanceCurriculumCallback(
    required_consecutive_evaluations=1,
    evaluation_environment=(
        evaluation_environment
    ),
    initial_stage="simple_bypass",
    verbose=0,
)
callback.model = FakeModel(
    training_environment
)

callback._on_training_start()

assert training_environment.stage_names == [
    "simple_bypass",
]
assert evaluation_environment.stage_names == [
    "simple_bypass",
]

assert callback.observe_metrics(passing)

assert (
    callback.current_stage.name
    == "curved_bypass"
)
assert training_environment.stage_names[-1] == (
    "curved_bypass"
)
assert evaluation_environment.stage_names[-1] == (
    "curved_bypass"
)

print(
    "Curriculum promotion unit tests passed."
)
