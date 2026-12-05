# Copyright 2026 Mezael Docoy
#
# Licensed under the Apache License, Version 2.0.

from dataclasses import replace
from pathlib import Path
import shutil

from swerve_drive_amr.training.evaluation import (
    EvaluationMetrics,
    TrainingEvaluationCallback,
    evaluation_score,
)


root = Path(
    "/tmp/swerve_training_evaluation_test"
)

if root.exists():
    shutil.rmtree(root)

metrics = EvaluationMetrics(
    timesteps=2048,
    episodes=4,
    successes=2,
    collisions=1,
    truncations=1,
    success_rate=0.5,
    collision_rate=0.25,
    truncation_rate=0.25,
    mean_reward=12.0,
    mean_steps=300.0,
    mean_final_distance_to_goal=0.4,
    mean_minimum_obstacle_distance=0.8,
)

assert evaluation_score(metrics) == (
    0.5,
    -0.25,
    -0.4,
    0.8,
    12.0,
)

more_success = replace(
    metrics,
    successes=3,
    success_rate=0.75,
)

assert (
    evaluation_score(more_success)
    > evaluation_score(metrics)
)

fewer_collisions = replace(
    metrics,
    collisions=0,
    collision_rate=0.0,
)

assert (
    evaluation_score(fewer_collisions)
    > evaluation_score(metrics)
)

closer_goal = replace(
    metrics,
    mean_final_distance_to_goal=0.2,
)

assert (
    evaluation_score(closer_goal)
    > evaluation_score(metrics)
)

try:
    EvaluationMetrics(
        timesteps=0,
        episodes=0,
        successes=0,
        collisions=0,
        truncations=0,
        success_rate=0.0,
        collision_rate=0.0,
        truncation_rate=0.0,
        mean_reward=0.0,
        mean_steps=0.0,
        mean_final_distance_to_goal=0.0,
        mean_minimum_obstacle_distance=0.0,
    )
except ValueError:
    pass
else:
    raise AssertionError(
        "Zero evaluation episodes were accepted."
    )

class FakeEnvironment:
    def close(self):
        self.closed = True

    def save(self, path):
        Path(path).touch()


environment = FakeEnvironment()
environment.closed = False

observed_metrics = []

callback = TrainingEvaluationCallback(
    evaluation_environment=environment,
    evaluation_frequency=1024,
    evaluation_episodes=4,
    seed_start=1000,
    output_directory=root,
    verbose=0,
    metrics_listeners=(
        observed_metrics.append,
    ),
)

assert callback.evaluation_frequency == 1024
assert callback.evaluation_episodes == 4
assert callback.seed_start == 1000
assert callback.best_score is None
assert callback.best_metrics is None
assert callback.metrics_listeners == (
    observed_metrics.append,
)

try:
    TrainingEvaluationCallback(
        evaluation_environment=environment,
        evaluation_frequency=1024,
        evaluation_episodes=4,
        seed_start=1000,
        output_directory=root,
        verbose=0,
        metrics_listeners=(object(),),
    )
except TypeError:
    pass
else:
    raise AssertionError(
        "A non-callable metrics listener was accepted."
    )

callback.close()
assert environment.closed

shutil.rmtree(
    root,
    ignore_errors=True,
)

print("Training evaluation unit tests passed.")
