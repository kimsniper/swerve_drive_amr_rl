# Copyright 2026 Mezael Docoy
#
# Licensed under the Apache License, Version 2.0.

import json
from pathlib import Path
import shutil

from swerve_drive_amr.training.experiment_config import (
    EXPERIMENT_CONFIGURATION_VERSION,
    ExperimentConfiguration,
    experiment_configuration_from_values,
    read_experiment_configuration,
    write_experiment_configuration,
)
from swerve_drive_amr.training.ppo_config import (
    PPOConfiguration,
)


root = Path(
    "/tmp/swerve_experiment_configuration_test"
)

if root.exists():
    shutil.rmtree(root)

path = root / "nested" / "experiment.json"

configuration = ExperimentConfiguration(
    experiment_name="unit-test",
    total_timesteps=4096,
    checkpoint_frequency=2048,
    seed=100,
    num_environments=2,
    start_method="fork",
    device="cpu",
    curriculum_mode="performance",
    promotion_consecutive_evaluations=3,
    curriculum_timesteps=8192,
    evaluation_frequency=2048,
    evaluation_episodes=4,
    evaluation_seed_start=1000,
    ppo_configuration=PPOConfiguration(
        learning_rate=0.0001,
        n_steps=512,
        batch_size=256,
        n_epochs=5,
        gamma=0.98,
        gae_lambda=0.90,
        clip_range=0.10,
        ent_coef=0.01,
        vf_coef=0.75,
        max_grad_norm=1.0,
        policy_hidden_sizes=(
            128,
            64,
        ),
    ),
)

written = write_experiment_configuration(
    path,
    configuration,
)

assert written == path.resolve()
assert path.is_file()

loaded = read_experiment_configuration(
    path
)

assert loaded == configuration
assert loaded.version == (
    EXPERIMENT_CONFIGURATION_VERSION
)
assert loaded.ppo_configuration == (
    configuration.ppo_configuration
)

values = loaded.json_values()

assert values["experiment_name"] == (
    "unit-test"
)
assert values["ppo_configuration"][
    "policy_hidden_sizes"
] == [
    128,
    64,
]

trainer_values = loaded.trainer_values()

assert trainer_values[
    "total_timesteps"
] == 4096
assert trainer_values[
    "num_environments"
] == 2
assert trainer_values[
    "policy_hidden_sizes"
] == (
    128,
    64,
)
assert "version" not in trainer_values
assert "experiment_name" not in trainer_values
assert "ppo_configuration" not in trainer_values

round_trip = (
    experiment_configuration_from_values(
        json.loads(
            path.read_text(
                encoding="utf-8"
            )
        )
    )
)

assert round_trip == configuration

try:
    experiment_configuration_from_values(
        {
            "experiment_name": "test",
            "unknown": True,
        }
    )
except ValueError:
    pass
else:
    raise AssertionError(
        "Unknown configuration field was accepted."
    )

for name in (
    "",
    "contains spaces",
    "/absolute",
    "../escape",
):
    try:
        ExperimentConfiguration(
            experiment_name=name
        )
    except ValueError:
        pass
    else:
        raise AssertionError(
            f"Invalid experiment name was accepted: {name}"
        )

try:
    experiment_configuration_from_values(
        []
    )
except TypeError:
    pass
else:
    raise AssertionError(
        "Non-object configuration was accepted."
    )

try:
    experiment_configuration_from_values(
        {
            "experiment_name": "test",
            "version": 999,
        }
    )
except ValueError:
    pass
else:
    raise AssertionError(
        "Unsupported version was accepted."
    )

try:
    experiment_configuration_from_values(
        {
            "experiment_name": "test",
            "num_environments": 2,
            "ppo_configuration": {
                "n_steps": 100,
                "batch_size": 64,
            },
        }
    )
except ValueError:
    pass
else:
    raise AssertionError(
        "Invalid rollout configuration was accepted."
    )

shutil.rmtree(
    root,
    ignore_errors=True,
)

print(
    "Experiment configuration unit tests passed."
)
