# Copyright 2026 Mezael Docoy
#
# Licensed under the Apache License, Version 2.0.

from dataclasses import replace

from swerve_drive_amr.training.ppo_config import (
    PPOConfiguration,
    parse_hidden_sizes,
)


configuration = PPOConfiguration()

assert configuration.learning_rate == 3e-4
assert configuration.n_steps == 2048
assert configuration.batch_size == 64
assert configuration.n_epochs == 10
assert configuration.gamma == 0.99
assert configuration.gae_lambda == 0.95
assert configuration.clip_range == 0.2
assert configuration.ent_coef == 0.0
assert configuration.vf_coef == 0.5
assert configuration.max_grad_norm == 0.5
assert configuration.policy_hidden_sizes == (
    256,
    256,
)

assert configuration.validate_rollout(1) == 2048
assert configuration.validate_rollout(2) == 4096
assert configuration.validate_rollout(4) == 8192

arguments = configuration.model_arguments()

assert arguments["learning_rate"] == 3e-4
assert arguments["n_steps"] == 2048
assert arguments["batch_size"] == 64
assert arguments["policy_kwargs"] == {
    "net_arch": [256, 256],
}

manifest_values = (
    configuration.manifest_values()
)

assert manifest_values[
    "policy_hidden_sizes"
] == [
    256,
    256,
]

assert parse_hidden_sizes(
    "256,256"
) == (
    256,
    256,
)

assert parse_hidden_sizes(
    "512, 256, 128"
) == (
    512,
    256,
    128,
)

assert parse_hidden_sizes(
    (64, 32)
) == (
    64,
    32,
)

custom = PPOConfiguration(
    learning_rate=1e-4,
    n_steps=512,
    batch_size=256,
    n_epochs=5,
    gamma=0.98,
    gae_lambda=0.90,
    clip_range=0.1,
    ent_coef=0.01,
    vf_coef=0.75,
    max_grad_norm=1.0,
    policy_hidden_sizes=(
        512,
        256,
        128,
    ),
)

assert custom.validate_rollout(2) == 1024
assert custom.model_arguments()[
    "policy_kwargs"
]["net_arch"] == [
    512,
    256,
    128,
]

invalid_configurations = (
    {"learning_rate": 0.0},
    {"n_steps": 0},
    {"batch_size": 0},
    {"n_epochs": 0},
    {"gamma": 0.0},
    {"gamma": 1.01},
    {"gae_lambda": 0.0},
    {"gae_lambda": 1.01},
    {"clip_range": 0.0},
    {"clip_range": 1.01},
    {"ent_coef": -0.01},
    {"vf_coef": -0.01},
    {"max_grad_norm": 0.0},
    {"policy_hidden_sizes": ()},
    {"policy_hidden_sizes": (256, 0)},
)

for values in invalid_configurations:
    try:
        PPOConfiguration(**values)
    except ValueError:
        pass
    else:
        raise AssertionError(
            f"Invalid configuration accepted: {values}"
        )

nondivisible = replace(
    configuration,
    n_steps=100,
    batch_size=64,
)

try:
    nondivisible.validate_rollout(1)
except ValueError:
    pass
else:
    raise AssertionError(
        "Nondivisible rollout was accepted."
    )

for value in (
    "",
    "256,",
    "256,invalid",
    "256,0",
    "-1,256",
):
    try:
        parse_hidden_sizes(value)
    except ValueError:
        pass
    else:
        raise AssertionError(
            f"Invalid hidden sizes accepted: {value}"
        )

print("PPO configuration unit tests passed.")
