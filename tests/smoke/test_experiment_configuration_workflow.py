# Copyright 2026 Mezael Docoy
#
# Licensed under the Apache License, Version 2.0.

import json
from pathlib import Path
import shutil
import subprocess
import sys


root = Path(
    "/tmp/swerve_experiment_configuration_workflow"
)
run_root = root / "run"
log_root = root / "logs"
config_path = root / "experiment.json"
effective_config_path = (
    root / "effective.json"
)

if root.exists():
    shutil.rmtree(root)

root.mkdir(
    parents=True,
    exist_ok=False,
)

configuration = {
    "version": 1,
    "experiment_name": "smoke-preset",
    "total_timesteps": 1024,
    "checkpoint_frequency": 1024,
    "seed": 100,
    "num_environments": 2,
    "start_method": "fork",
    "device": "cpu",
    "curriculum_mode": "timesteps",
    "promotion_consecutive_evaluations": 2,
    "curriculum_timesteps": 1024,
    "evaluation_frequency": 1024,
    "evaluation_episodes": 1,
    "evaluation_seed_start": 100,
    "ppo_configuration": {
        "learning_rate": 0.0001,
        "n_steps": 512,
        "batch_size": 256,
        "n_epochs": 5,
        "gamma": 0.98,
        "gae_lambda": 0.90,
        "clip_range": 0.10,
        "ent_coef": 0.01,
        "vf_coef": 0.75,
        "max_grad_norm": 1.0,
        "policy_hidden_sizes": [
            128,
            64,
        ],
    },
}

config_path.write_text(
    json.dumps(
        configuration,
        indent=2,
        sort_keys=True,
    )
    + "\n",
    encoding="utf-8",
)

command = [
    sys.executable,
    "-m",
    (
        "swerve_drive_amr.training."
        "train_swerve_obstacle_curriculum_ppo"
    ),
    "--config",
    str(config_path),
    "--experiment-name",
    "smoke-override",
    "--write-config",
    str(effective_config_path),
    "--output-directory",
    str(run_root),
    "--log-directory",
    str(log_root),
]

completed = subprocess.run(
    command,
    check=True,
    capture_output=True,
    text=True,
)

print(completed.stdout)

for expected in (
    "experiment_name=smoke-override",
    "total_timesteps=1024",
    "observation_shape=(2, 51)",
    "ppo_learning_rate=0.0001",
    "ppo_n_steps=512",
    "ppo_batch_size=256",
):
    assert expected in completed.stdout, expected

manifest = json.loads(
    (
        run_root
        / "training_manifest.json"
    ).read_text(
        encoding="utf-8"
    )
)

assert (
    manifest["experiment_name"]
    == "smoke-override"
)
assert manifest[
    "created_from_preset"
] is True
assert manifest[
    "experiment_configuration_path"
] == str(config_path.resolve())
assert (
    manifest["ppo_configuration"]
    == configuration[
        "ppo_configuration"
    ]
)

assert effective_config_path.is_file()

effective = json.loads(
    effective_config_path.read_text(
        encoding="utf-8"
    )
)

assert effective["experiment_name"] == "smoke-override"
assert effective["total_timesteps"] == 1024
assert effective["num_environments"] == 2
assert (
    effective["ppo_configuration"]
    == configuration["ppo_configuration"]
)
assert (
    "written_configuration_path="
    + str(effective_config_path.resolve())
    in completed.stdout
)

shutil.rmtree(
    root,
    ignore_errors=True,
)

print(
    "Experiment configuration workflow test passed."
)
