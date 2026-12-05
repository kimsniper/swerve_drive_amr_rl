# Copyright 2026 Mezael Docoy
#
# Licensed under the Apache License, Version 2.0.

from pathlib import Path
import json
import shutil
import subprocess
import sys


root = Path(
    "/tmp/swerve_configurable_ppo_workflow"
)
run_root = root / "run"
log_root = root / "logs"

if root.exists():
    shutil.rmtree(root)

command = [
    sys.executable,
    "-m",
    (
        "swerve_drive_amr.training."
        "train_swerve_obstacle_curriculum_ppo"
    ),
    "--total-timesteps",
    "1024",
    "--num-environments",
    "2",
    "--start-method",
    "fork",
    "--learning-rate",
    "0.0001",
    "--n-steps",
    "512",
    "--batch-size",
    "256",
    "--n-epochs",
    "5",
    "--gamma",
    "0.98",
    "--gae-lambda",
    "0.90",
    "--clip-range",
    "0.10",
    "--ent-coef",
    "0.01",
    "--vf-coef",
    "0.75",
    "--max-grad-norm",
    "1.0",
    "--policy-hidden-sizes",
    "128,64",
    "--checkpoint-frequency",
    "1024",
    "--evaluation-frequency",
    "1024",
    "--evaluation-episodes",
    "1",
    "--evaluation-seed-start",
    "100",
    "--curriculum-timesteps",
    "1024",
    "--seed",
    "100",
    "--device",
    "cpu",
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

expected_values = (
    "observation_shape=(2, 51)",
    "ppo_learning_rate=0.0001",
    "ppo_n_steps=512",
    "ppo_batch_size=256",
    "ppo_n_epochs=5",
    "ppo_gamma=0.98",
    "ppo_gae_lambda=0.9",
    "ppo_clip_range=0.1",
    "ppo_ent_coef=0.01",
    "ppo_vf_coef=0.75",
    "ppo_max_grad_norm=1.0",
    "ppo_policy_hidden_sizes=(128, 64)",
)

for expected in expected_values:
    assert expected in completed.stdout, expected

assert (
    run_root
    / "swerve_obstacle_curriculum_ppo_final.zip"
).is_file()
assert (
    run_root
    / "swerve_obstacle_curriculum_ppo_vecnormalize.pkl"
).is_file()
assert (
    run_root
    / "training_manifest.json"
).is_file()

manifest = json.loads(
    (
        run_root
        / "training_manifest.json"
    ).read_text(
        encoding="utf-8"
    )
)

expected_configuration = {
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
}

assert (
    manifest["ppo_configuration"]
    == expected_configuration
)

shutil.rmtree(
    root,
    ignore_errors=True,
)

print("Configurable PPO workflow test passed.")
