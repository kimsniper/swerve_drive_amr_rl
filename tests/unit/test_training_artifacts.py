# Copyright 2026 Mezael Docoy
#
# Licensed under the Apache License, Version 2.0.

from pathlib import Path
import json
import shutil

from swerve_drive_amr.training.artifacts import (
    ArtifactPair,
    TrainingManifest,
    discover_checkpoint_pairs,
    latest_checkpoint_pair,
    read_training_manifest,
    resolve_manifest_artifacts,
    write_training_manifest,
)


root = Path(
    "/tmp/swerve_training_artifacts_test"
)

if root.exists():
    shutil.rmtree(root)

checkpoints = root / "checkpoints"
checkpoints.mkdir(
    parents=True,
    exist_ok=False,
)

for name in (
    "run_1024_steps.zip",
    "run_vecnormalize_1024_steps.pkl",
    "run_2048_steps.zip",
    "run_vecnormalize_2048_steps.pkl",
    "run_4096_steps.zip",
    "other_8192_steps.zip",
    "other_vecnormalize_8192_steps.pkl",
):
    (checkpoints / name).touch()

pairs = discover_checkpoint_pairs(
    checkpoints,
    "run",
)

assert [
    pair.steps
    for pair in pairs
] == [
    1024,
    2048,
]

assert all(
    isinstance(pair, ArtifactPair)
    for pair in pairs
)

latest = latest_checkpoint_pair(
    checkpoints,
    "run",
)

assert latest.steps == 2048
assert (
    latest.model_path.name
    == "run_2048_steps.zip"
)
assert (
    latest.normalization_path.name
    == "run_vecnormalize_2048_steps.pkl"
)

try:
    latest_checkpoint_pair(
        checkpoints,
        "missing",
    )
except FileNotFoundError:
    pass
else:
    raise AssertionError(
        "Missing checkpoint prefix was accepted."
    )

model_path = root / "model.zip"
normalization_path = (
    root / "vecnormalize.pkl"
)

model_path.touch()
normalization_path.touch()

evaluation_directory = root / "evaluation"
evaluation_directory.mkdir()
evaluation_history = (
    evaluation_directory
    / "evaluation_history.jsonl"
)
best_model = (
    evaluation_directory / "best_model.zip"
)
best_normalization = (
    evaluation_directory
    / "best_vecnormalize.pkl"
)

evaluation_history.touch()
best_model.touch()
best_normalization.touch()

manifest = TrainingManifest(
    seed=100,
    total_timesteps=4096,
    model_path=model_path.name,
    normalization_path=(
        normalization_path.name
    ),
    latest_checkpoint_model=(
        "checkpoints/run_2048_steps.zip"
    ),
    latest_checkpoint_normalization=(
        "checkpoints/"
        "run_vecnormalize_2048_steps.pkl"
    ),
    latest_checkpoint_steps=2048,
    evaluation_history_path=(
        "evaluation/evaluation_history.jsonl"
    ),
    best_model_path=(
        "evaluation/best_model.zip"
    ),
    best_normalization_path=(
        "evaluation/best_vecnormalize.pkl"
    ),
    curriculum_mode="performance",
    curriculum_stage="simple_bypass",
    num_environments=4,
    start_method="spawn",
    ppo_configuration={
        "learning_rate": 0.0001,
        "n_steps": 1024,
        "batch_size": 128,
        "n_epochs": 5,
        "gamma": 0.98,
        "gae_lambda": 0.90,
        "clip_range": 0.10,
        "ent_coef": 0.01,
        "vf_coef": 0.75,
        "max_grad_norm": 1.0,
        "policy_hidden_sizes": [
            512,
            256,
        ],
    },
)

manifest_path = write_training_manifest(
    root,
    manifest,
)

assert manifest_path.is_file()

manifest_values = json.loads(
    manifest_path.read_text(
        encoding="utf-8"
    )
)

assert manifest_values["seed"] == 100
assert (
    manifest_values["total_timesteps"]
    == 4096
)

assert (
    manifest_values["num_environments"]
    == 4
)
assert (
    manifest_values["start_method"]
    == "spawn"
)

assert (
    manifest_values[
        "ppo_configuration"
    ]["n_steps"]
    == 1024
)
assert (
    manifest_values[
        "ppo_configuration"
    ]["policy_hidden_sizes"]
    == [
        512,
        256,
    ]
)

loaded_manifest = read_training_manifest(
    root
)

assert loaded_manifest == manifest

resolved = resolve_manifest_artifacts(
    root
)

assert resolved.steps == 4096
assert resolved.model_path == (
    model_path.resolve()
)
assert resolved.normalization_path == (
    normalization_path.resolve()
)

try:
    TrainingManifest(
        seed=0,
        total_timesteps=0,
        model_path="model.zip",
        normalization_path=(
            "vecnormalize.pkl"
        ),
        latest_checkpoint_model=None,
        latest_checkpoint_normalization=None,
        latest_checkpoint_steps=None,
    )
except ValueError:
    pass
else:
    raise AssertionError(
        "Invalid total timesteps were accepted."
    )

try:
    TrainingManifest(
        seed=0,
        total_timesteps=1,
        model_path="model.zip",
        normalization_path=(
            "vecnormalize.pkl"
        ),
        latest_checkpoint_model=(
            "checkpoint.zip"
        ),
        latest_checkpoint_normalization=None,
        latest_checkpoint_steps=1,
    )
except ValueError:
    pass
else:
    raise AssertionError(
        "Incomplete checkpoint fields were "
        "accepted."
    )

shutil.rmtree(
    root,
    ignore_errors=True,
)

print("Training artifact tests passed.")
