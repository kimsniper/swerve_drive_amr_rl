"""PPO training profiles, factories, and entry points."""

from swerve_drive_amr.training.artifacts import (
    ArtifactPair,
    TrainingManifest,
    discover_checkpoint_pairs,
    latest_checkpoint_pair,
    read_training_manifest,
    resolve_manifest_artifacts,
    write_training_manifest,
)

from swerve_drive_amr.training.profile_runner import (
    create_model,
    create_vector_environment,
    make_environment,
    run_training_profile,
)
from swerve_drive_amr.training.profiles import (
    TRAINING_PROFILES,
    TrainingProfile,
    get_training_profile,
)


__all__ = [
    "ArtifactPair",
    "TrainingManifest",
    "TRAINING_PROFILES",
    "TrainingProfile",
    "create_model",
    "create_vector_environment",
    "get_training_profile",
    "make_environment",
    "run_training_profile",
    "discover_checkpoint_pairs",
    "latest_checkpoint_pair",
    "read_training_manifest",
    "resolve_manifest_artifacts",
    "write_training_manifest",
]
