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

from swerve_drive_amr.training.curriculum import (
    CurriculumProgressCallback,
    CurriculumStage,
    DEFAULT_CURRICULUM_STAGES,
    curriculum_stage_for_progress,
    validate_curriculum_stages,
)
from swerve_drive_amr.training.evaluation import (
    EvaluationMetrics,
    TrainingEvaluationCallback,
    evaluate_deterministic_policy,
    evaluation_score,
)
from swerve_drive_amr.training.promotion import (
    CurriculumPromotionPolicy,
    DEFAULT_PROMOTION_THRESHOLDS,
    PerformanceCurriculumCallback,
    PromotionThreshold,
    metrics_meet_threshold,
    validate_promotion_thresholds,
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
    "CurriculumProgressCallback",
    "CurriculumPromotionPolicy",
    "CurriculumStage",
    "DEFAULT_PROMOTION_THRESHOLDS",
    "DEFAULT_CURRICULUM_STAGES",
    "EvaluationMetrics",
    "PerformanceCurriculumCallback",
    "PromotionThreshold",
    "TrainingEvaluationCallback",
    "TrainingManifest",
    "TRAINING_PROFILES",
    "TrainingProfile",
    "create_model",
    "create_vector_environment",
    "get_training_profile",
    "make_environment",
    "run_training_profile",
    "curriculum_stage_for_progress",
    "discover_checkpoint_pairs",
    "evaluate_deterministic_policy",
    "evaluation_score",
    "latest_checkpoint_pair",
    "metrics_meet_threshold",
    "read_training_manifest",
    "resolve_manifest_artifacts",
    "validate_curriculum_stages",
    "validate_promotion_thresholds",
    "write_training_manifest",
]
