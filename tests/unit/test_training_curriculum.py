# Copyright 2026 Mezael Docoy
#
# Licensed under the Apache License, Version 2.0.

from swerve_drive_amr.training.curriculum import (
    CurriculumProgressCallback,
    CurriculumStage,
    DEFAULT_CURRICULUM_STAGES,
    curriculum_stage_for_progress,
    validate_curriculum_stages,
)


stages = validate_curriculum_stages(
    DEFAULT_CURRICULUM_STAGES
)

assert len(stages) == 4
assert (
    curriculum_stage_for_progress(
        0.0
    ).name
    == "path_tracking"
)
assert (
    curriculum_stage_for_progress(
        0.249999
    ).name
    == "path_tracking"
)
assert (
    curriculum_stage_for_progress(
        0.25
    ).name
    == "simple_bypass"
)
assert (
    curriculum_stage_for_progress(
        0.50
    ).name
    == "curved_bypass"
)
assert (
    curriculum_stage_for_progress(
        0.75
    ).name
    == "full_randomization"
)
assert (
    curriculum_stage_for_progress(
        1.0
    ).name
    == "full_randomization"
)

for progress in (
    -0.01,
    1.01,
):
    try:
        curriculum_stage_for_progress(
            progress
        )
    except ValueError:
        pass
    else:
        raise AssertionError(
            "Invalid progress was accepted."
        )

try:
    validate_curriculum_stages(
        (
            CurriculumStage(
                name="late",
                minimum_progress=0.5,
                scenario_types=("straight",),
                offset_scale=1.0,
                path_scale=1.0,
                friction_scale=1.0,
            ),
        )
    )
except ValueError:
    pass
else:
    raise AssertionError(
        "A schedule not starting at zero was accepted."
    )



callback = CurriculumProgressCallback(
    curriculum_timesteps=1000,
    verbose=0,
)

assert callback.curriculum_timesteps == 1000
assert callback.current_progress is None
assert callback.current_stage is None

try:
    CurriculumProgressCallback(
        curriculum_timesteps=0
    )
except ValueError:
    pass
else:
    raise AssertionError(
        "Invalid curriculum duration was accepted."
    )

print("Training curriculum unit tests passed.")
