# Copyright 2026 Mezael Docoy
#
# Licensed under the Apache License, Version 2.0.

import numpy as np

from swerve_drive_amr.environments.obstacle_curriculum import (
    ObstacleCurriculumAMRNavigationEnv,
)


environment = (
    ObstacleCurriculumAMRNavigationEnv()
)

try:
    expectations = (
        (
            0.0,
            "path_tracking",
            {"straight"},
            0.025,
            0.0625,
            0.0,
        ),
        (
            0.25,
            "simple_bypass",
            {
                "straight",
                "single_turn",
            },
            0.05,
            0.125,
            0.35,
        ),
        (
            0.50,
            "curved_bypass",
            {
                "straight",
                "single_turn",
                "s_curve",
            },
            0.075,
            0.1875,
            0.70,
        ),
        (
            0.75,
            "full_randomization",
            set(environment.SCENARIO_TYPES),
            0.10,
            0.25,
            1.0,
        ),
    )

    for (
        progress,
        stage_name,
        scenario_types,
        lateral_limit,
        heading_limit,
        friction_scale,
    ) in expectations:
        environment.set_training_progress(
            progress
        )

        observed_scenarios = set()

        for seed in range(80):
            (
                observation,
                information,
            ) = environment.reset(
                seed=seed
            )

            assert observation.shape == (51,)
            assert (
                information[
                    "curriculum_stage"
                ]
                == stage_name
            )
            assert (
                information[
                    "training_progress"
                ]
                == progress
            )
            assert (
                information[
                    "curriculum_friction_scale"
                ]
                == friction_scale
            )
            assert (
                abs(
                    information[
                        "initial_lateral_offset"
                    ]
                )
                <= lateral_limit + 1e-12
            )
            assert (
                abs(
                    information[
                        "initial_heading_offset"
                    ]
                )
                <= heading_limit + 1e-12
            )

            observed_scenarios.add(
                information[
                    "scenario_type"
                ]
            )

            scales = information[
                "wheel_friction_scales"
            ]

            if friction_scale == 0.0:
                np.testing.assert_array_equal(
                    scales,
                    np.ones(4),
                )
            else:
                assert np.all(
                    scales >= (
                        1.0
                        - 0.10
                        * friction_scale
                        - 1e-12
                    )
                )
                assert np.all(
                    scales <= (
                        1.0
                        + 0.10
                        * friction_scale
                        + 1e-12
                    )
                )

        assert observed_scenarios == (
            scenario_types
        )

        print(
            f"progress={progress:.2f} "
            f"stage={stage_name} "
            f"scenarios="
            f"{sorted(observed_scenarios)}"
        )

    environment.set_curriculum_stage(
        "simple_bypass"
    )

    assert (
        environment.curriculum_stage.name
        == "simple_bypass"
    )
    assert (
        environment.training_progress
        == 0.25
    )

    for invalid_progress in (
        -0.01,
        1.01,
    ):
        try:
            environment.set_training_progress(
                invalid_progress
            )
        except ValueError:
            pass
        else:
            raise AssertionError(
                "Invalid environment progress was accepted."
            )

    try:
        environment.set_curriculum_stage(
            "missing"
        )
    except ValueError:
        pass
    else:
        raise AssertionError(
            "Unknown curriculum stage was accepted."
        )
finally:
    environment.close()

print("Staged obstacle curriculum test passed.")
