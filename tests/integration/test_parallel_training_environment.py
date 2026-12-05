# Copyright 2026 Mezael Docoy
#
# Licensed under the Apache License, Version 2.0.

import numpy as np

from swerve_drive_amr.training.vectorization import (
    create_raw_vector_environment,
)


def reset_parallel(seed):
    environment = (
        create_raw_vector_environment(
            num_environments=2,
            seed=seed,
            start_method="fork",
        )
    )

    try:
        observation = (
            environment.reset().copy()
        )
        scenarios = tuple(
            environment.get_attr(
                "scenario_type"
            )
        )
        friction_scales = tuple(
            np.asarray(value).copy()
            for value in environment.get_attr(
                "wheel_friction_scales"
            )
        )

        return (
            observation,
            scenarios,
            friction_scales,
        )
    finally:
        environment.close()


first = reset_parallel(100)
second = reset_parallel(100)
different = reset_parallel(200)

assert first[0].shape == (2, 51)
assert second[0].shape == (2, 51)
assert different[0].shape == (2, 51)

np.testing.assert_array_equal(
    first[0],
    second[0],
)

assert first[1] == second[1]

for first_scales, second_scales in zip(
    first[2],
    second[2],
):
    np.testing.assert_array_equal(
        first_scales,
        second_scales,
    )

same_different_seed_contract = (
    np.array_equal(
        first[0],
        different[0],
    )
    and first[1] == different[1]
    and all(
        np.array_equal(
            first_scales,
            different_scales,
        )
        for (
            first_scales,
            different_scales,
        ) in zip(
            first[2],
            different[2],
        )
    )
)

if same_different_seed_contract:
    raise AssertionError(
        "Different base seeds produced identical "
        "parallel environment contracts."
    )

serial_environment = (
    create_raw_vector_environment(
        num_environments=1,
        seed=100,
    )
)

try:
    serial_observation = (
        serial_environment.reset()
    )

    assert serial_observation.shape == (
        1,
        51,
    )
finally:
    serial_environment.close()

print(
    "Parallel training environment test passed."
)
