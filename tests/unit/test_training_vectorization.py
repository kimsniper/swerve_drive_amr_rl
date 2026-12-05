# Copyright 2026 Mezael Docoy
#
# Licensed under the Apache License, Version 2.0.

from swerve_drive_amr.training.vectorization import (
    EnvironmentFactory,
    callback_frequency,
    validate_num_environments,
    worker_seeds,
)


assert validate_num_environments(1) == 1
assert validate_num_environments(4) == 4

for value in (
    0,
    -1,
):
    try:
        validate_num_environments(value)
    except ValueError:
        pass
    else:
        raise AssertionError(
            "Invalid worker count was accepted."
        )

assert worker_seeds(
    100,
    4,
) == (
    100,
    101,
    102,
    103,
)

assert worker_seeds(
    None,
    3,
) == (
    None,
    None,
    None,
)

factory = EnvironmentFactory(
    seed=100,
    worker_index=3,
)

assert factory.worker_seed == 103

assert callback_frequency(
    100000,
    1,
) == 100000

assert callback_frequency(
    100000,
    4,
) == 25000

assert callback_frequency(
    10,
    4,
) == 3

assert callback_frequency(
    1,
    8,
) == 1

try:
    callback_frequency(
        0,
        4,
    )
except ValueError:
    pass
else:
    raise AssertionError(
        "Invalid callback interval was accepted."
    )

print(
    "Training vectorization unit tests passed."
)
