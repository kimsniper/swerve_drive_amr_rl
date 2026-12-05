# Copyright 2026 Mezael Docoy
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     https://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

from pathlib import Path
import sys


PROJECT_ROOT = Path(__file__).resolve().parent.parent

if str(PROJECT_ROOT) not in sys.path:
    sys.path.append(str(PROJECT_ROOT))

import numpy as np

from swerve_drive_amr.simulation.swerve_kinematics import (
    SwerveKinematics,
)


TOLERANCE = 1e-9
kinematics = SwerveKinematics(
    wheelbase=0.60,
    wheel_track=0.50,
    wheel_radius=0.10,
)


def assert_commands(
    drive_velocities,
    steering_positions,
    expected_drive,
    expected_steering,
):
    np.testing.assert_allclose(
        drive_velocities,
        expected_drive,
        atol=TOLERANCE,
    )
    np.testing.assert_allclose(
        steering_positions,
        expected_steering,
        atol=TOLERANCE,
    )


zero_positions = np.zeros(4)

drive, steering = kinematics.calculate(
    0.0,
    0.0,
    0.0,
    np.array([0.1, -0.2, 0.3, -0.4]),
)
assert_commands(
    drive,
    steering,
    np.zeros(4),
    np.array([0.1, -0.2, 0.3, -0.4]),
)

drive, steering = kinematics.calculate(
    1.0,
    0.0,
    0.0,
    zero_positions,
)
assert_commands(
    drive,
    steering,
    np.full(4, 10.0),
    np.zeros(4),
)

lateral_positions = np.full(4, np.pi * 0.5)
drive, steering = kinematics.calculate(
    0.0,
    1.0,
    0.0,
    lateral_positions,
)
assert_commands(
    drive,
    steering,
    np.full(4, 10.0),
    lateral_positions,
)

diagonal_positions = np.full(4, np.pi * 0.25)
drive, steering = kinematics.calculate(
    1.0,
    1.0,
    0.0,
    diagonal_positions,
)
assert_commands(
    drive,
    steering,
    np.full(4, np.sqrt(2.0) * 10.0),
    diagonal_positions,
)

rotation_positions = np.array(
    [
        np.arctan2(0.30, -0.25),
        np.arctan2(0.30, 0.25),
        np.arctan2(-0.30, -0.25),
        np.arctan2(-0.30, 0.25),
    ]
)

drive, steering = kinematics.calculate(
    0.0,
    0.0,
    1.0,
    rotation_positions,
)

expected_rotation_velocity = np.hypot(0.30, 0.25) / 0.10

assert_commands(
    drive,
    steering,
    np.full(4, expected_rotation_velocity),
    rotation_positions,
)

drive, steering = kinematics.calculate(
    1.0,
    0.0,
    0.0,
    np.full(4, np.pi),
)
assert_commands(
    drive,
    steering,
    np.full(4, -10.0),
    np.full(4, np.pi),
)

print("Swerve kinematics tests passed.")
