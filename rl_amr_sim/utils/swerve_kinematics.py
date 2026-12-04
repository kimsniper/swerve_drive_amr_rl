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

import numpy as np


MODULE_NAMES = (
    "front_left",
    "front_right",
    "rear_left",
    "rear_right",
)


class SwerveKinematics:

    def __init__(
        self,
        wheelbase=0.60,
        wheel_track=0.50,
        wheel_radius=0.10,
    ):
        if wheelbase <= 0.0:
            raise ValueError("wheelbase must be greater than zero")

        if wheel_track <= 0.0:
            raise ValueError("wheel_track must be greater than zero")

        if wheel_radius <= 0.0:
            raise ValueError("wheel_radius must be greater than zero")

        self.wheelbase = float(wheelbase)
        self.wheel_track = float(wheel_track)
        self.wheel_radius = float(wheel_radius)

        half_wheelbase = self.wheelbase * 0.5
        half_wheel_track = self.wheel_track * 0.5

        self.module_positions = np.array(
            [
                [half_wheelbase, half_wheel_track],
                [half_wheelbase, -half_wheel_track],
                [-half_wheelbase, half_wheel_track],
                [-half_wheelbase, -half_wheel_track],
            ],
            dtype=np.float64,
        )

    @staticmethod
    def normalize_angle(angle):
        return float(np.arctan2(np.sin(angle), np.cos(angle)))

    @classmethod
    def optimize(
        cls,
        drive_velocity,
        steering_position,
        current_steering_position,
    ):
        steering_delta = cls.normalize_angle(
            steering_position - current_steering_position
        )

        if abs(steering_delta) <= np.pi * 0.5:
            return (
                float(drive_velocity),
                float(current_steering_position + steering_delta),
            )

        reversed_position = cls.normalize_angle(
            steering_position + np.pi
        )
        reversed_delta = cls.normalize_angle(
            reversed_position - current_steering_position
        )

        return (
            float(-drive_velocity),
            float(current_steering_position + reversed_delta),
        )

    def calculate(
        self,
        linear_x,
        linear_y,
        angular_z,
        current_steering_positions,
    ):
        current_positions = np.asarray(
            current_steering_positions,
            dtype=np.float64,
        )

        if current_positions.shape != (4,):
            raise ValueError(
                "current_steering_positions must contain four values"
            )

        drive_velocities = np.zeros(4, dtype=np.float64)
        steering_positions = current_positions.copy()

        for index, (module_x, module_y) in enumerate(
            self.module_positions
        ):
            velocity_x = linear_x - angular_z * module_y
            velocity_y = linear_y + angular_z * module_x
            linear_speed = np.hypot(velocity_x, velocity_y)

            if linear_speed < 1e-9:
                continue

            steering_position = np.arctan2(
                velocity_y,
                velocity_x,
            )
            drive_velocity = linear_speed / self.wheel_radius

            (
                drive_velocities[index],
                steering_positions[index],
            ) = self.optimize(
                drive_velocity,
                steering_position,
                current_positions[index],
            )

        return drive_velocities, steering_positions
