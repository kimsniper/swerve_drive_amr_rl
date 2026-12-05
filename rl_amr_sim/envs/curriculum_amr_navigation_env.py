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

import mujoco
import numpy as np

from rl_amr_sim.envs.amr_navigation_env import (
    AMRNavigationEnv,
)
from swerve_drive_amr.paths.reference import (
    ReferencePath,
)


class CurriculumAMRNavigationEnv(
    AMRNavigationEnv
):

    SCENARIO_TYPES = (
        "straight",
        "single_turn",
        "s_curve",
        "randomized_curve",
    )

    def __init__(
        self,
        maximum_lateral_offset=0.10,
        maximum_heading_offset=0.25,
        maximum_path_y=0.35,
        path_preview_distance=0.25,
    ):
        super().__init__()

        if maximum_lateral_offset < 0.0:
            raise ValueError(
                "maximum_lateral_offset must be non-negative"
            )

        if maximum_heading_offset < 0.0:
            raise ValueError(
                "maximum_heading_offset must be non-negative"
            )

        if maximum_path_y < 0.10:
            raise ValueError(
                "maximum_path_y must be at least 0.10"
            )

        if path_preview_distance <= 0.0:
            raise ValueError(
                "path_preview_distance must be greater than zero"
            )

        self.maximum_lateral_offset = float(
            maximum_lateral_offset
        )
        self.maximum_heading_offset = float(
            maximum_heading_offset
        )
        self.maximum_path_y = float(
            maximum_path_y
        )
        self.path_preview_distance = float(
            path_preview_distance
        )

        self.scenario_type = None

    def _generate_reference_path(self):
        scenario_index = int(
            self.np_random.integers(
                0,
                len(self.SCENARIO_TYPES),
            )
        )

        self.scenario_type = self.SCENARIO_TYPES[
            scenario_index
        ]

        if self.scenario_type == "straight":
            path_y_values = np.zeros(
                4,
                dtype=np.float64,
            )

        elif self.scenario_type == "single_turn":
            direction = float(
                self.np_random.choice(
                    [-1.0, 1.0]
                )
            )
            amplitude = float(
                self.np_random.uniform(
                    0.10,
                    self.maximum_path_y,
                )
            )

            path_y_values = (
                direction
                * amplitude
                * np.array(
                    [
                        0.25,
                        0.65,
                        1.00,
                        0.55,
                    ],
                    dtype=np.float64,
                )
            )

        elif self.scenario_type == "s_curve":
            direction = float(
                self.np_random.choice(
                    [-1.0, 1.0]
                )
            )
            amplitude = float(
                self.np_random.uniform(
                    0.10,
                    self.maximum_path_y,
                )
            )

            normalized_x = np.array(
                [
                    0.2,
                    0.4,
                    0.6,
                    0.8,
                ],
                dtype=np.float64,
            )

            path_y_values = (
                direction
                * amplitude
                * np.sin(
                    2.0
                    * np.pi
                    * normalized_x
                )
            )

        else:
            first_amplitude = float(
                self.np_random.uniform(
                    -self.maximum_path_y,
                    self.maximum_path_y,
                )
            )
            second_amplitude = float(
                self.np_random.uniform(
                    -self.maximum_path_y * 0.50,
                    self.maximum_path_y * 0.50,
                )
            )

            normalized_x = np.array(
                [
                    0.2,
                    0.4,
                    0.6,
                    0.8,
                ],
                dtype=np.float64,
            )

            path_y_values = (
                first_amplitude
                * np.sin(
                    np.pi
                    * normalized_x
                )
                + second_amplitude
                * np.sin(
                    2.0
                    * np.pi
                    * normalized_x
                )
            )

            maximum_absolute_y = float(
                np.max(
                    np.abs(path_y_values)
                )
            )

            if (
                maximum_absolute_y
                > self.maximum_path_y
            ):
                path_y_values *= (
                    self.maximum_path_y
                    / maximum_absolute_y
                )

        return ReferencePath(
            [
                [0.0, 0.0],
                [0.4, path_y_values[0]],
                [0.8, path_y_values[1]],
                [1.2, path_y_values[2]],
                [1.6, path_y_values[3]],
                [self.goal_x, self.goal_y],
            ]
        )

    def reset(self, seed=None, options=None):
        super().reset(
            seed=seed,
            options=options,
        )

        self.reference_path = (
            self._generate_reference_path()
        )

        initial_lateral_offset = float(
            self.np_random.uniform(
                -self.maximum_lateral_offset,
                self.maximum_lateral_offset,
            )
        )
        initial_heading_offset = float(
            self.np_random.uniform(
                -self.maximum_heading_offset,
                self.maximum_heading_offset,
            )
        )

        self.data.qpos[
            self.base_y_qpos_address
        ] = initial_lateral_offset
        self.data.qpos[
            self.base_yaw_qpos_address
        ] = initial_heading_offset

        self.data.qvel.fill(0.0)
        self.data.ctrl.fill(0.0)

        mujoco.mj_forward(
            self.model,
            self.data,
        )

        (
            robot_x,
            robot_y,
            robot_yaw,
            _,
            _,
            _,
        ) = self._get_robot_state()

        path_state = (
            self.reference_path.get_tracking_state(
                robot_x,
                robot_y,
                robot_yaw,
            )
        )

        self.current_step = 0
        self.previous_distance_along_path = float(
            path_state["distance_along_path"]
        )
        self.previous_distance_to_goal = (
            self._get_distance_to_goal()
        )
        self.previous_action = np.zeros(
            3,
            dtype=np.float32,
        )

        observation = self._get_observation()

        info = {
            "robot_x": robot_x,
            "robot_y": robot_y,
            "robot_yaw": robot_yaw,
            "distance_to_goal": (
                self.previous_distance_to_goal
            ),
            "goal_x": self.goal_x,
            "goal_y": self.goal_y,
            "scenario_type": self.scenario_type,
            "initial_lateral_offset": (
                initial_lateral_offset
            ),
            "initial_heading_offset": (
                initial_heading_offset
            ),
            "path_error": path_state["path_error"],
            "signed_path_error": (
                path_state["signed_path_error"]
            ),
            "heading_error": (
                path_state["heading_error"]
            ),
            "distance_along_path": (
                path_state["distance_along_path"]
            ),
            "remaining_path_distance": (
                path_state["remaining_path_distance"]
            ),
            "reference_path_points": (
                self.reference_path.points.copy()
            ),
        }

        return observation, info
