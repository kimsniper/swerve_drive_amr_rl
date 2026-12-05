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

from gymnasium import spaces
from rl_amr_sim.envs.amr_navigation_env import AMRNavigationEnv
from swerve_drive_amr.paths.reference import ReferencePath


class CurriculumAMRNavigationEnv(
    AMRNavigationEnv
):

    def __init__(
        self,
        maximum_lateral_offset=0.10,
        maximum_heading_offset=0.25,
        maximum_path_y=0.35,
        path_preview_distance=0.25,
    ):

        super().__init__()

        self.maximum_lateral_offset = (
            maximum_lateral_offset
        )

        self.maximum_heading_offset = (
            maximum_heading_offset
        )

        self.maximum_path_y = (
            maximum_path_y
        )

        self.path_preview_distance = (
            path_preview_distance
        )

        self.scenario_type = None

        self.observation_space = spaces.Box(
            low=-np.inf,
            high=np.inf,
            shape=(9,),
            dtype=np.float32,
        )

    def _generate_reference_path(
        self,
    ):

        scenario_index = int(
            self.np_random.integers(
                0,
                4,
            )
        )

        if scenario_index == 0:

            self.scenario_type = (
                "straight"
            )

            path_y_values = np.zeros(
                4,
                dtype=np.float64,
            )

        elif scenario_index == 1:

            self.scenario_type = (
                "single_turn"
            )

            direction = float(
                self.np_random.choice(
                    [
                        -1.0,
                        1.0,
                    ]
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

        elif scenario_index == 2:

            self.scenario_type = (
                "s_curve"
            )

            direction = float(
                self.np_random.choice(
                    [
                        -1.0,
                        1.0,
                    ]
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
                        0.35,
                        1.00,
                        -1.00,
                        -0.35,
                    ],
                    dtype=np.float64,
                )
            )

        else:

            self.scenario_type = (
                "randomized_curve"
            )

            first_amplitude = float(
                self.np_random.uniform(
                    -self.maximum_path_y,
                    self.maximum_path_y,
                )
            )

            second_amplitude = float(
                self.np_random.uniform(
                    -self.maximum_path_y
                    * 0.50,
                    self.maximum_path_y
                    * 0.50,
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
                    np.abs(
                        path_y_values
                    )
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

    def _get_observation(self):

        (
            robot_x,
            robot_y,
            robot_yaw,
            linear_velocity,
            angular_velocity,
        ) = self._get_robot_state()

        path_state = (
            self.reference_path.get_tracking_state(
                robot_x,
                robot_y,
                robot_yaw,
            )
        )

        path_preview_distance_along_path = (
            path_state[
                "distance_along_path"
            ]
            + self.path_preview_distance
        )

        (
            path_preview_x,
            path_preview_y,
        ) = self.reference_path.get_point_at_distance(
            path_preview_distance_along_path
        )

        path_preview_delta_x = (
            path_preview_x
            - robot_x
        )

        path_preview_delta_y = (
            path_preview_y
            - robot_y
        )

        cosine_yaw = np.cos(
            robot_yaw
        )

        sine_yaw = np.sin(
            robot_yaw
        )

        path_preview_x_robot = (
            cosine_yaw
            * path_preview_delta_x
            + sine_yaw
            * path_preview_delta_y
        )

        path_preview_y_robot = (
            -sine_yaw
            * path_preview_delta_x
            + cosine_yaw
            * path_preview_delta_y
        )

        return np.array(
            [
                path_state[
                    "signed_path_error"
                ],
                path_state[
                    "heading_error"
                ],
                path_preview_x_robot,
                path_preview_y_robot,
                linear_velocity,
                angular_velocity,
                path_state[
                    "remaining_path_distance"
                ],
                self.previous_action[0],
                self.previous_action[1],
            ],
            dtype=np.float32,
        )

    def reset(
        self,
        seed=None,
        options=None,
    ):

        observation, info = super().reset(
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
        ) = self._get_robot_state()

        path_state = (
            self.reference_path.get_tracking_state(
                robot_x,
                robot_y,
                robot_yaw,
            )
        )

        self.previous_distance_along_path = (
            path_state[
                "distance_along_path"
            ]
        )

        self.previous_distance_to_goal = (
            self._get_distance_to_goal()
        )

        self.previous_action.fill(0.0)

        observation = (
            self._get_observation()
        )

        info = {
            "distance_to_goal": (
                self.previous_distance_to_goal
            ),
            "goal_x": self.goal_x,
            "goal_y": self.goal_y,
            "scenario_type": (
                self.scenario_type
            ),
            "initial_lateral_offset": (
                initial_lateral_offset
            ),
            "initial_heading_offset": (
                initial_heading_offset
            ),
            "reference_path_points": (
                self.reference_path.points.copy()
            ),
        }

        return observation, info