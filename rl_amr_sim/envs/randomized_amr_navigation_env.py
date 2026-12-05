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


class RandomizedAMRNavigationEnv(
    AMRNavigationEnv
):

    def __init__(
        self,
        maximum_lateral_offset=0.10,
        maximum_heading_offset=0.25,
        maximum_path_y=0.35,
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

        if maximum_path_y < 0.0:
            raise ValueError(
                "maximum_path_y must be non-negative"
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

    def _generate_reference_path(self):
        path_y_values = self.np_random.uniform(
            -self.maximum_path_y,
            self.maximum_path_y,
            size=4,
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
