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

from rl_amr_sim.envs.temporary_obstacle_amr_navigation_env import TemporaryObstacleAMRNavigationEnv
from swerve_drive_amr.paths.reference import ReferencePath


class PersistentObstacleAMRNavigationEnv(
    TemporaryObstacleAMRNavigationEnv
):

    def __init__(
        self,
        obstacle_appearance_step=60,
        replan_step=140,
        safety_stop_distance=0.25,
        safety_slow_distance=0.45,
    ):

        super().__init__(
            obstacle_appearance_step=obstacle_appearance_step,
            obstacle_disappearance_step=1000000,
            safety_stop_distance=safety_stop_distance,
            safety_slow_distance=safety_slow_distance,
        )

        self.replan_step = (
            replan_step
        )

        self.path_replanned = False

    def _generate_replanned_reference_path(
        self,
    ):

        (
            robot_x,
            robot_y,
            _,
            _,
            _,
        ) = self._get_robot_state()

        direction = float(
            self.np_random.choice(
                [
                    -1.0,
                    1.0,
                ]
            )
        )

        bypass_y = (
            direction
            * float(
                self.np_random.uniform(
                    0.30,
                    self.maximum_path_y,
                )
            )
        )

        return ReferencePath(
            [
                [robot_x, robot_y],
                [0.75, bypass_y],
                [1.00, bypass_y],
                [1.25, bypass_y],
                [1.50, bypass_y * 0.50],
                [1.75, 0.0],
                [self.goal_x, self.goal_y],
            ]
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

        self.path_replanned = False

        info[
            "path_replanned"
        ] = self.path_replanned

        info[
            "replan_step"
        ] = self.replan_step

        return observation, info

    def step(
        self,
        action,
    ):

        (
            observation,
            reward,
            terminated,
            truncated,
            info,
        ) = super().step(
            action
        )

        if (
            self.current_step
            == self.replan_step
            and not terminated
            and not truncated
        ):

            self.reference_path = (
                self._generate_replanned_reference_path()
            )

            self.scenario_type = (
                "persistent_obstacle_replan"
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

            self.path_replanned = True

            observation = (
                self._get_observation()
            )

            info[
                "reference_path_points"
            ] = (
                self.reference_path.points.copy()
            )

        info[
            "path_replanned"
        ] = self.path_replanned

        info[
            "scenario_type"
        ] = self.scenario_type

        return (
            observation,
            reward,
            terminated,
            truncated,
            info,
        )
