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

from rl_amr_sim.envs.obstacle_amr_navigation_env import ObstacleAMRNavigationEnv
from swerve_drive_amr.paths.reference import ReferencePath


class TemporaryObstacleAMRNavigationEnv(
    ObstacleAMRNavigationEnv
):

    def __init__(
        self,
        obstacle_appearance_step=60,
        obstacle_disappearance_step=140,
        safety_stop_distance=0.25,
        safety_slow_distance=0.45,
    ):

        super().__init__()

        self.safety_stop_distance = (
            safety_stop_distance
        )

        self.safety_slow_distance = (
            safety_slow_distance
        )

        self.obstacle_appearance_step = (
            obstacle_appearance_step
        )

        self.obstacle_disappearance_step = (
            obstacle_disappearance_step
        )

        self.obstacle_body_id = mujoco.mj_name2id(
            self.model,
            mujoco.mjtObj.mjOBJ_BODY,
            "obstacle_1",
        )

        self.obstacle_active_position = (
            self.model.body_pos[
                self.obstacle_body_id
            ].copy()
        )

        self.obstacle_hidden_position = (
            self.obstacle_active_position.copy()
        )

        self.obstacle_hidden_position[
            1
        ] = 5.0

        self.obstacle_active = False

    def _generate_reference_path(
        self,
    ):

        self.scenario_type = (
            "temporary_obstacle"
        )

        return ReferencePath(
            [
                [0.0, 0.0],
                [0.4, 0.0],
                [0.8, 0.0],
                [1.2, 0.0],
                [1.6, 0.0],
                [self.goal_x, self.goal_y],
            ]
        )

    def _set_obstacle_active(
        self,
        active,
    ):

        self.obstacle_active = bool(
            active
        )

        if self.obstacle_active:

            self.model.body_pos[
                self.obstacle_body_id
            ] = (
                self.obstacle_active_position
            )

        else:

            self.model.body_pos[
                self.obstacle_body_id
            ] = (
                self.obstacle_hidden_position
            )

        mujoco.mj_forward(
            self.model,
            self.data,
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

        self._set_obstacle_active(
            False
        )

        observation = (
            self._get_observation()
        )

        info[
            "obstacle_active"
        ] = self.obstacle_active

        info[
            "obstacle_distances"
        ] = (
            self._get_obstacle_distances()
        )

        return observation, info

    def step(
        self,
        action,
    ):

        next_step = (
            self.current_step
            + 1
        )

        if (
            next_step
            == self.obstacle_appearance_step
        ):

            self._set_obstacle_active(
                True
            )

        elif (
            next_step
            == self.obstacle_disappearance_step
        ):

            self._set_obstacle_active(
                False
            )

        filtered_action = (
            action.copy()
        )

        safety_intervention = False

        minimum_forward_distance = (
            self.maximum_obstacle_distance
        )

        if self.obstacle_active:

            obstacle_distances = (
                self._get_obstacle_distances()
            )

            minimum_forward_distance = float(
                min(
                    obstacle_distances[0],
                    obstacle_distances[1],
                    obstacle_distances[2],
                )
            )

            if (
                minimum_forward_distance
                <= self.safety_stop_distance
            ):

                filtered_action[
                    0
                ] = min(
                    float(
                        filtered_action[
                            0
                        ]
                    ),
                    0.0,
                )

                safety_intervention = True

            elif (
                minimum_forward_distance
                < self.safety_slow_distance
                and filtered_action[
                    0
                ] > 0.0
            ):

                velocity_scale = (
                    minimum_forward_distance
                    - self.safety_stop_distance
                ) / (
                    self.safety_slow_distance
                    - self.safety_stop_distance
                )

                filtered_action[
                    0
                ] *= max(
                    0.0,
                    min(
                        velocity_scale,
                        1.0,
                    ),
                )

                safety_intervention = True

        (
            observation,
            reward,
            terminated,
            truncated,
            info,
        ) = super().step(
            filtered_action
        )

        info[
            "obstacle_active"
        ] = self.obstacle_active

        info[
            "safety_intervention"
        ] = safety_intervention

        info[
            "minimum_forward_distance"
        ] = minimum_forward_distance

        info[
            "original_action"
        ] = action.copy()

        info[
            "filtered_action"
        ] = filtered_action.copy()

        return (
            observation,
            reward,
            terminated,
            truncated,
            info,
        )
