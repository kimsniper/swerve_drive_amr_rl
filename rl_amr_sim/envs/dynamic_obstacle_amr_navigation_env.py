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

from rl_amr_sim.envs.temporary_obstacle_amr_navigation_env import TemporaryObstacleAMRNavigationEnv


class DynamicObstacleAMRNavigationEnv(
    TemporaryObstacleAMRNavigationEnv
):

    def __init__(
        self,
        crossing_start_step=45,
        crossing_end_step=125,
        crossing_start_y=-0.60,
        crossing_end_y=0.60,
        safety_stop_distance=0.25,
        safety_slow_distance=0.45,
    ):

        super().__init__(
            obstacle_appearance_step=1000000,
            obstacle_disappearance_step=1000001,
            safety_stop_distance=safety_stop_distance,
            safety_slow_distance=safety_slow_distance,
        )

        self.crossing_start_step = (
            crossing_start_step
        )

        self.crossing_end_step = (
            crossing_end_step
        )

        self.crossing_start_y = (
            crossing_start_y
        )

        self.crossing_end_y = (
            crossing_end_y
        )

        self.dynamic_obstacle_active = False

    def reset(
        self,
        seed=None,
        options=None,
    ):

        observation, info = super().reset(
            seed=seed,
            options=options,
        )

        self.dynamic_obstacle_active = False
        self.scenario_type = "dynamic_obstacle"

        self.model.body_pos[
            self.obstacle_body_id
        ] = (
            self.obstacle_hidden_position
        )

        mujoco.mj_forward(
            self.model,
            self.data,
        )

        observation = (
            self._get_observation()
        )

        info[
            "scenario_type"
        ] = self.scenario_type

        info[
            "obstacle_active"
        ] = False

        info[
            "dynamic_obstacle_active"
        ] = False

        info[
            "obstacle_distances"
        ] = (
            self._get_obstacle_distances()
        )

        return observation, info

    def _update_dynamic_obstacle(
        self,
        next_step,
    ):

        if (
            self.crossing_start_step
            <= next_step
            <= self.crossing_end_step
        ):

            crossing_fraction = (
                next_step
                - self.crossing_start_step
            ) / (
                self.crossing_end_step
                - self.crossing_start_step
            )

            obstacle_y = (
                self.crossing_start_y
                + crossing_fraction
                * (
                    self.crossing_end_y
                    - self.crossing_start_y
                )
            )

            self.model.body_pos[
                self.obstacle_body_id
            ] = (
                self.obstacle_active_position
            )

            self.model.body_pos[
                self.obstacle_body_id,
                1,
            ] = obstacle_y

            self.obstacle_active = True
            self.dynamic_obstacle_active = True

        else:

            self.model.body_pos[
                self.obstacle_body_id
            ] = (
                self.obstacle_hidden_position
            )

            self.obstacle_active = False
            self.dynamic_obstacle_active = False

        mujoco.mj_forward(
            self.model,
            self.data,
        )

    def step(
        self,
        action,
    ):

        next_step = (
            self.current_step
            + 1
        )

        self._update_dynamic_obstacle(
            next_step
        )

        (
            observation,
            reward,
            terminated,
            truncated,
            info,
        ) = super().step(
            action
        )

        info[
            "obstacle_active"
        ] = self.dynamic_obstacle_active

        info[
            "dynamic_obstacle_active"
        ] = self.dynamic_obstacle_active

        info[
            "obstacle_position"
        ] = (
            self.data.geom_xpos[
                self.obstacle_geom_id
            ].copy()
        )

        return (
            observation,
            reward,
            terminated,
            truncated,
            info,
        )
