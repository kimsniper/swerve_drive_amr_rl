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

from gymnasium import spaces
import mujoco
import numpy as np

from rl_amr_sim.envs.amr_navigation_env import (
    AMRNavigationEnv,
)


class ObstacleAMRNavigationEnv(
    AMRNavigationEnv
):

    def __init__(
        self,
        reference_path=None,
        goal_heading=0.0,
        maximum_obstacle_distance=10.0,
        obstacle_sector_count=36,
        collision_penalty=100.0,
    ):
        if maximum_obstacle_distance <= 0.0:
            raise ValueError(
                "maximum_obstacle_distance must be greater than zero"
            )

        if obstacle_sector_count <= 0:
            raise ValueError(
                "obstacle_sector_count must be greater than zero"
            )

        project_root = Path(__file__).resolve().parents[2]
        model_path = (
            project_root
            / "rl_amr_description"
            / "mujoco"
            / "amr_obstacle.xml"
        )

        if reference_path is None:
            reference_path = [
                [0.0, 0.0],
                [0.70, 0.55],
                [1.40, 0.55],
                [2.20, 0.0],
            ]

        super().__init__(
            model_path=model_path,
            reference_path=reference_path,
            goal_heading=goal_heading,
        )

        self.model_path = model_path
        self.maximum_obstacle_distance = float(
            maximum_obstacle_distance
        )
        self.obstacle_sector_count = int(
            obstacle_sector_count
        )
        self.collision_penalty = float(
            collision_penalty
        )

        self.obstacle_geom_id = mujoco.mj_name2id(
            self.model,
            mujoco.mjtObj.mjOBJ_GEOM,
            "obstacle_1_geom",
        )

        if self.obstacle_geom_id < 0:
            raise RuntimeError(
                "Obstacle geometry not found: obstacle_1_geom"
            )

        self.ground_geom_id = mujoco.mj_name2id(
            self.model,
            mujoco.mjtObj.mjOBJ_GEOM,
            "ground",
        )

        if self.ground_geom_id < 0:
            raise RuntimeError(
                "Ground geometry not found: ground"
            )

        self.obstacle_ray_angles = np.linspace(
            -np.pi,
            np.pi,
            self.obstacle_sector_count,
            endpoint=False,
            dtype=np.float64,
        )

        self.observation_space = spaces.Box(
            low=-1.0,
            high=1.0,
            shape=(
                15 + self.obstacle_sector_count,
            ),
            dtype=np.float32,
        )

    @staticmethod
    def _get_ray_box_distance(
        ray_origin,
        ray_direction,
        box_minimum,
        box_maximum,
        maximum_distance,
    ):
        entry_distance = -np.inf
        exit_distance = np.inf

        for axis_index in range(2):
            direction = ray_direction[axis_index]
            origin = ray_origin[axis_index]

            if abs(direction) < 1e-12:
                if (
                    origin < box_minimum[axis_index]
                    or origin > box_maximum[axis_index]
                ):
                    return maximum_distance

                continue

            inverse_direction = 1.0 / direction

            first_distance = (
                box_minimum[axis_index] - origin
            ) * inverse_direction
            second_distance = (
                box_maximum[axis_index] - origin
            ) * inverse_direction

            if first_distance > second_distance:
                (
                    first_distance,
                    second_distance,
                ) = (
                    second_distance,
                    first_distance,
                )

            entry_distance = max(
                entry_distance,
                first_distance,
            )
            exit_distance = min(
                exit_distance,
                second_distance,
            )

            if exit_distance < entry_distance:
                return maximum_distance

        if exit_distance < 0.0:
            return maximum_distance

        distance = max(
            entry_distance,
            0.0,
        )

        return float(
            np.clip(
                distance,
                0.0,
                maximum_distance,
            )
        )

    def _get_obstacle_distances(self):
        (
            robot_x,
            robot_y,
            robot_yaw,
            _,
            _,
            _,
        ) = self._get_robot_state()

        obstacle_position = self.data.geom_xpos[
            self.obstacle_geom_id
        ]
        obstacle_size = self.model.geom_size[
            self.obstacle_geom_id
        ]

        box_minimum = (
            obstacle_position[:2]
            - obstacle_size[:2]
        )
        box_maximum = (
            obstacle_position[:2]
            + obstacle_size[:2]
        )

        ray_origin = np.array(
            [
                robot_x,
                robot_y,
            ],
            dtype=np.float64,
        )

        distances = np.full(
            self.obstacle_sector_count,
            self.maximum_obstacle_distance,
            dtype=np.float32,
        )

        for index, ray_angle in enumerate(
            self.obstacle_ray_angles
        ):
            world_angle = robot_yaw + ray_angle

            ray_direction = np.array(
                [
                    np.cos(world_angle),
                    np.sin(world_angle),
                ],
                dtype=np.float64,
            )

            distances[index] = (
                self._get_ray_box_distance(
                    ray_origin=ray_origin,
                    ray_direction=ray_direction,
                    box_minimum=box_minimum,
                    box_maximum=box_maximum,
                    maximum_distance=(
                        self.maximum_obstacle_distance
                    ),
                )
            )

        return distances

    def _get_normalized_obstacle_distances(self):
        distances = self._get_obstacle_distances()

        normalized = (
            distances
            / self.maximum_obstacle_distance
        )

        return np.clip(
            normalized,
            0.0,
            1.0,
        ).astype(np.float32)

    def _has_obstacle_collision(self):
        for contact_index in range(
            self.data.ncon
        ):
            contact = self.data.contact[
                contact_index
            ]

            if (
                contact.geom1
                == self.obstacle_geom_id
            ):
                other_geom_id = contact.geom2
            elif (
                contact.geom2
                == self.obstacle_geom_id
            ):
                other_geom_id = contact.geom1
            else:
                continue

            if other_geom_id != self.ground_geom_id:
                return True

        return False

    def _has_collision(self):
        return self._has_obstacle_collision()

    def _get_observation(self):
        base_observation = super()._get_observation()
        obstacle_observation = (
            self._get_normalized_obstacle_distances()
        )

        observation = np.concatenate(
            (
                base_observation,
                obstacle_observation,
            )
        ).astype(np.float32)

        return observation

    def reset(self, seed=None, options=None):
        observation, info = super().reset(
            seed=seed,
            options=options,
        )

        info["obstacle_position"] = (
            self.data.geom_xpos[
                self.obstacle_geom_id
            ].copy()
        )
        info["obstacle_size"] = (
            self.model.geom_size[
                self.obstacle_geom_id
            ].copy()
        )
        info["obstacle_distances"] = (
            self._get_obstacle_distances()
        )
        info["minimum_obstacle_distance"] = float(
            np.min(
                info["obstacle_distances"]
            )
        )
        info["collision"] = False
        info["collision_penalty"] = 0.0

        return observation, info

    def step(self, action):
        (
            observation,
            reward,
            terminated,
            truncated,
            info,
        ) = super().step(action)

        collision = bool(info["collision"])

        collision_penalty = (
            -self.collision_penalty
            if collision
            else 0.0
        )

        reward += collision_penalty

        obstacle_distances = (
            self._get_obstacle_distances()
        )

        info["obstacle_distances"] = (
            obstacle_distances
        )
        info["minimum_obstacle_distance"] = float(
            np.min(obstacle_distances)
        )
        info["collision"] = collision
        info["collision_penalty"] = (
            collision_penalty
        )

        if collision:
            terminated = True

        return (
            observation,
            float(reward),
            terminated,
            truncated,
            info,
        )
