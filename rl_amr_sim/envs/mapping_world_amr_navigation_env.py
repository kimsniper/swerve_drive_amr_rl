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


class MappingWorldAMRNavigationEnv(
    AMRNavigationEnv
):

    WORLD_GEOMETRY_NAMES = (
        "wall_one_geom",
        "wall_two_geom",
        "wall_three_geom",
        "wall_four_geom",
        "obstacle_one_geom",
        "obstacle_two_geom",
        "obstacle_three_geom",
    )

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
            / "mapping_world.xml"
        )

        if reference_path is None:
            reference_path = [
                [0.0, 0.0],
                [2.0, 0.0],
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

        self.ground_geom_id = mujoco.mj_name2id(
            self.model,
            mujoco.mjtObj.mjOBJ_GEOM,
            "ground",
        )

        if self.ground_geom_id < 0:
            raise RuntimeError(
                "Ground geometry not found"
            )

        self.robot_geom_ids = {
            mujoco.mj_name2id(
                self.model,
                mujoco.mjtObj.mjOBJ_GEOM,
                name,
            )
            for name in (
                "base_geom",
                "front_left_steering_geom",
                "front_left_wheel_geom",
                "front_right_steering_geom",
                "front_right_wheel_geom",
                "rear_left_steering_geom",
                "rear_left_wheel_geom",
                "rear_right_steering_geom",
                "rear_right_wheel_geom",
                "lidar_geom",
                "imu_geom",
            )
        }

        if -1 in self.robot_geom_ids:
            raise RuntimeError(
                "One or more robot geometries are missing"
            )

        self.world_geom_ids = {}

        for name in self.WORLD_GEOMETRY_NAMES:
            geom_id = mujoco.mj_name2id(
                self.model,
                mujoco.mjtObj.mjOBJ_GEOM,
                name,
            )

            if geom_id < 0:
                raise RuntimeError(
                    f"World geometry not found: {name}"
                )

            self.world_geom_ids[name] = geom_id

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
    def _ray_box_distance(
        ray_origin,
        ray_direction,
        box_center,
        box_half_size,
        maximum_distance,
    ):
        box_minimum = (
            box_center - box_half_size
        )
        box_maximum = (
            box_center + box_half_size
        )

        entry_distance = -np.inf
        exit_distance = np.inf

        for axis_index in range(2):
            direction = ray_direction[
                axis_index
            ]
            origin = ray_origin[
                axis_index
            ]

            if abs(direction) < 1e-12:
                if (
                    origin < box_minimum[axis_index]
                    or origin > box_maximum[axis_index]
                ):
                    return maximum_distance

                continue

            inverse_direction = (
                1.0 / direction
            )

            first_distance = (
                box_minimum[axis_index]
                - origin
            ) * inverse_direction
            second_distance = (
                box_maximum[axis_index]
                - origin
            ) * inverse_direction

            if (
                first_distance
                > second_distance
            ):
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

        return float(
            np.clip(
                max(entry_distance, 0.0),
                0.0,
                maximum_distance,
            )
        )

    @staticmethod
    def _ray_circle_distance(
        ray_origin,
        ray_direction,
        circle_center,
        radius,
        maximum_distance,
    ):
        offset = (
            ray_origin - circle_center
        )

        projection = float(
            np.dot(
                ray_direction,
                offset,
            )
        )
        constant = float(
            np.dot(offset, offset)
            - radius * radius
        )

        discriminant = (
            projection * projection
            - constant
        )

        if discriminant < 0.0:
            return maximum_distance

        square_root = np.sqrt(
            discriminant
        )

        first_distance = (
            -projection - square_root
        )
        second_distance = (
            -projection + square_root
        )

        valid_distances = [
            distance
            for distance in (
                first_distance,
                second_distance,
            )
            if distance >= 0.0
        ]

        if not valid_distances:
            return maximum_distance

        return float(
            np.clip(
                min(valid_distances),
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
            world_angle = (
                robot_yaw + ray_angle
            )

            ray_direction = np.array(
                [
                    np.cos(world_angle),
                    np.sin(world_angle),
                ],
                dtype=np.float64,
            )

            minimum_distance = (
                self.maximum_obstacle_distance
            )

            for name, geom_id in (
                self.world_geom_ids.items()
            ):
                geom_type = int(
                    self.model.geom_type[
                        geom_id
                    ]
                )
                center = (
                    self.data.geom_xpos[
                        geom_id,
                        :2,
                    ].copy()
                )

                if (
                    geom_type
                    == int(
                        mujoco.mjtGeom.mjGEOM_BOX
                    )
                ):
                    distance = (
                        self._ray_box_distance(
                            ray_origin=ray_origin,
                            ray_direction=ray_direction,
                            box_center=center,
                            box_half_size=(
                                self.model.geom_size[
                                    geom_id,
                                    :2,
                                ]
                            ),
                            maximum_distance=(
                                self.maximum_obstacle_distance
                            ),
                        )
                    )
                elif (
                    geom_type
                    == int(
                        mujoco.mjtGeom
                        .mjGEOM_CYLINDER
                    )
                ):
                    distance = (
                        self._ray_circle_distance(
                            ray_origin=ray_origin,
                            ray_direction=ray_direction,
                            circle_center=center,
                            radius=float(
                                self.model.geom_size[
                                    geom_id,
                                    0,
                                ]
                            ),
                            maximum_distance=(
                                self.maximum_obstacle_distance
                            ),
                        )
                    )
                else:
                    raise RuntimeError(
                        "Unsupported world geometry "
                        f"type for {name}: "
                        f"{geom_type}"
                    )

                minimum_distance = min(
                    minimum_distance,
                    distance,
                )

            distances[index] = (
                minimum_distance
            )

        return distances

    def _get_normalized_obstacle_distances(self):
        return np.clip(
            self._get_obstacle_distances()
            / self.maximum_obstacle_distance,
            0.0,
            1.0,
        ).astype(np.float32)

    def _has_collision(self):
        world_ids = set(
            self.world_geom_ids.values()
        )

        for contact_index in range(
            self.data.ncon
        ):
            contact = self.data.contact[
                contact_index
            ]

            pair = {
                int(contact.geom1),
                int(contact.geom2),
            }

            if (
                pair & self.robot_geom_ids
                and pair & world_ids
            ):
                return True

        return False

    def _get_observation(self):
        base_observation = (
            super()._get_observation()
        )
        obstacle_observation = (
            self._get_normalized_obstacle_distances()
        )

        return np.concatenate(
            (
                base_observation,
                obstacle_observation,
            )
        ).astype(np.float32)

    def reset(self, seed=None, options=None):
        observation, info = super().reset(
            seed=seed,
            options=options,
        )

        distances = (
            self._get_obstacle_distances()
        )

        info["obstacle_distances"] = (
            distances
        )
        info["minimum_obstacle_distance"] = float(
            np.min(distances)
        )
        info["collision"] = (
            self._has_collision()
        )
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

        collision = bool(
            info["collision"]
        )

        collision_penalty = (
            -self.collision_penalty
            if collision
            else 0.0
        )

        reward += collision_penalty

        distances = (
            self._get_obstacle_distances()
        )

        info["obstacle_distances"] = (
            distances
        )
        info["minimum_obstacle_distance"] = float(
            np.min(distances)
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
