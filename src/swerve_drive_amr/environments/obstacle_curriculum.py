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

from swerve_drive_amr.paths.reference import (
    ReferencePath,
)

from swerve_drive_amr.environments.curriculum import (
    CurriculumAMRNavigationEnv,
)
from swerve_drive_amr.environments.obstacle import (
    ObstacleAMRNavigationEnv,
)

from swerve_drive_amr.training.curriculum import (
    DEFAULT_CURRICULUM_STAGES,
    curriculum_stage_for_progress,
    validate_curriculum_stages,
)


class ObstacleCurriculumAMRNavigationEnv(
    ObstacleAMRNavigationEnv
):

    SCENARIO_TYPES = (
        CurriculumAMRNavigationEnv.SCENARIO_TYPES
    )

    def __init__(
        self,
        maximum_lateral_offset=0.10,
        maximum_heading_offset=0.25,
        maximum_path_y=0.80,
        path_preview_distance=0.25,
        maximum_obstacle_distance=10.0,
        obstacle_sector_count=36,
        collision_penalty=100.0,
        wheel_friction_scale_range=(0.90, 1.10),
        max_episode_steps=1600,
        curriculum_stages=DEFAULT_CURRICULUM_STAGES,
    ):
        super().__init__(
            reference_path=[
                [0.0, 0.0],
                [2.0, 0.0],
            ],
            maximum_obstacle_distance=(
                maximum_obstacle_distance
            ),
            obstacle_sector_count=(
                obstacle_sector_count
            ),
            collision_penalty=collision_penalty,
        )

        if len(wheel_friction_scale_range) != 2:
            raise ValueError(
                "wheel_friction_scale_range must contain "
                "exactly two values"
            )

        minimum_wheel_friction_scale = float(
            wheel_friction_scale_range[0]
        )
        maximum_wheel_friction_scale = float(
            wheel_friction_scale_range[1]
        )

        if minimum_wheel_friction_scale <= 0.0:
            raise ValueError(
                "minimum wheel friction scale must be "
                "greater than zero"
            )

        if (
            maximum_wheel_friction_scale
            < minimum_wheel_friction_scale
        ):
            raise ValueError(
                "maximum wheel friction scale must be "
                "greater than or equal to the minimum"
            )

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

        if max_episode_steps <= 0:
            raise ValueError(
                "max_episode_steps must be greater than zero"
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
        self.wheel_friction_scale_range = (
            minimum_wheel_friction_scale,
            maximum_wheel_friction_scale,
        )
        self.max_episode_steps = int(
            max_episode_steps
        )

        self.wheel_geom_ids = np.array(
            [
                mujoco.mj_name2id(
                    self.model,
                    mujoco.mjtObj.mjOBJ_GEOM,
                    f"{module_name}_wheel_geom",
                )
                for module_name in (
                    "front_left",
                    "front_right",
                    "rear_left",
                    "rear_right",
                )
            ],
            dtype=np.int32,
        )

        if np.any(self.wheel_geom_ids < 0):
            raise RuntimeError(
                "One or more wheel geometries are missing"
            )

        self.nominal_wheel_friction = (
            self.model.geom_friction[
                self.wheel_geom_ids
            ].copy()
        )
        self.wheel_friction_scales = np.ones(
            4,
            dtype=np.float64,
        )

        self.scenario_type = None
        self.curriculum_stages = (
            validate_curriculum_stages(
                curriculum_stages
            )
        )
        self.training_progress = 1.0
        self.curriculum_stage = (
            curriculum_stage_for_progress(
                self.training_progress,
                self.curriculum_stages,
            )
        )

    def set_training_progress(self, progress):
        """Set normalized progress and activate its stage."""

        progress = float(progress)

        if not 0.0 <= progress <= 1.0:
            raise ValueError(
                "progress must be in [0, 1]"
            )

        self.training_progress = progress
        self.curriculum_stage = (
            curriculum_stage_for_progress(
                progress,
                self.curriculum_stages,
            )
        )

    def set_curriculum_stage(self, stage_name):
        """Select a stage explicitly by name."""

        matches = [
            stage
            for stage in self.curriculum_stages
            if stage.name == stage_name
        ]

        if not matches:
            raise ValueError(
                f"Unknown curriculum stage: {stage_name}"
            )

        self.curriculum_stage = matches[0]
        self.training_progress = (
            self.curriculum_stage
            .minimum_progress
        )

    def _generate_reference_path(self):
        scenario_types = (
            self.curriculum_stage
            .scenario_types
        )
        scenario_index = int(
            self.np_random.integers(
                0,
                len(scenario_types),
            )
        )

        self.scenario_type = scenario_types[
            scenario_index
        ]

        bypass_direction = float(
            self.np_random.choice(
                [-1.0, 1.0]
            )
        )

        maximum_clearance = (
            0.72
            + (
                self.maximum_path_y
                - 0.72
            )
            * self.curriculum_stage.path_scale
        )
        maximum_clearance = max(
            0.72,
            maximum_clearance,
        )
        bypass_clearance = float(
            self.np_random.uniform(
                0.72,
                maximum_clearance,
            )
        )

        if self.scenario_type == "straight":
            approach_scale = 0.85

        elif self.scenario_type == "single_turn":
            approach_scale = 0.70

        elif self.scenario_type == "s_curve":
            approach_scale = 0.90

        else:
            approach_scale = float(
                self.np_random.uniform(
                    0.70,
                    0.95,
                )
            )

        side = bypass_direction * bypass_clearance

        return ReferencePath(
            [
                [0.0, 0.0],
                [0.35, side * approach_scale],
                [0.70, side],
                [1.00, side],
                [1.40, side],
                [1.70, side],
                [1.90, side],
                [2.0, 0.0],
            ]
        )

    def reset(self, seed=None, options=None):
        super().reset(
            seed=seed,
            options=options,
        )

        self.model.geom_friction[
            self.wheel_geom_ids
        ] = self.nominal_wheel_friction

        (
            minimum_wheel_friction_scale,
            maximum_wheel_friction_scale,
        ) = self.wheel_friction_scale_range

        friction_scale = (
            self.curriculum_stage
            .friction_scale
        )
        effective_minimum_friction = (
            1.0
            + (
                minimum_wheel_friction_scale
                - 1.0
            )
            * friction_scale
        )
        effective_maximum_friction = (
            1.0
            + (
                maximum_wheel_friction_scale
                - 1.0
            )
            * friction_scale
        )

        self.wheel_friction_scales = (
            self.np_random.uniform(
                effective_minimum_friction,
                effective_maximum_friction,
                size=4,
            )
        )

        self.model.geom_friction[
            self.wheel_geom_ids,
            0,
        ] = (
            self.nominal_wheel_friction[:, 0]
            * self.wheel_friction_scales
        )

        self.reference_path = (
            self._generate_reference_path()
        )

        offset_scale = (
            self.curriculum_stage
            .offset_scale
        )
        effective_lateral_offset = (
            self.maximum_lateral_offset
            * offset_scale
        )
        effective_heading_offset = (
            self.maximum_heading_offset
            * offset_scale
        )

        initial_lateral_offset = float(
            self.np_random.uniform(
                -effective_lateral_offset,
                effective_lateral_offset,
            )
        )
        initial_heading_offset = float(
            self.np_random.uniform(
                -effective_heading_offset,
                effective_heading_offset,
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
        obstacle_distances = (
            self._get_obstacle_distances()
        )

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
            "training_progress": (
                self.training_progress
            ),
            "curriculum_stage": (
                self.curriculum_stage.name
            ),
            "curriculum_offset_scale": (
                self.curriculum_stage
                .offset_scale
            ),
            "curriculum_path_scale": (
                self.curriculum_stage
                .path_scale
            ),
            "curriculum_friction_scale": (
                self.curriculum_stage
                .friction_scale
            ),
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
            "obstacle_position": (
                self.data.geom_xpos[
                    self.obstacle_geom_id
                ].copy()
            ),
            "obstacle_size": (
                self.model.geom_size[
                    self.obstacle_geom_id
                ].copy()
            ),
            "obstacle_distances": (
                obstacle_distances
            ),
            "minimum_obstacle_distance": float(
                np.min(obstacle_distances)
            ),
            "collision": (
                self._has_obstacle_collision()
            ),
            "collision_penalty": 0.0,
            "wheel_friction_scales": (
                self.wheel_friction_scales.copy()
            ),
            "wheel_friction_coefficients": (
                self.model.geom_friction[
                    self.wheel_geom_ids
                ].copy()
            ),
        }

        return observation, info
