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

from swerve_drive_amr.assets.resources import get_mujoco_model_path

import gymnasium as gym
from gymnasium import spaces
import mujoco
import numpy as np

from swerve_drive_amr.rewards.navigation import NavigationReward
from swerve_drive_amr.paths.reference import ReferencePath
from swerve_drive_amr.simulation.swerve_kinematics import (
    MODULE_NAMES,
    SwerveKinematics,
)


class AMRNavigationEnv(gym.Env):

    metadata = {
        "render_modes": [],
        "render_fps": 20,
    }

    def __init__(
        self,
        model_path=None,
        reference_path=None,
        goal_heading=0.0,
    ):
        super().__init__()

        if model_path is None:
            model_path = get_mujoco_model_path(
                "amr.xml"
            )
        else:
            model_path = Path(model_path).resolve()

        self.model_path = model_path

        self.model = mujoco.MjModel.from_xml_path(
            str(model_path)
        )
        self.data = mujoco.MjData(self.model)

        self.wheelbase = 0.60
        self.wheel_track = 0.50
        self.wheel_radius = 0.10

        self.max_linear_x_velocity = 0.35
        self.max_linear_y_velocity = 0.35
        self.max_angular_velocity = 0.80

        self.control_timestep = 0.05
        self.simulation_steps_per_control = max(
            1,
            round(
                self.control_timestep
                / self.model.opt.timestep
            ),
        )

        self.max_episode_steps = 1000
        self.goal_threshold = 0.25
        self.goal_heading_threshold = 0.25

        self.path_preview_distance = 0.75
        self.path_preview_normalization = 3.0
        self.goal_position_normalization = 5.0
        self.path_error_normalization = 2.0
        self.remaining_path_normalization = 10.0

        if reference_path is None:
            reference_path = [
                [0.0, 0.0],
                [2.0, 0.0],
            ]

        self.reference_path = ReferencePath(
            reference_path
        )

        self.goal_x = float(
            self.reference_path.points[-1, 0]
        )
        self.goal_y = float(
            self.reference_path.points[-1, 1]
        )
        self.goal_heading = float(goal_heading)

        self.navigation_reward = NavigationReward()

        self.kinematics = SwerveKinematics(
            wheelbase=self.wheelbase,
            wheel_track=self.wheel_track,
            wheel_radius=self.wheel_radius,
        )

        self.current_step = 0
        self.previous_distance_along_path = 0.0
        self.previous_distance_to_goal = 0.0
        self.previous_action = np.zeros(
            3,
            dtype=np.float32,
        )

        self.base_x_qpos_address = self._get_qpos_address(
            "base_x"
        )
        self.base_y_qpos_address = self._get_qpos_address(
            "base_y"
        )
        self.base_yaw_qpos_address = self._get_qpos_address(
            "base_yaw"
        )

        self.base_x_qvel_address = self._get_qvel_address(
            "base_x"
        )
        self.base_y_qvel_address = self._get_qvel_address(
            "base_y"
        )
        self.base_yaw_qvel_address = self._get_qvel_address(
            "base_yaw"
        )

        self.steering_qpos_addresses = []
        self.drive_qvel_addresses = []
        self.steering_actuator_ids = []
        self.drive_actuator_ids = []

        for module_name in MODULE_NAMES:
            self.steering_qpos_addresses.append(
                self._get_qpos_address(
                    f"{module_name}_steering_joint"
                )
            )
            self.drive_qvel_addresses.append(
                self._get_qvel_address(
                    f"{module_name}_drive_joint"
                )
            )
            self.steering_actuator_ids.append(
                self._get_actuator_id(
                    f"{module_name}_steering_actuator"
                )
            )
            self.drive_actuator_ids.append(
                self._get_actuator_id(
                    f"{module_name}_drive_actuator"
                )
            )

        self.action_space = spaces.Box(
            low=-1.0,
            high=1.0,
            shape=(3,),
            dtype=np.float32,
        )

        self.observation_space = spaces.Box(
            low=-1.0,
            high=1.0,
            shape=(15,),
            dtype=np.float32,
        )

    def _get_joint_id(self, name):
        joint_id = mujoco.mj_name2id(
            self.model,
            mujoco.mjtObj.mjOBJ_JOINT,
            name,
        )

        if joint_id < 0:
            raise ValueError(f"Missing joint: {name}")

        return joint_id

    def _get_qpos_address(self, name):
        return self.model.jnt_qposadr[
            self._get_joint_id(name)
        ]

    def _get_qvel_address(self, name):
        return self.model.jnt_dofadr[
            self._get_joint_id(name)
        ]

    def _get_actuator_id(self, name):
        actuator_id = mujoco.mj_name2id(
            self.model,
            mujoco.mjtObj.mjOBJ_ACTUATOR,
            name,
        )

        if actuator_id < 0:
            raise ValueError(f"Missing actuator: {name}")

        return actuator_id

    @staticmethod
    def _clip_normalized(value):
        return float(np.clip(value, -1.0, 1.0))

    @staticmethod
    def _world_to_robot(
        world_x,
        world_y,
        robot_x,
        robot_y,
        robot_yaw,
    ):
        delta_x = world_x - robot_x
        delta_y = world_y - robot_y

        cosine = np.cos(robot_yaw)
        sine = np.sin(robot_yaw)

        robot_x_value = (
            cosine * delta_x
            + sine * delta_y
        )
        robot_y_value = (
            -sine * delta_x
            + cosine * delta_y
        )

        return (
            float(robot_x_value),
            float(robot_y_value),
        )

    def _get_robot_state(self):
        robot_x = float(
            self.data.qpos[self.base_x_qpos_address]
        )
        robot_y = float(
            self.data.qpos[self.base_y_qpos_address]
        )
        robot_yaw = float(
            self.data.qpos[self.base_yaw_qpos_address]
        )

        world_velocity_x = float(
            self.data.qvel[self.base_x_qvel_address]
        )
        world_velocity_y = float(
            self.data.qvel[self.base_y_qvel_address]
        )
        angular_velocity = float(
            self.data.qvel[self.base_yaw_qvel_address]
        )

        cosine = np.cos(robot_yaw)
        sine = np.sin(robot_yaw)

        body_velocity_x = (
            cosine * world_velocity_x
            + sine * world_velocity_y
        )
        body_velocity_y = (
            -sine * world_velocity_x
            + cosine * world_velocity_y
        )

        return (
            robot_x,
            robot_y,
            robot_yaw,
            float(body_velocity_x),
            float(body_velocity_y),
            angular_velocity,
        )

    def _get_steering_positions(self):
        return np.array(
            [
                self.data.qpos[address]
                for address in self.steering_qpos_addresses
            ],
            dtype=np.float64,
        )

    def _get_drive_velocities(self):
        return np.array(
            [
                self.data.qvel[address]
                for address in self.drive_qvel_addresses
            ],
            dtype=np.float64,
        )

    def _get_distance_to_goal(self):
        robot_x, robot_y, _, _, _, _ = (
            self._get_robot_state()
        )

        return float(
            np.hypot(
                self.goal_x - robot_x,
                self.goal_y - robot_y,
            )
        )

    def _get_observation(self):
        (
            robot_x,
            robot_y,
            robot_yaw,
            body_velocity_x,
            body_velocity_y,
            angular_velocity,
        ) = self._get_robot_state()

        path_state = self.reference_path.get_tracking_state(
            robot_x,
            robot_y,
            robot_yaw,
        )

        path_preview_distance = min(
            self.reference_path.total_length,
            (
                path_state["distance_along_path"]
                + self.path_preview_distance
            ),
        )

        path_preview_x, path_preview_y = (
            self.reference_path.get_point_at_distance(
                path_preview_distance
            )
        )

        local_path_preview_x, local_path_preview_y = (
            self._world_to_robot(
                path_preview_x,
                path_preview_y,
                robot_x,
                robot_y,
                robot_yaw,
            )
        )

        local_goal_x, local_goal_y = (
            self._world_to_robot(
                self.goal_x,
                self.goal_y,
                robot_x,
                robot_y,
                robot_yaw,
            )
        )

        goal_heading_error = (
            ReferencePath.wrap_angle(
                self.goal_heading - robot_yaw
            )
        )

        observation = np.array(
            [
                self._clip_normalized(
                    local_path_preview_x
                    / self.path_preview_normalization
                ),
                self._clip_normalized(
                    local_path_preview_y
                    / self.path_preview_normalization
                ),
                self._clip_normalized(
                    local_goal_x
                    / self.goal_position_normalization
                ),
                self._clip_normalized(
                    local_goal_y
                    / self.goal_position_normalization
                ),
                float(
                    np.sin(path_state["heading_error"])
                ),
                float(
                    np.cos(path_state["heading_error"])
                ),
                self._clip_normalized(
                    body_velocity_x
                    / self.max_linear_x_velocity
                ),
                self._clip_normalized(
                    body_velocity_y
                    / self.max_linear_y_velocity
                ),
                self._clip_normalized(
                    angular_velocity
                    / self.max_angular_velocity
                ),
                float(self.previous_action[0]),
                float(self.previous_action[1]),
                float(self.previous_action[2]),
                self._clip_normalized(
                    path_state["signed_path_error"]
                    / self.path_error_normalization
                ),
                self._clip_normalized(
                    path_state["remaining_path_distance"]
                    / self.remaining_path_normalization
                ),
                self._clip_normalized(
                    goal_heading_error / np.pi
                ),
            ],
            dtype=np.float32,
        )

        return observation

    def _action_to_velocity_command(self, action):
        normalized_action = np.asarray(
            action,
            dtype=np.float32,
        )

        if normalized_action.shape != (3,):
            raise ValueError(
                "Swerve action must have shape (3,)"
            )

        normalized_action = np.clip(
            normalized_action,
            -1.0,
            1.0,
        )

        return (
            normalized_action,
            float(
                normalized_action[0]
                * self.max_linear_x_velocity
            ),
            float(
                normalized_action[1]
                * self.max_linear_y_velocity
            ),
            float(
                normalized_action[2]
                * self.max_angular_velocity
            ),
        )

    def _apply_body_velocity_command(
        self,
        linear_x,
        linear_y,
        angular_z,
    ):
        (
            drive_velocities,
            steering_positions,
        ) = self.kinematics.calculate(
            linear_x,
            linear_y,
            angular_z,
            self._get_steering_positions(),
        )

        for index in range(4):
            self.data.ctrl[
                self.steering_actuator_ids[index]
            ] = steering_positions[index]
            self.data.ctrl[
                self.drive_actuator_ids[index]
            ] = drive_velocities[index]

        return (
            drive_velocities,
            steering_positions,
        )

    def _step_simulation(self):
        for _ in range(
            self.simulation_steps_per_control
        ):
            mujoco.mj_step(
                self.model,
                self.data,
            )

    def _has_collision(self):
        return False

    def reset(self, seed=None, options=None):
        super().reset(seed=seed)

        mujoco.mj_resetData(
            self.model,
            self.data,
        )
        mujoco.mj_forward(
            self.model,
            self.data,
        )

        self.current_step = 0
        self.previous_action = np.zeros(
            3,
            dtype=np.float32,
        )

        (
            robot_x,
            robot_y,
            robot_yaw,
            _,
            _,
            _,
        ) = self._get_robot_state()

        path_state = self.reference_path.get_tracking_state(
            robot_x,
            robot_y,
            robot_yaw,
        )

        self.previous_distance_along_path = float(
            path_state["distance_along_path"]
        )
        self.previous_distance_to_goal = (
            self._get_distance_to_goal()
        )

        observation = self._get_observation()

        info = {
            "robot_x": robot_x,
            "robot_y": robot_y,
            "robot_yaw": robot_yaw,
            "distance_to_goal": (
                self.previous_distance_to_goal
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
        }

        return observation, info

    def step(self, action):
        (
            normalized_action,
            linear_x_command,
            linear_y_command,
            angular_z_command,
        ) = self._action_to_velocity_command(action)

        (
            target_drive_velocities,
            target_steering_positions,
        ) = self._apply_body_velocity_command(
            linear_x_command,
            linear_y_command,
            angular_z_command,
        )

        self._step_simulation()
        self.current_step += 1

        (
            robot_x,
            robot_y,
            robot_yaw,
            body_velocity_x,
            body_velocity_y,
            angular_velocity,
        ) = self._get_robot_state()

        path_state = self.reference_path.get_tracking_state(
            robot_x,
            robot_y,
            robot_yaw,
        )

        distance_to_goal = self._get_distance_to_goal()
        goal_distance_progress = float(
            self.previous_distance_to_goal
            - distance_to_goal
        )

        path_progress = float(
            path_state["distance_along_path"]
            - self.previous_distance_along_path
        )

        goal_heading_error = ReferencePath.wrap_angle(
            self.goal_heading - robot_yaw
        )

        goal_reached = (
            distance_to_goal < self.goal_threshold
            and abs(goal_heading_error)
            < self.goal_heading_threshold
        )

        collision = self._has_collision()

        reward, reward_components = (
            self.navigation_reward.compute(
                path_progress=path_progress,
                path_error=path_state["path_error"],
                heading_error=path_state[
                    "heading_error"
                ],
                action=normalized_action,
                previous_action=self.previous_action,
                goal_reached=goal_reached,
                goal_distance_progress=(
                    goal_distance_progress
                ),
                distance_to_goal=distance_to_goal,
                goal_heading_error=goal_heading_error,
            )
        )

        terminated = bool(
            goal_reached or collision
        )
        truncated = bool(
            self.current_step
            >= self.max_episode_steps
        )

        self.previous_distance_to_goal = (
            distance_to_goal
        )
        self.previous_distance_along_path = float(
            path_state["distance_along_path"]
        )
        self.previous_action = (
            normalized_action.copy()
        )

        observation = self._get_observation()

        info = {
            "robot_x": robot_x,
            "robot_y": robot_y,
            "robot_yaw": robot_yaw,
            "body_velocity_x": body_velocity_x,
            "body_velocity_y": body_velocity_y,
            "angular_velocity": angular_velocity,
            "distance_to_goal": distance_to_goal,
            "goal_heading_error": (
                goal_heading_error
            ),
            "collision": collision,
            "goal_reached": goal_reached,
            "path_progress": path_progress,
            "path_error": path_state["path_error"],
            "signed_path_error": (
                path_state["signed_path_error"]
            ),
            "heading_error": (
                path_state["heading_error"]
            ),
            "path_heading": (
                path_state["path_heading"]
            ),
            "distance_along_path": (
                path_state["distance_along_path"]
            ),
            "remaining_path_distance": (
                path_state["remaining_path_distance"]
            ),
            "linear_x_command": linear_x_command,
            "linear_y_command": linear_y_command,
            "angular_z_command": angular_z_command,
            "target_drive_velocities": (
                target_drive_velocities.copy()
            ),
            "target_steering_positions": (
                target_steering_positions.copy()
            ),
            "measured_drive_velocities": (
                self._get_drive_velocities()
            ),
            **reward_components,
        }

        return (
            observation,
            float(reward),
            terminated,
            truncated,
            info,
        )

    def close(self):
        pass
