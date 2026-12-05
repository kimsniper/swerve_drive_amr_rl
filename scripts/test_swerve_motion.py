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
import sys

import mujoco
import numpy as np

from swerve_drive_amr.assets.resources import get_mujoco_model_path


PROJECT_ROOT = Path(__file__).resolve().parent.parent

if str(PROJECT_ROOT) not in sys.path:
    sys.path.append(str(PROJECT_ROOT))

from swerve_drive_amr.simulation.swerve_kinematics import (
    MODULE_NAMES,
    SwerveKinematics,
)


MODEL_PATH = get_mujoco_model_path(
    "amr.xml"
)

STEERING_SETTLE_TIME = 1.0
MOTION_TIME = 2.0
STOP_SETTLE_TIME = 1.0

STEERING_TOLERANCE = 0.03
DRIVE_VELOCITY_TOLERANCE = 0.20
STOP_VELOCITY_TOLERANCE = 0.05
STOP_DISPLACEMENT_TOLERANCE = 0.03

model = mujoco.MjModel.from_xml_path(str(MODEL_PATH))
data = mujoco.MjData(model)

kinematics = SwerveKinematics(
    wheelbase=0.60,
    wheel_track=0.50,
    wheel_radius=0.10,
)

base_joint_names = (
    "base_x",
    "base_y",
    "base_yaw",
)

base_qpos_addresses = {}
base_qvel_addresses = {}

for name in base_joint_names:
    joint_id = mujoco.mj_name2id(
        model,
        mujoco.mjtObj.mjOBJ_JOINT,
        name,
    )
    base_qpos_addresses[name] = model.jnt_qposadr[joint_id]
    base_qvel_addresses[name] = model.jnt_dofadr[joint_id]

steering_qpos_addresses = []
drive_qvel_addresses = []
steering_actuator_ids = []
drive_actuator_ids = []

for module_name in MODULE_NAMES:
    steering_joint_id = mujoco.mj_name2id(
        model,
        mujoco.mjtObj.mjOBJ_JOINT,
        f"{module_name}_steering_joint",
    )
    drive_joint_id = mujoco.mj_name2id(
        model,
        mujoco.mjtObj.mjOBJ_JOINT,
        f"{module_name}_drive_joint",
    )

    steering_qpos_addresses.append(
        model.jnt_qposadr[steering_joint_id]
    )
    drive_qvel_addresses.append(
        model.jnt_dofadr[drive_joint_id]
    )

    steering_actuator_ids.append(
        mujoco.mj_name2id(
            model,
            mujoco.mjtObj.mjOBJ_ACTUATOR,
            f"{module_name}_steering_actuator",
        )
    )
    drive_actuator_ids.append(
        mujoco.mj_name2id(
            model,
            mujoco.mjtObj.mjOBJ_ACTUATOR,
            f"{module_name}_drive_actuator",
        )
    )


def get_pose():
    return np.array(
        [
            data.qpos[base_qpos_addresses["base_x"]],
            data.qpos[base_qpos_addresses["base_y"]],
            data.qpos[base_qpos_addresses["base_yaw"]],
        ],
        dtype=np.float64,
    )


def get_body_velocity():
    return np.array(
        [
            data.qvel[base_qvel_addresses["base_x"]],
            data.qvel[base_qvel_addresses["base_y"]],
            data.qvel[base_qvel_addresses["base_yaw"]],
        ],
        dtype=np.float64,
    )


def get_steering_positions():
    return np.array(
        [
            data.qpos[address]
            for address in steering_qpos_addresses
        ],
        dtype=np.float64,
    )


def get_drive_velocities():
    return np.array(
        [
            data.qvel[address]
            for address in drive_qvel_addresses
        ],
        dtype=np.float64,
    )


def calculate_command(command):
    return kinematics.calculate(
        command[0],
        command[1],
        command[2],
        get_steering_positions(),
    )


def apply_targets(drive_velocities, steering_positions):
    for index in range(4):
        data.ctrl[steering_actuator_ids[index]] = steering_positions[index]
        data.ctrl[drive_actuator_ids[index]] = drive_velocities[index]


def step_for(duration, drive_velocities, steering_positions):
    start_time = data.time

    while data.time - start_time < duration:
        apply_targets(
            drive_velocities,
            steering_positions,
        )
        mujoco.mj_step(model, data)

        if not np.all(np.isfinite(data.qpos)):
            raise RuntimeError("Nonfinite MuJoCo position state")

        if not np.all(np.isfinite(data.qvel)):
            raise RuntimeError("Nonfinite MuJoCo velocity state")


def wrapped_angle_error(actual, expected):
    return np.arctan2(
        np.sin(actual - expected),
        np.cos(actual - expected),
    )


def run_case(name, command):
    mujoco.mj_resetData(model, data)
    mujoco.mj_forward(model, data)

    target_drive, target_steering = calculate_command(command)

    step_for(
        STEERING_SETTLE_TIME,
        np.zeros(4),
        target_steering,
    )

    steering_error = wrapped_angle_error(
        get_steering_positions(),
        target_steering,
    )
    maximum_steering_error = float(
        np.max(np.abs(steering_error))
    )

    assert maximum_steering_error < STEERING_TOLERANCE, (
        f"{name}: steering error "
        f"{maximum_steering_error:.6f} rad"
    )

    initial_pose = get_pose()

    step_for(
        MOTION_TIME,
        target_drive,
        target_steering,
    )

    final_pose = get_pose()
    displacement = final_pose - initial_pose

    measured_drive = get_drive_velocities()
    maximum_drive_error = float(
        np.max(np.abs(measured_drive - target_drive))
    )

    assert maximum_drive_error < DRIVE_VELOCITY_TOLERANCE, (
        f"{name}: drive velocity error "
        f"{maximum_drive_error:.6f} rad/s"
    )

    stop_start_pose = get_pose()

    step_for(
        STOP_SETTLE_TIME,
        np.zeros(4),
        target_steering,
    )

    stop_end_pose = get_pose()
    stop_displacement = stop_end_pose - stop_start_pose

    maximum_stopped_drive_velocity = float(
        np.max(np.abs(get_drive_velocities()))
    )
    stopped_body_speed = float(
        np.linalg.norm(get_body_velocity())
    )
    post_stop_displacement = float(
        np.linalg.norm(stop_displacement[:2])
    )
    post_stop_yaw = abs(float(stop_displacement[2]))

    assert (
        maximum_stopped_drive_velocity
        < STOP_VELOCITY_TOLERANCE
    ), (
        f"{name}: stopped drive velocity "
        f"{maximum_stopped_drive_velocity:.6f} rad/s"
    )

    assert post_stop_displacement < STOP_DISPLACEMENT_TOLERANCE, (
        f"{name}: post-stop displacement "
        f"{post_stop_displacement:.6f} m"
    )

    assert post_stop_yaw < 0.03, (
        f"{name}: post-stop yaw "
        f"{post_stop_yaw:.6f} rad"
    )

    print(
        f"{name}: "
        f"dx={displacement[0]:.4f}, "
        f"dy={displacement[1]:.4f}, "
        f"dyaw={displacement[2]:.4f}, "
        f"steering_error={maximum_steering_error:.5f}, "
        f"drive_error={maximum_drive_error:.5f}, "
        f"stopped_drive={maximum_stopped_drive_velocity:.5f}, "
        f"stopped_body_speed={stopped_body_speed:.5f}, "
        f"post_stop_translation={post_stop_displacement:.5f}, "
        f"post_stop_yaw={post_stop_yaw:.5f}"
    )

    return displacement


forward = run_case(
    "forward",
    (0.30, 0.0, 0.0),
)
assert forward[0] > 0.50
assert abs(forward[1]) < 0.03
assert abs(forward[2]) < 0.03

reverse = run_case(
    "reverse",
    (-0.30, 0.0, 0.0),
)
assert reverse[0] < -0.50
assert abs(reverse[1]) < 0.03
assert abs(reverse[2]) < 0.03

lateral = run_case(
    "lateral",
    (0.0, 0.30, 0.0),
)
assert lateral[1] > 0.50
assert abs(lateral[0]) < 0.03
assert abs(lateral[2]) < 0.03

diagonal = run_case(
    "diagonal",
    (0.25, 0.25, 0.0),
)
assert diagonal[0] > 0.40
assert diagonal[1] > 0.40
assert abs(diagonal[0] - diagonal[1]) < 0.08
assert abs(diagonal[2]) < 0.03

rotation = run_case(
    "rotation",
    (0.0, 0.0, 0.60),
)
assert rotation[2] > 0.90
assert np.hypot(rotation[0], rotation[1]) < 0.03

combined = run_case(
    "combined",
    (0.20, 0.10, 0.40),
)
assert np.hypot(combined[0], combined[1]) > 0.25
assert combined[2] > 0.55

print("Qualified articulated swerve motion tests passed.")
