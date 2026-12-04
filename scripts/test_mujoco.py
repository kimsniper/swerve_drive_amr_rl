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

import mujoco


PROJECT_ROOT = Path(__file__).resolve().parent.parent
MODEL_PATH = (
    PROJECT_ROOT
    / "rl_amr_description"
    / "mujoco"
    / "amr.xml"
)

model = mujoco.MjModel.from_xml_path(str(MODEL_PATH))
data = mujoco.MjData(model)

expected_actuators = (
    "front_left_steering_actuator",
    "front_left_drive_actuator",
    "front_right_steering_actuator",
    "front_right_drive_actuator",
    "rear_left_steering_actuator",
    "rear_left_drive_actuator",
    "rear_right_steering_actuator",
    "rear_right_drive_actuator",
)

expected_joints = (
    "base_x",
    "base_y",
    "base_yaw",
    "front_left_steering_joint",
    "front_left_drive_joint",
    "front_right_steering_joint",
    "front_right_drive_joint",
    "rear_left_steering_joint",
    "rear_left_drive_joint",
    "rear_right_steering_joint",
    "rear_right_drive_joint",
)

for name in expected_actuators:
    actuator_id = mujoco.mj_name2id(
        model,
        mujoco.mjtObj.mjOBJ_ACTUATOR,
        name,
    )
    assert actuator_id >= 0, name

for name in expected_joints:
    joint_id = mujoco.mj_name2id(
        model,
        mujoco.mjtObj.mjOBJ_JOINT,
        name,
    )
    assert joint_id >= 0, name

assert model.nu == 8
assert model.njnt == 11

mujoco.mj_forward(model, data)

print("Swerve MuJoCo model loaded.")
print("Bodies:", model.nbody)
print("Joints:", model.njnt)
print("Actuators:", model.nu)
print("Sensors:", model.nsensor)
