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

import time

import mujoco
import mujoco.viewer
import numpy as np

from swerve_drive_amr.assets.resources import get_mujoco_model_path


from swerve_drive_amr.simulation.swerve_kinematics import (
    MODULE_NAMES,
    SwerveKinematics,
)



def main():
    MODEL_PATH = get_mujoco_model_path(
        "mapping_world.xml"
    )

    STEERING_SETTLE_TIME = 0.60
    STOP_TIME = 0.50

    SEQUENCE = (
        (
            "forward",
            np.array(
                [0.25, 0.0, 0.0],
                dtype=np.float64,
            ),
            1.50,
        ),
        (
            "stop",
            np.zeros(3, dtype=np.float64),
            STOP_TIME,
        ),
        (
            "strafe left",
            np.array(
                [0.0, 0.25, 0.0],
                dtype=np.float64,
            ),
            1.50,
        ),
        (
            "stop",
            np.zeros(3, dtype=np.float64),
            STOP_TIME,
        ),
        (
            "rotate left",
            np.array(
                [0.0, 0.0, 0.55],
                dtype=np.float64,
            ),
            1.60,
        ),
        (
            "stop",
            np.zeros(3, dtype=np.float64),
            STOP_TIME,
        ),
        (
            "combined motion",
            np.array(
                [0.18, -0.12, -0.30],
                dtype=np.float64,
            ),
            1.70,
        ),
        (
            "stop",
            np.zeros(3, dtype=np.float64),
            STOP_TIME,
        ),
        (
            "return",
            np.array(
                [-0.20, -0.16, 0.0],
                dtype=np.float64,
            ),
            1.50,
        ),
        (
            "final stop",
            np.zeros(3, dtype=np.float64),
            2.00,
        ),
    )


    model = mujoco.MjModel.from_xml_path(
        str(MODEL_PATH)
    )
    data = mujoco.MjData(model)

    kinematics = SwerveKinematics(
        wheelbase=0.60,
        wheel_track=0.50,
        wheel_radius=0.10,
    )

    base_x_joint_id = mujoco.mj_name2id(
        model,
        mujoco.mjtObj.mjOBJ_JOINT,
        "base_x",
    )
    base_y_joint_id = mujoco.mj_name2id(
        model,
        mujoco.mjtObj.mjOBJ_JOINT,
        "base_y",
    )
    base_yaw_joint_id = mujoco.mj_name2id(
        model,
        mujoco.mjtObj.mjOBJ_JOINT,
        "base_yaw",
    )

    if min(
        base_x_joint_id,
        base_y_joint_id,
        base_yaw_joint_id,
    ) < 0:
        raise RuntimeError(
            "One or more base pose joints are missing"
        )

    base_qpos_addresses = np.array(
        [
            model.jnt_qposadr[base_x_joint_id],
            model.jnt_qposadr[base_y_joint_id],
            model.jnt_qposadr[base_yaw_joint_id],
        ],
        dtype=np.int32,
    )

    steering_qpos_addresses = []
    steering_actuator_ids = []
    drive_actuator_ids = []

    for module_name in MODULE_NAMES:
        steering_joint_id = mujoco.mj_name2id(
            model,
            mujoco.mjtObj.mjOBJ_JOINT,
            f"{module_name}_steering_joint",
        )
        steering_actuator_id = mujoco.mj_name2id(
            model,
            mujoco.mjtObj.mjOBJ_ACTUATOR,
            f"{module_name}_steering_actuator",
        )
        drive_actuator_id = mujoco.mj_name2id(
            model,
            mujoco.mjtObj.mjOBJ_ACTUATOR,
            f"{module_name}_drive_actuator",
        )

        if min(
            steering_joint_id,
            steering_actuator_id,
            drive_actuator_id,
        ) < 0:
            raise RuntimeError(
                f"Incomplete module contract: {module_name}"
            )

        steering_qpos_addresses.append(
            model.jnt_qposadr[steering_joint_id]
        )
        steering_actuator_ids.append(
            steering_actuator_id
        )
        drive_actuator_ids.append(
            drive_actuator_id
        )

    steering_qpos_addresses = np.asarray(
        steering_qpos_addresses,
        dtype=np.int32,
    )
    steering_actuator_ids = np.asarray(
        steering_actuator_ids,
        dtype=np.int32,
    )
    drive_actuator_ids = np.asarray(
        drive_actuator_ids,
        dtype=np.int32,
    )


    def get_pose():
        return data.qpos[
            base_qpos_addresses
        ].copy()


    def get_steering_positions():
        return data.qpos[
            steering_qpos_addresses
        ].copy()


    def calculate_targets(command):
        return kinematics.calculate(
            command[0],
            command[1],
            command[2],
            get_steering_positions(),
        )


    def apply_targets(
        drive_velocities,
        steering_positions,
    ):
        data.ctrl[
            steering_actuator_ids
        ] = steering_positions
        data.ctrl[
            drive_actuator_ids
        ] = drive_velocities


    def run_segment(
        viewer,
        label,
        command,
        duration,
    ):
        drive_targets, steering_targets = (
            calculate_targets(command)
        )

        print(
            f"{label}: "
            f"vx={command[0]:.2f}, "
            f"vy={command[1]:.2f}, "
            f"wz={command[2]:.2f}, "
            f"duration={duration:.2f}"
        )

        if np.any(np.abs(drive_targets) > 0.0):
            settle_start = data.time

            while (
                viewer.is_running()
                and data.time - settle_start
                < STEERING_SETTLE_TIME
            ):
                wall_start = time.monotonic()

                apply_targets(
                    np.zeros(4, dtype=np.float64),
                    steering_targets,
                )
                mujoco.mj_step(model, data)

                if not np.all(np.isfinite(data.qpos)):
                    raise RuntimeError(
                        "Nonfinite position state"
                    )

                viewer.sync()

                remaining = (
                    model.opt.timestep
                    - (
                        time.monotonic()
                        - wall_start
                    )
                )

                if remaining > 0.0:
                    time.sleep(remaining)

        segment_start = data.time

        while (
            viewer.is_running()
            and data.time - segment_start < duration
        ):
            wall_start = time.monotonic()

            apply_targets(
                drive_targets,
                steering_targets,
            )
            mujoco.mj_step(model, data)

            if not np.all(np.isfinite(data.qpos)):
                raise RuntimeError(
                    "Nonfinite position state"
                )

            if not np.all(np.isfinite(data.qvel)):
                raise RuntimeError(
                    "Nonfinite velocity state"
                )

            viewer.sync()

            remaining = (
                model.opt.timestep
                - (
                    time.monotonic()
                    - wall_start
                )
            )

            if remaining > 0.0:
                time.sleep(remaining)


    mujoco.mj_resetData(model, data)
    mujoco.mj_forward(model, data)

    initial_pose = get_pose()

    print("Deterministic swerve movement demonstration")
    print("Mouse controls:")
    print("  Left drag: rotate")
    print("  Right drag: pan")
    print("  Scroll: zoom")
    print("Close the viewer at any time to stop.")

    with mujoco.viewer.launch_passive(
        model,
        data,
    ) as viewer:
        viewer.cam.type = (
            mujoco.mjtCamera.mjCAMERA_TRACKING
        )
        viewer.cam.fixedcamid = -1
        viewer.cam.trackbodyid = mujoco.mj_name2id(
            model,
            mujoco.mjtObj.mjOBJ_BODY,
            "base_link",
        )
        viewer.cam.distance = 4.8
        viewer.cam.azimuth = 145.0
        viewer.cam.elevation = -20.0

        for (
            label,
            command,
            duration,
        ) in SEQUENCE:
            if not viewer.is_running():
                break

            run_segment(
                viewer,
                label,
                command,
                duration,
            )

        apply_targets(
            np.zeros(4, dtype=np.float64),
            get_steering_positions(),
        )

        final_pose = get_pose()
        displacement = final_pose - initial_pose

        print(
            "Final measured pose: "
            f"x={final_pose[0]:.4f}, "
            f"y={final_pose[1]:.4f}, "
            f"yaw={final_pose[2]:.4f}"
        )
        print(
            "Total measured change: "
            f"dx={displacement[0]:.4f}, "
            f"dy={displacement[1]:.4f}, "
            f"dyaw={displacement[2]:.4f}"
        )
        print(
            "Sequence complete. "
            "Close the viewer to return."
        )

        while viewer.is_running():
            wall_start = time.monotonic()

            apply_targets(
                np.zeros(4, dtype=np.float64),
                get_steering_positions(),
            )
            mujoco.mj_step(model, data)
            viewer.sync()

            remaining = (
                model.opt.timestep
                - (
                    time.monotonic()
                    - wall_start
                )
            )

            if remaining > 0.0:
                time.sleep(remaining)


if __name__ == "__main__":
    main()
