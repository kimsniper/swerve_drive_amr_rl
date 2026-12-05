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
import mujoco.viewer


from swerve_drive_amr.assets.resources import get_mujoco_model_path


def main():
    model = mujoco.MjModel.from_xml_path(
        str(
            get_mujoco_model_path(
                "mapping_world.xml"
            )
        )
    )

    data = mujoco.MjData(model)

    with mujoco.viewer.launch_passive(model, data) as viewer:

        viewer.cam.type = (
            mujoco.mjtCamera.mjCAMERA_FREE
        )
        viewer.cam.fixedcamid = -1
        viewer.cam.trackbodyid = -1
        viewer.cam.lookat[:] = [0.0, 0.0, 0.35]
        viewer.cam.distance = 5.8
        viewer.cam.azimuth = 145.0
        viewer.cam.elevation = -20.0

        print("Mouse camera controls:")
        print("  Left drag: rotate")
        print("  Right drag: pan")
        print("  Scroll: zoom")
        print("  Double-click an object: select it")
        print("  F1: show MuJoCo viewer help")

        while viewer.is_running():

            mujoco.mj_step(model, data)

            viewer.sync()


if __name__ == "__main__":
    main()
