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
import xml.etree.ElementTree as ET

import mujoco
import numpy as np

from swerve_drive_amr.assets.resources import get_mujoco_model_path


PROJECT_ROOT = Path(__file__).resolve().parent.parent

GAZEBO_WORLD = (
    Path.home()
    / "swerve_drive_amr_ws"
    / "src"
    / "swerve_drive_amr_ros2"
    / "robot_sim"
    / "worlds"
    / "mapping.world"
)

MUJOCO_WORLD = get_mujoco_model_path(
    "mapping_world.xml"
)

EXPECTED_GEOMETRY = {
    "wall_one": {
        "type": "box",
        "position": [0.0, 3.0, 0.5],
        "full_size": [8.0, 0.1, 1.0],
    },
    "wall_two": {
        "type": "box",
        "position": [0.0, -3.0, 0.5],
        "full_size": [8.0, 0.1, 1.0],
    },
    "wall_three": {
        "type": "box",
        "position": [4.0, 0.0, 0.5],
        "full_size": [0.1, 6.0, 1.0],
    },
    "wall_four": {
        "type": "box",
        "position": [-4.0, 0.0, 0.5],
        "full_size": [0.1, 6.0, 1.0],
    },
    "obstacle_one": {
        "type": "box",
        "position": [1.5, 0.8, 0.5],
        "full_size": [0.6, 0.6, 1.0],
    },
    "obstacle_two": {
        "type": "cylinder",
        "position": [-1.4, 1.2, 0.4],
        "radius": 0.35,
        "length": 0.8,
    },
    "obstacle_three": {
        "type": "box",
        "position": [0.0, -1.5, 0.35],
        "full_size": [1.2, 0.3, 0.7],
    },
}


def parse_gazebo_world():
    root = ET.parse(GAZEBO_WORLD).getroot()
    geometry = {}

    for model in root.findall(".//world/model"):
        name = model.get("name")
        pose = np.fromstring(
            model.findtext("pose"),
            sep=" ",
            dtype=np.float64,
        )

        collision_geometry = model.find(
            "link/collision/geometry"
        )

        box = collision_geometry.find("box")

        if box is not None:
            geometry[name] = {
                "type": "box",
                "position": pose[:3],
                "full_size": np.fromstring(
                    box.findtext("size"),
                    sep=" ",
                    dtype=np.float64,
                ),
            }
            continue

        cylinder = collision_geometry.find(
            "cylinder"
        )

        if cylinder is not None:
            geometry[name] = {
                "type": "cylinder",
                "position": pose[:3],
                "radius": float(
                    cylinder.findtext("radius")
                ),
                "length": float(
                    cylinder.findtext("length")
                ),
            }

    return geometry


def get_mujoco_geometry(model, data, name):
    body_id = mujoco.mj_name2id(
        model,
        mujoco.mjtObj.mjOBJ_BODY,
        name,
    )
    geom_id = mujoco.mj_name2id(
        model,
        mujoco.mjtObj.mjOBJ_GEOM,
        f"{name}_geom",
    )

    if body_id < 0 or geom_id < 0:
        raise AssertionError(
            f"Missing MuJoCo geometry: {name}"
        )

    geom_type = int(
        model.geom_type[geom_id]
    )

    if (
        geom_type
        == int(mujoco.mjtGeom.mjGEOM_BOX)
    ):
        return {
            "type": "box",
            "position": data.geom_xpos[
                geom_id
            ].copy(),
            "full_size": (
                2.0
                * model.geom_size[
                    geom_id
                ].copy()
            ),
        }

    if (
        geom_type
        == int(mujoco.mjtGeom.mjGEOM_CYLINDER)
    ):
        return {
            "type": "cylinder",
            "position": data.geom_xpos[
                geom_id
            ].copy(),
            "radius": float(
                model.geom_size[geom_id, 0]
            ),
            "length": float(
                2.0
                * model.geom_size[geom_id, 1]
            ),
        }

    raise AssertionError(
        f"Unexpected MuJoCo geometry type: {name}"
    )


assert GAZEBO_WORLD.is_file()
assert MUJOCO_WORLD.is_file()

gazebo_geometry = parse_gazebo_world()

assert set(gazebo_geometry) == set(
    EXPECTED_GEOMETRY
)

model = mujoco.MjModel.from_xml_path(
    str(MUJOCO_WORLD)
)
data = mujoco.MjData(model)

mujoco.mj_forward(
    model,
    data,
)

assert model.njnt == 11
assert model.nu == 8

for name, expected in EXPECTED_GEOMETRY.items():
    gazebo = gazebo_geometry[name]
    mujoco_geometry = get_mujoco_geometry(
        model,
        data,
        name,
    )

    assert gazebo["type"] == expected["type"]
    assert (
        mujoco_geometry["type"]
        == expected["type"]
    )

    np.testing.assert_allclose(
        gazebo["position"],
        expected["position"],
        atol=1e-12,
    )
    np.testing.assert_allclose(
        mujoco_geometry["position"],
        expected["position"],
        atol=1e-12,
    )

    if expected["type"] == "box":
        np.testing.assert_allclose(
            gazebo["full_size"],
            expected["full_size"],
            atol=1e-12,
        )
        np.testing.assert_allclose(
            mujoco_geometry["full_size"],
            expected["full_size"],
            atol=1e-12,
        )
    else:
        assert np.isclose(
            gazebo["radius"],
            expected["radius"],
        )
        assert np.isclose(
            mujoco_geometry["radius"],
            expected["radius"],
        )
        assert np.isclose(
            gazebo["length"],
            expected["length"],
        )
        assert np.isclose(
            mujoco_geometry["length"],
            expected["length"],
        )

    print(
        name,
        mujoco_geometry,
    )

print(
    "Gazebo and MuJoCo mapping-world "
    "collision geometry matches."
)
