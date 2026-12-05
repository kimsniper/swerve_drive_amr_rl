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

"""Access to installed MuJoCo model assets."""

from importlib import resources
from pathlib import Path


MUJOCO_ASSET_PACKAGE = (
    "swerve_drive_amr.assets.mujoco"
)

MUJOCO_ASSET_NAMES = (
    "amr.xml",
    "amr_obstacle.xml",
    "mapping_world.xml",
)


def get_mujoco_model_path(model_name):
    """Return the filesystem path for a packaged MuJoCo model."""

    if model_name not in MUJOCO_ASSET_NAMES:
        raise ValueError(
            "Unknown MuJoCo model: "
            f"{model_name!r}. Expected one of "
            f"{MUJOCO_ASSET_NAMES}."
        )

    resource = resources.files(
        MUJOCO_ASSET_PACKAGE
    ).joinpath(model_name)

    if not resource.is_file():
        raise FileNotFoundError(
            "Packaged MuJoCo model is missing: "
            f"{model_name}"
        )

    path = Path(str(resource)).resolve()

    if not path.is_file():
        raise FileNotFoundError(
            "MuJoCo model is not available as a "
            f"filesystem path: {path}"
        )

    return path
