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

from dataclasses import dataclass

import mujoco
import numpy as np

from swerve_drive_amr.assets.resources import (
    MUJOCO_ASSET_NAMES,
    get_mujoco_model_path,
)
from swerve_drive_amr.environments.base import (
    AMRNavigationEnv,
)
from swerve_drive_amr.environments.curriculum import (
    CurriculumAMRNavigationEnv,
)
from swerve_drive_amr.environments.dynamic_obstacle import (
    DynamicObstacleAMRNavigationEnv,
)
from swerve_drive_amr.environments.mapping_world import (
    MappingWorldAMRNavigationEnv,
)
from swerve_drive_amr.environments.obstacle import (
    ObstacleAMRNavigationEnv,
)
from swerve_drive_amr.environments.obstacle_curriculum import (
    ObstacleCurriculumAMRNavigationEnv,
)
from swerve_drive_amr.environments.persistent_obstacle import (
    PersistentObstacleAMRNavigationEnv,
)
from swerve_drive_amr.environments.randomized import (
    RandomizedAMRNavigationEnv,
)
from swerve_drive_amr.environments.temporary_obstacle import (
    TemporaryObstacleAMRNavigationEnv,
)


EXPECTED_MODEL_COUNTS = {
    "amr.xml": (13, 11, 8, 10),
    "amr_obstacle.xml": (14, 11, 8, 10),
    "mapping_world.xml": (20, 11, 8, 10),
}


@dataclass(frozen=True)
class EnvironmentSpec:
    name: str
    factory: object
    observation_shape: tuple
    model_name: str


ENVIRONMENT_SPECS = (
    EnvironmentSpec(
        "nominal",
        AMRNavigationEnv,
        (15,),
        "amr.xml",
    ),
    EnvironmentSpec(
        "curriculum",
        CurriculumAMRNavigationEnv,
        (15,),
        "amr.xml",
    ),
    EnvironmentSpec(
        "randomized",
        RandomizedAMRNavigationEnv,
        (15,),
        "amr.xml",
    ),
    EnvironmentSpec(
        "obstacle",
        ObstacleAMRNavigationEnv,
        (51,),
        "amr_obstacle.xml",
    ),
    EnvironmentSpec(
        "obstacle_curriculum",
        ObstacleCurriculumAMRNavigationEnv,
        (51,),
        "amr_obstacle.xml",
    ),
    EnvironmentSpec(
        "mapping_world",
        MappingWorldAMRNavigationEnv,
        (51,),
        "mapping_world.xml",
    ),
    EnvironmentSpec(
        "temporary_obstacle",
        TemporaryObstacleAMRNavigationEnv,
        (51,),
        "amr_obstacle.xml",
    ),
    EnvironmentSpec(
        "persistent_obstacle",
        PersistentObstacleAMRNavigationEnv,
        (51,),
        "amr_obstacle.xml",
    ),
    EnvironmentSpec(
        "dynamic_obstacle",
        DynamicObstacleAMRNavigationEnv,
        (51,),
        "amr_obstacle.xml",
    ),
)


def main():
    if set(MUJOCO_ASSET_NAMES) != set(
        EXPECTED_MODEL_COUNTS
    ):
        raise RuntimeError(
            "Unexpected packaged asset inventory."
        )

    for model_name, expected_counts in (
        EXPECTED_MODEL_COUNTS.items()
    ):
        path = get_mujoco_model_path(
            model_name
        )
        model = mujoco.MjModel.from_xml_path(
            str(path)
        )
        actual_counts = (
            model.nbody,
            model.njnt,
            model.nu,
            model.nsensor,
        )

        print(
            f"{model_name}: path={path}, "
            f"counts={actual_counts}"
        )

        if actual_counts != expected_counts:
            raise RuntimeError(
                f"{model_name}: unexpected "
                "model counts."
            )

    for spec in ENVIRONMENT_SPECS:
        environment = spec.factory()

        try:
            observation, info = (
                environment.reset(seed=17)
            )

            print(
                f"{spec.name}: "
                f"class="
                f"{type(environment).__module__}."
                f"{type(environment).__name__}, "
                f"observation="
                f"{observation.shape}, "
                f"action="
                f"{environment.action_space.shape}, "
                f"model_path="
                f"{environment.model_path}"
            )

            if (
                observation.shape
                != spec.observation_shape
            ):
                raise RuntimeError(
                    f"{spec.name}: unexpected "
                    "observation shape."
                )

            if (
                environment.action_space.shape
                != (3,)
            ):
                raise RuntimeError(
                    f"{spec.name}: unexpected "
                    "action shape."
                )

            if not np.all(
                np.isfinite(observation)
            ):
                raise RuntimeError(
                    f"{spec.name}: nonfinite "
                    "observation."
                )

            if (
                environment.model_path.name
                != spec.model_name
            ):
                raise RuntimeError(
                    f"{spec.name}: unexpected "
                    "model path."
                )

            if not type(
                environment
            ).__module__.startswith(
                "swerve_drive_amr.environments."
            ):
                raise RuntimeError(
                    f"{spec.name}: unexpected "
                    "environment owner."
                )
        finally:
            environment.close()

    print(
        "Environment and asset migration "
        "integration test passed."
    )


if __name__ == "__main__":
    main()
