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

from rl_amr_rl.rewards.navigation_reward import (
    NavigationReward as LegacyNavigationReward,
)
from rl_amr_sim.utils.reference_path import (
    ReferencePath as LegacyReferencePath,
)
from rl_amr_sim.utils.swerve_kinematics import (
    SwerveKinematics as LegacySwerveKinematics,
)
from swerve_drive_amr.paths.reference import (
    ReferencePath,
)
from swerve_drive_amr.rewards.navigation import (
    NavigationReward,
)
from swerve_drive_amr.simulation.swerve_kinematics import (
    SwerveKinematics,
)


def main():
    pairs = (
        (
            "ReferencePath",
            LegacyReferencePath,
            ReferencePath,
        ),
        (
            "SwerveKinematics",
            LegacySwerveKinematics,
            SwerveKinematics,
        ),
        (
            "NavigationReward",
            LegacyNavigationReward,
            NavigationReward,
        ),
    )

    for name, legacy_class, migrated_class in pairs:
        print(
            f"{name}: "
            f"legacy={legacy_class}, "
            f"migrated={migrated_class}"
        )

        if legacy_class is not migrated_class:
            raise RuntimeError(
                f"{name} compatibility import does "
                "not preserve class identity."
            )

        expected_prefix = "swerve_drive_amr."

        if not migrated_class.__module__.startswith(
            expected_prefix
        ):
            raise RuntimeError(
                f"{name} is owned by an unexpected "
                f"module: {migrated_class.__module__}"
            )

    print(
        "Leaf-module compatibility test passed."
    )


if __name__ == "__main__":
    main()
