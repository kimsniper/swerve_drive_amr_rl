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

from importlib import import_module
from pathlib import Path


EXPECTED_SUBPACKAGES = (
    "controllers",
    "environments",
    "evaluation",
    "paths",
    "rewards",
    "simulation",
    "training",
    "visualization",
)


def main():
    package = import_module(
        "swerve_drive_amr"
    )
    package_path = Path(
        package.__file__
    ).resolve()

    print(f"package_path={package_path}")

    expected_fragment = (
        Path("src")
        / "swerve_drive_amr"
        / "__init__.py"
    )

    if not str(package_path).endswith(
        str(expected_fragment)
    ):
        raise RuntimeError(
            "Package did not resolve from the "
            "src layout."
        )

    for subpackage_name in EXPECTED_SUBPACKAGES:
        module = import_module(
            "swerve_drive_amr."
            f"{subpackage_name}"
        )
        module_path = Path(
            module.__file__
        ).resolve()

        print(
            f"{module.__name__}="
            f"{module_path}"
        )

        if module_path.name != "__init__.py":
            raise RuntimeError(
                "Unexpected subpackage module file: "
                f"{module_path}"
            )

    print("Package-layout smoke test passed.")


if __name__ == "__main__":
    main()
