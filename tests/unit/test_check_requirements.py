# Copyright 2026 Mezael Docoy
#
# Licensed under the Apache License, Version 2.0.

import json
from pathlib import Path
import shutil

from swerve_drive_amr.evaluation.check_requirements import (
    REQUIREMENTS_VERSION,
    read_requirements,
    requirements_from_values,
    requirements_values,
    write_requirements,
)
from swerve_drive_amr.evaluation.check_summary import (
    SummaryRequirements,
)


root = Path(
    "/tmp/swerve_check_requirements_unit"
)

if root.exists():
    shutil.rmtree(root)

requirements = SummaryRequirements(
    minimum_episodes=20,
    minimum_success_rate=0.70,
    maximum_collision_rate=0.10,
    maximum_truncation_rate=0.20,
    required_scenarios=(
        "straight",
        "single_turn",
        "s_curve",
        "randomized_curve",
    ),
    scenario_minimum_success_rate=0.60,
    scenario_maximum_collision_rate=0.20,
    scenario_maximum_truncation_rate=0.30,
)

values = requirements_values(
    requirements
)

assert values["version"] == (
    REQUIREMENTS_VERSION
)
assert values["minimum_episodes"] == 20
assert values["required_scenarios"] == [
    "straight",
    "single_turn",
    "s_curve",
    "randomized_curve",
]

rebuilt = requirements_from_values(
    values
)

assert rebuilt == requirements

path = (
    root
    / "nested"
    / "requirements.json"
)

written = write_requirements(
    path,
    requirements,
)

assert written == path.resolve()
assert path.is_file()
assert path.read_bytes().endswith(
    b"\n"
)

loaded = read_requirements(
    path
)

assert loaded == requirements

try:
    requirements_from_values(
        {
            **values,
            "unknown": True,
        }
    )
except ValueError:
    pass
else:
    raise AssertionError(
        "Unknown field was accepted."
    )

try:
    requirements_from_values(
        {
            **values,
            "version": 999,
        }
    )
except ValueError:
    pass
else:
    raise AssertionError(
        "Unsupported version was accepted."
    )

missing = dict(values)
missing.pop("minimum_episodes")

try:
    requirements_from_values(
        missing
    )
except ValueError:
    pass
else:
    raise AssertionError(
        "Missing field was accepted."
    )

invalid_scenarios = {
    **values,
    "required_scenarios": "straight",
}

try:
    requirements_from_values(
        invalid_scenarios
    )
except TypeError:
    pass
else:
    raise AssertionError(
        "Invalid scenario list was accepted."
    )

try:
    read_requirements(
        root / "missing.json"
    )
except FileNotFoundError:
    pass
else:
    raise AssertionError(
        "Missing requirements file was accepted."
    )

invalid_json = root / "invalid.json"
invalid_json.write_text(
    "{invalid}\n",
    encoding="utf-8",
)

try:
    read_requirements(
        invalid_json
    )
except json.JSONDecodeError:
    pass
else:
    raise AssertionError(
        "Invalid JSON was accepted."
    )

shutil.rmtree(
    root,
    ignore_errors=True,
)

print("Saved quality settings unit tests passed.")
