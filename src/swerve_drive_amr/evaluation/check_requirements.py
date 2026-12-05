# Copyright 2026 Mezael Docoy
#
# Licensed under the Apache License, Version 2.0.

"""Read and write saved evaluation requirements."""

from dataclasses import asdict
import json
from pathlib import Path

from swerve_drive_amr.evaluation.check_summary import (
    SummaryRequirements,
)


REQUIREMENTS_VERSION = 1

REQUIREMENT_FIELDS = {
    "minimum_episodes",
    "minimum_success_rate",
    "maximum_collision_rate",
    "maximum_truncation_rate",
    "required_scenarios",
    "scenario_minimum_success_rate",
    "scenario_maximum_collision_rate",
    "scenario_maximum_truncation_rate",
}


def requirements_values(requirements):
    """Return a versioned JSON-compatible mapping."""

    if not isinstance(
        requirements,
        SummaryRequirements,
    ):
        raise TypeError(
            "requirements must be SummaryRequirements"
        )

    values = asdict(requirements)
    values["required_scenarios"] = list(
        requirements.required_scenarios
    )

    return {
        "version": REQUIREMENTS_VERSION,
        **values,
    }


def requirements_from_values(values):
    """Build validated requirements from a JSON mapping."""

    if not isinstance(values, dict):
        raise TypeError(
            "Requirements JSON must contain an object"
        )

    allowed = {
        "version",
        *REQUIREMENT_FIELDS,
    }
    unknown = set(values) - allowed

    if unknown:
        raise ValueError(
            "Unknown requirement fields: "
            + ", ".join(sorted(unknown))
        )

    if values.get("version") != REQUIREMENTS_VERSION:
        raise ValueError(
            "Unsupported requirements version"
        )

    missing = (
        REQUIREMENT_FIELDS
        - set(values)
    )

    if missing:
        raise ValueError(
            "Missing requirement fields: "
            + ", ".join(sorted(missing))
        )

    normalized = {
        name: values[name]
        for name in REQUIREMENT_FIELDS
    }

    scenarios = normalized[
        "required_scenarios"
    ]

    if not isinstance(scenarios, list):
        raise TypeError(
            "required_scenarios must contain a list"
        )

    normalized["required_scenarios"] = tuple(
        scenarios
    )

    return SummaryRequirements(
        **normalized
    )


def read_requirements(path):
    """Read and validate one requirements file."""

    source = Path(path).resolve()

    if not source.is_file():
        raise FileNotFoundError(
            f"Requirements file is missing: {source}"
        )

    values = json.loads(
        source.read_text(
            encoding="utf-8"
        )
    )

    return requirements_from_values(
        values
    )


def write_requirements(
    path,
    requirements,
):
    """Write requirements atomically."""

    destination = Path(path).resolve()
    destination.parent.mkdir(
        parents=True,
        exist_ok=True,
    )
    temporary = (
        destination.parent
        / f".{destination.name}.tmp"
    )

    temporary.write_text(
        json.dumps(
            requirements_values(
                requirements
            ),
            indent=2,
            sort_keys=True,
        )
        + "\n",
        encoding="utf-8",
    )
    temporary.replace(destination)

    return destination
