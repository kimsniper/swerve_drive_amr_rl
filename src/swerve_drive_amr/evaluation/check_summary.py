# Copyright 2026 Mezael Docoy
#
# Licensed under the Apache License, Version 2.0.

"""Check an evaluation summary against required quality levels."""

import argparse
from dataclasses import asdict
from dataclasses import dataclass
import json
from pathlib import Path
import sys

from swerve_drive_amr.evaluation.summary import (
    read_evaluation_summary,
)


SUPPORTED_POLICIES = (
    "untrained",
    "random",
    "path_preview",
    "trained",
)

SUPPORTED_SCENARIOS = (
    "straight",
    "single_turn",
    "s_curve",
    "randomized_curve",
)


@dataclass(frozen=True)
class SummaryRequirements:
    """Required evaluation quality levels."""

    minimum_episodes: int = 1
    minimum_success_rate: float = 0.0
    maximum_collision_rate: float = 1.0
    maximum_truncation_rate: float = 1.0
    required_scenarios: tuple[str, ...] = ()
    scenario_minimum_success_rate: float | None = None
    scenario_maximum_collision_rate: float | None = None
    scenario_maximum_truncation_rate: float | None = None

    def __post_init__(self):
        if self.minimum_episodes <= 0:
            raise ValueError(
                "minimum_episodes must be greater than zero"
            )

        for name, value in (
            (
                "minimum_success_rate",
                self.minimum_success_rate,
            ),
            (
                "maximum_collision_rate",
                self.maximum_collision_rate,
            ),
            (
                "maximum_truncation_rate",
                self.maximum_truncation_rate,
            ),
        ):
            if not 0.0 <= float(value) <= 1.0:
                raise ValueError(
                    f"{name} must be in [0, 1]"
                )

        for name, value in (
            (
                "scenario_minimum_success_rate",
                self.scenario_minimum_success_rate,
            ),
            (
                "scenario_maximum_collision_rate",
                self.scenario_maximum_collision_rate,
            ),
            (
                "scenario_maximum_truncation_rate",
                self.scenario_maximum_truncation_rate,
            ),
        ):
            if (
                value is not None
                and not 0.0 <= float(value) <= 1.0
            ):
                raise ValueError(
                    f"{name} must be in [0, 1]"
                )

        unknown = (
            set(self.required_scenarios)
            - set(SUPPORTED_SCENARIOS)
        )

        if unknown:
            raise ValueError(
                "Unknown required scenarios: "
                + ", ".join(sorted(unknown))
            )

        if (
            len(set(self.required_scenarios))
            != len(self.required_scenarios)
        ):
            raise ValueError(
                "Required scenarios must be unique"
            )


def requirement_result(
    name,
    actual,
    required,
    comparison,
):
    """Create one machine-readable requirement result."""

    if comparison == "minimum":
        passed = actual >= required
    elif comparison == "maximum":
        passed = actual <= required
    else:
        raise ValueError(
            f"Unknown comparison type: {comparison}"
        )

    return {
        "name": name,
        "comparison": comparison,
        "actual": actual,
        "required": required,
        "passed": passed,
    }


def metric_checks(
    values,
    requirements,
    prefix,
    scenario=False,
):
    """Check one overall or scenario metric group."""

    if scenario:
        minimum_success_rate = (
            requirements.scenario_minimum_success_rate
        )
        maximum_collision_rate = (
            requirements.scenario_maximum_collision_rate
        )
        maximum_truncation_rate = (
            requirements.scenario_maximum_truncation_rate
        )
    else:
        minimum_success_rate = (
            requirements.minimum_success_rate
        )
        maximum_collision_rate = (
            requirements.maximum_collision_rate
        )
        maximum_truncation_rate = (
            requirements.maximum_truncation_rate
        )

    checks = []

    if not scenario:
        checks.append(
            requirement_result(
                name=f"{prefix}.episodes",
                actual=values["episodes"],
                required=(
                    requirements.minimum_episodes
                ),
                comparison="minimum",
            )
        )

    for name, actual, required, comparison in (
        (
            "success_rate",
            values["success_rate"],
            minimum_success_rate,
            "minimum",
        ),
        (
            "collision_rate",
            values["collision_rate"],
            maximum_collision_rate,
            "maximum",
        ),
        (
            "truncation_rate",
            values["truncation_rate"],
            maximum_truncation_rate,
            "maximum",
        ),
    ):
        if required is None:
            continue

        checks.append(
            requirement_result(
                name=f"{prefix}.{name}",
                actual=actual,
                required=required,
                comparison=comparison,
            )
        )

    return checks


def check_summary_values(
    summary,
    policy,
    requirements,
):
    """Check one validated summary mapping."""

    if policy not in SUPPORTED_POLICIES:
        raise ValueError(
            f"Unsupported policy: {policy}"
        )

    required_attributes = (
        "minimum_episodes",
        "minimum_success_rate",
        "maximum_collision_rate",
        "maximum_truncation_rate",
        "required_scenarios",
        "scenario_minimum_success_rate",
        "scenario_maximum_collision_rate",
        "scenario_maximum_truncation_rate",
    )

    if any(
        not hasattr(requirements, name)
        for name in required_attributes
    ):
        raise TypeError(
            "requirements must provide summary requirement fields"
        )

    if policy not in summary["policies"]:
        raise ValueError(
            f"Summary has no policy named {policy}"
        )

    checks = metric_checks(
        values=summary["policies"][policy],
        requirements=requirements,
        prefix="overall",
    )

    scenarios = summary[
        "scenarios"
    ].get(
        policy,
        {},
    )

    for scenario in requirements.required_scenarios:
        present = scenario in scenarios

        checks.append(
            {
                "name": (
                    f"scenario.{scenario}.present"
                ),
                "comparison": "required",
                "actual": present,
                "required": True,
                "passed": present,
            }
        )

        if not present:
            continue

        checks.extend(
            metric_checks(
                values=scenarios[scenario],
                requirements=requirements,
                prefix=f"scenario.{scenario}",
                scenario=True,
            )
        )

    failures = [
        item
        for item in checks
        if not item["passed"]
    ]

    return {
        "version": 1,
        "policy": policy,
        "passed": not failures,
        "requirements": {
            **asdict(requirements),
            "required_scenarios": list(
                requirements.required_scenarios
            ),
        },
        "checks": checks,
        "failures": failures,
    }


def check_summary_file(
    summary_path,
    policy,
    requirements,
):
    """Read and check one evaluation summary file."""

    source = Path(summary_path).resolve()
    summary = read_evaluation_summary(
        source
    )
    result = check_summary_values(
        summary,
        policy,
        requirements,
    )
    result["summary_path"] = str(source)

    return result


def write_check_result(
    path,
    values,
):
    """Write a quality-check result atomically."""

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
            values,
            indent=2,
            sort_keys=True,
        )
        + "\n",
        encoding="utf-8",
    )
    temporary.replace(destination)

    return destination


def parse_scenarios(value):
    """Parse comma-separated required scenario names."""

    if value is None:
        return ()

    values = tuple(
        item.strip()
        for item in value.split(",")
        if item.strip()
    )

    if not values:
        raise ValueError(
            "Required scenarios must not be empty"
        )

    return values


def parse_arguments():
    """Parse evaluation quality-check arguments."""

    parser = argparse.ArgumentParser(
        description=(
            "Check an evaluation summary against "
            "required quality levels."
        )
    )
    parser.add_argument(
        "summary",
        type=Path,
    )
    parser.add_argument(
        "--requirements",
        type=Path,
        default=None,
    )
    parser.add_argument(
        "--policy",
        choices=SUPPORTED_POLICIES,
        default="trained",
    )
    parser.add_argument(
        "--minimum-episodes",
        type=int,
        default=1,
    )
    parser.add_argument(
        "--minimum-success-rate",
        type=float,
        default=0.0,
    )
    parser.add_argument(
        "--maximum-collision-rate",
        type=float,
        default=1.0,
    )
    parser.add_argument(
        "--maximum-truncation-rate",
        type=float,
        default=1.0,
    )
    parser.add_argument(
        "--required-scenarios",
        default=None,
    )
    parser.add_argument(
        "--scenario-minimum-success-rate",
        type=float,
        default=None,
    )
    parser.add_argument(
        "--scenario-maximum-collision-rate",
        type=float,
        default=None,
    )
    parser.add_argument(
        "--scenario-maximum-truncation-rate",
        type=float,
        default=None,
    )
    parser.add_argument(
        "--output",
        type=Path,
        required=True,
    )

    return parser.parse_args()


def main():
    """Run the evaluation quality-check CLI."""

    arguments = parse_arguments()

    if arguments.requirements is not None:
        from swerve_drive_amr.evaluation.check_requirements import (
            read_requirements,
        )
    if arguments.requirements is not None:
        requirements = read_requirements(
            arguments.requirements
        )
    else:
        requirements = SummaryRequirements(
            minimum_episodes=(
                arguments.minimum_episodes
            ),
            minimum_success_rate=(
                arguments.minimum_success_rate
            ),
            maximum_collision_rate=(
                arguments.maximum_collision_rate
            ),
            maximum_truncation_rate=(
                arguments.maximum_truncation_rate
            ),
            required_scenarios=parse_scenarios(
                arguments.required_scenarios
            ),
            scenario_minimum_success_rate=(
                arguments
                .scenario_minimum_success_rate
            ),
            scenario_maximum_collision_rate=(
                arguments
                .scenario_maximum_collision_rate
            ),
            scenario_maximum_truncation_rate=(
                arguments
                .scenario_maximum_truncation_rate
            ),
        )
    result = check_summary_file(
        summary_path=arguments.summary,
        policy=arguments.policy,
        requirements=requirements,
    )
    output_path = write_check_result(
        arguments.output,
        result,
    )

    print(
        f"policy={result['policy']} "
        f"passed={result['passed']} "
        f"failures={len(result['failures'])}"
    )
    print(f"check_path={output_path}")

    if not result["passed"]:
        for failure in result["failures"]:
            print(
                "failed="
                f"{failure['name']} "
                f"actual={failure['actual']} "
                f"required={failure['required']}"
            )

        raise SystemExit(1)


if __name__ == "__main__":
    main()
