# Copyright 2026 Mezael Docoy
#
# Licensed under the Apache License, Version 2.0.

"""Resolve a validated model package for policy evaluation."""

from dataclasses import dataclass
from pathlib import Path

from swerve_drive_amr.evaluation.model_package import (
    validate_model_package,
)


@dataclass(frozen=True)
class PackagePolicyFiles:
    """Validated files needed to load a packaged policy."""

    package_directory: Path
    model_path: Path
    normalization_path: Path
    training_manifest_path: Path
    evaluation_history_path: Path
    comparison_report_path: Path
    package_manifest_path: Path
    experiment_name: str

    def __post_init__(self):
        if not self.package_directory.is_dir():
            raise FileNotFoundError(
                "Model package directory is missing: "
                f"{self.package_directory}"
            )

        for path in (
            self.model_path,
            self.normalization_path,
            self.training_manifest_path,
            self.evaluation_history_path,
            self.comparison_report_path,
            self.package_manifest_path,
        ):
            if not path.is_file():
                raise FileNotFoundError(
                    f"Model package file is missing: {path}"
                )

        if not self.experiment_name:
            raise ValueError(
                "Package experiment name must not be empty"
            )


def resolve_package_policy(path):
    """Validate a model package and resolve policy files."""

    package_directory = Path(path).resolve()
    metadata = validate_model_package(
        package_directory
    )

    experiment_name = metadata.get(
        "experiment_name"
    )

    if not isinstance(
        experiment_name,
        str,
    ) or not experiment_name:
        raise ValueError(
            "Package manifest has no experiment name"
        )

    return PackagePolicyFiles(
        package_directory=package_directory,
        model_path=(
            package_directory / "model.zip"
        ),
        normalization_path=(
            package_directory
            / "normalization.pkl"
        ),
        training_manifest_path=(
            package_directory
            / "training_manifest.json"
        ),
        evaluation_history_path=(
            package_directory
            / "evaluation_history.jsonl"
        ),
        comparison_report_path=(
            package_directory
            / "comparison_report.json"
        ),
        package_manifest_path=(
            package_directory
            / "package_manifest.json"
        ),
        experiment_name=experiment_name,
    )
