# Copyright 2026 Mezael Docoy
#
# Licensed under the Apache License, Version 2.0.

"""Create validated packages for selected trained models."""

import argparse
import hashlib
import json
from pathlib import Path
import shutil
import tempfile

from swerve_drive_amr.training.artifacts import (
    read_training_manifest,
)


PACKAGE_VERSION = 1

PACKAGE_FILES = (
    "model.zip",
    "normalization.pkl",
    "training_manifest.json",
    "evaluation_history.jsonl",
    "comparison_report.json",
)


def sha256_file(path):
    """Return the SHA-256 digest of one file."""

    source = Path(path)

    if not source.is_file():
        raise FileNotFoundError(
            f"Checksum source is missing: {source}"
        )

    digest = hashlib.sha256()

    with source.open("rb") as input_file:
        for chunk in iter(
            lambda: input_file.read(1024 * 1024),
            b"",
        ):
            digest.update(chunk)

    return digest.hexdigest()


def read_comparison_report(path):
    """Read and validate a version-one comparison report."""

    report_path = Path(path).resolve()

    if not report_path.is_file():
        raise FileNotFoundError(
            f"Comparison report is missing: {report_path}"
        )

    values = json.loads(
        report_path.read_text(
            encoding="utf-8"
        )
    )

    if not isinstance(values, dict):
        raise TypeError(
            "Comparison report must contain an object"
        )

    if values.get("version") != 1:
        raise ValueError(
            "Unsupported comparison report version"
        )

    if not isinstance(
        values.get("recommended_runs"),
        list,
    ):
        raise ValueError(
            "Comparison report has no recommended_runs list"
        )

    if not isinstance(values.get("runs"), list):
        raise ValueError(
            "Comparison report has no runs list"
        )

    return values


def selected_run(report, experiment_name):
    """Return one uniquely recommended run from a report."""

    matches = [
        item
        for item in report["runs"]
        if (
            item.get("experiment_name")
            == experiment_name
        )
    ]

    if len(matches) != 1:
        raise ValueError(
            "Comparison report must contain exactly one "
            f"run named {experiment_name}"
        )

    item = matches[0]

    if experiment_name not in report[
        "recommended_runs"
    ]:
        raise ValueError(
            f"Run is not recommended: {experiment_name}"
        )

    if not item.get(
        "recommended_for_promotion",
        False,
    ):
        raise ValueError(
            "Selected run is not marked for promotion"
        )

    return item


def write_json(path, values):
    """Write JSON atomically with a trailing newline."""

    destination = Path(path)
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


def create_model_package(
    comparison_report_path,
    experiment_name,
    output_directory,
    model_source="best",
):
    """Create and validate one model package directory."""

    report_path = Path(
        comparison_report_path
    ).resolve()
    output_path = Path(
        output_directory
    ).resolve()

    report = read_comparison_report(
        report_path
    )
    selected = selected_run(
        report,
        experiment_name,
    )

    run_directory = Path(
        selected["run_directory"]
    ).resolve()
    manifest = read_training_manifest(
        run_directory
    )

    if model_source not in {
        "best",
        "final",
    }:
        raise ValueError(
            "model_source must be best or final"
        )

    if (
        manifest.experiment_name
        and manifest.experiment_name
        != experiment_name
    ):
        raise ValueError(
            "Manifest experiment name does not match "
            "the comparison report"
        )

    if manifest.evaluation_history_path is None:
        raise ValueError(
            "Model package requires evaluation history"
        )

    if model_source == "best":
        if (
            manifest.best_model_path is None
            or manifest.best_normalization_path
            is None
        ):
            raise ValueError(
                "Best model package requires best model "
                "and normalization paths"
            )

        selected_model_path = (
            manifest.best_model_path
        )
        selected_normalization_path = (
            manifest.best_normalization_path
        )
    else:
        selected_model_path = manifest.model_path
        selected_normalization_path = (
            manifest.normalization_path
        )

    sources = {
        "model.zip": (
            run_directory
            / selected_model_path
        ).resolve(),
        "normalization.pkl": (
            run_directory
            / selected_normalization_path
        ).resolve(),
        "training_manifest.json": (
            run_directory
            / "training_manifest.json"
        ).resolve(),
        "evaluation_history.jsonl": (
            run_directory
            / manifest.evaluation_history_path
        ).resolve(),
        "comparison_report.json": report_path,
    }

    for source in sources.values():
        if not source.is_file():
            raise FileNotFoundError(
                f"Package source is missing: {source}"
            )

    if output_path.exists():
        raise FileExistsError(
            f"Package output already exists: {output_path}"
        )

    output_path.parent.mkdir(
        parents=True,
        exist_ok=True,
    )

    temporary_root = Path(
        tempfile.mkdtemp(
            prefix=".model-package-",
            dir=output_path.parent,
        )
    )

    try:
        for name, source in sources.items():
            shutil.copy2(
                source,
                temporary_root / name,
            )

        checksums = {
            name: sha256_file(
                temporary_root / name
            )
            for name in PACKAGE_FILES
        }

        metadata = {
            "version": PACKAGE_VERSION,
            "experiment_name": experiment_name,
            "source_run_directory": str(
                run_directory
            ),
            "source_comparison_report": str(
                report_path
            ),
            "selected_rank": selected["rank"],
            "model_source": model_source,
            "source_model_path": (
                selected_model_path
            ),
            "source_normalization_path": (
                selected_normalization_path
            ),
            "best_metrics": selected[
                "best_metrics"
            ],
            "checksums": checksums,
        }

        write_json(
            temporary_root
            / "package_manifest.json",
            metadata,
        )

        temporary_root.replace(
            output_path
        )
    except Exception:
        shutil.rmtree(
            temporary_root,
            ignore_errors=True,
        )
        raise

    validate_model_package(
        output_path
    )

    return output_path


def validate_model_package(path):
    """Validate package inventory and every recorded checksum."""

    package_path = Path(path).resolve()

    if not package_path.is_dir():
        raise FileNotFoundError(
            f"Model package is missing: {package_path}"
        )

    package_manifest_path = (
        package_path
        / "package_manifest.json"
    )

    if not package_manifest_path.is_file():
        raise FileNotFoundError(
            "Package manifest is missing"
        )

    values = json.loads(
        package_manifest_path.read_text(
            encoding="utf-8"
        )
    )

    if values.get("version") != PACKAGE_VERSION:
        raise ValueError(
            "Unsupported model package version"
        )

    checksums = values.get("checksums")

    if not isinstance(checksums, dict):
        raise ValueError(
            "Package checksums are missing"
        )

    expected_inventory = set(PACKAGE_FILES) | {
        "package_manifest.json",
    }
    actual_inventory = {
        item.name
        for item in package_path.iterdir()
        if item.is_file()
    }

    if actual_inventory != expected_inventory:
        raise ValueError(
            "Model package inventory is invalid"
        )

    if set(checksums) != set(PACKAGE_FILES):
        raise ValueError(
            "Package checksum inventory is invalid"
        )

    for name, expected_digest in checksums.items():
        actual_digest = sha256_file(
            package_path / name
        )

        if actual_digest != expected_digest:
            raise ValueError(
                f"Package checksum mismatch: {name}"
            )

    return values


def parse_arguments():
    """Parse model-package-package command-line arguments."""

    parser = argparse.ArgumentParser(
        description=(
            "Package a comparison-recommended policy "
            "and its supporting evidence."
        )
    )
    parser.add_argument(
        "--comparison-report",
        type=Path,
        default=None,
    )
    parser.add_argument(
        "--experiment-name",
        default=None,
    )
    parser.add_argument(
        "--output-directory",
        type=Path,
        default=None,
    )
    parser.add_argument(
        "--model-source",
        choices=(
            "best",
            "final",
        ),
        default="best",
    )
    parser.add_argument(
        "--validate-only",
        type=Path,
        default=None,
    )

    return parser.parse_args()


def main():
    """Run the model-package-package CLI."""

    arguments = parse_arguments()

    if arguments.validate_only is not None:
        if any(
            value is not None
            for value in (
                arguments.comparison_report,
                arguments.experiment_name,
                arguments.output_directory,
            )
        ):
            raise ValueError(
                "--validate-only cannot be combined "
                "with package-creation arguments"
            )

        values = validate_model_package(
            arguments.validate_only
        )
        print(
            "package_valid=True "
            f"experiment="
            f"{values['experiment_name']}"
        )
        return

    required_values = (
        arguments.comparison_report,
        arguments.experiment_name,
        arguments.output_directory,
    )

    if any(
        value is None
        for value in required_values
    ):
        raise ValueError(
            "Package creation requires "
            "--comparison-report, "
            "--experiment-name, and "
            "--output-directory"
        )

    output_path = create_model_package(
        comparison_report_path=(
            arguments.comparison_report
        ),
        experiment_name=(
            arguments.experiment_name
        ),
        output_directory=(
            arguments.output_directory
        ),
        model_source=arguments.model_source,
    )
    values = validate_model_package(
        output_path
    )

    print(
        f"package_path={output_path}"
    )
    print(
        "package_valid=True "
        f"experiment="
        f"{values['experiment_name']}"
    )


if __name__ == "__main__":
    main()
