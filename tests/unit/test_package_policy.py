# Copyright 2026 Mezael Docoy
#
# Licensed under the Apache License, Version 2.0.

import json
from pathlib import Path
import shutil

from swerve_drive_amr.evaluation.model_package import (
    PACKAGE_FILES,
    sha256_file,
)
from swerve_drive_amr.evaluation.package_policy import (
    PackagePolicyFiles,
    resolve_package_policy,
)


root = Path(
    "/tmp/swerve_package_policy_unit"
)

if root.exists():
    shutil.rmtree(root)

package = root / "candidate"
package.mkdir(
    parents=True,
    exist_ok=False,
)

contents = {
    "model.zip": b"model",
    "normalization.pkl": b"normalization",
    "training_manifest.json": b"{}\n",
    "evaluation_history.jsonl": b"{}\n",
    "comparison_report.json": b"{}\n",
}

for name, content in contents.items():
    (package / name).write_bytes(content)

checksums = {
    name: sha256_file(package / name)
    for name in PACKAGE_FILES
}

(package / "package_manifest.json").write_text(
    json.dumps(
        {
            "version": 1,
            "experiment_name": "candidate",
            "source_run_directory": (
                "/tmp/candidate"
            ),
            "source_comparison_report": (
                "/tmp/comparison.json"
            ),
            "selected_rank": 1,
            "best_metrics": {},
            "checksums": checksums,
        },
        indent=2,
        sort_keys=True,
    )
    + "\n",
    encoding="utf-8",
)

resolved = resolve_package_policy(
    package
)

assert isinstance(
    resolved,
    PackagePolicyFiles,
)
assert resolved.package_directory == (
    package.resolve()
)
assert resolved.model_path == (
    package.resolve() / "model.zip"
)
assert resolved.normalization_path == (
    package.resolve()
    / "normalization.pkl"
)
assert resolved.training_manifest_path == (
    package.resolve()
    / "training_manifest.json"
)
assert resolved.evaluation_history_path == (
    package.resolve()
    / "evaluation_history.jsonl"
)
assert resolved.comparison_report_path == (
    package.resolve()
    / "comparison_report.json"
)
assert resolved.package_manifest_path == (
    package.resolve()
    / "package_manifest.json"
)
assert resolved.experiment_name == "candidate"

(package / "model.zip").write_bytes(
    b"changed"
)

try:
    resolve_package_policy(package)
except ValueError:
    pass
else:
    raise AssertionError(
        "Package with changed model was accepted."
    )

try:
    resolve_package_policy(
        root / "missing"
    )
except FileNotFoundError:
    pass
else:
    raise AssertionError(
        "Missing model package was accepted."
    )

shutil.rmtree(
    root,
    ignore_errors=True,
)

print("Package policy unit tests passed.")
