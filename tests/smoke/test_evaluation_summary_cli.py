# Copyright 2026 Mezael Docoy
#
# Licensed under the Apache License, Version 2.0.

import json
from pathlib import Path
import shutil
import subprocess
import sys


root = Path(
    "/tmp/swerve_evaluation_summary_cli"
)

if root.exists():
    shutil.rmtree(root)

completed = subprocess.run(
    [
        sys.executable,
        "-m",
        "swerve_drive_amr.evaluation.baselines",
        "--episodes",
        "1",
        "--seed-start",
        "100",
        "--device",
        "cpu",
        "--output-directory",
        str(root),
    ],
    check=True,
    capture_output=True,
    text=True,
)

print(completed.stdout)

summary_path = root / "summary.json"

assert summary_path.is_file()
assert summary_path.read_bytes().endswith(
    b"\n"
)
assert (
    f"summary_path={summary_path.resolve()}"
    in completed.stdout
)

summary = json.loads(
    summary_path.read_text(
        encoding="utf-8"
    )
)

assert summary["version"] == 1
assert summary["seed_start"] == 100
assert summary["episodes"] == 1
assert summary["model_package"] is None
assert summary["package_experiment"] is None
assert set(summary["policies"]) == {
    "untrained",
    "random",
    "path_preview",
}

for values in summary["policies"].values():
    assert values["episodes"] == 1
    assert (
        values["successes"]
        + values["collisions"]
        + values["truncations"]
        == 1
    )

shutil.rmtree(
    root,
    ignore_errors=True,
)

print(
    "Evaluation summary CLI smoke test passed."
)
