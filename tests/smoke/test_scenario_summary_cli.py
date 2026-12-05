# Copyright 2026 Mezael Docoy
#
# Licensed under the Apache License, Version 2.0.

import json
from pathlib import Path
import shutil
import subprocess
import sys


root = Path(
    "/tmp/swerve_scenario_summary_cli"
)

if root.exists():
    shutil.rmtree(root)

completed = subprocess.run(
    [
        sys.executable,
        "-m",
        "swerve_drive_amr.evaluation.baselines",
        "--episodes",
        "2",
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

summary = json.loads(
    (
        root / "summary.json"
    ).read_text(
        encoding="utf-8"
    )
)

assert set(summary["scenarios"]) == {
    "untrained",
    "random",
    "path_preview",
}

for policy in (
    "untrained",
    "random",
    "path_preview",
):
    scenarios = summary[
        "scenarios"
    ][policy]

    assert set(scenarios) == {
        "straight",
        "single_turn",
    }

    assert sum(
        values["episodes"]
        for values in scenarios.values()
    ) == 2

    assert (
        scenarios["straight"]["episodes"]
        == 1
    )
    assert (
        scenarios[
            "single_turn"
        ]["episodes"]
        == 1
    )

shutil.rmtree(
    root,
    ignore_errors=True,
)

print("Scenario summary CLI smoke test passed.")
