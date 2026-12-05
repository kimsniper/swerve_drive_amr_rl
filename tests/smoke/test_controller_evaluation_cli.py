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

from dataclasses import asdict
from pathlib import Path
import csv
import shutil
import subprocess
import sys


OUTPUT_ROOT = Path(
    "/tmp/swerve_controller_evaluation_cli_test"
)

if OUTPUT_ROOT.exists():
    shutil.rmtree(OUTPUT_ROOT)

command = [
    sys.executable,
    "-m",
    (
        "swerve_drive_amr.evaluation."
        "baselines"
    ),
    "--episodes",
    "1",
    "--seed-start",
    "100",
    "--device",
    "cpu",
    "--output-directory",
    str(OUTPUT_ROOT),
]

print(
    "command="
    + " ".join(command)
)

result = subprocess.run(
    command,
    check=True,
    capture_output=True,
    text=True,
)

print(result.stdout)

expected_files = {
    "untrained_policy.csv": "untrained",
    "random_policy.csv": "random",
    "path_preview_controller.csv": (
        "path_preview"
    ),
}

for filename, expected_policy_type in (
    expected_files.items()
):
    path = OUTPUT_ROOT / filename

    assert path.is_file(), path

    with path.open(
        "r",
        encoding="utf-8",
        newline="",
    ) as input_file:
        rows = list(
            csv.DictReader(input_file)
        )

    assert len(rows) == 1
    assert (
        rows[0]["policy_type"]
        == expected_policy_type
    )
    assert int(rows[0]["seed"]) == 100
    assert int(rows[0]["steps"]) > 0

assert "Untrained policy summary" in (
    result.stdout
)
assert "Random policy summary" in (
    result.stdout
)
assert (
    "Path-preview controller summary"
    in result.stdout
)
assert "path_preview_collision=" in (
    result.stdout
)

shutil.rmtree(
    OUTPUT_ROOT,
    ignore_errors=True,
)

print(
    "Controller evaluation CLI test passed."
)
