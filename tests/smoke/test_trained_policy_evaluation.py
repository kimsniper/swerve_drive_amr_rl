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

from pathlib import Path
import csv
import shutil
import subprocess
import sys

from swerve_drive_amr.training.train_swerve_obstacle_curriculum_ppo import (
    create_model,
    create_vector_environment,
)


root = Path(
    "/tmp/swerve_trained_policy_smoke"
)
model_path = root / "model"
normalization_path = (
    root / "vecnormalize.pkl"
)
output_path = root / "results"

if root.exists():
    shutil.rmtree(root)

root.mkdir(
    parents=True,
    exist_ok=False,
)

environment = (
    create_vector_environment(seed=100)
)
model = create_model(
    vector_environment=environment,
    tensorboard_log=None,
    seed=100,
    device="cpu",
)

try:
    model.learn(
        total_timesteps=2048,
        reset_num_timesteps=True,
    )
    model.save(str(model_path))
    environment.save(
        str(normalization_path)
    )
finally:
    environment.close()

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
    "--trained-model",
    str(model_path) + ".zip",
    "--normalization-state",
    str(normalization_path),
    "--output-directory",
    str(output_path),
]

completed = subprocess.run(
    command,
    check=True,
    capture_output=True,
    text=True,
)

print(completed.stdout)

trained_csv = (
    output_path / "trained_policy.csv"
)

assert trained_csv.is_file()

with trained_csv.open(
    "r",
    encoding="utf-8",
    newline="",
) as input_file:
    rows = list(
        csv.DictReader(input_file)
    )

assert len(rows) == 1
assert rows[0]["policy_type"] == "trained"
assert int(rows[0]["seed"]) == 100
assert int(rows[0]["steps"]) > 0
assert "Trained policy summary" in (
    completed.stdout
)

shutil.rmtree(
    root,
    ignore_errors=True,
)

print(
    "Trained policy evaluation smoke test passed."
)
